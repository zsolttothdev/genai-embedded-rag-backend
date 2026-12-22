from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient

from app.api.errors import validation_error_handler
from app.api.routes.knowledge_base import get_knowledge_base_service, router
from app.rag.vector_store import DocumentInfo
from app.services.knowledge_base_service import KnowledgeBaseService


@pytest.fixture
def fake_service():
    service = MagicMock(spec=KnowledgeBaseService)
    service.run = AsyncMock()
    service.list_documents = AsyncMock()
    return service


@pytest.fixture
def client(fake_service):
    app = FastAPI()
    app.include_router(router)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.state.knowledge_base_service = fake_service
    return TestClient(app)


class TestGetKnowledgeBaseService:
    def test_returns_service_from_app_state(self, fake_service):
        request = SimpleNamespace(
            app=SimpleNamespace(
                state=SimpleNamespace(knowledge_base_service=fake_service)
            )
        )

        resolved = get_knowledge_base_service(request)

        assert resolved is fake_service

    def test_raises_attribute_error_when_missing_from_state(self):
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace()))

        with pytest.raises(AttributeError):
            get_knowledge_base_service(request)


class TestKnowledgeBaseQueryRoute:
    def test_query_groups_sources_by_doc_id(self, client, fake_service):
        fake_service.run.return_value = {
            "answer": "A szabadság mértéke munkaviszonytól függ.",
            "sources": [
                {"doc_id": "doc-1", "chunk_id": "c-1"},
                {"doc_id": "doc-1", "chunk_id": "c-2"},
                {"doc_id": "doc-2", "chunk_id": "c-9"},
            ],
        }

        response = client.post(
            "/knowledge-base/query",
            json={"question": "Mennyi szabadság jár?"},
        )

        assert response.status_code == 200
        fake_service.run.assert_awaited_once_with(question="Mennyi szabadság jár?")

        payload = response.json()
        assert payload["answer"] == "A szabadság mértéke munkaviszonytól függ."
        assert payload["sources"] == [
            {"doc_id": "doc-1", "chunk_ids": ["c-1", "c-2"]},
            {"doc_id": "doc-2", "chunk_ids": ["c-9"]},
        ]

    def test_query_empty_sources(self, client, fake_service):
        fake_service.run.return_value = {
            "answer": "Nem találtam releváns forrást.",
            "sources": [],
        }

        response = client.post(
            "/knowledge-base/query",
            json={"question": "Ismeretlen kérdés"},
        )

        assert response.status_code == 200
        assert response.json() == {
            "answer": "Nem találtam releváns forrást.",
            "sources": [],
        }

    def test_query_invalid_body_returns_400(self, client, fake_service):
        response = client.post(
            "/knowledge-base/query",
            json={},
        )

        assert response.status_code == 400
        payload = response.json()
        assert payload["error"]["code"] == "invalid_request"
        fake_service.run.assert_not_awaited()

    def test_query_blank_question_returns_400(self, client, fake_service):
        response = client.post(
            "/knowledge-base/query",
            json={"question": "   "},
        )

        assert response.status_code == 400
        assert response.json()["error"]["code"] == "invalid_request"
        fake_service.run.assert_not_awaited()

    def test_query_timeout_returns_504(self, client, fake_service):
        fake_service.run.side_effect = TimeoutError("LLM timed out")

        response = client.post(
            "/knowledge-base/query",
            json={"question": "Mennyi szabadság jár?"},
        )

        assert response.status_code == 504
        assert response.json()["error"]["code"] == "upstream_timeout"

    def test_query_upstream_error_returns_502(self, client, fake_service):
        fake_service.run.side_effect = RuntimeError("Model unavailable")

        response = client.post(
            "/knowledge-base/query",
            json={"question": "Mennyi szabadság jár?"},
        )

        assert response.status_code == 502
        assert response.json()["error"]["code"] == "upstream_error"

    def test_query_unexpected_error_returns_500(self, client, fake_service):
        fake_service.run.side_effect = ValueError("Unexpected failure")

        response = client.post(
            "/knowledge-base/query",
            json={"question": "Mennyi szabadság jár?"},
        )

        assert response.status_code == 500
        assert response.json()["error"]["code"] == "internal_error"


# ---------------------------------------------------------------------------
# KnowledgeBaseService tests
# ---------------------------------------------------------------------------


class TestKnowledgeBaseService:
    @pytest.fixture
    def service_deps(self):
        vector_store = MagicMock()
        rewriter = MagicMock()
        researcher = MagicMock()
        graph = MagicMock()
        graph.ainvoke = AsyncMock()

        with (
            patch(
                "app.services.knowledge_base_service.QARewriterAgent",
                return_value=rewriter,
            ),
            patch(
                "app.services.knowledge_base_service.DocumentResearchAgent",
                return_value=researcher,
            ),
            patch(
                "app.services.knowledge_base_service.build_graph",
                return_value=graph,
            ) as build_graph_mock,
        ):
            service = KnowledgeBaseService(vector_store=vector_store)
            yield service, vector_store, rewriter, researcher, build_graph_mock, graph

    @pytest.mark.asyncio
    async def test_run_invokes_graph_and_formats_sources(self, service_deps):
        service, vector_store, rewriter, researcher, build_graph_mock, graph = service_deps
        graph.ainvoke.return_value = {
            "answer": "Végső válasz",
            "sources": [
                SimpleNamespace(doc_id="doc-a", chunk_id="chunk-1", score=0.9),
                SimpleNamespace(doc_id="doc-b", chunk_id="chunk-4", score=0.7),
            ],
        }

        result = await service.run("Mi a felmondási idő?")

        build_graph_mock.assert_called_once_with(vector_store, rewriter, researcher)
        graph.ainvoke.assert_awaited_once_with({"question": "Mi a felmondási idő?"})
        assert result == {
            "answer": "Végső válasz",
            "sources": [
                {"doc_id": "doc-a", "chunk_id": "chunk-1"},
                {"doc_id": "doc-b", "chunk_id": "chunk-4"},
            ],
        }

    @pytest.mark.asyncio
    async def test_run_handles_empty_sources(self, service_deps):
        service, _, _, _, _, graph = service_deps
        graph.ainvoke.return_value = {
            "answer": "Nincs találat",
            "sources": [],
        }

        result = await service.run("Üres találat")

        assert result == {"answer": "Nincs találat", "sources": []}

    @pytest.mark.asyncio
    async def test_run_propagates_graph_error(self, service_deps):
        service, _, _, _, _, graph = service_deps
        graph.ainvoke.side_effect = RuntimeError("Workflow failed")

        with pytest.raises(RuntimeError, match="Workflow failed"):
            await service.run("Hibás futás")

    @pytest.mark.asyncio
    async def test_accepts_injected_agents_and_builds_graph_once(self):
        vector_store = MagicMock()
        rewriter = MagicMock()
        researcher = MagicMock()
        graph = MagicMock()
        graph.ainvoke = AsyncMock(
            return_value={"answer": "OK", "sources": []}
        )

        with patch(
            "app.services.knowledge_base_service.build_graph",
            return_value=graph,
        ) as build_graph_mock:
            service = KnowledgeBaseService(
                vector_store=vector_store,
                rewriter_agent=rewriter,
                researcher_agent=researcher,
            )
            await service.run("Első kérdés")
            await service.run("Második kérdés")

        build_graph_mock.assert_called_once_with(vector_store, rewriter, researcher)
        assert graph.ainvoke.await_count == 2

    @pytest.mark.asyncio
    async def test_list_documents_returns_vector_store_documents(self, service_deps):
        service, vector_store, _, _, _, _ = service_deps
        expected = [DocumentInfo(doc_id="policy.pdf", chunk_count=4)]
        vector_store.alist_documents = AsyncMock(return_value=expected)

        result = await service.list_documents()

        vector_store.alist_documents.assert_awaited_once()
        assert result == expected


class TestKnowledgeBaseDocumentsRoute:
    def test_list_documents_returns_200(self, client, fake_service):
        fake_service.list_documents.return_value = [
            DocumentInfo(doc_id="cafeteria-szabalyzat-minta.pdf", chunk_count=12),
            DocumentInfo(doc_id="mintagepjarmuvek-hasznalataszabalyzat.pdf", chunk_count=8),
        ]

        response = client.get("/knowledge-base/documents")

        assert response.status_code == 200
        assert response.json() == {
            "documents": [
                {"doc_id": "cafeteria-szabalyzat-minta.pdf", "chunk_count": 12},
                {"doc_id": "mintagepjarmuvek-hasznalataszabalyzat.pdf", "chunk_count": 8},
            ],
            "total": 2,
        }

    def test_list_documents_empty(self, client, fake_service):
        fake_service.list_documents.return_value = []

        response = client.get("/knowledge-base/documents")

        assert response.status_code == 200
        assert response.json() == {"documents": [], "total": 0}

    def test_list_documents_timeout_returns_504(self, client, fake_service):
        fake_service.list_documents.side_effect = TimeoutError("Store timed out")

        response = client.get("/knowledge-base/documents")

        assert response.status_code == 504
        assert response.json()["error"]["code"] == "upstream_timeout"

    def test_list_documents_upstream_error_returns_502(self, client, fake_service):
        fake_service.list_documents.side_effect = RuntimeError("Store down")

        response = client.get("/knowledge-base/documents")

        assert response.status_code == 502
        assert response.json()["error"]["code"] == "upstream_error"


class TestKnowledgeBaseUploadRoute:
    @pytest.fixture
    def pdf_bytes(self):
        return b"%PDF-1.4 fake pdf content"

    def test_upload_valid_pdf_returns_201(self, client, fake_service, pdf_bytes):
        fake_service.upload_and_index = AsyncMock(return_value="abc123def456.pdf")

        response = client.post(
            "/knowledge-base/documents",
            files={"file": ("policy.pdf", pdf_bytes, "application/pdf")},
        )

        assert response.status_code == 201
        payload = response.json()
        assert payload["doc_id"] == "abc123def456.pdf"
        assert "message" in payload
        fake_service.upload_and_index.assert_awaited_once_with(pdf_bytes)

    def test_upload_non_pdf_extension_returns_400(self, client, fake_service):
        response = client.post(
            "/knowledge-base/documents",
            files={"file": ("report.docx", b"not a pdf", "application/octet-stream")},
        )

        assert response.status_code == 400
        assert response.json()["error"]["code"] == "invalid_file_type"

    def test_upload_pdf_extension_but_invalid_magic_bytes_returns_400(self, client, fake_service):
        response = client.post(
            "/knowledge-base/documents",
            files={"file": ("report.pdf", b"not a pdf", "application/pdf")},
        )

        assert response.status_code == 400
        assert response.json()["error"]["code"] == "invalid_file_type"

    def test_upload_empty_file_returns_400(self, client, fake_service):
        response = client.post(
            "/knowledge-base/documents",
            files={"file": ("empty.pdf", b"", "application/pdf")},
        )

        assert response.status_code == 400
        assert response.json()["error"]["code"] == "empty_file"

    def test_upload_timeout_returns_504(self, client, fake_service, pdf_bytes):
        fake_service.upload_and_index = AsyncMock(side_effect=TimeoutError("Index timeout"))

        response = client.post(
            "/knowledge-base/documents",
            files={"file": ("policy.pdf", pdf_bytes, "application/pdf")},
        )

        assert response.status_code == 504
        assert response.json()["error"]["code"] == "upstream_timeout"

    def test_upload_indexing_error_returns_502(self, client, fake_service, pdf_bytes):
        fake_service.upload_and_index = AsyncMock(side_effect=RuntimeError("Chroma unavailable"))

        response = client.post(
            "/knowledge-base/documents",
            files={"file": ("policy.pdf", pdf_bytes, "application/pdf")},
        )

        assert response.status_code == 502
        assert response.json()["error"]["code"] == "upstream_error"
