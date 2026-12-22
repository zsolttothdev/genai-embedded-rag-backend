"""
Integrációs tesztek: FastAPI routes valódi ChromaVectorStore + EmbeddingService ellen.

A teljes main.py lifespan-t NEM indítjuk (az Postgres-t, seed-et és LLM-eket igényel).
Helyette egy minimál FastAPI alkalmazást építünk fel, amely:
  - valódi ChromaVectorStore-t csatlakoztat (ideiglenes könyvtárban),
  - valódi EmbeddingService-t tölt be,
  - a healthcheck és knowledge_base route-okat regisztrálja,
  - a KnowledgeBaseService-t LLM-mentes stub agentekkel indítja.

Így minden DB- és embedding-hívás valódi kódot futtat, de LLM-et nem hív meg.
"""

import io
import os
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# PDF fixtures
# ---------------------------------------------------------------------------

_RAW_DOCUMENTS = Path(__file__).parent.parent.parent / "raw_documents"
_SAMPLE_PDF = _RAW_DOCUMENTS / "mintabelfoldi-kikuldetesi-szabalyzat.pdf"


def _sample_pdf_bytes() -> bytes:
    """Visszaadja a mintabelföldi kiküldetési szabályzat PDF tartalmát.

    Ez egy valódi, pymupdf4llm által parse-olható dokumentum, amely garantáltan
    tartalmaz szöveget, tehát az indexelés után legalább egy chunk keletkezik.
    """
    return _SAMPLE_PDF.read_bytes()


# ---------------------------------------------------------------------------
# Settings patch – modul szinten, az importok előtt
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True, scope="module")
def _patch_settings(tmp_path_factory):
    chroma_dir = tmp_path_factory.mktemp("api_chroma")
    raw_docs_dir = tmp_path_factory.mktemp("api_raw_docs")
    processed_docs_dir = tmp_path_factory.mktemp("api_processed_docs")

    env_overrides = {
        "VECTOR_STORE": "chroma_db",
        "CHROMA_PATH": str(chroma_dir),
        "CHROMA_COLLECTION": "test_api_collection",
        "RAW_DOCUMENTS": str(raw_docs_dir),
        "PROCESSED_DOCUMENTS": str(processed_docs_dir),
    }
    if not os.environ.get("EMBEDDING_PATH"):
        env_overrides["EMBEDDING_PATH"] = (
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )

    old_values = {}
    for key, value in env_overrides.items():
        old_values[key] = os.environ.get(key)
        os.environ[key] = value

    from app.config import get_settings
    get_settings.cache_clear()

    from app.rag.embedding_service import EmbeddingService
    EmbeddingService._instance = None

    yield

    for key, old_val in old_values.items():
        if old_val is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old_val

    get_settings.cache_clear()
    EmbeddingService._instance = None


# ---------------------------------------------------------------------------
# Stub Agent – LLM nélkül, hogy a KnowledgeBaseService felépíthető legyen
# ---------------------------------------------------------------------------

class _StubAgent:
    """Minimális Agent stub, amit a KnowledgeBaseService elfogad."""

    async def ainvoke(self, *args, **kwargs):
        return {"answer": "stub", "sources": []}


# ---------------------------------------------------------------------------
# Test app factory
# ---------------------------------------------------------------------------

def _build_test_app() -> tuple[FastAPI, object]:
    """
    Felépít egy FastAPI app-ot a valódi route-okkal és egy valódi
    ChromaVectorStore-ral. Visszaadja az app-ot és a store-t (cleanup-hoz).
    """
    from app.api.errors import validation_error_handler
    from app.api.routes import healthcheck, knowledge_base
    from app.rag.vector_stores.chroma import ChromaVectorStore
    from app.services.knowledge_base_service import KnowledgeBaseService

    store_holder: list = []

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store = ChromaVectorStore()
        await store.aconnect()
        store_holder.append(store)

        # KnowledgeBaseService stub agentekkel, valódi store-ral.
        stub_agent = _StubAgent()
        app.state.knowledge_base_service = KnowledgeBaseService(
            vector_store=store,
            rewriter_agent=stub_agent,
            researcher_agent=stub_agent,
        )
        yield
        await store.aclose()

    app = FastAPI(lifespan=lifespan)
    app.include_router(healthcheck.router)
    app.include_router(knowledge_base.router)
    app.add_exception_handler(RequestValidationError, validation_error_handler)

    return app, store_holder


@pytest.fixture(scope="module")
def api_client():
    app, _ = _build_test_app()
    with TestClient(app, raise_server_exceptions=True) as client:
        yield client


# ---------------------------------------------------------------------------
# Tesztek
# ---------------------------------------------------------------------------

class TestHealthcheckIntegration:
    def test_returns_200_with_ok_statuses(self, api_client):
        response = api_client.get("/healthcheck")

        assert response.status_code == 200
        body = response.json()
        assert body["vector_store"] == "OK"
        assert body["embedding"] == "OK"
        assert body["status"] == "OK"


class TestKnowledgeBaseDocumentsIntegration:
    def test_returns_200_with_valid_structure(self, api_client):
        response = api_client.get("/knowledge-base/documents")

        assert response.status_code == 200
        body = response.json()
        assert "documents" in body
        assert "total" in body
        assert isinstance(body["documents"], list)
        assert isinstance(body["total"], int)
        assert body["total"] >= 0
        assert body["total"] == len(body["documents"])

    def test_each_document_has_doc_id_and_chunk_count(self, api_client):
        response = api_client.get("/knowledge-base/documents")
        body = response.json()

        for doc in body["documents"]:
            assert "doc_id" in doc
            assert "chunk_count" in doc
            assert isinstance(doc["doc_id"], str)
            assert isinstance(doc["chunk_count"], int)
            assert doc["chunk_count"] >= 0


class TestKnowledgeBaseQueryValidationIntegration:
    def test_empty_question_returns_400_invalid_request(self, api_client):
        response = api_client.post(
            "/knowledge-base/query",
            json={"question": ""},
        )

        assert response.status_code == 400
        body = response.json()
        assert body["error"]["code"] == "invalid_request"

    def test_too_short_question_returns_400(self, api_client):
        # min_length=3, tehát 2 karakter érvénytelen
        response = api_client.post(
            "/knowledge-base/query",
            json={"question": "ab"},
        )

        assert response.status_code == 400
        body = response.json()
        assert body["error"]["code"] == "invalid_request"

    def test_missing_question_field_returns_400(self, api_client):
        response = api_client.post(
            "/knowledge-base/query",
            json={},
        )

        assert response.status_code == 400
        body = response.json()
        assert body["error"]["code"] == "invalid_request"

    def test_extra_field_returns_400_due_to_extra_forbid(self, api_client):
        response = api_client.post(
            "/knowledge-base/query",
            json={"question": "Érvényes kérdés?", "unknown_field": "x"},
        )

        assert response.status_code == 400
        body = response.json()
        assert body["error"]["code"] == "invalid_request"


class TestKnowledgeBaseUploadIntegration:
    def test_valid_pdf_upload_returns_201_with_doc_id(self, api_client):
        response = api_client.post(
            "/knowledge-base/documents",
            files={"file": ("policy.pdf", _sample_pdf_bytes(), "application/pdf")},
        )

        assert response.status_code == 201
        body = response.json()
        assert "doc_id" in body
        assert body["doc_id"].endswith(".pdf")
        # uuid4 hex = 32 karakter + ".pdf"
        assert len(body["doc_id"]) == 36
        assert "message" in body

    def test_uploaded_document_appears_in_document_list(self, api_client):
        upload = api_client.post(
            "/knowledge-base/documents",
            files={"file": ("policy2.pdf", _sample_pdf_bytes(), "application/pdf")},
        )
        assert upload.status_code == 201
        doc_id = upload.json()["doc_id"]

        documents = api_client.get("/knowledge-base/documents")
        assert documents.status_code == 200
        doc_ids = [d["doc_id"] for d in documents.json()["documents"]]
        assert doc_id in doc_ids

    def test_empty_pdf_returns_422(self, api_client):
        # Érvényes PDF magic bytes, de szöveges tartalom nélkül — nem keletkezik chunk
        empty_pdf = b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n%%EOF"

        response = api_client.post(
            "/knowledge-base/documents",
            files={"file": ("empty.pdf", empty_pdf, "application/pdf")},
        )

        assert response.status_code == 422
        assert response.json()["error"]["code"] == "empty_document"

    def test_non_pdf_extension_and_content_type_returns_400(self, api_client):
        response = api_client.post(
            "/knowledge-base/documents",
            files={"file": ("report.docx", b"not a pdf", "application/octet-stream")},
        )

        assert response.status_code == 400
        assert response.json()["error"]["code"] == "invalid_file_type"

    def test_pdf_extension_but_invalid_magic_bytes_returns_400(self, api_client):
        response = api_client.post(
            "/knowledge-base/documents",
            files={"file": ("fake.pdf", b"not a real pdf", "application/pdf")},
        )

        assert response.status_code == 400
        assert response.json()["error"]["code"] == "invalid_file_type"

    def test_empty_file_returns_400(self, api_client):
        response = api_client.post(
            "/knowledge-base/documents",
            files={"file": ("empty.pdf", b"", "application/pdf")},
        )

        assert response.status_code == 400
        assert response.json()["error"]["code"] == "empty_file"

    def test_each_upload_gets_unique_doc_id(self, api_client):
        pdf = _sample_pdf_bytes()
        ids = set()
        for _ in range(3):
            response = api_client.post(
                "/knowledge-base/documents",
                files={"file": ("policy.pdf", pdf, "application/pdf")},
            )
            assert response.status_code == 201
            ids.add(response.json()["doc_id"])

        assert len(ids) == 3
