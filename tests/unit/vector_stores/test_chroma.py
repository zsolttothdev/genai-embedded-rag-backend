from unittest.mock import AsyncMock, MagicMock, patch
import pytest
import pytest_asyncio

from app.rag.vector_store import (
    Chunk,
    DocumentInfo,
    Metadata,
    SearchResult,
    SearchResultPart,
)
from app.rag.vector_stores.chroma import ChromaVectorStore


@pytest_asyncio.fixture
async def chroma_dependencies():
    """
    Mock ChromaDB and EmbeddingService dependencies.
    Instantiate and connect ChromaVectorStore using the mocked dependencies.
    """
    client = MagicMock()
    collection = MagicMock()
    embedding_service = MagicMock()

    with (
        patch(
            "app.rag.vector_stores.chroma.get_chroma_client",
            return_value=client,
        ),
        patch(
            "app.rag.vector_stores.chroma.get_chroma_collection",
            return_value=collection,
        ),
        patch(
            "app.rag.vector_stores.chroma.EmbeddingService",
            return_value=embedding_service,
        ),
    ):
        store = ChromaVectorStore()
        await store.aconnect()

    return store, client, collection, embedding_service


@pytest.fixture
def sample_chunk():
    return Chunk(
        id="chunk-001",
        text="A munkavállaló éves szabadságra jogosult.",
        embedding=[0.1, 0.2, 0.3],
        metadata=Metadata(
            source="employee_handbook.pdf",
            page=2,
            chunk=0,
        ),
    )


class TestChromaVectorStoreAdd:

    @pytest.mark.asyncio
    async def test_add_chunks_calls_upsert(
        self,
        chroma_dependencies,
        sample_chunk,
    ):
        store, _, collection, _ = chroma_dependencies

        await store.add([sample_chunk])

        collection.upsert.assert_called_once_with(
            ids=["chunk-001"],
            documents=["A munkavállaló éves szabadságra jogosult."],
            embeddings=[[0.1, 0.2, 0.3]],
            metadatas=[{"source": "employee_handbook.pdf", "page": 2, "chunk": 0}],
        )

    @pytest.mark.asyncio
    async def test_add_multiple_chunks(self, chroma_dependencies):
        store, _, collection, _ = chroma_dependencies

        chunks = [
            Chunk("chunk-001", "Első dokumentumrész.", [0.1, 0.2], Metadata("doc1.pdf", 1, 0)),
            Chunk("chunk-002", "Második dokumentumrész.", [0.3, 0.4], Metadata("doc2.pdf", 2, 1)),
        ]

        await store.add(chunks)

        collection.upsert.assert_called_once_with(
            ids=["chunk-001", "chunk-002"],
            documents=["Első dokumentumrész.", "Második dokumentumrész."],
            embeddings=[[0.1, 0.2], [0.3, 0.4]],
            metadatas=[
                {"source": "doc1.pdf", "page": 1, "chunk": 0},
                {"source": "doc2.pdf", "page": 2, "chunk": 1},
            ],
        )

    @pytest.mark.asyncio
    async def test_add_empty_list_does_not_call_upsert(self, chroma_dependencies):
        store, _, collection, _ = chroma_dependencies

        await store.add([])

        collection.upsert.assert_not_called()


class TestChromaVectorStoreSearch:

    @pytest.mark.asyncio
    async def test_search_returns_search_result(self, chroma_dependencies):
        store, _, collection, embedding_service = chroma_dependencies

        embedding_service.encode.return_value = [0.1, 0.2, 0.3]
        collection.query.return_value = {
            "ids": [["chunk-001"]],
            "documents": [["A munkavállaló éves szabadságra jogosult."]],
            "metadatas": [[{"source": "employee_handbook.pdf", "page": 2, "chunk": 0}]],
            "distances": [[0.15]],
        }

        result = await store.search(
            query="Mennyi szabadság jár?",
            top_k=3,
            max_chars=500,
        )

        embedding_service.encode.assert_called_once_with("Mennyi szabadság jár?")
        collection.query.assert_called_once_with(
            query_embeddings=[[0.1, 0.2, 0.3]],
            n_results=3,
            include=["documents", "metadatas", "distances"],
        )

        assert isinstance(result, SearchResult)
        assert result.query == "Mennyi szabadság jár?"
        assert result.count == 1

        match = result.matches[0]
        assert isinstance(match, SearchResultPart)
        assert match.doc_id == "employee_handbook.pdf"
        assert match.chunk_id == "chunk-001"
        assert match.text == "A munkavállaló éves szabadságra jogosult."
        assert match.score == pytest.approx(0.85)
        assert match.metadata == Metadata("employee_handbook.pdf", 2, 0)

    @pytest.mark.asyncio
    async def test_search_clamps_similarity_score_to_zero_when_distance_exceeds_one(
        self, chroma_dependencies
    ):
        store, _, collection, embedding_service = chroma_dependencies

        embedding_service.encode.return_value = [0.1, 0.2]
        collection.query.return_value = {
            "ids": [["chunk-001"]],
            "documents": [["Távoli találat."]],
            "metadatas": [[{"source": "doc.pdf", "page": 1, "chunk": 0}]],
            "distances": [[1.4]],
        }

        result = await store.search("test")

        assert result.matches[0].score == 0.0

    @pytest.mark.asyncio
    async def test_search_truncates_document_text(self, chroma_dependencies):
        store, _, collection, embedding_service = chroma_dependencies

        embedding_service.encode.return_value = [0.1, 0.2]
        collection.query.return_value = {
            "ids": [["chunk-001"]],
            "documents": [["A" * 1000]],
            "metadatas": [[{"source": "doc.pdf", "page": 1, "chunk": 0}]],
            "distances": [[0.2]],
        }

        result = await store.search(query="test", max_chars=100)

        assert result.matches[0].text == "A" * 100

    @pytest.mark.asyncio
    async def test_search_returns_empty_result_when_no_matches(self, chroma_dependencies):
        store, _, collection, embedding_service = chroma_dependencies

        embedding_service.encode.return_value = [0.1, 0.2]
        collection.query.return_value = {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        }

        result = await store.search("ismeretlen kérdés")

        assert isinstance(result, SearchResult)
        assert result.query == "ismeretlen kérdés"
        assert result.count == 0
        assert result.matches == []

    @pytest.mark.asyncio
    async def test_search_handles_missing_metadata(self, chroma_dependencies):
        store, _, collection, embedding_service = chroma_dependencies

        embedding_service.encode.return_value = [0.1, 0.2]
        collection.query.return_value = {
            "ids": [["chunk-001"]],
            "documents": [["Dokumentum szövege."]],
            "metadatas": [[None]],
            "distances": [[0.25]],
        }

        result = await store.search("test")

        match = result.matches[0]
        assert match.doc_id == ""
        assert match.metadata == Metadata(source="", page=0, chunk=0)

    @pytest.mark.asyncio
    async def test_search_handles_missing_ids_and_distances(self, chroma_dependencies):
        store, _, collection, embedding_service = chroma_dependencies

        embedding_service.encode.return_value = [0.1, 0.2]
        collection.query.return_value = {
            "ids": [[]],
            "documents": [["Dokumentum szövege."]],
            "metadatas": [[{"source": "doc.pdf", "page": 1, "chunk": 0}]],
            "distances": [[]],
        }

        result = await store.search("test")

        match = result.matches[0]
        assert match.chunk_id == ""
        assert match.score == 0.0

    @pytest.mark.asyncio
    async def test_search_propagates_embedding_error(self, chroma_dependencies):
        store, _, collection, embedding_service = chroma_dependencies

        embedding_service.encode.side_effect = RuntimeError("Embedding service unavailable")

        with pytest.raises(RuntimeError, match="Embedding service unavailable"):
            await store.search("test")

        collection.query.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_propagates_chroma_error(self, chroma_dependencies):
        store, _, collection, embedding_service = chroma_dependencies

        embedding_service.encode.return_value = [0.1, 0.2]
        collection.query.side_effect = RuntimeError("ChromaDB unavailable")

        with pytest.raises(RuntimeError, match="ChromaDB unavailable"):
            await store.search("test")


class TestChromaVectorStoreLifecycle:

    @pytest.mark.asyncio
    async def test_aclose_calls_sync_client_close(self, chroma_dependencies):
        store, client, _, _ = chroma_dependencies

        await store.aclose()

        client.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_aclose_awaits_async_client_close(self, chroma_dependencies):
        store, client, _, _ = chroma_dependencies
        client.close = AsyncMock()

        await store.aclose()

        client.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_async_context_manager_calls_aclose(self, chroma_dependencies):
        store, client, _, _ = chroma_dependencies

        async with store as entered:
            assert entered is store

        client.close.assert_called_once()


class TestChromaVectorStoreHealthcheck:

    @pytest.mark.asyncio
    async def test_ahealthcheck_returns_true_when_heartbeat_succeeds(
        self, chroma_dependencies
    ):
        store, client, _, _ = chroma_dependencies
        client.heartbeat.return_value = 123456

        assert await store.ahealthcheck() is True
        client.heartbeat.assert_called_once()

    @pytest.mark.asyncio
    async def test_ahealthcheck_returns_false_when_heartbeat_fails(
        self, chroma_dependencies
    ):
        store, client, _, _ = chroma_dependencies
        client.heartbeat.side_effect = RuntimeError("Chroma down")

        assert await store.ahealthcheck() is False

    @pytest.mark.asyncio
    async def test_ahealthcheck_returns_false_before_connect(self):
        with patch("app.rag.vector_stores.chroma.EmbeddingService"):
            store = ChromaVectorStore()

        assert await store.ahealthcheck() is False


class TestChromaVectorStoreListDocuments:

    @pytest.mark.asyncio
    async def test_alist_documents_groups_and_sorts_by_source(
        self, chroma_dependencies
    ):
        store, _, collection, _ = chroma_dependencies
        collection.get.return_value = {
            "metadatas": [
                {"source": "b.pdf", "page": 1, "chunk": 0},
                {"source": "a.pdf", "page": 1, "chunk": 0},
                {"source": "b.pdf", "page": 2, "chunk": 1},
                None,
                {"page": 1, "chunk": 0},
            ]
        }

        documents = await store.alist_documents()

        collection.get.assert_called_once_with(include=["metadatas"])
        assert documents == [
            DocumentInfo(doc_id="a.pdf", chunk_count=1),
            DocumentInfo(doc_id="b.pdf", chunk_count=2),
        ]

    @pytest.mark.asyncio
    async def test_alist_documents_returns_empty_list_when_collection_is_empty(
        self, chroma_dependencies
    ):
        store, _, collection, _ = chroma_dependencies
        collection.get.return_value = {"metadatas": []}

        assert await store.alist_documents() == []

    @pytest.mark.asyncio
    async def test_alist_documents_propagates_chroma_error(
        self, chroma_dependencies
    ):
        store, _, collection, _ = chroma_dependencies
        collection.get.side_effect = RuntimeError("ChromaDB unavailable")

        with pytest.raises(RuntimeError, match="ChromaDB unavailable"):
            await store.alist_documents()
