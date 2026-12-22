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
from app.rag.vector_stores.neo4j import Neo4jVectorStore


def _make_async_driver_mock():
    """Aszinkron Neo4j driver + session + result mock fizikai I/O nélkül."""
    result = MagicMock()
    result.data = AsyncMock(return_value=[])
    result.consume = AsyncMock(return_value=None)

    session = MagicMock()
    session.run = AsyncMock(return_value=result)

    session_ctx = MagicMock()
    session_ctx.__aenter__ = AsyncMock(return_value=session)
    session_ctx.__aexit__ = AsyncMock(return_value=None)

    driver = MagicMock()
    driver.session = MagicMock(return_value=session_ctx)
    driver.close = AsyncMock()

    return driver, session, result


@pytest_asyncio.fixture
async def neo4j_dependencies():
    driver, session, result = _make_async_driver_mock()
    embedding_service = MagicMock()

    with (
        patch(
            "app.rag.vector_stores.neo4j.get_neo4j_driver",
            return_value=driver,
        ),
        patch(
            "app.rag.vector_stores.neo4j.connect_neo4j",
            new=AsyncMock(),
        ),
        patch(
            "app.rag.vector_stores.neo4j.EmbeddingService",
            return_value=embedding_service,
        ),
    ):
        store = Neo4jVectorStore()
        # Felülírjuk a modulszintű config értékeket, hogy a tesztek
        # izoláltak legyenek az éles adatbázis nevétől és index nevétől.
        store._database = "test_db"
        store._index_name = "test_index"
        await store.aconnect()

    return store, driver, session, result, embedding_service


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


class TestNeo4jVectorStoreAdd:

    @pytest.mark.asyncio
    async def test_add_single_chunk_runs_unwind_merge(
        self,
        neo4j_dependencies,
        sample_chunk,
    ):
        store, driver, session, _, _ = neo4j_dependencies

        await store.add([sample_chunk])

        driver.session.assert_called_once_with(database="test_db")
        session.run.assert_awaited_once()

        args, kwargs = session.run.call_args
        cypher = args[0]
        assert "UNWIND $chunks AS chunk" in cypher
        assert "MERGE (c:Chunk {id: chunk.id})" in cypher
        assert kwargs["chunks"] == [
            {
                "id": "chunk-001",
                "text": "A munkavállaló éves szabadságra jogosult.",
                "embedding": [0.1, 0.2, 0.3],
                "source": "employee_handbook.pdf",
                "page": 2,
                "chunk": 0,
            }
        ]

    @pytest.mark.asyncio
    async def test_add_multiple_chunks(self, neo4j_dependencies):
        store, _, session, _, _ = neo4j_dependencies

        chunks = [
            Chunk("chunk-001", "Első rész.", [0.1, 0.2], Metadata("doc1.pdf", 1, 0)),
            Chunk("chunk-002", "Második rész.", [0.3, 0.4], Metadata("doc2.pdf", 2, 1)),
        ]

        await store.add(chunks)

        _, kwargs = session.run.call_args
        assert len(kwargs["chunks"]) == 2
        assert [c["id"] for c in kwargs["chunks"]] == ["chunk-001", "chunk-002"]

    @pytest.mark.asyncio
    async def test_add_empty_list_does_not_open_session(self, neo4j_dependencies):
        store, driver, session, _, _ = neo4j_dependencies

        await store.add([])

        driver.session.assert_not_called()
        session.run.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_add_propagates_neo4j_error(
        self,
        neo4j_dependencies,
        sample_chunk,
    ):
        store, _, session, _, _ = neo4j_dependencies
        session.run.side_effect = RuntimeError("Neo4j write failed")

        with pytest.raises(RuntimeError, match="Neo4j write failed"):
            await store.add([sample_chunk])


class TestNeo4jVectorStoreSearch:

    @pytest.mark.asyncio
    async def test_search_returns_search_result(self, neo4j_dependencies):
        store, driver, session, result_mock, embedding_service = neo4j_dependencies

        embedding_service.encode.return_value = [0.1, 0.2, 0.3]
        result_mock.data.return_value = [
            {
                "id": "chunk-001",
                "text": "A munkavállaló éves szabadságra jogosult.",
                "source": "employee_handbook.pdf",
                "page": 2,
                "chunk": 0,
                "score": 0.91,
            }
        ]

        result = await store.search(
            query="Mennyi szabadság jár?",
            top_k=3,
            max_chars=500,
        )

        embedding_service.encode.assert_called_once_with("Mennyi szabadság jár?")
        driver.session.assert_called_once_with(database="test_db")
        session.run.assert_awaited_once()

        args, kwargs = session.run.call_args
        assert "db.index.vector.queryNodes" in args[0]
        assert kwargs == {
            "index_name": "test_index",
            "top_k": 3,
            "embedding": [0.1, 0.2, 0.3],
            "min_score": 0.0,
        }

        assert isinstance(result, SearchResult)
        assert result.query == "Mennyi szabadság jár?"
        assert result.count == 1
        assert result.matches == [
            SearchResultPart(
                doc_id="employee_handbook.pdf",
                chunk_id="chunk-001",
                text="A munkavállaló éves szabadságra jogosult.",
                score=0.91,
                metadata=Metadata(
                    source="employee_handbook.pdf",
                    page=2,
                    chunk=0,
                ),
            )
        ]

    @pytest.mark.asyncio
    async def test_search_truncates_document_text(self, neo4j_dependencies):
        store, _, _, result_mock, embedding_service = neo4j_dependencies

        embedding_service.encode.return_value = [0.1, 0.2]
        result_mock.data.return_value = [
            {
                "id": "chunk-001",
                "text": "A" * 1000,
                "source": "doc.pdf",
                "page": 1,
                "chunk": 0,
                "score": 0.8,
            }
        ]

        result = await store.search(query="test", max_chars=100)

        assert result.matches[0].text == "A" * 100

    @pytest.mark.asyncio
    async def test_search_returns_empty_result_when_no_matches(
        self,
        neo4j_dependencies,
    ):
        store, _, _, result_mock, embedding_service = neo4j_dependencies

        embedding_service.encode.return_value = [0.1, 0.2]
        result_mock.data.return_value = []

        result = await store.search("ismeretlen kérdés")

        assert isinstance(result, SearchResult)
        assert result.query == "ismeretlen kérdés"
        assert result.count == 0
        assert result.matches == []

    @pytest.mark.asyncio
    async def test_search_handles_missing_and_null_fields(self, neo4j_dependencies):
        store, _, _, result_mock, embedding_service = neo4j_dependencies

        embedding_service.encode.return_value = [0.1, 0.2]
        result_mock.data.return_value = [
            {
                "id": None,
                "text": None,
                "source": None,
                "page": None,
                "chunk": None,
                "score": None,
            }
        ]

        result = await store.search("test")

        match = result.matches[0]
        assert match.doc_id == ""
        assert match.chunk_id == ""
        assert match.text == ""
        assert match.score == 0.0
        assert match.metadata == Metadata(source="", page=0, chunk=0)

    @pytest.mark.asyncio
    async def test_search_propagates_embedding_error_without_querying(
        self,
        neo4j_dependencies,
    ):
        store, _, session, _, embedding_service = neo4j_dependencies

        embedding_service.encode.side_effect = RuntimeError(
            "Embedding service unavailable"
        )

        with pytest.raises(RuntimeError, match="Embedding service unavailable"):
            await store.search("test")

        session.run.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_search_propagates_neo4j_error(self, neo4j_dependencies):
        store, _, session, _, embedding_service = neo4j_dependencies

        embedding_service.encode.return_value = [0.1, 0.2]
        session.run.side_effect = RuntimeError("Neo4j query failed")

        with pytest.raises(RuntimeError, match="Neo4j query failed"):
            await store.search("test")


class TestNeo4jVectorStoreLifecycle:

    @pytest.mark.asyncio
    async def test_aclose_closes_driver(self, neo4j_dependencies):
        store, driver, _, _, _ = neo4j_dependencies

        await store.aclose()

        driver.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_async_context_manager_closes_driver(self, neo4j_dependencies):
        store, driver, _, _, _ = neo4j_dependencies

        async with store as entered:
            assert entered is store

        driver.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_aclose_is_not_idempotent_with_direct_driver_close(
        self,
        neo4j_dependencies,
    ):
        store, driver, _, _, _ = neo4j_dependencies

        await store.aclose()
        await store.aclose()

        assert driver.close.await_count == 2


class TestNeo4jVectorStoreHealthcheck:

    @pytest.mark.asyncio
    async def test_ahealthcheck_returns_true_when_connectivity_succeeds(
        self, neo4j_dependencies
    ):
        store, driver, _, _, _ = neo4j_dependencies
        driver.verify_connectivity = AsyncMock()

        assert await store.ahealthcheck() is True
        driver.verify_connectivity.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_ahealthcheck_returns_false_when_connectivity_fails(
        self, neo4j_dependencies
    ):
        store, driver, _, _, _ = neo4j_dependencies
        driver.verify_connectivity = AsyncMock(
            side_effect=RuntimeError("Neo4j down")
        )

        assert await store.ahealthcheck() is False

    @pytest.mark.asyncio
    async def test_ahealthcheck_returns_false_before_connect(self):
        with patch("app.rag.vector_stores.neo4j.EmbeddingService"):
            store = Neo4jVectorStore()

        assert await store.ahealthcheck() is False


class TestNeo4jVectorStoreListDocuments:

    @pytest.mark.asyncio
    async def test_alist_documents_queries_aggregated_sources(
        self, neo4j_dependencies
    ):
        store, driver, session, result, _ = neo4j_dependencies
        result.data.return_value = [
            {"doc_id": "a.pdf", "chunk_count": 3},
            {"doc_id": "b.pdf", "chunk_count": 5},
        ]

        documents = await store.alist_documents()

        driver.session.assert_called_once_with(database="test_db")
        session.run.assert_awaited_once()
        cypher = session.run.call_args.args[0]
        assert "RETURN c.source AS doc_id, count(c) AS chunk_count" in cypher
        assert documents == [
            DocumentInfo(doc_id="a.pdf", chunk_count=3),
            DocumentInfo(doc_id="b.pdf", chunk_count=5),
        ]

    @pytest.mark.asyncio
    async def test_alist_documents_returns_empty_list(self, neo4j_dependencies):
        store, _, _, result, _ = neo4j_dependencies
        result.data.return_value = []

        assert await store.alist_documents() == []

    @pytest.mark.asyncio
    async def test_alist_documents_propagates_neo4j_error(self, neo4j_dependencies):
        store, _, session, _, _ = neo4j_dependencies
        session.run.side_effect = RuntimeError("Neo4j unavailable")

        with pytest.raises(RuntimeError, match="Neo4j unavailable"):
            await store.alist_documents()


class TestNeo4jVectorStoreEnsureSchema:

    @pytest.mark.asyncio
    async def test_ensure_schema_runs_three_statements_and_consumes_each(
        self, neo4j_dependencies
    ):
        store, driver, session, result_mock, _ = neo4j_dependencies

        await store.ensure_schema()

        # session.run háromszor hívódott: constraint, index, awaitIndexes
        assert session.run.await_count == 3
        assert result_mock.consume.await_count == 3

    @pytest.mark.asyncio
    async def test_ensure_schema_creates_constraint(self, neo4j_dependencies):
        store, _, session, _, _ = neo4j_dependencies

        await store.ensure_schema()

        first_call_cypher = session.run.call_args_list[0].args[0]
        assert "CREATE CONSTRAINT chunk_id_unique" in first_call_cypher
        assert "IF NOT EXISTS" in first_call_cypher
        assert "c.id IS UNIQUE" in first_call_cypher

    @pytest.mark.asyncio
    async def test_ensure_schema_creates_vector_index_with_correct_params(
        self, neo4j_dependencies
    ):
        store, _, session, _, _ = neo4j_dependencies

        await store.ensure_schema()

        second_call = session.run.call_args_list[1]
        cypher = second_call.args[0]
        kwargs = second_call.kwargs

        assert "CREATE VECTOR INDEX" in cypher
        assert "IF NOT EXISTS" in cypher
        assert "c.embedding" in cypher
        assert kwargs["index_name"] == "test_index"
        assert kwargs["dimensions"] == 384
        assert kwargs["similarity"] == "cosine"

    @pytest.mark.asyncio
    async def test_ensure_schema_calls_await_indexes_with_60s_timeout(
        self, neo4j_dependencies
    ):
        store, _, session, _, _ = neo4j_dependencies

        await store.ensure_schema()

        third_call = session.run.call_args_list[2]
        cypher = third_call.args[0]
        kwargs = third_call.kwargs

        assert "db.awaitIndexes" in cypher
        assert kwargs["timeout"] == 60

    @pytest.mark.asyncio
    async def test_ensure_schema_propagates_neo4j_error(self, neo4j_dependencies):
        store, _, session, _, _ = neo4j_dependencies
        session.run.side_effect = RuntimeError("Schema creation failed")

        with pytest.raises(RuntimeError, match="Schema creation failed"):
            await store.ensure_schema()


class TestNeo4jVectorStoreAddConsume:

    @pytest.mark.asyncio
    async def test_add_consumes_result(self, neo4j_dependencies, sample_chunk):
        store, _, _, result_mock, _ = neo4j_dependencies

        await store.add([sample_chunk])

        result_mock.consume.assert_awaited_once()


class TestNeo4jVectorStoreSearchMinScore:

    @pytest.mark.asyncio
    async def test_search_passes_min_score_to_cypher(self, neo4j_dependencies):
        store, _, session, result_mock, embedding_service = neo4j_dependencies

        embedding_service.encode.return_value = [0.1, 0.2, 0.3]
        result_mock.data.return_value = []

        await store.search("kérdés", top_k=5, min_score=0.3)

        _, kwargs = session.run.call_args
        assert kwargs["min_score"] == 0.3

    @pytest.mark.asyncio
    async def test_search_cypher_uses_score_gte_not_lte(self, neo4j_dependencies):
        store, _, session, result_mock, embedding_service = neo4j_dependencies

        embedding_service.encode.return_value = [0.1, 0.2]
        result_mock.data.return_value = []

        await store.search("kérdés")

        cypher = session.run.call_args.args[0]
        assert "score >= $min_score" in cypher
        assert "score <=" not in cypher

    @pytest.mark.asyncio
    async def test_search_default_min_score_is_zero(self, neo4j_dependencies):
        store, _, session, result_mock, embedding_service = neo4j_dependencies

        embedding_service.encode.return_value = [0.1, 0.2]
        result_mock.data.return_value = []

        await store.search("kérdés")

        _, kwargs = session.run.call_args
        assert kwargs["min_score"] == 0.0