import asyncio
import logging

from neo4j import AsyncDriver

from app.databases.neo4j import connect_neo4j, get_neo4j_driver
from app.rag.embedding_service import EmbeddingService
from app.rag.vector_store import (
    Chunk,
    DocumentInfo,
    Metadata,
    SearchResult,
    SearchResultPart,
    VectorStore,
)
from app.config import settings

logger = logging.getLogger(__name__)

EMBEDDING_DIMENSIONS = 384
SIMILARITY_FUNCTION = "cosine"

DATABASE_NAME=settings.neo4j_database
INDEX_NAME=settings.neo4j_index


class Neo4jVectorStore(VectorStore):
    _driver: AsyncDriver | None = None

    def __init__(
        self,
    ):
        self._database = DATABASE_NAME
        self._index_name = INDEX_NAME
        self._embedding_service = EmbeddingService()

    async def aconnect(self) -> None:
        await connect_neo4j()
        self._driver = get_neo4j_driver()

    async def is_connected(self) -> bool:
        driver = getattr(self, "_driver", None)
        if driver is None:
            return False
        try:
            await driver.verify_connectivity()
            return True
        except Exception:
            return False

    async def ensure_schema(self) -> None:
        """Létrehozza a vektorindexet és az id egyediségi megszorítást, ha még nem léteznek.

        - chunk_embedding_index: Chunk.embedding, 384 dimenzió, cosine
        - chunk_id_unique: UNIQUE constraint a Chunk.id-re
        - db.awaitIndexes(60): megvárja, amíg az indexek ONLINE állapotra váltanak
        """
        create_constraint = """
        CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS
        FOR (c:Chunk) REQUIRE c.id IS UNIQUE
        """

        create_index = """
        CREATE VECTOR INDEX $index_name IF NOT EXISTS
        FOR (c:Chunk) ON (c.embedding)
        OPTIONS {
            indexConfig: {
                `vector.dimensions`: $dimensions,
                `vector.similarity_function`: $similarity
            }
        }
        """

        await_indexes = "CALL db.awaitIndexes($timeout)"

        async with self._driver.session(database=self._database) as session:
            result = await session.run(create_constraint)
            await result.consume()

            result = await session.run(
                create_index,
                index_name=self._index_name,
                dimensions=EMBEDDING_DIMENSIONS,
                similarity=SIMILARITY_FUNCTION,
            )
            await result.consume()

            result = await session.run(await_indexes, timeout=60)
            await result.consume()

        logger.info(
            "Neo4j schema ensured (index=%s, dims=%d, similarity=%s)",
            self._index_name,
            EMBEDDING_DIMENSIONS,
            SIMILARITY_FUNCTION,
        )

    async def ahealthcheck(self) -> bool:
        driver = getattr(self, "_driver", None)
        if driver is None:
            return False

        try:
            await driver.verify_connectivity()
            return True
        except Exception:
            logger.exception("Neo4j healthcheck failed")
            return False

    async def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return

        records = [
            {
                "id": chunk.id,
                "text": chunk.text,
                "embedding": chunk.embedding,
                "source": chunk.metadata.source,
                "page": chunk.metadata.page,
                "chunk": chunk.metadata.chunk,
            }
            for chunk in chunks
        ]

        query = """
        UNWIND $chunks AS chunk
        MERGE (c:Chunk {id: chunk.id})
        SET
            c.text = chunk.text,
            c.embedding = chunk.embedding,
            c.source = chunk.source,
            c.page = chunk.page,
            c.chunk = chunk.chunk
        """

        async with self._driver.session(database=self._database) as session:
            result = await session.run(query, chunks=records)
            await result.consume()

    async def search(
        self,
        query: str,
        top_k: int = 5,
        max_chars: int = 500,
        min_score: float = 0.0,
    ) -> SearchResult:

        query_embedding = await asyncio.to_thread(
            self._embedding_service.encode,
            query,
        )

        cypher = """
        CALL db.index.vector.queryNodes(
            $index_name,
            $top_k,
            $embedding
        )
        YIELD node, score

        WHERE score >= $min_score

        RETURN
            node.id    AS id,
            node.text  AS text,
            node.source AS source,
            node.page  AS page,
            node.chunk AS chunk,
            score      AS score

        ORDER BY score DESC
        """

        async with self._driver.session(database=self._database) as session:
            result = await session.run(
                cypher,
                index_name=self._index_name,
                top_k=top_k,
                embedding=query_embedding,
                min_score=min_score,
            )
            records = await result.data()

        output = []
        for record in records:
            metadata = Metadata(
                source=record.get("source") or "",
                page=record.get("page") or 0,
                chunk=record.get("chunk") or 0,
            )
            output.append(
                SearchResultPart(
                    doc_id=metadata.source,
                    chunk_id=record.get("id") or "",
                    text=(record.get("text") or "")[:max_chars],
                    metadata=metadata,
                    score=record.get("score") or 0.0,
                )
            )

        return SearchResult(
            query=query,
            count=len(output),
            matches=output,
        )

    async def alist_documents(self) -> list[DocumentInfo]:
        cypher = """
        MATCH (c:Chunk)
        WHERE c.source IS NOT NULL AND c.source <> ""
        RETURN c.source AS doc_id, count(c) AS chunk_count
        ORDER BY doc_id
        """

        async with self._driver.session(database=self._database) as session:
            result = await session.run(cypher)
            records = await result.data()

        return [
            DocumentInfo(
                doc_id=record["doc_id"],
                chunk_count=int(record["chunk_count"]),
            )
            for record in records
        ]

    async def aclose(self) -> None:
        if self._driver:
            await self._driver.close()
