import asyncio
from collections import Counter
import inspect
import logging

from app.databases.chromadb import get_chroma_client, get_chroma_collection
from app.rag.embedding_service import EmbeddingService
from app.rag.vector_store import (
    DocumentInfo,
    Metadata,
    SearchResult,
    SearchResultPart,
    VectorStore,
)

logger = logging.getLogger(__name__)


class ChromaVectorStore(VectorStore):

    def __init__(self):
        self._embedding_service = EmbeddingService()

    async def aconnect(self) -> None:
        self._client = get_chroma_client()
        self._collection = get_chroma_collection()

    async def is_connected(self) -> bool:
        client = getattr(self, "_client", None)
        if client is None:
            return False
        try:
            await asyncio.to_thread(client.heartbeat)
            return True
        except Exception:
            return False

    async def ahealthcheck(self) -> bool:
        client = getattr(self, "_client", None)
        if client is None:
            return False

        try:
            await asyncio.to_thread(client.heartbeat)
            return True
        except Exception:
            logger.exception("ChromaDB healthcheck failed")
            return False

    async def add(self, chunks: list):

        if not chunks:
            return

        def _add():
            self._collection.upsert(
                ids=[chunk.id for chunk in chunks],
                documents=[chunk.text for chunk in chunks],
                embeddings=[chunk.embedding for chunk in chunks],
                metadatas=[chunk.metadata.to_payload() for chunk in chunks],
            )

        await asyncio.to_thread(_add)

    async def search(self, query: str, top_k: int = 5, max_chars: int = 500) -> SearchResult:

        query_embedding = await asyncio.to_thread(
            self._embedding_service.encode,
            query,
        )

        results = await asyncio.to_thread(
            self._collection.query,
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        output = []
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]
        ids = (results.get("ids") or [[]])[0]

        for i, document in enumerate(results["documents"][0]):
            meta_dict = metadatas[i] or {}
            meta_obj = Metadata(
                source=meta_dict.get("source", ""),
                page=meta_dict.get("page", 0),
                chunk=meta_dict.get("chunk", 0),
            )
            similarity = (
                max(0.0, 1.0 - distances[i]) if i < len(distances) else 0.0
            )

            output.append(
                SearchResultPart(
                    doc_id=meta_obj.source,
                    chunk_id=ids[i] if i < len(ids) else "",
                    text=document[:max_chars],
                    metadata=meta_obj,
                    score=similarity,
                )
            )

        return SearchResult(
            query=query,
            count=len(output),
            matches=output
        )

    async def alist_documents(self) -> list[DocumentInfo]:
        results = await asyncio.to_thread(
            self._collection.get,
            include=["metadatas"],
        )

        counts: Counter[str] = Counter()
        for meta in results.get("metadatas") or []:
            if isinstance(meta, dict):
                doc_id = meta.get("source")
                if doc_id:
                    counts[doc_id] += 1

        return [
            DocumentInfo(doc_id=doc_id, chunk_count=chunk_count)
            for doc_id, chunk_count in sorted(counts.items())
        ]

    async def aclose(self) -> None:
        result = self._client.close()

        if inspect.isawaitable(result):
            await result
