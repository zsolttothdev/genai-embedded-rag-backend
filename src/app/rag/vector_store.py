from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from types import TracebackType
from typing import Any, Self

from app.config import settings

DEFAULT_VECTOR_STORE = settings.vector_store


@dataclass
class Metadata:
    source: str
    page: int
    chunk: int

    def to_payload(self) -> dict[str, Any]:
        payload = {k: v for k, v in asdict(self).items() if v is not None}
        return payload or {"source": self.source or ""}


@dataclass
class Chunk:
    id: str
    text: str
    embedding: list[float]
    metadata: Metadata

    def to_record(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "embedding": self.embedding,
            "metadata": self.metadata.to_payload(),
        }


@dataclass
class SearchResultPart:
    doc_id: str
    chunk_id: str
    text: str
    score: float
    metadata: Metadata


@dataclass
class SearchResult:
    query: str
    count: int
    matches: list[SearchResultPart]


@dataclass
class DocumentInfo:
    doc_id: str
    chunk_count: int


class VectorStore(ABC):

    @abstractmethod
    async def aconnect(self) -> None:
        """Kapcsolat felépítése a háttértárolóhoz."""
        ...

    @abstractmethod
    async def add(self, chunks: list[Chunk]) -> None:
        """Chunkok beszúrása vagy frissítése."""
        ...

    @abstractmethod
    async def search(
        self,
        query: str,
        top_k: int = 5,
        max_chars: int = 500,
    ) -> SearchResult:
        """Hasonló chunkok keresése."""
        ...

    @abstractmethod
    async def is_connected(self) -> bool:
        """Ellenőrzi, hogy a háttértárolóval él-e az aktív kapcsolat."""
        ...

    async def ahealthcheck(self) -> bool:
        """Ellenőrzi, hogy a vektoradatbázis elérhető-e."""
        return True

    async def alist_documents(self) -> list[DocumentInfo]:
        """Visszaadja az indexelt dokumentumok listáját és chunk-számát."""
        return []

    async def aclose(self) -> None:
        """Backend-kapcsolatok és erőforrások felszabadítása."""

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.aclose()


async def create_vector_store(name: str) -> VectorStore:

    if name == "chroma_db":
        from app.rag.vector_stores import chroma
        return chroma.ChromaVectorStore()

    if name == "neo4j":
        from app.rag.vector_stores import neo4j
        return neo4j.Neo4jVectorStore()

    raise ValueError(f"Unknown vector backend: {name}")
