import asyncio
import logging
import uuid
from pathlib import Path

from app.agents.agent import Agent
from app.agents.document_research_agent import DocumentResearchAgent
from app.agents.qa_rewriter_agent import QARewriterAgent
from app.config import settings
from app.rag.process_document import process_pdf
from app.rag.vector_store import DocumentInfo, VectorStore
from app.workflows.document_research.workflow import build_graph

logger = logging.getLogger(__name__)

DEFAULT_REQUEST_TIMEOUT_SECONDS = settings.request_timeout_seconds


class KnowledgeBaseService:
    def __init__(
        self,
        vector_store: VectorStore,
        rewriter_agent: Agent | None = None,
        researcher_agent: Agent | None = None,
        timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    ):
        self._vector_store = vector_store
        self._rewriter_agent = rewriter_agent or QARewriterAgent()
        self._researcher_agent = researcher_agent or DocumentResearchAgent()
        self._timeout_seconds = timeout_seconds
        self._graph = build_graph(
            self._vector_store,
            self._rewriter_agent,
            self._researcher_agent,
        )

    @property
    def vector_store(self) -> VectorStore:
        return self._vector_store

    async def run(self, question: str) -> dict:
        result = await asyncio.wait_for(
            self._graph.ainvoke({"question": question}),
            timeout=self._timeout_seconds,
        )

        return {
            "answer": result["answer"],
            "sources": [
                {"doc_id": source.doc_id, "chunk_id": source.chunk_id}
                for source in result["sources"]
            ],
        }

    async def list_documents(self) -> list[DocumentInfo]:
        return await asyncio.wait_for(
            self._vector_store.alist_documents(),
            timeout=self._timeout_seconds,
        )

    async def upload_and_index(self, data: bytes) -> str:
        """PDF tartalmát elmenti RAW_DOCUMENTS alá egyedi névvel, majd indexeli.

        Returns:
            A mentett fájl neve (pl. „a1b2c3d4e5f6.pdf").

        Raises:
            ValueError: Ha a PDF nem parse-olható vagy nem tartalmaz kinyerhető szöveget.
        """
        filename = f"{uuid.uuid4().hex}.pdf"
        dest = Path(settings.raw_documents) / filename

        await asyncio.to_thread(dest.write_bytes, data)
        logger.info("Uploaded document saved: %s", dest)

        try:
            await asyncio.wait_for(
                process_pdf(dest, vector_store=self._vector_store),
                timeout=self._timeout_seconds,
            )
        except TimeoutError:
            await asyncio.to_thread(dest.unlink, True)
            raise
        except Exception as exc:
            logger.warning(
                "process_pdf failed for %s (%s: %s), cleaning up",
                filename, type(exc).__name__, exc,
            )
            await asyncio.to_thread(dest.unlink, True)
            raise ValueError(
                f"Failed to process uploaded PDF: {filename}"
            ) from exc

        logger.info("Document indexed: %s", filename)

        documents = await self._vector_store.alist_documents()
        if not any(doc.doc_id == filename for doc in documents):
            await asyncio.to_thread(dest.unlink, True)
            raise ValueError(
                f"No extractable text found in uploaded PDF: {filename}"
            )

        return filename
