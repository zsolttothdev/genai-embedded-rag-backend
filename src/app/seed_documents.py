import asyncio
import logging
from pathlib import Path

from app.rag.process_document import RAW_DOCUMENTS, process_pdf
from app.rag.vector_store import DEFAULT_VECTOR_STORE, create_vector_store

logger = logging.getLogger(__name__)


def find_pdfs(root_dir: str | Path) -> list[Path]:
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Path does not exist: {root}")

    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() == ".pdf"
    )


async def process_documents() -> None:
    pdf_files = find_pdfs(RAW_DOCUMENTS)
    logger.info("Found %d PDF files in %s", len(pdf_files), RAW_DOCUMENTS)

    vector_store = await create_vector_store(DEFAULT_VECTOR_STORE)
    await vector_store.aconnect()

    if hasattr(vector_store, "ensure_schema"):
        logger.info("Ensuring vector store schema before indexing")
        await vector_store.ensure_schema()

    try:
        for file in pdf_files:
            logger.info("Processing document: %s", file.stem)
            await process_pdf(file)
    finally:
        await vector_store.aclose()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    asyncio.run(process_documents())


if __name__ == "__main__":
    main()
