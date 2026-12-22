from app.config import settings
from app.rag.vector_store import Chunk, Metadata, create_vector_store, DEFAULT_VECTOR_STORE
from app.rag.embedding_service import EmbeddingService

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pathlib import Path

import pymupdf4llm
import re

RAW_DOCUMENTS = settings.raw_documents
PROCESSED_DOCUMENTS = settings.processed_documents

CHUNK_SIZE = settings.chunk_size
CHUNK_OVERLAP = settings.chunk_overlap

PAGE_REGEX = re.compile(r"^<!--\s*page:\s*(\d+)\s*-->\s*$", re.MULTILINE)
HEADING_REGEX = re.compile(r"^#{1,6}\s+(.*\S)\s*$")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=[
        "\n## ",
        "\n### ",
        "\n\n",
        "\n",
        ". ",
        " "
    ]
)

def get_markdown_path(pdf: Path):
    return PROCESSED_DOCUMENTS / f"{pdf.stem}.md"

def get_markdown_path_exists(pdf: Path):
    return (PROCESSED_DOCUMENTS / f"{pdf.stem}.md").exists()

def convert_pdf_to_markdown(pdf: Path):
    pages = pymupdf4llm.to_markdown(str(pdf), page_chunks=True)
    
    parts = [
        f"<!-- page: {i} -->\n{page['text'].strip()}"
        for i, page in enumerate(pages, start=1)
    ]
    
    PROCESSED_DOCUMENTS.mkdir(parents=True, exist_ok=True)
    
    out = PROCESSED_DOCUMENTS / f"{pdf.stem}.md"
    
    out.write_text("\n\n".join(parts), encoding="utf-8")
    
    parts = [
        (i, page)
        for i, page in enumerate(pages, start=1)
    ]
    
    return parts

def parse_markdown(markdown_path: Path) -> list[tuple[int, str]]:
    text = markdown_path.read_text(encoding="utf-8")
    matches = list(PAGE_REGEX.finditer(text))

    if not matches:
        stripped = text.strip()
        return [(1, stripped)] if stripped else []

    parts: list[tuple[int, str]] = []
    for idx, match in enumerate(matches):
        page_num = int(match.group(1))
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        page_text = text[start:end].strip()
        if page_text:
            parts.append((page_num, page_text))

    return parts
    
async def process_pdf(pdf_path: Path, vector_store=None):

    markdown_path = get_markdown_path(pdf_path)

    parts = []

    if get_markdown_path_exists(pdf_path):
        parts = parse_markdown(markdown_path)
    else:
        parts = convert_pdf_to_markdown(pdf_path)

    await index_content(pdf_path, parts, vector_store=vector_store)


async def index_content(pdf_path: Path, pages: list, vector_store=None):
    embedding_service = EmbeddingService()
    final_chunks = []

    for page_index, page in pages:
        if isinstance(page, dict):
            page = page.get("text", "")

        if not isinstance(page, str):
            raise TypeError(
                f"{pdf_path.name} (page_index={page_index}): "
                f"expected str for page text, got {type(page).__name__}"
            )

        if not page.strip():
            continue

        chunks = splitter.split_text(page)

        for chunk_index, chunk in enumerate(chunks):

            if not chunk.strip():
                continue

            final_chunks.append(
                Chunk(
                    id=f"{pdf_path.stem}_{page_index}_{chunk_index}",
                    text=chunk,
                    embedding=embedding_service.encode(chunk),
                    metadata=Metadata(
                        source=pdf_path.name,
                        page=page_index,
                        chunk=chunk_index
                    )
                )
            )

    if vector_store is not None:
        await vector_store.add(final_chunks)
    else:
        async with await create_vector_store(DEFAULT_VECTOR_STORE) as vs:
            if not await vs.is_connected():
                await vs.aconnect()
            await vs.add(final_chunks)