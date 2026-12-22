from collections.abc import Awaitable
import asyncio
import logging
from typing import TypeVar

from fastapi import APIRouter, Depends, Request, UploadFile
from fastapi.responses import JSONResponse

from app.api.errors import build_error_response
from app.schemas.error import ErrorResponse
from app.schemas.knowledge_base import (
    IndexedDocument,
    KnowledgeBaseDocumentsResponse,
    KnowledgeBaseQueryRequest,
    KnowledgeBaseQueryResponse,
    KnowledgeBaseSource,
    KnowledgeBaseUploadResponse,
)
from app.services.knowledge_base_service import KnowledgeBaseService

logger = logging.getLogger(__name__)

router = APIRouter()

T = TypeVar("T")


def get_knowledge_base_service(request: Request) -> KnowledgeBaseService:
    return request.app.state.knowledge_base_service


async def _run_service_call(
    coro: Awaitable[T],
    operation: str,
) -> T | JSONResponse:
    try:
        return await coro
    except TimeoutError:
        logger.warning("%s timed out", operation)
        return build_error_response(
            status_code=504,
            code="upstream_timeout",
            message="The request timed out while processing the request.",
        )
    except (ConnectionError, RuntimeError):
        logger.exception("Upstream service error during %s", operation)
        return build_error_response(
            status_code=502,
            code="upstream_error",
            message="Failed to process the request due to an upstream service error.",
        )
    except Exception:
        logger.exception("Unexpected error during %s", operation)
        return build_error_response(
            status_code=500,
            code="internal_error",
            message="An unexpected error occurred.",
        )


@router.post(
    "/knowledge-base/query",
    response_model=KnowledgeBaseQueryResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid request payload."},
        500: {"model": ErrorResponse, "description": "Unexpected internal error."},
        502: {"model": ErrorResponse, "description": "Upstream model or store error."},
        504: {"model": ErrorResponse, "description": "Request timed out."},
    },
)
async def query(
    body: KnowledgeBaseQueryRequest,
    service: KnowledgeBaseService = Depends(get_knowledge_base_service),
) -> KnowledgeBaseQueryResponse | JSONResponse:
    logger.info("Knowledge base query received (length=%d)", len(body.question))

    result = await _run_service_call(
        service.run(question=body.question),
        operation="knowledge base query",
    )
    if isinstance(result, JSONResponse):
        return result

    sources: dict[str, KnowledgeBaseSource] = {}

    for source in result["sources"]:
        if source["doc_id"] not in sources:
            sources[source["doc_id"]] = KnowledgeBaseSource(
                doc_id=source["doc_id"],
                chunk_ids=[],
            )

        sources[source["doc_id"]].chunk_ids.append(source["chunk_id"])

    logger.info("Knowledge base query completed (sources=%d)", len(sources))

    return KnowledgeBaseQueryResponse(
        answer=result["answer"],
        sources=list(sources.values()),
    )


@router.get(
    "/knowledge-base/documents",
    response_model=KnowledgeBaseDocumentsResponse,
    responses={
        500: {"model": ErrorResponse, "description": "Unexpected internal error."},
        502: {"model": ErrorResponse, "description": "Upstream vector store error."},
        504: {"model": ErrorResponse, "description": "Request timed out."},
    },
)
async def list_documents(
    service: KnowledgeBaseService = Depends(get_knowledge_base_service),
) -> KnowledgeBaseDocumentsResponse | JSONResponse:
    logger.info("Listing indexed documents")

    documents = await _run_service_call(
        service.list_documents(),
        operation="listing indexed documents",
    )
    if isinstance(documents, JSONResponse):
        return documents

    items = [
        IndexedDocument(doc_id=doc.doc_id, chunk_count=doc.chunk_count)
        for doc in documents
    ]
    logger.info("Indexed documents listed (total=%d)", len(items))

    return KnowledgeBaseDocumentsResponse(
        documents=items,
        total=len(items),
    )


_PDF_CONTENT_TYPES = {"application/pdf", "application/octet-stream"}
_MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB


@router.post(
    "/knowledge-base/documents",
    response_model=KnowledgeBaseUploadResponse,
    status_code=201,
    responses={
        400: {"model": ErrorResponse, "description": "Not a PDF or file too large."},
        422: {"model": ErrorResponse, "description": "PDF contains no extractable text."},
        500: {"model": ErrorResponse, "description": "Unexpected internal error."},
        502: {"model": ErrorResponse, "description": "Indexing failed."},
        504: {"model": ErrorResponse, "description": "Indexing timed out."},
    },
)
async def upload_document(
    file: UploadFile,
    service: KnowledgeBaseService = Depends(get_knowledge_base_service),
) -> KnowledgeBaseUploadResponse | JSONResponse:
    logger.info("Document upload received (filename=%s, content_type=%s)", file.filename, file.content_type)

    if not (file.filename or "").lower().endswith(".pdf") and file.content_type not in _PDF_CONTENT_TYPES:
        return build_error_response(
            status_code=400,
            code="invalid_file_type",
            message="Only PDF files are accepted.",
        )

    data = await file.read()

    if len(data) == 0:
        return build_error_response(
            status_code=400,
            code="empty_file",
            message="Uploaded file is empty.",
        )

    if len(data) > _MAX_UPLOAD_BYTES:
        return build_error_response(
            status_code=400,
            code="file_too_large",
            message=f"File exceeds the {_MAX_UPLOAD_BYTES // (1024 * 1024)} MB size limit.",
        )

    if not data.startswith(b"%PDF"):
        return build_error_response(
            status_code=400,
            code="invalid_file_type",
            message="Only PDF files are accepted.",
        )

    try:
        doc_id = await service.upload_and_index(data)
    except TimeoutError:
        logger.warning("document upload and indexing timed out")
        return build_error_response(
            status_code=504,
            code="upstream_timeout",
            message="The request timed out while processing the request.",
        )
    except ValueError as exc:
        logger.warning("Upload rejected: %s", exc)
        return build_error_response(
            status_code=422,
            code="empty_document",
            message="The uploaded PDF contains no extractable text and cannot be indexed.",
        )
    except (ConnectionError, RuntimeError):
        logger.exception("Upstream service error during document upload and indexing")
        return build_error_response(
            status_code=502,
            code="upstream_error",
            message="Failed to process the request due to an upstream service error.",
        )
    except Exception:
        logger.exception("Unexpected error during document upload and indexing")
        return build_error_response(
            status_code=500,
            code="internal_error",
            message="An unexpected error occurred.",
        )

    logger.info("Document uploaded and indexed (doc_id=%s)", doc_id)

    return KnowledgeBaseUploadResponse(
        doc_id=doc_id,
        message="Document uploaded and indexed successfully.",
    )
