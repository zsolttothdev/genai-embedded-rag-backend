import asyncio
import logging

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.rag.embedding_service import EmbeddingService
from app.schemas.healthcheck import HealthCheckResponse

logger = logging.getLogger(__name__)

router = APIRouter()

SERVICE_STATUS_OK = "OK"
SERVICE_STATUS_NOT_AVAILABLE = "NOT_AVAILABLE"


async def _check_vector_store(request: Request) -> bool:
    service = getattr(request.app.state, "knowledge_base_service", None)
    if service is None:
        return False

    vector_store = getattr(service, "vector_store", None)
    if vector_store is None:
        return False

    try:
        return await vector_store.ahealthcheck()
    except Exception:
        logger.exception("Vector store healthcheck failed")
        return False


async def _check_embedding() -> bool:
    try:
        return await asyncio.to_thread(lambda: EmbeddingService().healthcheck())
    except Exception:
        logger.exception("Embedding service healthcheck failed")
        return False


@router.get(
    "/healthcheck",
    response_model=HealthCheckResponse,
    responses={
        503: {
            "model": HealthCheckResponse,
            "description": "One or more dependencies are unavailable.",
        }
    },
)
async def healthcheck(request: Request) -> HealthCheckResponse | JSONResponse:
    vector_store_ok, embedding_ok = await asyncio.gather(
        _check_vector_store(request),
        _check_embedding(),
    )

    overall_ok = vector_store_ok and embedding_ok
    payload = HealthCheckResponse(
        status=SERVICE_STATUS_OK if overall_ok else SERVICE_STATUS_NOT_AVAILABLE,
        vector_store=(
            SERVICE_STATUS_OK if vector_store_ok else SERVICE_STATUS_NOT_AVAILABLE
        ),
        embedding=(
            SERVICE_STATUS_OK if embedding_ok else SERVICE_STATUS_NOT_AVAILABLE
        ),
    )

    if not overall_ok:
        logger.warning(
            "Healthcheck degraded: vector_store=%s, embedding=%s",
            payload.vector_store,
            payload.embedding,
        )
        return JSONResponse(status_code=503, content=payload.model_dump())

    return payload
