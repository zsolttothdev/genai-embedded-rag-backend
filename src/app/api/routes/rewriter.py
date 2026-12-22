import logging

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.agents.qa_rewriter_agent import QARewriterAgent
from app.api.errors import build_error_response
from app.schemas.rewriter import RewriterRequest, RewriterResponse

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/debug/rewriter",
    response_model=RewriterResponse,
    summary="QA Rewriter Agent tesztelése",
    description=(
        "Elküldi a kérdést a QARewriterAgent-nek, és visszaadja "
        "az eredeti és az átírt kérdést. Kizárólag fejlesztési célra."
    ),
    responses={
        400: {"description": "Érvénytelen kérés."},
        502: {"description": "Az LLM nem érhető el."},
        500: {"description": "Váratlan hiba."},
    },
    tags=["debug"],
)
async def rewrite_question(body: RewriterRequest) -> RewriterResponse | JSONResponse:
    logger.info("Rewriter debug request (length=%d)", len(body.question))

    try:
        agent = QARewriterAgent()
        response = await agent.invoke(body.question)
        rewritten = response.get_last_message()
    except (ConnectionError, RuntimeError) as exc:
        logger.warning("Rewriter agent upstream error: %s", exc)
        return build_error_response(
            status_code=502,
            code="upstream_error",
            message="Az LLM nem érhető el vagy hibát adott vissza.",
        )
    except Exception as exc:
        logger.exception("Rewriter agent unexpected error")
        return build_error_response(
            status_code=500,
            code="internal_error",
            message="Váratlan hiba történt.",
        )

    logger.info("Rewriter debug response ready")
    return RewriterResponse(original=body.question, rewritten=rewritten)
