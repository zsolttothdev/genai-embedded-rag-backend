from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError

from app.agents.document_research_agent import DocumentResearchAgent
from app.agents.qa_rewriter_agent import QARewriterAgent
from app.api.errors import validation_error_handler
from app.api.routes import healthcheck, knowledge_base, rewriter
from app.databases.postgres import (
    AsyncSessionLocal as PostgresAsyncSessionLocal,
    engine as PostgresEngine,
)
from app.models.base import Base
from app.rag.vector_store import DEFAULT_VECTOR_STORE, create_vector_store
from app.seed import seed_data
from app.services.knowledge_base_service import KnowledgeBaseService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    vector_store = None
    try:
        logger.info("Starting application (vector_store=%s)", DEFAULT_VECTOR_STORE)
        async with PostgresEngine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        async with PostgresAsyncSessionLocal() as db:
            await seed_data(db)

        vector_store = await create_vector_store(DEFAULT_VECTOR_STORE)
        await vector_store.aconnect()

        rewriter_agent = QARewriterAgent()
        researcher_agent = DocumentResearchAgent()

        app.state.knowledge_base_service = KnowledgeBaseService(
            vector_store=vector_store,
            rewriter_agent=rewriter_agent,
            researcher_agent=researcher_agent,
        )
        logger.info("Application startup completed")

        yield

    except Exception:
        logger.exception("Application startup failed")
        raise
    finally:
        logger.info("Shutting down application")
        if vector_store is not None:
            await vector_store.aclose()
        await PostgresEngine.dispose()


# app = FastAPI(prefix="/api/v1")
app = FastAPI(lifespan=lifespan)

app.include_router(knowledge_base.router)
app.include_router(healthcheck.router)
app.include_router(rewriter.router)

app.add_exception_handler(RequestValidationError, validation_error_handler)
