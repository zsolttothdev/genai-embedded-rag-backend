from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes.healthcheck import (
    SERVICE_STATUS_NOT_AVAILABLE,
    SERVICE_STATUS_OK,
    router,
)


def _make_client(vector_store=None, with_service: bool = True) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    if with_service:
        app.state.knowledge_base_service = SimpleNamespace(vector_store=vector_store)
    return TestClient(app)


class TestHealthcheckRoute:
    def test_returns_200_when_vector_store_and_embedding_are_ok(self):
        vector_store = MagicMock()
        vector_store.ahealthcheck = AsyncMock(return_value=True)

        fake_embedding = MagicMock()
        fake_embedding.healthcheck.return_value = True

        client = _make_client(vector_store=vector_store)

        with patch(
            "app.api.routes.healthcheck.EmbeddingService",
            return_value=fake_embedding,
        ):
            response = client.get("/healthcheck")

        assert response.status_code == 200
        assert response.json() == {
            "status": SERVICE_STATUS_OK,
            "vector_store": SERVICE_STATUS_OK,
            "embedding": SERVICE_STATUS_OK,
        }
        vector_store.ahealthcheck.assert_awaited_once()
        fake_embedding.healthcheck.assert_called_once()

    def test_returns_503_when_vector_store_is_unavailable(self):
        vector_store = MagicMock()
        vector_store.ahealthcheck = AsyncMock(return_value=False)

        fake_embedding = MagicMock()
        fake_embedding.healthcheck.return_value = True

        client = _make_client(vector_store=vector_store)

        with patch(
            "app.api.routes.healthcheck.EmbeddingService",
            return_value=fake_embedding,
        ):
            response = client.get("/healthcheck")

        assert response.status_code == 503
        assert response.json() == {
            "status": SERVICE_STATUS_NOT_AVAILABLE,
            "vector_store": SERVICE_STATUS_NOT_AVAILABLE,
            "embedding": SERVICE_STATUS_OK,
        }

    def test_returns_503_when_embedding_fails_to_load_or_encode(self):
        vector_store = MagicMock()
        vector_store.ahealthcheck = AsyncMock(return_value=True)

        client = _make_client(vector_store=vector_store)

        with patch(
            "app.api.routes.healthcheck.EmbeddingService",
            side_effect=RuntimeError("Model missing"),
        ):
            response = client.get("/healthcheck")

        assert response.status_code == 503
        assert response.json() == {
            "status": SERVICE_STATUS_NOT_AVAILABLE,
            "vector_store": SERVICE_STATUS_OK,
            "embedding": SERVICE_STATUS_NOT_AVAILABLE,
        }

    def test_returns_503_when_service_is_missing_from_state(self):
        fake_embedding = MagicMock()
        fake_embedding.healthcheck.return_value = True

        client = _make_client(with_service=False)

        with patch(
            "app.api.routes.healthcheck.EmbeddingService",
            return_value=fake_embedding,
        ):
            response = client.get("/healthcheck")

        assert response.status_code == 503
        assert response.json() == {
            "status": SERVICE_STATUS_NOT_AVAILABLE,
            "vector_store": SERVICE_STATUS_NOT_AVAILABLE,
            "embedding": SERVICE_STATUS_OK,
        }
