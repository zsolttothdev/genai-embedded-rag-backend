from unittest.mock import MagicMock, patch
import pytest

from app.rag.embedding_service import EMBEDDING_PATH, EmbeddingService


@pytest.fixture(autouse=True)
def reset_embedding_service_singleton():
    """Izolálja a singleton állapotot a tesztek előtt és után."""
    EmbeddingService._instance = None
    yield
    EmbeddingService._instance = None


class TestEmbeddingService:

    def test_singleton_returns_same_instance_and_loads_model_once(self, capsys):
        fake_model = MagicMock()

        with patch(
            "app.rag.embedding_service.SentenceTransformer",
            return_value=fake_model,
        ) as model_cls:
            first = EmbeddingService()
            second = EmbeddingService()

        assert first is second
        model_cls.assert_called_once_with(EMBEDDING_PATH)

        captured = capsys.readouterr()
        assert captured.out.count("Loading model") == 1

    def test_encode_normalizes_and_returns_list_of_floats(self):
        fake_vector = MagicMock()
        fake_vector.tolist.return_value = [0.12, -0.34, 0.56]

        fake_model = MagicMock()
        fake_model.encode.return_value = fake_vector

        with patch(
            "app.rag.embedding_service.SentenceTransformer",
            return_value=fake_model,
        ):
            service = EmbeddingService()
            result = service.encode("Milyen a szabadságolási szabályzat?")

        fake_model.encode.assert_called_once_with(
            "Milyen a szabadságolási szabályzat?",
            normalize_embeddings=True,
        )
        fake_vector.tolist.assert_called_once_with()
        assert result == [0.12, -0.34, 0.56]
        assert isinstance(result, list)

    def test_reinit_after_reset_loads_fresh_model(self):
        model_a = MagicMock()
        model_b = MagicMock()

        with patch(
            "app.rag.embedding_service.SentenceTransformer",
            side_effect=[model_a, model_b],
        ) as model_cls:
            service_a = EmbeddingService()
            EmbeddingService._instance = None
            service_b = EmbeddingService()

        assert service_a is not service_b
        assert service_a._model is model_a
        assert service_b._model is model_b
        assert model_cls.call_count == 2

    def test_model_load_error_propagates(self):
        with patch(
            "app.rag.embedding_service.SentenceTransformer",
            side_effect=OSError("Model directory not found"),
        ):
            with pytest.raises(OSError, match="Model directory not found"):
                EmbeddingService()

    def test_encode_error_propagates(self):
        fake_model = MagicMock()
        fake_model.encode.side_effect = RuntimeError("Encoding failed")

        with patch(
            "app.rag.embedding_service.SentenceTransformer",
            return_value=fake_model,
        ):
            service = EmbeddingService()
            with pytest.raises(RuntimeError, match="Encoding failed"):
                service.encode("test")