import logging

from sentence_transformers import SentenceTransformer

from app.config import settings

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

EMBEDDING_PATH = settings.embedding_path


class EmbeddingService:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._model = None
        return cls._instance

    def __init__(self):
        if self._model is None:
            print(f"Loading model {EMBEDDING_PATH}")
            self._model = SentenceTransformer(EMBEDDING_PATH)

    def encode(self, content: str) -> list[float]:
        return self._model.encode(content, normalize_embeddings=True).tolist()

    def healthcheck(self) -> bool:
        if self._model is None:
            return False

        try:
            embedding = self.encode("healthcheck")
            return isinstance(embedding, list) and len(embedding) > 0
        except Exception:
            logger.exception("Embedding healthcheck failed")
            return False
