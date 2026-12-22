import chromadb

from app.config import settings

CHROMA_PATH = settings.chroma_path
CHROMA_COLLECTION = settings.chroma_collection


def get_chroma_client():
    return chromadb.PersistentClient(path=CHROMA_PATH)


def get_chroma_collection():
    return get_chroma_client().get_or_create_collection(
        name=CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )
