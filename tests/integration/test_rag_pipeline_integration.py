"""
Integrációs tesztek: EmbeddingService + ChromaVectorStore + process_document pipeline

LLM-et nem használ; az embedding modell lokálisan fut.
A ChromaDB egy ideiglenes könyvtárban indul, így nem érinti az éles adatokat.
"""

import os
import textwrap
from pathlib import Path

import pytest
import pytest_asyncio

# A tesztek futtatásakor az embedding modell útját a környezeti változóból vesszük,
# de ha nincs beállítva, a singleton újra fog tölteni. A lru_cache-t kikerüljük azzal,
# hogy monkeypatchen keresztül kontrolláljuk a Settings-t.


@pytest.fixture(autouse=True, scope="module")
def _patch_settings(tmp_path_factory):
    """
    Felülírja a chroma_path / chroma_collection / processed_documents értékeket,
    hogy a tesztek ne nyúljanak az éles ChromaDB adatbázishoz.
    Az embedding_path-t csak akkor módosítjuk, ha az env-ben nincs megadva.
    """
    chroma_dir = tmp_path_factory.mktemp("chroma")
    docs_dir = tmp_path_factory.mktemp("processed_docs")

    env_overrides = {
        "VECTOR_STORE": "chroma_db",
        "CHROMA_PATH": str(chroma_dir),
        "CHROMA_COLLECTION": "test_integration_collection",
        "PROCESSED_DOCUMENTS": str(docs_dir),
    }
    if not os.environ.get("EMBEDDING_PATH"):
        env_overrides["EMBEDDING_PATH"] = (
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )

    # Beállítjuk a környezeti változókat a modul betöltése előtt.
    old_values = {}
    for key, value in env_overrides.items():
        old_values[key] = os.environ.get(key)
        os.environ[key] = value

    # A Settings lru_cache-t töröljük, hogy az új értékek érvényesüljenek.
    from app.config import get_settings
    get_settings.cache_clear()

    # Az EmbeddingService singleton-t is reseteljük.
    from app.rag.embedding_service import EmbeddingService
    EmbeddingService._instance = None

    yield

    # Teardown: visszaállítjuk az env-t és a cache-t.
    for key, old_val in old_values.items():
        if old_val is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old_val

    get_settings.cache_clear()
    EmbeddingService._instance = None


@pytest_asyncio.fixture(scope="module")
async def indexed_vector_store(tmp_path_factory):
    """
    Felépít egy valódi ChromaVectorStore-t és beindexel egy kis markdown dokumentumot,
    majd visszaadja a store-t a teszteknek.

    Az index_content() helyett közvetlenül a store.add()-ot hívjuk, hogy elkerüljük
    a process_document.py modulszintű DEFAULT_VECTOR_STORE konstansát, amely a modul
    betöltésekor rögzül és figyelmen kívül hagyja a _patch_settings env-override-jait.
    """
    from app.config import get_settings
    from app.rag.vector_stores.chroma import ChromaVectorStore
    from app.rag.process_document import parse_markdown
    from app.rag.embedding_service import EmbeddingService
    from app.rag.vector_store import Chunk, Metadata
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    settings = get_settings()

    doc_path = Path(settings.processed_documents) / "cafeteria-minta.md"
    doc_path.write_text(
        textwrap.dedent("""\
            <!-- page: 1 -->
            # Cafeteria szabályzat

            A cafeteria rendszer célja, hogy a munkavállalók béren kívüli juttatásokat
            vehessenek igénybe. Az éves keretösszeg 500 000 Ft.

            <!-- page: 2 -->
            ## Igénybe vehető juttatások

            A munkavállaló SZÉP kártya, kulturális utalvány és helyi közlekedési bérlet
            között választhat. Az egyes elemek maximuma eltérő lehet.
        """),
        encoding="utf-8",
    )

    pages = parse_markdown(doc_path)

    embedding_service = EmbeddingService()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    chunks = []
    for page_index, page_text in pages:
        for chunk_index, chunk_text in enumerate(splitter.split_text(page_text)):
            if chunk_text.strip():
                chunks.append(
                    Chunk(
                        id=f"cafeteria-minta_{page_index}_{chunk_index}",
                        text=chunk_text,
                        embedding=embedding_service.encode(chunk_text),
                        metadata=Metadata(
                            source="cafeteria-minta.md",
                            page=page_index,
                            chunk=chunk_index,
                        ),
                    )
                )

    store = ChromaVectorStore()
    await store.aconnect()
    await store.add(chunks)

    yield store

    await store.aclose()


class TestEmbeddingServiceHealthcheck:
    def test_healthcheck_returns_true(self):
        from app.rag.embedding_service import EmbeddingService

        svc = EmbeddingService()
        assert svc.healthcheck() is True


class TestVectorStorePipelineIntegration:
    @pytest.mark.asyncio
    async def test_ahealthcheck_returns_true(self, indexed_vector_store):
        result = await indexed_vector_store.ahealthcheck()
        assert result is True

    @pytest.mark.asyncio
    async def test_alist_documents_returns_indexed_doc(self, indexed_vector_store):
        docs = await indexed_vector_store.alist_documents()

        doc_ids = [d.doc_id for d in docs]
        assert "cafeteria-minta.md" in doc_ids

        cafeteria_doc = next(d for d in docs if d.doc_id == "cafeteria-minta.md")
        assert cafeteria_doc.chunk_count > 0

    @pytest.mark.asyncio
    async def test_search_relevant_hungarian_query_returns_scores_in_range(
        self, indexed_vector_store
    ):
        result = await indexed_vector_store.search(
            "Mennyi az éves cafeteria keretösszeg?", top_k=3
        )

        assert result.count > 0
        for match in result.matches:
            assert 0.0 <= match.score <= 1.0

    @pytest.mark.asyncio
    async def test_search_relevant_query_score_above_threshold(
        self, indexed_vector_store
    ):
        result = await indexed_vector_store.search(
            "cafeteria keretösszeg juttatás", top_k=3
        )

        assert result.count > 0
        top_score = max(m.score for m in result.matches)
        assert top_score >= 0.3, (
            f"A legjobb találat score-ja ({top_score:.4f}) kisebb, mint 0.3"
        )

    @pytest.mark.asyncio
    async def test_search_offtopic_query_returns_low_scores(
        self, indexed_vector_store
    ):
        result = await indexed_vector_store.search(
            "kvantumfizika részecskegyorsító Higgs-bozon", top_k=3
        )

        if result.count > 0:
            top_score = max(m.score for m in result.matches)
            # Témán kívüli kérdésre a legjobb score is alacsony legyen.
            assert top_score < 0.6, (
                f"Témán kívüli kérdésre a score ({top_score:.4f}) váratlanul magas"
            )
