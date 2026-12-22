# Vállalati Szabályzat Kérdezz-Felelek — RAG Backend

HTTP API-alapú kérdés-válasz backend, amely belső vállalati szabályzatokban keres releváns részleteket, majd ezek alapján természetes nyelvű magyar választ generál.

---

## 1. Probléma és célfelhasználó

**Célfelhasználó:** Vállalati munkavállalók és HR/adminisztratív munkatársak.

**Probléma:** A belső szabályzatok (pl.: cafetéria, gépjármű-használat, belföldi kiküldetés) jellemzően többoldalas PDF dokumentumokban érhetők el. Egy konkrét szabály, határidő vagy összeg kikeresése időigényes, és a válasz a pontos oldalszámra vagy bekezdésre való hivatkozás nélkül nehezen ellenőrizhető.

**Megoldás:** Dokumentumalapú kérdés-válasz (RAG) HTTP API, amely természetes nyelvű magyar kérdésekre keres releváns szabályzatrészleteket, majd kizárólag ezek alapján ad tömör, forrásazonosítókkal ellátott választ.

### Mintaadatok

Három nyilvánosan elérhető magyar mintaszabályzat PDF (`raw_documents/`) és azok előfeldolgozott Markdown változata (`processed_documents/`) van mellékelve. Nem tartalmaznak bizalmas adatot, és az alkalmazás saját dokumentumok nélkül is kipróbálható velük.

| Fájl | Forrás |
|---|---|
| `cafeteria-szabalyzat-minta.pdf` | https://image.dashofer.hu/cafeteria-szabalyzat-minta.pdf |
| `mintagepjarmuvek-hasznalataszabalyzat.pdf` | https://szabolcs-cic.hu/uploads/2021/05/mintagepjarmuvek-hasznalataszabalyzat.pdf |
| `mintabelfoldi-kikuldetesi-szabalyzat.pdf` | https://szabolcs-cic.hu/uploads/2021/05/mintabelfoldi-kikuldetesi-szabalyzat.pdf |

### Megvalósított képességek és korlátok

| Képesség | Állapot |
|---|---|
| Dokumentumalapú kérdés-válasz magyarul | ✅ |
| Forrásazonosítók a válasz mellett (`doc_id`, `chunk_ids`) | ✅ |
| Állapotellenőrző végpont komponensenkénti státusszal | ✅ |
| Indexelt dokumentumok listázása | ✅ |
| Lokális, ingyenes LLM (Ollama) és felhős LLM (Google Gemini, AWS Bedrock) | ✅ |
| Konfigurációs alapú modellváltás kódmódosítás nélkül | ✅ |
| Bemenetvalidáció, egységes hibaválaszok, strukturált naplózás | ✅ |
| Fájlfeltöltő API (`POST /knowledge-base/documents`) | ✅ |
| Felhasználókezelés, autentikáció | ❌ |
| Beszélgetési előzmények | ❌ |

---

## 2. Architektúra

### Könyvtárstruktúra

```text
src/app/
├── main.py                          # FastAPI app, lifespan (DI, kapcsolatok, logging)
├── config.py                        # Pydantic Settings, környezeti változókból
├── api/
│   ├── errors.py                    # Egységes ErrorResponse építő és validációs handler
│   └── routes/
│       ├── knowledge_base.py        # POST /knowledge-base/query, GET /knowledge-base/documents
│       ├── healthcheck.py           # GET /healthcheck
│       └── rewriter.py              # POST /debug/rewriter (fejlesztési segédvégpont)
├── services/
│   └── knowledge_base_service.py   # Alkalmazáslogika, timeout kezelés, gráf futtatása
├── workflows/document_research/
│   └── workflow.py                  # LangGraph RAG-gráf
├── agents/
│   ├── agent.py                     # Agent ABC, AgentResponse, create_model_instance
│   ├── qa_rewriter_agent.py         # Kérdés-átíró agent
│   └── document_research_agent.py  # Válaszgeneráló agent
├── rag/
│   ├── process_document.py          # PDF→Markdown konverzió, darabolás, indexelés
│   ├── embedding_service.py         # SentenceTransformer Singleton
│   ├── vector_store.py              # VectorStore ABC (aconnect, is_connected, search, add, …)
│   └── vector_stores/
│       ├── chroma.py                # ChromaDB implementáció
│       └── neo4j.py                 # Neo4j implementáció
├── databases/                       # DB kliensek (ChromaDB, Neo4j, Postgres, Redis)
├── schemas/                         # Request / Response / Error Pydantic sémák
└── seed_documents.py                # CLI belépési pont a dokumentumok indexeléséhez
```

### Adatáramlás

```mermaid
flowchart TD
    A[POST /knowledge-base/query] --> B[KnowledgeBaseService]
    B --> C[rewrite_query\nQARewriterAgent]
    C --> D[retrieve\nVectorStore.search]
    D --> E[EmbeddingService.encode\nkérdés → vektor]
    E --> F[Vektoros hasonlóság keresés\nChromaDB / Neo4j]
    F --> G{score >= min_score?}
    G -- Igen --> H[generate\nDocumentResearchAgent]
    G -- Nem --> I[no_answer\nrögzített szöveg]
    H --> J[Válasz + Forrás azonosítók]
    I --> J
```

### Fő tervezési döntések

**Darabolás:** `pymupdf4llm` alakítja PDF-ből Markdownná az oldalakat (`<!-- page: N -->` jelölőkkel), majd `RecursiveCharacterTextSplitter` (`CHUNK_SIZE=1000`, `CHUNK_OVERLAP=150`) szeli fel a szöveget. A szeparátorsor (`\n## `, `\n### `, `\n\n`, …) biztosítja, hogy bekezdések és fejezetcímek lehetőleg egyben maradjanak.

**Embedding:** Lokális `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` — többnyelvű, magyarra is megfelelő minőségű, ingyenes, API-kulcs nélkül fut. A modell Singletonként töltődik be, így az alkalmazásindítás után nem kell újra betölteni. Az embedding segítségével pontosabb tudunk keresni a megadott vector adatbázisban, mivel a chunk-ok és a beérkező kérdések embedding vektorokkal
lesznek összehasonlítva.

**Vektoros tároló:** Cserélhető `VectorStore` absztrakció, amit konfigurációs szinten lehetséges módosítani. A `chroma_db` alapértelmezett lokális futtatáshoz, a `neo4j` opcionálisan választható. A ChromaDB cosine distance értéke `1.0 - distance` képlettel alakul similarity score-rá, hogy a `RAG_MIN_SCORE` szűrés mindkét vektor adatbázis típus és más ki nem próbált alternatívák esetén is egységesen működjön.

**Modellváltás:** A projekt során próbáltam ingyenes, kvótával ellátott modelleket a nagyobb modell szolgáltatóktól, mint például a Google Gemini modellje, illetve fizetős oldalról az AWS Bedrock szolgáltatásán is futtattam az alkalmazást az olcsóbb modelleken, mint például az AWS saját Nova modellje. Ezen túlmenően elérhetővé tettem a lokális modell integrációt is egy Ollama konténeren keresztül, így van lehetőség futtatni az alkalmazást az ollama konténerben elérhető modellen keresztül. A modellek és a providerek, mind állíthatóak, viszont törekedtem arra, hogy minimálisan legyen szükség speciális konfigurációra a modellek inicializálásakor. Ez azt jelenti, hogy felhasználtam a langchain által ellenőrzött környezeti változókat és csak az Ollama esetén ágaztattam el az inicializálást a specifikus URL attribútum miatt.

**Agentek:** A `QARewriterAgent` és a `DocumentResearchAgent` ugyanazt a szerződést követi. A `get_agent()` egy toolokhoz kötött nyelvi modellt és a tool listát adja vissza. Az `invoke()` addig hívja a modellt, amíg az nem kér újabb tool hívást, majd `AgentResponse`-t ad vissza. A keresőkérdés és a végső válasz a legutolsó, tool hívást nem tartalmazó AI-üzenet szövege (`AgentResponse.get_last_message()`). A rewriter sima szöveget ad vissza, strukturált kimenet nélkül.

**Hibakezelés:** Kérés-szintű timeout (`asyncio.wait_for`), LLM `max_retries=2`, egységes `502`/`504`/`500`/`422`/`400` hibaválaszok. A rewriter agent hibája vagy üres válasza esetén a workflow az eredeti kérdéssel folytatja a visszakeresést.

---

## 3. Telepítés és indítás

### Előfeltételek

- Docker és Docker Compose
- `make`
- `uv` (az embedding modell letöltéséhez, az első `make build` előtt)

### Lépések

**1. Konfiguráció létrehozása:**

```bash
cp .env.example .env
```

**2. Teljes build** (embedding letöltés, Ollama indítás és modellhúzás, backend image build, dokumentumok indexelése):

```bash
make build
```

Ez elvégzi sorban: `download-embedding` → `build-ollama` → `download-ollama-model` → `docker compose up --build backend` → `seed-documents`.

**3. Indítás / újraindítás (build után):**

```bash
make run
```

**4. Dokumentumok kézi újraindexelése:**

```bash
make seed-documents
```

**5. Leállítás:**

```bash
make stop
```

**6. Teljes törlés** (konténerek, volume-ok, letöltött embedding):

```bash
make destroy
```

---

## 4. Végpontok és mintakérések

Az automatikus OpenAPI/Swagger dokumentáció elérhető a futó alkalmazáson: `http://localhost:8000/docs`

### `GET /healthcheck`

Visszaadja a vektortároló és az embedding modell állapotát. Ha bármelyik nem elérhető, `503`-mal válaszol.

```bash
curl -s http://localhost:8000/healthcheck | jq
```

```json
{
  "status": "OK",
  "vector_store": "OK",
  "embedding": "OK"
}
```

### `POST /knowledge-base/query`

Természetes nyelvű kérdést fogad, releváns dokumentumrészleteket keres, majd ezek alapján választ generál.

```bash
curl -s -X POST http://localhost:8000/knowledge-base/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Milyen feltételekkel vehető igénybe a cafetéria?"}' | jq
```

```json
{
  "answer": "A cafetéria juttatás igénybevételének feltételei...",
  "sources": [
    {
      "doc_id": "cafeteria-szabalyzat-minta.pdf",
      "chunk_ids": ["cafeteria-szabalyzat-minta_3_0", "cafeteria-szabalyzat-minta_3_1"]
    }
  ]
}
```

**Hibaesetek:**

| Eset | HTTP státusz | `error.code` |
|---|---|---|
| Hiányzó vagy túl rövid kérdés | `400` | `invalid_request` |
| Ismeretlen JSON mező a kérésben | `400` | `invalid_request` |
| LLM vagy vektortároló nem elérhető | `502` | `upstream_error` |
| Kérés túllépte a timeoutot | `504` | `upstream_timeout` |
| Váratlan belső hiba | `500` | `internal_error` |

### `GET /knowledge-base/documents`

Listázza az indexelt dokumentumokat és az egyes dokumentumokhoz tartozó chunkok számát.

```bash
curl -s http://localhost:8000/knowledge-base/documents | jq
```

```json
{
  "documents": [
    {"doc_id": "cafeteria-szabalyzat-minta.pdf", "chunk_count": 42},
    {"doc_id": "mintabelfoldi-kikuldetesi-szabalyzat.pdf", "chunk_count": 31},
    {"doc_id": "mintagepjarmuvek-hasznalataszabalyzat.pdf", "chunk_count": 27}
  ],
  "total": 3
}
```

### `POST /knowledge-base/documents`

PDF fájlt tölt fel és azonnal indexeli. Sikeres feltöltésnél a válasz státusza `201`. A mentett fájl neve véletlenszerűen generált (`uuid4` hex), az eredeti fájlnév nem kerül megőrzésre. Maximum 20 MB méretű PDF fogadható el.

```bash
curl -s -X POST http://localhost:8000/knowledge-base/documents \
  -F "file=@cafeteria-szabalyzat-minta.pdf" | jq
```

```json
{
  "doc_id": "a1b2c3d4e5f67890abcdef1234567890.pdf",
  "message": "Document uploaded and indexed successfully."
}
```

**Hibaesetek:**

| Eset | HTTP státusz | `error.code` |
|---|---|---|
| Nem PDF kiterjesztés és content-type | `400` | `invalid_file_type` |
| PDF kiterjesztés, de érvénytelen tartalom (magic bytes) | `400` | `invalid_file_type` |
| Üres fájl | `400` | `empty_file` |
| Fájl meghaladja a 20 MB-os korlátot | `400` | `file_too_large` |
| A PDF-ből nem nyerhető ki szöveg | `422` | `empty_document` |
| Indexelés közben upstream hiba | `502` | `upstream_error` |
| Indexelés túllépte a timeoutot | `504` | `upstream_timeout` |

### `POST /debug/rewriter`

Fejlesztési segédvégpont: visszaadja, hogyan írja át a QARewriterAgent az eredeti kérdést a vektorkereséshez.

```bash
curl -s -X POST http://localhost:8000/debug/rewriter \
  -H "Content-Type: application/json" \
  -d '{"question": "Ki mondja meg, hogy mikor mehetek szabira?"}' | jq
```

```json
{
  "original": "Ki mondja meg, hogy mikor mehetek szabira?",
  "rewritten": "Ki jogosult meghatározni a munkavállaló éves szabadságának időpontját?"
}
```

---

## 5. Modellkonfiguráció és lokális alternatíva

A két üzemmód között a `.env` fájlban lehet váltani, az alkalmazáslogika módosítása nélkül.

### Lokális mód — Ollama (alapértelmezett)

Fizetős API-kulcs nélkül futtatható, a teljes RAG-folyamat működőképes benne, beleértve az embeddinget is.

```env
DEFAULT_AGENT=ollama:qwen3:0.6b
DEFAULT_RESEARCH_AGENT=ollama:qwen3:0.6b
OLLAMA_MODEL=qwen3:0.6b
OLLAMA_URL=http://ollama:11434
OLLAMA_NUM_CTX=2048
```

**Modell beszerzése és indítása:** A `make build` automatikusan elindítja az `ollama` Docker konténert és lefuttatja az `ollama pull` parancsot. Az első futtatáshoz internetkapcsolat szükséges.

**Erőforrásigény:**
- Ollama konténer (`qwen3:0.6b`): ~1–2 GB RAM/VRAM
- Backend konténer (embedding modell betöltve): ~1 GB RAM
- Összesen: ~2–3 GB RAM CPU-módban

**Korlátok:** Kisebb lokális modellnél lassabb válaszidő (~5–30 másodperc) és gyengébb szövegértési, hivatkozási pontosság várható a felhős alternatívákhoz képest.

### Felhős mód — Google Gemini

Nagyobb kontextuskezelés, jobb magyar nyelvi pontosság, gyorsabb inferencia.

*Hátrány*: specifikus időszakban, helyi időszerint délután 3 órától akadozik a 
model szolgáltatók saját modell API-ja, ilyen esetben javasolt a dedikált felhő szolgáltató, 
mint az Azure vagy az AWS.

```env
DEFAULT_AGENT=google_genai:gemini-2.5-flash
DEFAULT_RESEARCH_AGENT=google_genai:gemini-2.5-flash
GOOGLE_API_KEY=<valódi-api-kulcs>
```

### Felhős mód — AWS Bedrock

```env
DEFAULT_AGENT=bedrock_converse:eu.amazon.nova-micro-v1:0
DEFAULT_RESEARCH_AGENT=bedrock_converse:eu.amazon.nova-lite-v1:0
AWS_REGION=eu-central-1
AWS_BEARER_TOKEN_BEDROCK=<token>
```

---

## 6. Tesztelés

### Unit tesztek (külső szolgáltatás nélkül)

Mockolt modell- és visszakereső komponensekkel futnak, fizetős API-kulcs és futó Docker konténerek nélkül.

```bash
make unit-tests
```

Lefedett esetek:
- Sikeres kérdésfeldolgozás és forráscsoportosítás
- Üres és alacsony pontszámú találati lista → `no_answer` ág
- Rewriter agent hibája → fallback az eredeti kérdésre
- `min_score` határérték pontos kezelése
- Timeout → `504`, upstream hiba → `502`, váratlan hiba → `500`
- Hiányzó vagy érvénytelen kérés → `400`
- PDF-feltöltés: érvényes fájl → `201`, hibás típus, üres fájl vagy érvénytelen tartalom → `400`, kinyerhetetlen szöveg → `422`, timeout → `504`, upstream hiba → `502`
- Healthcheck komponensenkénti állapotjelentése

### Integrációs tesztek (valódi ChromaDB + embedding, LLM nélkül)

Valódi `ChromaVectorStore` és `EmbeddingService` ellen futnak, de az LLM-et stub agent helyettesíti. Futó Docker konténer szükséges hozzájuk.

```bash
make integration-tests
```

Lefedett esetek:
- Healthcheck végpont valódi komponensekkel
- Dokumentumlista struktúra validálása
- PDF-feltöltés, egyedi `doc_id`, és a feltöltött dokumentum megjelenése a listában
- Bemenetvalidáció integrációs szinten

### Minden teszt egyszerre

```bash
make tests
```

---

## 7. Konkurens felhasználók és skálázhatóság

### Kérések elkülönítése

A `KnowledgeBaseService` és a lefordított LangGraph gráf (`self._graph`) állapotmentes a kérések között: a `RagState` TypedDict kérésenként izoláltan jön létre és nem kerül megosztásra. Az `EmbeddingService` Singleton megosztott, de csak olvasási műveletet végez (`encode`), így nem okoz adatkeveredést.

### Párhuzamos végrehajtás

A szinkron, blokkoló hívások (ChromaDB `query`, `heartbeat`, embedding `encode`, `SentenceTransformer`) `asyncio.to_thread`-ben futnak, hogy ne blokkolják az event loopot. Az LLM-hívások (`ainvoke`) natívan aszinkronok. Nagyobb dokumentum-feldolgozáshoz külön worker folyamat (pl. Redis + ARQ vagy Celery) javasolt, hogy az indexelés ne foglalja le az API worker folyamatát.

### Erőforráskorlátok és hibatűrés

- Kérés-szintű timeout: `REQUEST_TIMEOUT_SECONDS` (alapértelmezett: 60 s), `asyncio.wait_for`-ral kikényszerítve.
- LLM `max_retries=2` átmeneti hibákra.
- Következő lépésként `asyncio.Semaphore` a párhuzamos LLM-hívások korlátozásához, exponenciális backoff és circuit breaker az upstream hibák kezeléséhez.

### Több alkalmazáspéldány

A FastAPI backend állapotmentes maradhat (több `--workers` vagy több replica). A beágyazott ChromaDB `PersistentClient` viszont fájlrendszer-alapú: több példánynál kliens-szerver módú Chroma vagy más központi vektoradatbázis (Neo4j, Qdrant, pgvector) szükséges megosztott tárolóként.

### Szűk keresztmetszetek és fejlesztési sorrend

**Fő szűk keresztmetszet:** Az LLM inferencia ideje (különösen lokális Ollamával) és az `OLLAMA_NUM_PARALLEL=1` korlát, ami miatt a párhuzamos LLM-hívások sorba állnak.

**Figyelendő metrikák:** kérés-latencia (p95, p99), LLM válaszidő, `502`/`504` hibaarány, embedding és retrieval idő külön mérve.

**Fejlesztési sorrend:**
1. Külső vektoradatbázis-szerver (kliens-szerver ChromaDB vagy Neo4j), hogy több backend példány ossza meg az indexet.
2. LLM konkurencia-korlát (`Semaphore`) és válasz-cache (pl. Redis) ismétlődő kérdésekre.
3. Több backend worker (`--workers > 1` vagy Kubernetes replica).
4. Aszinkron dokumentum-indexelő worker sor az API-tól elkülönítve.

---

## 8. Konfiguráció

Az összes beállítás a `.env` fájlból olvasódik be. Minta: `.env.example`.

| Változó | Alapértelmezett | Leírás |
|---|---|---|
| `VECTOR_STORE` | `chroma_db` | Vektortároló backend (`chroma_db` vagy `neo4j`) |
| `RAG_TOP_K` | `5` | Visszakeresett chunkok maximális száma |
| `RAG_MIN_SCORE` | `0.3` | Minimális similarity score a releváns találatokhoz |
| `CHUNK_SIZE` | `1000` | Chunk mérete karakterben |
| `CHUNK_OVERLAP` | `150` | Szomszédos chunkok átfedése karakterben |
| `REQUEST_TIMEOUT_SECONDS` | `60` | Kérés-szintű timeout másodpercben |
| `DEFAULT_RESEARCH_AGENT` | `ollama:qwen3:0.6b` | Válaszgeneráló LLM (`ollama:*`, `google_genai:*`, `bedrock_converse:*`) |
| `DEFAULT_AGENT` | `ollama:qwen3:0.6b` | Rewriter LLM |
| `OLLAMA_URL` | `http://ollama:11434` | Ollama API URL |
| `OLLAMA_NUM_CTX` | `2048` | Ollama kontextusablak mérete tokenben |
| `EMBEDDING_PATH` | `/embedding/models/…` | Lokális embedding modell elérési útja |
| `CHROMA_PATH` | `/app/data/chroma` | ChromaDB perzisztens könyvtár |
| `CHROMA_COLLECTION` | `policy_documents` | ChromaDB kollekció neve |

---

## 9. Ismert korlátok és következő fejlesztési lépések

### Ismert korlátok

**A feltöltött PDF eredeti neve nem marad meg.** A `POST /knowledge-base/documents` egyedi `uuid4` hex néven menti és indexeli a fájlt. Törlés és felülírás nincs. A mellékelt mintadokumentumok továbbra is a `make seed-documents` paranccsal indexelhetők a `raw_documents/` könyvtárból.

**Nincs felhasználókezelés, autentikáció és beszélgetési előzmény.** Minden kérés független, a rendszer nem tárolja a korábbi kérdéseket és válaszokat. Az API végpontjai hitelesítés nélkül elérhetők.

**A ChromaDB `PersistentClient` fájlrendszer-alapú.** Egyetlen folyamaton belül működik megbízhatóan; több párhuzamos writer vagy több alkalmazáspéldány esetén adatsérülés kockázata áll fenn. Ez az architektúra egyetlen `--workers=1` konfigurációra érvényes.

**A `docker-compose.yml` indít Postgres és Neo4j konténereket is**, amelyeket az alapértelmezett ChromaDB konfiguráció nem használ. Ezek jövőbeli bővítéshez előkészített szolgáltatások; az alapértelmezett futtatáshoz szükségtelenek, de a `depends_on` feltétel miatt a backend indulása megvárja őket.

**A `uv.lock` csak `linux/x86_64` platformra rögzített** (`required-environments` a `pyproject.toml`-ban). Windows-on vagy ARM-on `uv sync --frozen` hibát ad; ezeken a platformokon csak Docker-en belül futtatható az alkalmazás.

**Lokális Ollama modellnél (`qwen3:0.6b`) gyengébb válaszminőség és lassabb válaszidő** várható (~5–30 másodperc kérésenként), különösen összetett, több forrásból ötvöző kérdéseknél. Az `OLLAMA_NUM_PARALLEL=1` beállítás miatt a párhuzamos kérések sorba állnak.

### Következő fejlesztési lépések

**Cache** - Redis-alapú válasz-cache azonos vagy nagyon hasonló kérdésekre. Érdemes lehet a QA Rewriter agent után az embedding vektor létrehozása után ellenőrizni, hogy van-e már a vektorra
cache-elt válasz (Semantic Response Cache jellegű megközelítés.)

**LLM konkurencia-korlát és cache** — `asyncio.Semaphore` a párhuzamos LLM-hívások számának korlátozásához.

**Külső vektoradatbázis-szerver** — kliens-szerver módú ChromaDB vagy Neo4j, hogy több backend replika osztozhasson ugyanazon az indexen, és a `PersistentClient` egypéldányos korlátja megszűnjön.

**Felhasználóhoz kötött request-ek / authentikáció** — A backend felhasználó integráció (SSO javasolt, ha létező rendszerhez integráljuk), segítségével személyre tudjuk szabni és limitálni a backendre nehezedő forgalmat. Ez által ki tudjuk szűrni
azokat a request-eket, amelyek nem authentikáltak és a felhasználókhoz is tudunk limitet meghatározni a rendszer infrastruktúrájához és költségeihez mérten, kordában tartva ezzel a token használatot is.

**Beszélgetési előzmények** - A felhasználók bevezetésével, lehetőségünk lesz a beszélgetési előzményeket is lekezelni, amit a már korábban elérhetővé tett PostgresSQL szerver ki is szolgálna.

**Aszinkron indexelő worker** — az indexelési feladatok leválasztása az API folyamatáról egy vagy több worker konténer segítségével event driven architecturúrában, hogy nagy dokumentumok feltöltése ne blokkolja a kérések kiszolgálását.

**Teljes körű integrációs tesztek** — LLM-et is bevonó end-to-end tesztek egy dedikált tesztkörnyezetben, a retrieval és generálás minőségének ellenőrzésére.

**Skálázhatóság** - A FastAPI-nak állíthatjuk, hogy hány szálon / worker-rel dolgozzon, viszont egy igény szerinti horizontális skálázáson is érdemes elgondolkodni használat függvényéban. On Premise rendszerben Kubernetes használatával, cloud-on belül pedig az adott szolgáltató specifikus megoldásával pl.: AWS ECS.
