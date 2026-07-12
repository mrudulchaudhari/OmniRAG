# OmniRAG
the only multisource retrieval augmented QA that you need ;)

A multi-source Retrieval-Augmented Generation (RAG) app: ingest **PDFs, web pages, and CSVs**,
then ask questions and get answers grounded in that content — with a basic built-in chat frontend.

## Stack

- **Backend:** FastAPI
- **Embeddings:** `sentence-transformers` (local, no API key needed — `all-MiniLM-L6-v2` by default)
- **Vector store:** FAISS (local, in-process, persisted to disk — no external vector DB required)
- **Sparse retrieval:** BM25 (`rank_bm25`), fused with dense scores for hybrid search
- **Generation:** any OpenAI-compatible chat completion endpoint (OpenAI, Azure OpenAI via proxy, Groq, local Ollama server, etc.)
- **Frontend:** plain HTML/CSS/JS, served directly by FastAPI — no build step

No LangChain — every stage (chunking, embedding, retrieval, generation) is written directly
against the underlying libraries, so it's easy to read, swap parts, and reason about in an interview.

## Project structure

```
omnirag/
├── backend/
│   ├── main.py              # FastAPI app & routes
│   ├── config.py            # env-driven settings
│   ├── models.py            # pydantic schemas
│   ├── ingestion/
│   │   ├── pdf_loader.py
│   │   ├── web_loader.py
│   │   ├── csv_loader.py
│   │   └── chunker.py
│   └── rag/
│       ├── embeddings.py
│       ├── vector_store.py  # FAISS wrapper + persistence
│       ├── retriever.py     # hybrid dense + BM25 retrieval
│       └── generator.py     # LLM call
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── data/                    # uploads + FAISS index persisted here
├── requirements.txt
└── .env.example
```

## Setup

```bash
cd omnirag
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and add your OPENAI_API_KEY (or point OPENAI_BASE_URL at another
# OpenAI-compatible endpoint). Without a key, ingestion + retrieval still work,
# you just won't get a generated answer — retrieved chunks are still returned.
```

## Run

```bash
uvicorn backend.main:app --reload
```

Open **http://localhost:8000** — the frontend is served directly at the root URL.

## API endpoints

| Method | Path              | Description                          |
|--------|--------------------|---------------------------------------|
| POST   | `/api/ingest/pdf`  | Upload a PDF (multipart form, field `file`) |
| POST   | `/api/ingest/csv`  | Upload a CSV (multipart form, field `file`) |
| POST   | `/api/ingest/web`  | Ingest a web page — body `{"url": "..."}` |
| POST   | `/api/query`       | Ask a question — body `{"question": "...", "top_k": 5, "source_filter": "pdf"}` |
| GET    | `/api/documents`   | List ingested documents + chunk counts |
| DELETE | `/api/documents`   | Clear the entire index                |
| GET    | `/api/health`      | Health check                          |

Interactive API docs (Swagger) are auto-generated at **http://localhost:8000/docs**.

## How it works

1. **Ingest** — each source type has its own loader (`pypdf` for PDFs, `BeautifulSoup` for
   web pages, `pandas` for CSVs) which extracts text and hands it to a shared word-window
   chunker.
2. **Embed** — chunks are embedded locally with `sentence-transformers` and L2-normalized
   so inner product = cosine similarity.
3. **Store** — vectors go into a FAISS `IndexFlatIP`, persisted to `data/index/`; a parallel
   JSON metadata file tracks each chunk's source text/filename/type.
4. **Retrieve** — a query is embedded and searched against FAISS (dense), and separately
   scored with BM25 (sparse) over the same corpus. Scores are fused with a configurable
   weight (`HYBRID_ALPHA`) so both semantic and exact-keyword matches surface.
5. **Generate** — top chunks are stuffed into a prompt and sent to the configured chat model,
   which is instructed to answer only from the given context and flag when it can't.

## Extending this template

- **Swap the vector store**: replace `backend/rag/vector_store.py` with a Qdrant/Pinecone/pgvector
  client behind the same `add()` / `search()` interface — nothing else needs to change.
- **Add more source types**: drop a new loader in `backend/ingestion/` that returns
  `List[Tuple[chunk_text, source_label]]`, add a `/api/ingest/<type>` route in `main.py`.
- **Evaluate quality**: wire up RAGAS against the `/api/query` responses (you already have
  `answer` + retrieved `sources` in the right shape for faithfulness/relevancy scoring).
- **Auth**: add an API-key dependency to `main.py` routes if this moves beyond local use.
