import shutil
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from backend.config import settings
from backend.models import (
    IngestURLRequest, QueryRequest, QueryResponse, IngestResponse, SourceChunk
)
from backend.ingestion.pdf_loader import load_pdf
from backend.ingestion.web_loader import load_web
from backend.ingestion.csv_loader import load_csv
from backend.rag.embeddings import embed_texts
from backend.rag.vector_store import vector_store
from backend.rag.retriever import retrieve
from backend.rag.generator import generate_answer

app = FastAPI(title="OmniRAG", description="Multi-source Retrieval Augmented Generation API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _add_chunks(chunk_pairs, source_type: str) -> int:
    if not chunk_pairs:
        return 0
    texts = [c for c, _ in chunk_pairs]
    source = chunk_pairs[0][1]
    embeddings = embed_texts(texts)
    vector_store.add(embeddings, texts, source=source, source_type=source_type)
    return len(texts)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/ingest/pdf", response_model=IngestResponse)
async def ingest_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only .pdf files are supported on this endpoint")

    dest = settings.UPLOAD_DIR / file.filename
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    chunk_pairs = load_pdf(dest)
    added = _add_chunks(chunk_pairs, "pdf")
    return IngestResponse(status="success", source=file.filename, chunks_added=added)


@app.post("/api/ingest/csv", response_model=IngestResponse)
async def ingest_csv(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Only .csv files are supported on this endpoint")

    dest = settings.UPLOAD_DIR / file.filename
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    chunk_pairs = load_csv(dest)
    added = _add_chunks(chunk_pairs, "csv")
    return IngestResponse(status="success", source=file.filename, chunks_added=added)


@app.post("/api/ingest/web", response_model=IngestResponse)
async def ingest_web(payload: IngestURLRequest):
    try:
        chunk_pairs = load_web(payload.url)
    except Exception as e:
        raise HTTPException(400, f"Failed to fetch URL: {e}")

    added = _add_chunks(chunk_pairs, "web")
    return IngestResponse(status="success", source=payload.url, chunks_added=added)


@app.post("/api/query", response_model=QueryResponse)
def query(payload: QueryRequest):
    try:
        chunks = retrieve(payload.question, top_k=payload.top_k, source_filter=payload.source_filter)
        answer = generate_answer(payload.question, chunks)
        sources = [
            SourceChunk(text=c["text"], source=c["source"], source_type=c["source_type"], score=c["score"])
            for c in chunks
        ]
        return QueryResponse(answer=answer, sources=sources)
    except Exception as e:
        # Never let an unhandled exception fall through to a plain-text 500 -
        # always return structured JSON so the frontend can show a real message.
        raise HTTPException(500, f"Query failed: {e}")


@app.get("/api/documents")
def documents():
    return vector_store.stats()


@app.delete("/api/documents")
def clear_documents():
    vector_store.clear()
    return {"status": "cleared"}


# --- Serve the basic frontend ---
frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")


@app.get("/")
def serve_frontend():
    return FileResponse(str(frontend_dir / "index.html"))