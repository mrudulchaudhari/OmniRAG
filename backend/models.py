from pydantic import BaseModel, Field
from typing import List, Optional


class IngestURLRequest(BaseModel):
    url: str = Field(..., description="Web page URL to ingest")


class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = None
    source_filter: Optional[str] = None  # 'pdf' | 'web' | 'csv' | None (all)


class SourceChunk(BaseModel):
    text: str
    source: str
    source_type: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]


class IngestResponse(BaseModel):
    status: str
    source: str
    chunks_added: int


class DocumentInfo(BaseModel):
    source: str
    source_type: str
    chunk_count: int
