from pathlib import Path
from typing import List, Tuple
from pypdf import PdfReader
from backend.ingestion.chunker import chunk_text


def load_pdf(file_path: Path) -> List[Tuple[str, str]]:
    """Returns list of (chunk_text, source_label)."""
    reader = PdfReader(str(file_path))
    full_text = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        full_text.append(page_text)
    text = "\n".join(full_text)

    chunks = chunk_text(text)
    source_label = file_path.name
    return [(c, source_label) for c in chunks]
