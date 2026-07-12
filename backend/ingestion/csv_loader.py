from pathlib import Path
from typing import List, Tuple
import pandas as pd
from backend.ingestion.chunker import chunk_text


def load_csv(file_path: Path, rows_per_chunk: int = 10) -> List[Tuple[str, str]]:
    """
    Converts CSV rows into readable text chunks so they can be embedded
    and retrieved like any other document. Groups a few rows per chunk
    to keep context coherent.
    """
    df = pd.read_csv(file_path)
    df = df.fillna("")

    source_label = file_path.name
    results = []

    row_texts = []
    for _, row in df.iterrows():
        row_str = ", ".join(f"{col}: {row[col]}" for col in df.columns)
        row_texts.append(row_str)

    for i in range(0, len(row_texts), rows_per_chunk):
        group = row_texts[i:i + rows_per_chunk]
        chunk = "\n".join(group)
        results.append((chunk, source_label))

    return results
