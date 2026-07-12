from typing import List, Tuple
import re
import requests
from bs4 import BeautifulSoup
from backend.ingestion.chunker import chunk_text

HEADERS = {"User-Agent": "Mozilla/5.0 (OmniRAG ingestion bot)"}

# Tags that are essentially never real article content
NOISE_TAGS = [
    "script", "style", "nav", "footer", "header", "noscript",
    "aside", "form", "iframe", "svg", "button",
]

# Class/id substrings that mark boilerplate on Wikipedia and most other
# content sites (reference lists, nav boxes, edit links, table of contents,
# category footers, etc.). Matched case-insensitively against class+id.
NOISE_SELECTORS = [
    "reflist", "reference", "navbox", "catlinks", "editsection",
    "toc", "vector-toc", "printfooter", "sidebar", "mw-editsection",
    "infobox-caption", "noprint", "ambox", "hatnote",
]

# Preferred containers for the "real" article body, checked in order.
CONTENT_SELECTORS = [
    ("div", {"id": "mw-content-text"}),   # Wikipedia / MediaWiki
    ("article", {}),
    ("main", {}),
    ("div", {"id": "content"}),
    ("div", {"class": re.compile(r"(post|entry|article)-?content", re.I)}),
]


def _strip_noise(soup: BeautifulSoup) -> None:
    for tag in soup(NOISE_TAGS):
        tag.decompose()

    for tag in soup.find_all(True):
        attrs = " ".join(tag.get("class", [])) + " " + (tag.get("id") or "")
        if any(marker in attrs.lower() for marker in NOISE_SELECTORS):
            tag.decompose()


def _find_content_root(soup: BeautifulSoup):
    for name, attrs in CONTENT_SELECTORS:
        found = soup.find(name, attrs=attrs)
        if found is not None:
            return found
    return soup.body or soup


def load_web(url: str, timeout: int = 15) -> List[Tuple[str, str]]:
    """Fetch a URL, extract the main article body, strip boilerplate/citation
    noise, and chunk the resulting text."""
    resp = requests.get(url, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    _strip_noise(soup)
    content_root = _find_content_root(soup)

    text = content_root.get_text(separator=" ")

    # Strip inline citation markers like [1], [23], [citation needed]
    text = re.sub(r"\[\s*\d+\s*\]", " ", text)
    text = re.sub(r"\[\s*citation needed\s*\]", " ", text, flags=re.I)

    chunks = chunk_text(text)
    return [(c, url) for c in chunks]