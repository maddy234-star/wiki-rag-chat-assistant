"""
index_wikipages.py

Loads a Wikipedia page into memory, splits it into chunks, and builds a
TF-IDF index so the agent can retrieve the most relevant passages for a query.

Pipeline:
    1. Fetch the page's plain text from the Wikipedia API.
    2. Split the text into sections using the "== Heading ==" markers.
    3. Split each section into chunks of roughly `max_chars` characters.
    4. Vectorize the chunks with TF-IDF and keep the matrix in memory.
    5. At query time, rank chunks by cosine similarity to the query.

Note: Claude does not provide an embeddings endpoint, so this project uses
TF-IDF (keyword-weighted vectors) for retrieval. It needs no extra model
downloads. See README.md for how to swap in an embedding model later.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

WIKI_API_URL = "https://en.wikipedia.org/w/api.php"
WIKI_BASE_URL = "https://en.wikipedia.org/wiki/"
USER_AGENT = "wiki-react-rag-agent/1.0 (learning project)"

# Sections that rarely contain answers to user questions.
SKIP_SECTIONS = {
    "see also",
    "references",
    "external links",
    "further reading",
    "notes",
    "bibliography",
}

HEADING_RE = re.compile(r"^(={2,6})\s*(.+?)\s*\1$")


@dataclass
class Chunk:
    """A passage of a Wikipedia page."""

    text: str
    section: str
    page_title: str
    url: str


def fetch_wikipedia_page(title: str) -> dict:
    """Fetch the plain-text content of a Wikipedia page.

    Args:
        title: The page title, for example "Artificial intelligence".

    Returns:
        A dict with keys "title", "text", and "url".

    Raises:
        ValueError: if the page does not exist.
        requests.HTTPError: if the Wikipedia API request fails.
    """
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": 1,
        "redirects": 1,
        "titles": title,
        "format": "json",
        "formatversion": 2,
    }
    response = requests.get(
        WIKI_API_URL,
        params=params,
        headers={"User-Agent": USER_AGENT},
        timeout=30,
    )
    response.raise_for_status()

    pages = response.json().get("query", {}).get("pages", [])
    if not pages or pages[0].get("missing"):
        raise ValueError(f"Wikipedia page not found: {title!r}")

    page = pages[0]
    page_title = page["title"]
    return {
        "title": page_title,
        "text": page.get("extract", ""),
        "url": WIKI_BASE_URL + page_title.replace(" ", "_"),
    }


def split_into_sections(text: str) -> list[tuple[str, str]]:
    """Split plain Wikipedia text into (section_name, section_body) pairs."""
    sections: list[tuple[str, str]] = []
    current_heading = "Introduction"
    buffer: list[str] = []

    for line in text.splitlines():
        match = HEADING_RE.match(line.strip())
        if match:
            body = "\n".join(buffer).strip()
            if body:
                sections.append((current_heading, body))
            current_heading = match.group(2)
            buffer = []
        else:
            buffer.append(line)

    body = "\n".join(buffer).strip()
    if body:
        sections.append((current_heading, body))
    return sections


def chunk_text(body: str, max_chars: int = 800) -> list[str]:
    """Group paragraphs into chunks of at most roughly `max_chars` characters.

    Paragraphs longer than `max_chars` are split into fixed-size windows.
    """
    paragraphs: list[str] = []
    for paragraph in (p.strip() for p in body.split("\n")):
        if not paragraph:
            continue
        if len(paragraph) > max_chars:
            paragraphs.extend(
                paragraph[i : i + max_chars] for i in range(0, len(paragraph), max_chars)
            )
        else:
            paragraphs.append(paragraph)

    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if current and len(current) + len(paragraph) + 1 > max_chars:
            chunks.append(current)
            current = paragraph
        else:
            current = f"{current}\n{paragraph}" if current else paragraph
    if current:
        chunks.append(current)
    return chunks


class WikiIndex:
    """In-memory TF-IDF index over the chunks of one Wikipedia page."""

    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("Cannot build an index with no chunks.")
        self.chunks = chunks
        self.page_title = chunks[0].page_title
        self.url = chunks[0].url
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])

    @classmethod
    def from_wikipedia(cls, title: str, max_chars: int = 800) -> "WikiIndex":
        """Fetch a Wikipedia page and build an index over it."""
        page = fetch_wikipedia_page(title)
        chunks: list[Chunk] = []
        for section, body in split_into_sections(page["text"]):
            if section.strip().lower() in SKIP_SECTIONS:
                continue
            for piece in chunk_text(body, max_chars=max_chars):
                chunks.append(
                    Chunk(
                        text=piece,
                        section=section,
                        page_title=page["title"],
                        url=page["url"],
                    )
                )
        return cls(chunks)

    def search(self, query: str, top_k: int = 4) -> list[tuple[Chunk, float]]:
        """Return up to `top_k` (chunk, score) pairs, best first.

        Chunks with a score of zero (no shared terms) are dropped.
        """
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.matrix).ravel()
        best_indices = scores.argsort()[::-1][:top_k]
        return [
            (self.chunks[i], float(scores[i]))
            for i in best_indices
            if scores[i] > 0
        ]


def format_results(results: list[tuple[Chunk, float]]) -> str:
    """Format search results as numbered passages for the agent's Observation."""
    if not results:
        return "No relevant passages found."
    blocks = [
        f"[{number}] Section: {chunk.section}\n{chunk.text}"
        for number, (chunk, _score) in enumerate(results, start=1)
    ]
    return "\n\n".join(blocks)


if __name__ == "__main__":
    # Quick manual test: python index_wikipages.py
    index = WikiIndex.from_wikipedia("Artificial intelligence")
    print(f"Indexed {len(index.chunks)} chunks from '{index.page_title}'.\n")
    for chunk, score in index.search("history of neural networks", top_k=3):
        print(f"score={score:.3f} section={chunk.section}")
        print(chunk.text[:200], "...\n")
