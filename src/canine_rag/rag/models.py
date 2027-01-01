from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievedChunk:
    id: int
    page_url: str
    page_title: str
    section_heading: str
    content: str
    similarity: float


@dataclass(frozen=True)
class Citation:
    source_id: int
    page_url: str
    page_title: str
    section_heading: str
    snippet: str
    similarity: float


@dataclass(frozen=True)
class RagAnswer:
    question: str
    answer: str
    answered: bool
    citations: tuple[Citation, ...]
    retrieved_chunks: tuple[RetrievedChunk, ...]
    latency_ms: float
