from dataclasses import dataclass

from canine_rag.processing.extractor import ExtractedPage


@dataclass(frozen=True)
class TextChunk:
    """A text slice with its page, section, and page-wide position."""

    page_url: str
    chunk_index: int
    page_title: str
    section_heading: str
    content: str


def chunk_page(
    page: ExtractedPage,
    max_chars: int = 900,
    overlap_chars: int = 150,
) -> list[TextChunk]:
    """Split sections into stripped chunks using overlapping source windows."""
    if not 0 <= overlap_chars < max_chars:
        raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < max_chars")

    chunks: list[TextChunk] = []
    for section in page.sections:
        # Restart at zero so overlap never carries text across section boundaries.
        start = 0
        text = section.text
        while start < len(text):
            end = min(start + max_chars, len(text))
            if end < len(text):
                # Prefer paragraph, sentence, then word boundaries within the limit.
                for separator in ("\n\n", ". ", " "):
                    position = text.rfind(separator, start, end)
                    boundary = position + len(separator)
                    # The next start must advance even after subtracting overlap.
                    if position >= start and boundary > start + overlap_chars:
                        end = boundary
                        break
            content = text[start:end].strip()
            if content:
                chunks.append(
                    TextChunk(
                        page_url=page.url,
                        chunk_index=len(chunks),
                        page_title=page.title,
                        section_heading=section.heading,
                        content=content,
                    )
                )
            if end == len(text):
                break
            # Overlap the source windows before stripping their contents.
            start = end - overlap_chars

    return chunks
