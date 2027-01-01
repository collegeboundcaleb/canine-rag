import hashlib
from dataclasses import dataclass

from bs4 import BeautifulSoup

from canine_rag.crawler.wp_api import CrawledDocument

# Remove non-content elements before collecting headings and text blocks.
NOISE_TAGS: tuple[str, ...] = (
    "script", "style", "noscript", "svg", "form", "iframe", "button", "nav", "footer",
)
HEADING_TAGS: frozenset[str] = frozenset({"h1", "h2", "h3", "h4"})
CONTENT_TAGS: frozenset[str] = frozenset({"p", "li", "blockquote"})


@dataclass(frozen=True)
class ExtractedSection:
    """A heading and the text blocks that follow it, up to the next heading."""

    heading: str
    text: str


@dataclass(frozen=True)
class ExtractedPage:
    """Source metadata, extracted sections, and a hash of the combined text."""

    url: str
    title: str
    content_type: str
    modified_gmt: str
    sections: tuple[ExtractedSection, ...]
    cleaned_text: str
    content_hash: str


def _normalize_whitespace(text: str) -> str:
    """Collapse runs of whitespace so HTML formatting does not affect the text."""
    return " ".join(text.split())


def extract_page(
    doc: CrawledDocument,
    min_text_length: int = 150,
) -> ExtractedPage | None:
    """Extract ordered text sections, or return None if the page is too short."""
    soup = BeautifulSoup(doc.html, "lxml")

    for tag in soup.find_all(NOISE_TAGS):
        # A parent may already have decomposed a nested noise tag.
        if tag.name is not None:
            tag.decompose()

    sections: list[ExtractedSection] = []
    current_heading = ""
    current_lines: list[str] = []

    # Text before the first heading belongs to a section with an empty heading.
    for tag in soup.find_all(list(HEADING_TAGS | CONTENT_TAGS)):
        if tag.name in HEADING_TAGS:
            # Start a new section at each heading, keeping only sections with text.
            if current_lines:
                sections.append(
                    ExtractedSection(current_heading, "\n\n".join(current_lines))
                )
                current_lines = []
            current_heading = _normalize_whitespace(tag.get_text(" ", strip=True))
        else:
            # The nested paragraphs will be visited separately; do not copy them twice.
            if tag.name in ("li", "blockquote") and tag.find("p"):
                continue
            text = _normalize_whitespace(tag.get_text(" ", strip=True))
            if text:
                current_lines.append(text)

    if current_lines:
        sections.append(ExtractedSection(current_heading, "\n\n".join(current_lines)))

    # Some page builders use only divs rather than the recognized content tags.
    if not sections:
        fallback_text = _normalize_whitespace(soup.get_text(" ", strip=True))
        if fallback_text:
            sections.append(ExtractedSection("", fallback_text))

    # Include headings in the canonical text used for length checks and hashing.
    cleaned_text = "\n\n".join(
        f"{section.heading}\n{section.text}" if section.heading else section.text
        for section in sections
    )
    if len(cleaned_text) < min_text_length:
        return None

    return ExtractedPage(
        url=doc.url,
        title=doc.title,
        content_type=doc.content_type,
        modified_gmt=doc.modified_gmt,
        sections=tuple(sections),
        cleaned_text=cleaned_text,
        content_hash=hashlib.sha256(cleaned_text.encode("utf-8")).hexdigest(),
    )