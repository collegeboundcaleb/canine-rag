import hashlib
from itertools import pairwise

import pytest

from canine_rag.crawler.wp_api import CrawledDocument
from canine_rag.processing.chunker import chunk_page
from canine_rag.processing.extractor import (
    ExtractedPage,
    ExtractedSection,
    extract_page,
)


def document(html: str) -> CrawledDocument:
    return CrawledDocument(
        url="https://canine.org/example",
        title="Example",
        html=html,
        modified_gmt="2026-01-01",
        content_type="pages",
    )


def test_extract_page_groups_content_and_removes_noise() -> None:
    page = extract_page(
        document(
            """
            <nav><p>Navigation</p></nav>
            <script>script noise</script>
            <form><p>form noise</p></form>
            <p> Introduction  text. </p>
            <h2>First section</h2>
            <p>First paragraph.</p>
            <ul><li><p>List item.</p></li></ul>
            <h3>Second section</h3>
            <p>Second paragraph.</p>
            """
        ),
        min_text_length=1,
    )

    assert page is not None
    assert page.sections == (
        ExtractedSection("", "Introduction text."),
        ExtractedSection("First section", "First paragraph.\n\nList item."),
        ExtractedSection("Second section", "Second paragraph."),
    )
    assert page.cleaned_text.count("List item.") == 1
    assert "noise" not in page.cleaned_text
    assert "Navigation" not in page.cleaned_text


def test_extract_page_rejects_short_content() -> None:
    assert extract_page(document("<p>Short</p>"), min_text_length=6) is None


def test_extract_page_hash_ignores_html_noise() -> None:
    first = extract_page(
        document("<nav>first menu</nav><h2>Heading</h2><p>Useful text.</p>"),
        min_text_length=1,
    )
    second = extract_page(
        document(
            "<nav>different menu</nav><script>new script</script>"
            "<form>new form</form><h2>Heading</h2><p>Useful text.</p>"
        ),
        min_text_length=1,
    )

    assert first is not None and second is not None
    assert first.cleaned_text == second.cleaned_text
    assert first.content_hash == second.content_hash
    assert first.content_hash == hashlib.sha256(
        first.cleaned_text.encode("utf-8")
    ).hexdigest()


def test_chunk_page_overlaps_only_within_sections() -> None:
    sections = (
        ExtractedSection("Letters", "abcdefghijklmnopqrstuvwxyz"),
        ExtractedSection("Digits", "01234567890123456789012345"),
    )
    page = ExtractedPage(
        url="https://canine.org/example",
        title="Example",
        content_type="pages",
        modified_gmt="2026-01-01",
        sections=sections,
        cleaned_text="",
        content_hash="",
    )

    chunks = chunk_page(page, max_chars=10, overlap_chars=3)

    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(0 < len(chunk.content) <= 10 for chunk in chunks)
    assert all(
        chunk.page_url == page.url and chunk.page_title == page.title for chunk in chunks
    )
    for section in sections:
        contents = [
            chunk.content for chunk in chunks if chunk.section_heading == section.heading
        ]
        assert len(contents) > 1
        assert contents[0] == section.text[:10]
        assert all(previous[-3:] == current[:3] for previous, current in pairwise(contents))
        assert contents[0] + "".join(content[3:] for content in contents[1:]) == section.text


@pytest.mark.parametrize(("max_chars", "overlap"), [(0, 0), (10, -1), (10, 10)])
def test_chunk_page_rejects_invalid_overlap(max_chars: int, overlap: int) -> None:
    page = ExtractedPage("", "", "", "", (), "", "")
    with pytest.raises(ValueError):
        chunk_page(page, max_chars=max_chars, overlap_chars=overlap)
