from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from canine_rag.crawler.wp_api import CrawledDocument
from canine_rag.processing.chunker import TextChunk, chunk_page
from canine_rag.processing.extractor import ExtractedPage, extract_page


class Embedder(Protocol):
    """Provide one embedding per chunk, in the same order."""

    def embed_chunks(self, chunks: list[TextChunk]) -> list[list[float]]: ...


class VectorStore(Protocol):
    """Read page hashes and update or delete indexed pages."""

    def get_page_hashes(self) -> dict[str, str]: ...

    def upsert_page(
        self,
        page: ExtractedPage,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
    ) -> None: ...

    def delete_pages(self, urls: list[str]) -> int: ...


@dataclass(frozen=True)
class SyncStats:
    """Counts for one incremental sync."""

    total_crawled: int
    skipped_short: int
    unchanged: int
    indexed: int
    deleted: int
    chunks_written: int


def run_incremental_sync(
    documents: Sequence[CrawledDocument],
    embedder: Embedder,
    store: VectorStore,
    min_text_length: int = 150,
    max_chars: int = 900,
    overlap_chars: int = 150,
    allow_prune: bool = True,
) -> SyncStats:
    """Index changed pages and optionally remove pages absent from the valid crawl."""
    existing_hashes = store.get_page_hashes()
    seen_valid_urls: set[str] = set()

    skipped_short = 0
    unchanged = 0
    indexed = 0
    chunks_written = 0

    for doc in documents:
        page = extract_page(doc, min_text_length=min_text_length)
        if page is None:
            skipped_short += 1
            continue
        # Valid unchanged pages must also be protected from stale-page deletion.
        seen_valid_urls.add(page.url)
        if existing_hashes.get(page.url) == page.content_hash:
            unchanged += 1
            continue

        chunks = chunk_page(page, max_chars=max_chars, overlap_chars=overlap_chars)
        embeddings = embedder.embed_chunks(chunks)
        store.upsert_page(page, chunks, embeddings)
        # Remember successful writes so duplicate documents with the same hash are skipped.
        existing_hashes[page.url] = page.content_hash
        indexed += 1
        chunks_written += len(chunks)

    stale_urls = sorted(set(existing_hashes) - seen_valid_urls)
    # Do not prune partial test crawls or an empty crawl that may indicate an outage.
    deleted = (
        store.delete_pages(stale_urls)
        if allow_prune and stale_urls and seen_valid_urls
        else 0
    )

    return SyncStats(
        total_crawled=len(documents),
        skipped_short=skipped_short,
        unchanged=unchanged,
        indexed=indexed,
        deleted=deleted,
        chunks_written=chunks_written,
    )
