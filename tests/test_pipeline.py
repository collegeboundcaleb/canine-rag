from canine_rag.crawler.wp_api import CrawledDocument
from canine_rag.indexing.pipeline import SyncStats, run_incremental_sync
from canine_rag.processing.chunker import TextChunk
from canine_rag.processing.extractor import ExtractedPage


class FakeEmbedder:
    def __init__(self) -> None:
        self.batches: list[list[TextChunk]] = []

    def embed_chunks(self, chunks: list[TextChunk]) -> list[list[float]]:
        self.batches.append(chunks)
        return [[float(chunk.chunk_index)] for chunk in chunks]


class FakeVectorStore:
    def __init__(self) -> None:
        self.pages: dict[str, tuple[ExtractedPage, list[TextChunk], list[list[float]]]] = {}
        self.deletions: list[list[str]] = []

    def get_page_hashes(self) -> dict[str, str]:
        return {url: page.content_hash for url, (page, _, _) in self.pages.items()}

    def upsert_page(
        self,
        page: ExtractedPage,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
    ) -> None:
        assert len(chunks) == len(embeddings)
        self.pages[page.url] = (page, chunks, embeddings)

    def delete_pages(self, urls: list[str]) -> int:
        self.deletions.append(urls)
        for url in urls:
            del self.pages[url]
        return len(urls)


def document(slug: str, text: str) -> CrawledDocument:
    return CrawledDocument(
        url=f"https://canine.org/{slug}",
        title=slug,
        html=f"<h2>Heading</h2><p>{text}</p>",
        modified_gmt="2026-01-01",
        content_type="pages",
    )


def test_incremental_sync_across_crawls() -> None:
    embedder = FakeEmbedder()
    store = FakeVectorStore()
    changed = document("changed", "A long original version of the page.")
    kept = document("kept", "A long page that remains unchanged.")
    removed = document("removed", "A long page that will be removed.")
    short = document("short", "Tiny")
    documents = [changed, kept, removed, short]

    first = run_incremental_sync(documents, embedder, store, min_text_length=20)
    assert first == SyncStats(4, 1, 0, 3, 0, 3)
    assert set(store.pages) == {changed.url, kept.url, removed.url}
    assert len(embedder.batches) == 3

    second = run_incremental_sync(documents, embedder, store, min_text_length=20)
    assert second == SyncStats(4, 1, 3, 0, 0, 0)
    assert len(embedder.batches) == 3
    assert store.deletions == []

    updated = document("changed", "A substantially different version of the page.")
    third = run_incremental_sync([updated, kept, short], embedder, store, min_text_length=20)
    assert third == SyncStats(3, 1, 1, 1, 1, 1)
    assert len(embedder.batches) == 4
    assert [chunk.page_url for chunk in embedder.batches[-1]] == [changed.url]
    assert store.pages[changed.url][0].cleaned_text.endswith(
        "A substantially different version of the page."
    )
    assert set(store.pages) == {changed.url, kept.url}
    assert store.deletions == [[removed.url]]

    empty = run_incremental_sync([], embedder, store, min_text_length=20)
    assert empty == SyncStats(0, 0, 0, 0, 0, 0)
    assert store.deletions == [[removed.url]]
    assert set(store.pages) == {changed.url, kept.url}


def test_sync_duplicate_urls_and_disabled_pruning() -> None:
    embedder = FakeEmbedder()
    store = FakeVectorStore()
    first = document("first", "First page with enough content.")
    second = document("second", "Second page with enough content.")
    run_incremental_sync([first, second], embedder, store, min_text_length=20)
    embedder.batches.clear()
    updated = document("first", "Updated page with different content.")

    stats = run_incremental_sync(
        [updated, updated],
        embedder,
        store,
        min_text_length=20,
        allow_prune=False,
    )

    assert stats == SyncStats(2, 0, 1, 1, 0, 1)
    assert len(embedder.batches) == 1
    assert store.deletions == []
    assert set(store.pages) == {first.url, second.url}
