from datetime import UTC, datetime

from supabase.httpx import create_client

from canine_rag.processing.chunker import TextChunk
from canine_rag.processing.extractor import ExtractedPage


class SupabaseVectorStore:
    """Store page metadata and associated embedding vectors in Supabase."""

    def __init__(self, supabase_url: str, supabase_key: str) -> None:
        self._client = create_client(supabase_url, supabase_key)

    def get_page_hashes(self) -> dict[str, str]:
        """Read page hashes in URL order using inclusive 1,000-row ranges."""
        hashes: dict[str, str] = {}
        start = 0
        while True:
            response = (
                self._client.table("pages")
                .select("url, content_hash")
                .order("url")
                .range(start, start + 999)
                .execute()
            )
            for row in response.data:
                hashes[row["url"]] = row["content_hash"]
            # A full page may have a successor, even when it is the final page.
            if len(response.data) < 1000:
                return hashes
            start += 1000

    def upsert_page(
        self,
        page: ExtractedPage,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Replace one page and its chunks; the separate requests are not atomic."""
        # Validate before making changes so mismatched data cannot delete old chunks.
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if any(chunk.page_url != page.url for chunk in chunks):
            raise ValueError("all chunks must belong to the page")

        page_row = {
            "url": page.url,
            "title": page.title,
            "content_type": page.content_type,
            "modified_gmt": page.modified_gmt,
            "content_hash": page.content_hash,
            "last_crawled_at": datetime.now(UTC).isoformat(),
        }
        chunk_rows = [
            {
                "page_url": chunk.page_url,
                "chunk_index": chunk.chunk_index,
                "page_title": chunk.page_title,
                "section_heading": chunk.section_heading,
                "content": chunk.content,
                "embedding": embedding,
            }
            for chunk, embedding in zip(chunks, embeddings, strict=True)
        ]

        # Create the parent first, then replace its existing child rows.
        self._client.table("pages").upsert(page_row, on_conflict="url").execute()
        self._client.table("chunks").delete().eq("page_url", page.url).execute()
        if chunk_rows:
            self._client.table("chunks").insert(chunk_rows).execute()

    def delete_pages(self, urls: list[str]) -> int:
        """Delete URLs in batches and return the number requested, not rows deleted."""
        for start in range(0, len(urls), 100):
            batch = urls[start : start + 100]
            self._client.table("pages").delete().in_("url", batch).execute()
        return len(urls)
