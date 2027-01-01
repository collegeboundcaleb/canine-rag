import argparse
import time

from canine_rag.config import get_settings
from canine_rag.crawler.fetcher import PoliteFetcher
from canine_rag.crawler.robots import UrlPolicy
from canine_rag.crawler.wp_api import fetch_wp_documents
from canine_rag.indexing.embedder import GeminiEmbedder
from canine_rag.indexing.pipeline import run_incremental_sync
from canine_rag.indexing.store import SupabaseVectorStore


def _positive_int(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("limit must be a positive integer") from exc
    if result <= 0:
        raise argparse.ArgumentTypeError("limit must be a positive integer")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Incremental canine.org RAG sync")
    parser.add_argument(
        "--limit",
        type=_positive_int,
        default=None,
        help="Cap crawled documents for smoke testing (disables pruning).",
    )
    args = parser.parse_args()

    settings = get_settings()
    if not (settings.supabase_url and settings.supabase_service_key and settings.gemini_api_key):
        raise SystemExit("Missing SUPABASE_URL, SUPABASE_SERVICE_KEY, or GEMINI_API_KEY")

    started = time.monotonic()
    with PoliteFetcher(
        user_agent=settings.crawler_user_agent,
        rate_limit_rps=settings.crawler_rate_limit_rps,
        timeout_seconds=settings.request_timeout_seconds,
        max_retries=settings.max_retries,
    ) as fetcher:
        robots_txt = fetcher.fetch_text(settings.robots_url)
        policy = UrlPolicy(robots_txt=robots_txt, user_agent=settings.crawler_user_agent)
        pages = fetch_wp_documents(
            settings.base_url,
            "pages",
            fetcher.fetch_json,
            policy,
            per_page=min(50, args.limit) if args.limit is not None else 50,
            limit=args.limit,
        )
        remaining = args.limit - len(pages) if args.limit is not None else None
        posts = (
            fetch_wp_documents(
                settings.base_url,
                "posts",
                fetcher.fetch_json,
                policy,
                per_page=min(50, remaining) if remaining is not None else 50,
                limit=remaining,
            )
            if remaining is None or remaining > 0
            else []
        )

    embedder = GeminiEmbedder(
        api_key=settings.gemini_api_key,
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
    )
    store = SupabaseVectorStore(
        supabase_url=settings.supabase_url,
        supabase_key=settings.supabase_service_key,
    )
    stats = run_incremental_sync(
        documents=pages + posts,
        embedder=embedder,
        store=store,
        allow_prune=args.limit is None,
    )
    elapsed = time.monotonic() - started
    print(f"Sync complete in {elapsed:.1f}s: {stats}")


if __name__ == "__main__":
    main()
