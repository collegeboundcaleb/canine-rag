from canine_rag.config import get_settings
from canine_rag.crawler.fetcher import PoliteFetcher
from canine_rag.crawler.robots import UrlPolicy
from canine_rag.crawler.wp_api import fetch_wp_documents


def main() -> None:
    settings = get_settings()

    with PoliteFetcher(
        user_agent=settings.crawler_user_agent,
        rate_limit_rps=settings.crawler_rate_limit_rps,
        timeout_seconds=settings.request_timeout_seconds,
        max_retries=settings.max_retries,
    ) as fetcher:
        robots_txt = fetcher.fetch_text(settings.robots_url)
        policy = UrlPolicy(
            robots_txt=robots_txt,
            user_agent=settings.crawler_user_agent,
        )

        pages = fetch_wp_documents(
            settings.base_url, "pages", fetcher.fetch_json, policy
        )
        posts = fetch_wp_documents(
            settings.base_url, "posts", fetcher.fetch_json, policy
        )

        print(f"Pages: {len(pages)}")
        print(f"Posts: {len(posts)}")
        print("\nFirst 10 pages:")
        for page in pages[:10]:
            print(f"  - {page.url}: {page.title}")

        if pages:
            print(f"\nFirst page HTML length: {len(pages[0].html)} characters")
        else:
            print("\nNo pages available to report HTML length.")


if __name__ == "__main__":
    main()