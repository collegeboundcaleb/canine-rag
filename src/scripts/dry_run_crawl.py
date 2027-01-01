from canine_rag.config import get_settings
from canine_rag.crawler.fetcher import PoliteFetcher
from canine_rag.crawler.robots import UrlPolicy
from canine_rag.crawler.sitemap import discover_urls


def main() -> None:
    settings = get_settings()

    with PoliteFetcher(
        user_agent=settings.crawler_user_agent,
        rate_limit_rps=settings.crawler_rate_limit_rps,
        timeout_seconds=settings.request_timeout_seconds,
        max_retries=settings.max_retries,
    ) as fetcher:
        # 1. Download live robots.txt and pass the string into UrlPolicy
        robots_txt = fetcher.fetch_text(settings.robots_url)
        policy = UrlPolicy(
            robots_txt=robots_txt,
            user_agent=settings.crawler_user_agent,
        )

        # 2. Walk sitemap_index.xml -> sub-sitemaps -> filtered page URLs
        urls = discover_urls(
            sitemap_url=settings.sitemap_url,
            fetch_text=fetcher.fetch_text,
            policy=policy,
            excluded_sitemaps=settings.excluded_sitemaps,
        )

        print(f"Discovered {len(urls)} allowed HTML URLs.")
        print("\nFirst 10 URLs:")
        for url in urls[:10]:
            print(f"  - {url}")

        # 3. Fetch one real page to verify HTML retrieval works end-to-end
        if urls:
            result = fetcher.fetch_html(urls[0])
            if result is None:
                print(f"\nSkipped non-HTML response for {urls[0]}")
            else:
                final_url, html = result
                print(f"\nSample fetch OK: {final_url} ({len(html):,} chars)")


if __name__ == "__main__":
    main()