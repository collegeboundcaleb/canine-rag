from canine_rag.crawler.robots import UrlPolicy
from canine_rag.crawler.sitemap import discover_urls, parse_sitemap_xml


def test_parse_namespaced_sitemap_index() -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
        <sitemap>
            <loc> https://canine.org/page-sitemap.xml </loc>
            <lastmod>2026-01-01T00:00:00+00:00</lastmod>
        </sitemap>
        <sitemap><loc>https://canine.org/post-sitemap.xml</loc></sitemap>
    </sitemapindex>
    """

    assert parse_sitemap_xml(xml) == (
        [
            "https://canine.org/page-sitemap.xml",
            "https://canine.org/post-sitemap.xml",
        ],
        [],
    )


def test_parse_namespaced_urlset() -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
        <url>
            <loc> https://canine.org/about/ </loc>
            <lastmod>2026-01-01T00:00:00+00:00</lastmod>
        </url>
        <url><loc>https://canine.org/puppies/</loc></url>
    </urlset>
    """

    assert parse_sitemap_xml(xml) == (
        [],
        ["https://canine.org/about/", "https://canine.org/puppies/"],
    )


def test_discover_urls_recurses_filters_and_deduplicates() -> None:
    root = "https://canine.org/sitemap_index.xml"
    pages = "https://canine.org/page-sitemap.xml"
    nested = "https://canine.org/nested-sitemap.xml"
    posts = "https://canine.org/post-sitemap.xml"
    excluded = "https://canine.org/cc-event-sitemap.xml"
    documents = {
        root: f"""<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
            <sitemap><loc>{pages}</loc></sitemap>
            <sitemap><loc>{nested}</loc></sitemap>
            <sitemap><loc>{excluded}</loc></sitemap>
        </sitemapindex>""",
        nested: f"""<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
            <sitemap><loc>{root}</loc></sitemap>
            <sitemap><loc>{posts}</loc></sitemap>
        </sitemapindex>""",
        pages: """<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
            <url><loc>HTTPS://CANINE.ORG/about/#intro</loc></url>
            <url><loc>https://canine.org/puppies/</loc></url>
            <url><loc>https://other.example/page</loc></url>
            <url><loc>https://canine.org/?s=puppy</loc></url>
            <url><loc>https://canine.org/guide.pdf</loc></url>
            <url><loc>https://canine.org/feed</loc></url>
            <url><loc>https://canine.org/private/page</loc></url>
        </urlset>""",
        posts: """<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
            <url><loc>https://canine.org/about/#details</loc></url>
            <url><loc>https://canine.org/puppies/</loc></url>
            <url><loc>https://canine.org/feedback</loc></url>
        </urlset>""",
    }
    fetched: list[str] = []

    def fetch_text(url: str) -> str:
        fetched.append(url)
        return documents[url]

    policy = UrlPolicy(
        robots_txt="User-agent: *\nDisallow: /private/\n",
        user_agent="CanineRAGTestBot",
    )

    assert discover_urls(root, fetch_text, policy, [excluded.rsplit("/", 1)[-1]]) == [
        "https://canine.org/about/",
        "https://canine.org/puppies/",
        "https://canine.org/feedback",
    ]
    assert fetched == [root, pages, nested, posts]
