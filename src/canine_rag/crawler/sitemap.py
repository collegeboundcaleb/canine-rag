from collections.abc import Callable
from xml.etree import ElementTree as ET

from canine_rag.crawler.robots import UrlPolicy


def _local_tag(tag: str) -> str:
    """Strip XML namespace: '{http://...}loc' -> 'loc'."""
    return tag.rsplit("}", 1)[-1]


def parse_sitemap_xml(xml_text: str) -> tuple[list[str], list[str]]:
    """Parse a sitemap or sitemapindex XML string.

    Returns:
        (child_sitemaps, page_urls)
    """
    root = ET.fromstring(xml_text)
    root_name = _local_tag(root.tag)
    
    # - If root_name == "sitemapindex":
    #     collect stripped text of every <loc> inside each <sitemap> child into child_sitemaps
    # - If root_name == "urlset":
    #     collect stripped text of every <loc> inside each <url> child into page_urls
    # - Return (child_sitemaps, page_urls)

    child_sitemaps: list[str] = []
    page_urls: list[str] = []

    if root_name == "sitemapindex":
        for child in root:
            if _local_tag(child.tag) == "sitemap":
                for sub in child:
                    if _local_tag(sub.tag) == "loc" and sub.text:
                        child_sitemaps.append(sub.text.strip())
    elif root_name == "urlset":
        for child in root:
            if _local_tag(child.tag) == "url":
                for sub in child:
                    if _local_tag(sub.tag) == "loc" and sub.text:
                        page_urls.append(sub.text.strip())

    return child_sitemaps, page_urls


def discover_urls(
    sitemap_url: str,
    fetch_text: Callable[[str], str],
    policy: UrlPolicy,
    excluded_sitemaps: list[str] | None = None,
) -> list[str]:
    """Recursively discover, filter, and deduplicate allowed URLs from a sitemap."""
    excluded = tuple(excluded_sitemaps or [])
    visited_sitemaps: set[str] = set()
    seen_urls: set[str] = set()
    discovered: list[str] = []

    def _crawl(current_sitemap_url: str) -> None:
        # 1. Return early if current_sitemap_url is already in visited_sitemaps
        #    or ends with any filename in excluded
        # 2. Add current_sitemap_url to visited_sitemaps
        # 3. Call fetch_text(current_sitemap_url) and pass the result to parse_sitemap_xml(...)
        # 4. For each child_sitemap: recursively call _crawl(child_sitemap)
        # 5. For each page_url:
        #    - normalize it via policy.normalize_url(page_url)
        #    - if normalized not in seen_urls and policy.is_allowed(normalized):
        #        add to seen_urls and append to discovered
        if current_sitemap_url in visited_sitemaps or current_sitemap_url.endswith(excluded):
            return
        visited_sitemaps.add(current_sitemap_url)
        xml_text = fetch_text(current_sitemap_url)
        child_sitemaps, page_urls = parse_sitemap_xml(xml_text)
        for child_sitemap in child_sitemaps:
            _crawl(child_sitemap)
        for page_url in page_urls:
            normalized = policy.normalize_url(page_url)
            if normalized not in seen_urls and policy.is_allowed(normalized):
                seen_urls.add(normalized)
                discovered.append(normalized)

    _crawl(sitemap_url)
    return discovered