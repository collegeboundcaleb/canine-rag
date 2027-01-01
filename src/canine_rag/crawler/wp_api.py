from collections.abc import Callable, Mapping
from dataclasses import dataclass
from html import unescape

from canine_rag.crawler.robots import UrlPolicy


@dataclass(frozen=True)
class CrawledDocument:
    url: str
    title: str
    html: str
    modified_gmt: str
    content_type: str


def _string_field(item: Mapping[str, object], field: str) -> str:
    value = item.get(field)
    if not isinstance(value, str):
        raise TypeError(f"WordPress field {field!r} must be a string")
    return value


def _rendered_field(item: Mapping[str, object], field: str) -> str:
    value = item.get(field)
    if not isinstance(value, Mapping):
        raise TypeError(f"WordPress field {field!r} must be an object")
    return _string_field(value, "rendered")


def fetch_wp_documents(
    base_url: str,
    resource: str,
    fetch_json: Callable[[str], tuple[object, Mapping[str, str]]],
    policy: UrlPolicy,
    per_page: int = 50,
    limit: int | None = None,
) -> list[CrawledDocument]:
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    documents: list[CrawledDocument] = []
    seen_urls: set[str] = set()
    page = 1

    while True:
        url = (
            f"{base_url.rstrip('/')}/wp-json/wp/v2/{resource}"
            f"?per_page={per_page}&page={page}"
            "&_fields=link,title,content,modified_gmt,status"
        )
        payload, headers = fetch_json(url)
        total_pages_header = next(
            (value for key, value in headers.items() if key.lower() == "x-wp-totalpages"),
            None,
        )
        if total_pages_header is None:
            raise ValueError("WordPress response is missing X-WP-TotalPages")
        total_pages = int(total_pages_header)
        if total_pages < 0:
            raise ValueError("X-WP-TotalPages must be non-negative")
        if not isinstance(payload, list):
            raise TypeError("WordPress response must be a list")

        for item in payload:
            if not isinstance(item, Mapping):
                raise TypeError("WordPress response items must be objects")
            if item.get("status") != "publish":
                continue
            normalized_url = policy.normalize_url(_string_field(item, "link"))
            if normalized_url in seen_urls or not policy.is_allowed(normalized_url):
                continue
            documents.append(
                CrawledDocument(
                    url=normalized_url,
                    title=unescape(_rendered_field(item, "title")),
                    html=_rendered_field(item, "content"),
                    modified_gmt=_string_field(item, "modified_gmt"),
                    content_type=resource,
                )
            )
            seen_urls.add(normalized_url)
            if limit is not None and len(documents) >= limit:
                return documents

        if page >= total_pages:
            return documents
        page += 1
