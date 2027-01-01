from urllib.parse import urlsplit, urlunsplit

from protego import Protego

BLOCKED_EXTENSIONS: frozenset[str] = frozenset({
    ".pdf", ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp",
    ".mp4", ".mp3", ".zip", ".doc", ".docx", ".xls", ".xlsx",
})

BLOCKED_PATH_PREFIXES: tuple[str, ...] = (
    "/wp-admin", "/wp-login", "/wp-content", "/wp-includes",
    "/wp-json", "/feed", "/cart", "/checkout", "/my-account",
    "/login", "/portal",
)


class UrlPolicy:
    def __init__(
        self,
        robots_txt: str,
        user_agent: str,
        allowed_host: str = "canine.org",
    ) -> None:
        self.user_agent = user_agent
        self.allowed_host = allowed_host.lower()
        self._protego = Protego.parse(robots_txt)

    def crawl_delay(self) -> float | None:
        return self._protego.crawl_delay(self.user_agent)

    def normalize_url(self, url: str) -> str:
  
        # 1. Strip whitespace from url
        # 2. Split it with urlsplit(...)
        # 3. Rebuild with urlunsplit((scheme_lower, netloc_lower, path, query, ""))
        #    (Notice the empty string "" at the end drops any #fragment!)

        url = url.strip()
        parts = urlsplit(url)
        scheme_lower = parts.scheme.lower()
        netloc_lower = parts.netloc.lower()
        return urlunsplit((scheme_lower, netloc_lower, parts.path, parts.query, ""))

    def is_allowed(self, url: str) -> bool:

        # 1. Call self.normalize_url(url) and split it with urlsplit(...)
        # 2. Return False if scheme not in ("http", "https")
        # 3. Return False if (parts.hostname or "").lower() != self.allowed_host
        # 4. Return False if parts.query is non-empty
        # 5. Lowercase parts.path and return False if:
        #    - it ends with any extension in BLOCKED_EXTENSIONS
        #    - it starts with any prefix in BLOCKED_PATH_PREFIXES
        # 6. Finally, return self._protego.can_fetch(normalized, self.user_agent)

        normalized = self.normalize_url(url)
        parts = urlsplit(normalized)
        if parts.scheme not in ("http", "https"):
            return False
        if (parts.hostname or "").lower() != self.allowed_host:
            return False
        if parts.query:
            return False
        path_lower = parts.path.lower()
        if any(path_lower.endswith(ext) for ext in BLOCKED_EXTENSIONS):
            return False
        if any(
            path_lower == prefix or path_lower.startswith(f"{prefix}/")
            for prefix in BLOCKED_PATH_PREFIXES
        ):
            return False
        return self._protego.can_fetch(normalized, self.user_agent)