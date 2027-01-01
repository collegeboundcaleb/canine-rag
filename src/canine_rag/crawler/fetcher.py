import math
import time
from types import TracebackType
from typing import Self

import httpx
from tenacity import (
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)


class RetryableHttpError(httpx.HTTPStatusError):
    """An HTTP response that may succeed on a later attempt."""


class PoliteFetcher:
    def __init__(
        self,
        user_agent: str,
        rate_limit_rps: float = 1.5,
        timeout_seconds: float = 15.0,
        max_retries: int = 3,
        crawl_delay: float | None = None,
    ) -> None:
        if not math.isfinite(rate_limit_rps) or rate_limit_rps <= 0:
            raise ValueError("rate_limit_rps must be finite and greater than zero")
        if crawl_delay is not None and (not math.isfinite(crawl_delay) or crawl_delay < 0):
            raise ValueError("crawl_delay must be finite and non-negative")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")

        self._interval = max(1.0 / rate_limit_rps, crawl_delay or 0.0)
        self._last_request_at: float | None = None
        self._client = httpx.Client(
            headers={"User-Agent": user_agent},
            timeout=timeout_seconds,
        )
        self._retrying = Retrying(
            retry=retry_if_exception_type(
                (httpx.TimeoutException, httpx.NetworkError, RetryableHttpError)
            ),
            stop=stop_after_attempt(max_retries + 1),
            wait=wait_exponential_jitter(),
            reraise=True,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._client.close()

    def _send(self, request: httpx.Request) -> httpx.Response:
        for attempt in self._retrying:
            with attempt:
                if self._last_request_at is not None:
                    remaining = self._interval - (
                        time.monotonic() - self._last_request_at
                    )
                    if remaining > 0:
                        time.sleep(remaining)
                self._last_request_at = time.monotonic()
                response = self._client.send(request, follow_redirects=False)
                if response.status_code == 429 or response.status_code >= 500:
                    raise RetryableHttpError(
                        f"Retryable HTTP status {response.status_code} for {request.url}",
                        request=request,
                        response=response,
                    )
                if response.is_error:
                    response.raise_for_status()
                return response
        raise RuntimeError("Request retry loop ended without a response")

    def _fetch(self, url: str) -> httpx.Response:
        request = self._client.build_request("GET", url)
        redirects = 0
        while True:
            response = self._send(request)
            next_request = response.next_request
            if next_request is None:
                response.raise_for_status()
                return response
            response.close()
            if redirects >= self._client.max_redirects:
                raise httpx.TooManyRedirects(
                    "Exceeded maximum allowed redirects", request=request
                )
            redirects += 1
            request = next_request

    def fetch_text(self, url: str) -> str:
        return self._fetch(url).text

    def fetch_html(self, url: str) -> tuple[str, str] | None:
        response = self._fetch(url)
        if "text/html" not in response.headers.get("content-type", "").lower():
            return None
        return str(response.url), response.text

    def fetch_json(self, url: str) -> tuple[object, httpx.Headers]:
        response = self._fetch(url)
        return response.json(), response.headers
