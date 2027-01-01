import pytest

from canine_rag.crawler.robots import UrlPolicy


@pytest.fixture
def policy() -> UrlPolicy:
    return UrlPolicy(
        robots_txt="User-agent: *\nDisallow: /private/\n",
        user_agent="CanineRAGTestBot",
    )


@pytest.mark.parametrize(
    ("url", "allowed"),
    [
        ("https://canine.org/about/", True),
        ("https://canine.org/feedback", True),
        ("https://canine.org/feedback/stories", True),
        ("https://other.example/about/", False),
        ("https://canine.org.evil.example/about/", False),
        ("https://canine.org/?s=puppy", False),
        ("https://canine.org/files/guide.pdf", False),
        ("https://canine.org/images/dog.JPG", False),
        ("https://canine.org/wp-admin", False),
        ("https://canine.org/wp-admin/options", False),
        ("https://canine.org/feed", False),
        ("https://canine.org/feed/posts", False),
        ("https://canine.org/private/page", False),
    ],
)
def test_url_policy(policy: UrlPolicy, url: str, allowed: bool) -> None:
    assert policy.is_allowed(url) is allowed


def test_normalize_url_strips_fragment_and_lowercases_scheme_and_host(
    policy: UrlPolicy,
) -> None:
    url = "  HTTPS://CANINE.ORG/About/Story#section  "

    assert policy.normalize_url(url) == "https://canine.org/About/Story"
    assert policy.is_allowed(url)
