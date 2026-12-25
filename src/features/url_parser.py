"""Safe stdlib URL extraction and lexical risk heuristics for phishing triage."""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from urllib.parse import urlparse

_URL_RE = re.compile(
    r"(?:https?://|www\.)[^\s<>\"')\]}]+|"
    r"\b(?:[a-z0-9-]+\.)+(?:com|net|org|info|biz|co|io|xyz|top|tk|ml|ga|cf|gq|"
    r"click|link|zip|mov|ru|cn|support|online|site|shop|live|vip|icu|buzz|app|"
    r"me|in)\b(?:/[^\s<>\"')\]}]*)?",
    re.IGNORECASE,
)

SHORTENER_DOMAINS = frozenset(
    {
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "goo.gl",
        "ow.ly",
        "is.gd",
        "buff.ly",
        "rebrand.ly",
        "cutt.ly",
        "rb.gy",
        "tiny.cc",
        "shorturl.at",
        "lnkd.in",
    }
)

RISKY_TLDS = frozenset(
    {
        "xyz",
        "top",
        "tk",
        "ml",
        "ga",
        "cf",
        "gq",
        "click",
        "link",
        "zip",
        "mov",
        "icu",
        "buzz",
        "live",
        "shop",
        "site",
        "online",
        "support",
        "vip",
        "ru",
        "cn",
    }
)


@dataclass(frozen=True)
class UrlStats:
    urls: list[str]
    primary_domain: str
    url_count: int
    has_ip_url: bool
    has_shortener_url: bool
    has_risky_tld: bool
    has_punycode_url: bool
    has_at_in_url: bool
    max_url_len: int
    max_subdomain_depth: int


def _normalize_url(raw: str) -> str:
    cleaned = raw.rstrip(".,;:!?'\"")
    if cleaned.lower().startswith("www."):
        return f"http://{cleaned}"
    if not cleaned.lower().startswith(("http://", "https://")):
        return f"http://{cleaned}"
    return cleaned


def _is_ip_host(host: str) -> bool:
    stripped = host.strip("[]")
    try:
        ipaddress.ip_address(stripped)
        return True
    except ValueError:
        return False


def extract_urls(text: str) -> list[str]:
    """Extract candidate URLs from arbitrary SMS/email text without network calls."""
    if not text:
        return []
    return [match.group(0).rstrip(".,;:!?'\"") for match in _URL_RE.finditer(text)]


def analyze_urls(text: str) -> UrlStats:
    """Compute lexical URL risk features safely using stdlib urllib only."""
    urls = extract_urls(text)
    if not urls:
        return UrlStats(
            urls=[],
            primary_domain="",
            url_count=0,
            has_ip_url=False,
            has_shortener_url=False,
            has_risky_tld=False,
            has_punycode_url=False,
            has_at_in_url=False,
            max_url_len=0,
            max_subdomain_depth=0,
        )

    has_ip = False
    has_shortener = False
    has_risky_tld = False
    has_punycode = False
    has_at = False
    max_len = 0
    max_depth = 0
    primary_domain = ""

    for raw in urls:
        max_len = max(max_len, len(raw))
        if "@" in raw:
            has_at = True

        try:
            parsed = urlparse(_normalize_url(raw))
            host = (parsed.hostname or "").lower().rstrip(".")
        except ValueError:
            continue
        if not host:
            continue

        if not primary_domain:
            primary_domain = host

        if _is_ip_host(host):
            has_ip = True
        if host.startswith("xn--") or ".xn--" in host:
            has_punycode = True
        if host in SHORTENER_DOMAINS:
            has_shortener = True

        labels = [lbl for lbl in host.split(".") if lbl]
        if len(labels) >= 2:
            tld = labels[-1]
            if tld in RISKY_TLDS:
                has_risky_tld = True
            depth = max(0, len(labels) - 2)
            max_depth = max(max_depth, depth)

    return UrlStats(
        urls=urls,
        primary_domain=primary_domain,
        url_count=len(urls),
        has_ip_url=has_ip,
        has_shortener_url=has_shortener,
        has_risky_tld=has_risky_tld,
        has_punycode_url=has_punycode,
        has_at_in_url=has_at,
        max_url_len=max_len,
        max_subdomain_depth=max_depth,
    )
