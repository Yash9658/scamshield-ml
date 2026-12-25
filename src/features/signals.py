"""Original L1 deterministic phishing rules and lexical signal counters."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .url_parser import SHORTENER_DOMAINS, UrlStats, analyze_urls

_URGENCY_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\b(urgent|immediately|act now|right away|final notice|last chance)\b",
        r"\b(account|card|wallet|profile)\s+(suspended|locked|frozen|deactivated|blocked)\b",
        r"\bwithin\s+\d+\s*(hours?|hrs?|minutes?|mins?|days?)\b",
        r"\bexpires?\s+(today|tonight|soon|in\s+\d+)\b",
    )
]

_CREDENTIAL_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\b(verify|confirm|update|reset|unlock|validate)\s+"
        r"(your\s+)?(account|password|identity|kyc|login|billing|details)\b",
        r"\b(click|tap|follow)\s+(here|the\s+link|below|this\s+link)\b",
        r"\b(sign\s*in|log\s*in)\s+(to\s+avoid|to\s+restore|immediately)\b",
        r"\b(enter|share|send)\s+(your\s+)?(pin|cvv|otp|ssn|passcode|password|card\s+number)\b",
    )
]

_BRAND_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\b(paypal|apple\s*id|microsoft|amazon|netflix|dhl|fedex|ups|usps|irs|"
        r"bank\s+of\s+america|chase|wells\s+fargo|hdfc|sbi|icici|paytm|gpay|"
        r"phonepe|binance|coinbase|metamask)\b",
    )
]

_PHONE_OTP_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\b(otp|2fa|verification\s+code|security\s+code|one[- ]time\s+password)\b",
        r"\b(call|text|whatsapp|reply)\s+(now|immediately|stop|\+?\d{7,})\b",
        r"\b(?:free|won|winner|prize|jackpot|claim\s+your|guaranteed\s+return|double\s+your)\b",
    )
]

_CURRENCY_RE = re.compile(r"[$€£₹]|usd|inr|eur|gbp|rs\.?", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_LONG_NUM_RE = re.compile(r"\b\d{3,}\b")


@dataclass(frozen=True)
class SignalReport:
    url_stats: UrlStats
    urgency_hits: int
    credential_hits: int
    brand_impersonation_hits: int
    phone_or_otp_hits: int
    currency_count: int
    hard_block: bool
    hard_block_reasons: list[str]


def normalize_text(text: str) -> str:
    """Normalize whitespace without destroying punctuation cues."""
    return _WHITESPACE_RE.sub(" ", (text or "").strip())


def shannon_entropy(text: str) -> float:
    """Compute character-level Shannon entropy in bits."""
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    total = len(text)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def tokenize_words(text: str) -> list[str]:
    return _WORD_RE.findall(text or "")


def make_template_skeleton(text: str, primary_domain: str = "") -> str:
    """Canonicalize variable tokens so same-domain/near-duplicate spam never leaks."""
    domain = primary_domain.lower().strip()
    if domain and domain not in SHORTENER_DOMAINS:
        return f"dom:{domain}"
    norm = normalize_text(text).lower()
    norm = _EMAIL_RE.sub("<email>", norm)
    norm = re.sub(r"(?:https?://|www\.)\S+", "<url>", norm)
    norm = _LONG_NUM_RE.sub("<num>", norm)
    return f"tpl:{norm[:160]}"


def _count_matches(text: str, patterns: list[re.Pattern[str]]) -> int:
    return sum(1 for pat in patterns if pat.search(text))


def evaluate_signals(text: str) -> SignalReport:
    """Run L1 deterministic phishing checks and collect L2 signal counts."""
    clean = normalize_text(text)
    url_stats = analyze_urls(clean)

    urgency = _count_matches(clean, _URGENCY_PATTERNS)
    credential = _count_matches(clean, _CREDENTIAL_PATTERNS)
    brand = _count_matches(clean, _BRAND_PATTERNS)
    phone_otp = _count_matches(clean, _PHONE_OTP_PATTERNS)
    currency = len(_CURRENCY_RE.findall(clean))

    reasons: list[str] = []
    # High-precision hard-block rules (aim for near-zero false positives!)
    if url_stats.has_ip_url and (credential >= 1 or urgency >= 1):
        reasons.append("ip_literal_url_with_urgent_or_credential_lure")
    if url_stats.has_punycode_url and (brand >= 1 or credential >= 1):
        reasons.append("punycode_homograph_url_with_brand_or_credential_lure")
    if url_stats.has_at_in_url and url_stats.url_count >= 1 and credential >= 1:
        reasons.append("at_symbol_url_obfuscation_with_credential_request")
    if re.search(
        r"\b(share|send|enter|reply\s+with)\s+(your\s+)?(cvv|pin|otp|passcode|password)\b",
        clean,
        re.IGNORECASE,
    ):
        reasons.append("direct_secret_or_otp_harvesting_request")

    return SignalReport(
        url_stats=url_stats,
        urgency_hits=urgency,
        credential_hits=credential,
        brand_impersonation_hits=brand,
        phone_or_otp_hits=phone_otp,
        currency_count=currency,
        hard_block=bool(reasons),
        hard_block_reasons=reasons,
    )
