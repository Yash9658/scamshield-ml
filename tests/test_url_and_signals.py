"""Tests for safe URL parsing, L1 hard-block rules, and 22-dim tabular schema."""

from __future__ import annotations

from src.features.extractor import (
    N_TABULAR_FEATURES,
    TABULAR_FEATURE_NAMES,
    build_feature_names,
    combine_features,
    extract_tabular_batch,
    extract_tabular_features,
)
from src.features.signals import evaluate_signals, shannon_entropy
from src.features.url_parser import analyze_urls


def test_url_parser_flags_ip_shortener_punycode_and_risky_tld():
    text = (
        "Check http://198.51.100.12/login and https://bit.ly/3fake "
        "and https://xn--pypal-4ve.xyz/verify?u=1@evil"
    )
    stats = analyze_urls(text)
    assert stats.url_count == 3
    assert stats.has_ip_url is True
    assert stats.has_shortener_url is True
    assert stats.has_risky_tld is True
    assert stats.has_punycode_url is True
    assert stats.has_at_in_url is True


def test_l1_hard_blocks_obvious_credential_and_otp_phishing():
    msg = "URGENT: Your PayPal account is suspended. Share your OTP at http://198.51.100.5/reset"
    report = evaluate_signals(msg)
    assert report.hard_block is True
    assert "ip_literal_url_with_urgent_or_credential_lure" in report.hard_block_reasons
    assert "direct_secret_or_otp_harvesting_request" in report.hard_block_reasons


def test_l1_does_not_block_normal_everyday_message():
    msg = "Hey, can you send the DBMS notes before our 5 PM study session tomorrow?"
    report = evaluate_signals(msg)
    assert report.hard_block is False
    assert report.urgency_hits == 0
    assert report.credential_hits == 0


def test_tabular_feature_schema_and_entropy():
    vec, _ = extract_tabular_features("Claim your free prize now at https://bit.ly/win!")
    assert vec.shape == (N_TABULAR_FEATURES,)
    assert len(TABULAR_FEATURE_NAMES) == 22
    assert len(build_feature_names(include_embeddings=True, emb_dim=384)) == 406
    assert len(build_feature_names(include_embeddings=False)) == 22
    assert shannon_entropy("") == 0.0
    assert shannon_entropy("aaaa") == 0.0
    assert shannon_entropy("ab") == 1.0

    batch = extract_tabular_batch(["hello", "world"])
    assert batch.shape == (2, 22)
    combined = combine_features(batch, None)
    assert combined.shape == (2, 22)


def test_url_parser_handles_malformed_ipv6_bracket_url():
    stats = analyze_urls("Broken email link http://[invalid-ipv6 and http://ok.xyz/path")
    assert stats.url_count == 2
    assert stats.primary_domain == "ok.xyz"
    assert stats.has_risky_tld is True
