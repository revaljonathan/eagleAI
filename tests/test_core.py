import math

import numpy as np
import pandas as pd
import pytest

from src.core import (
    URL_NUM_COLS,
    build_features,
    choose_risk_thresholds,
    extract_url_features,
    get_risk_tier,
    normalize_url,
    registered_domain,
    strip_scheme,
    wilson_interval,
)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("  https://example.com  ", "https://example.com"),
        ("'https://example.com'", "https://example.com"),
        (None, ""),
        (float("nan"), ""),
        (123, "123"),
    ],
)
def test_normalize_url(raw, expected):
    assert normalize_url(raw) == expected


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://example.com/", "example.com"),
        ("HTTP://example.com", "example.com"),
        ("example.com/login", "example.com/login"),
        ("https://example.com/a/", "example.com/a/"),
    ],
)
def test_strip_scheme(url, expected):
    assert strip_scheme(url) == expected


@pytest.mark.parametrize(
    "host, expected",
    [
        ("mail.google.com", "google.com"),
        ("google.com", "google.com"),
        ("www.ui.ac.id", "ui.ac.id"),
        ("shop.tokopedia.co.id", "tokopedia.co.id"),
        ("news.bbc.co.uk", "bbc.co.uk"),
        ("192.168.1.1", "192.168.1.1"),
        ("localhost", "localhost"),
        ("", ""),
    ],
)
def test_registered_domain(host, expected):
    assert registered_domain(host) == expected


def test_features_ignore_the_scheme():
    """http://, https:// and no scheme must give identical model features (anti HTTPS spoofing)."""
    variants = ["http://example.com/login?id=1", "https://example.com/login?id=1", "example.com/login?id=1"]
    feats = [extract_url_features(u) for u in variants]
    for col in URL_NUM_COLS + ["url_no_scheme", "Domain", "RootDomain", "TLD"]:
        assert feats[0][col] == feats[1][col] == feats[2][col], col


def test_feature_values_for_a_phishing_like_url():
    f = extract_url_features("http://secure-paypal.login.tk/signin.php?user=1&token=%41")
    assert f["Domain"] == "secure-paypal.login.tk"
    assert f["TLD"] == "tk"
    assert f["NoOfSubDomain"] == 1
    assert f["NoOfQMarkInURL"] == 1
    assert f["NoOfAmpersandInURL"] == 1
    assert f["NoOfEqualsInURL"] == 2
    assert f["NoOfObfuscatedChar"] == 1
    assert f["HasObfuscation"] == 1
    assert f["has_url_path"] == 1


def test_userinfo_trick_uses_the_real_host():
    f = extract_url_features("https://google.com@evil.tk/x")
    assert f["Domain"] == "evil.tk"


def test_ip_host_is_flagged():
    f = extract_url_features("http://192.168.1.1:8080/admin")
    assert f["IsDomainIP"] == 1
    assert f["TLD"] == ""
    assert f["Domain"] == "192.168.1.1"


def test_empty_url_has_no_domain():
    f = extract_url_features("")
    assert f["Domain"] == ""
    assert f["URLLength"] == 0
    assert f["CharContinuationRate"] == 0.0


def test_build_features_keeps_index_and_adds_columns():
    df = pd.DataFrame({"URL": ["a.com", "b.org/x"]}, index=[10, 20])
    out = build_features(df)
    assert list(out.index) == [10, 20]
    assert set(URL_NUM_COLS).issubset(out.columns)


@pytest.mark.parametrize(
    "score, tier",
    [(0.0, "Low Risk"), (0.199, "Low Risk"), (0.2, "Caution"), (0.699, "Caution"), (0.7, "High Risk"), (1.0, "High Risk")],
)
def test_get_risk_tier_boundaries(score, tier):
    assert get_risk_tier(score, {"caution": 0.2, "high": 0.7}) == tier


def test_choose_risk_thresholds_orders_caution_below_high():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    prob = np.clip(y * 0.6 + rng.normal(0.2, 0.2, 500), 0, 1)
    t = choose_risk_thresholds(y, prob, caution_recall=0.95)
    assert 0 <= t["caution"] <= t["high"] <= 1
    caught = np.mean(prob[y == 1] >= t["caution"])
    assert caught >= 0.95 - 1e-9


def test_wilson_interval():
    assert wilson_interval(0, 0) == (0.0, 0.0)
    lo, hi = wilson_interval(5, 100)
    assert lo < 0.05 < hi
    assert 0.0 <= lo and hi <= 1.0
    lo0, _ = wilson_interval(0, 50)
    assert math.isclose(lo0, 0.0, abs_tol=1e-12)
