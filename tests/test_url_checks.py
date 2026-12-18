import pytest

from src.url_checks import url_warnings


def _has(warnings, text):
    return any(text in w for w in warnings)


@pytest.mark.parametrize("url", ["https://gnu.org", "example.com/login?id=1", "https://www.ui.ac.id:443/akademik"])
def test_normal_urls_have_no_warnings(url):
    assert url_warnings(url) == []


@pytest.mark.parametrize("url", ["bit.ly/3abc", "https://s.id/promo", "http://tinyurl.com/x"])
def test_shorteners_are_flagged(url):
    assert _has(url_warnings(url), "link shortener")


def test_userinfo_trick_names_the_real_host():
    warnings = url_warnings("https://google.com@evil.tk/login")
    assert _has(warnings, "'@'")
    assert _has(warnings, "evil.tk")


def test_punycode_host_is_flagged():
    assert _has(url_warnings("https://xn--pypal-4ve.com/login"), "punycode")


def test_unicode_host_is_flagged():
    assert _has(url_warnings("https://pаypal.com"), "non-ASCII")  # Cyrillic "а"


def test_non_standard_port_is_flagged():
    assert _has(url_warnings("http://203.0.113.5:8080/admin"), "8080")


@pytest.mark.parametrize("url", ["", "   ", "https://"])
def test_empty_input_reports_missing_host(url):
    warnings = url_warnings(url)
    assert len(warnings) == 1


def test_invalid_port_does_not_crash():
    assert _has(url_warnings("http://example.com:99999/"), "invalid")
