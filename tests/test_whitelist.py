from src.whitelist import (
    WHITELISTED_SCORE_CAP,
    apply_whitelist_guard,
    host_from_url,
    is_whitelisted_host,
    is_whitelisted_url,
    load_whitelist,
)

DOMAINS = frozenset({"google.com", "gnu.org"})


def test_host_from_url():
    assert host_from_url("https://Mail.Google.com./inbox") == "mail.google.com"
    assert host_from_url("google.com@evil.tk/login") == "evil.tk"
    assert host_from_url("") == ""


def test_exact_host_and_www_are_trusted():
    assert is_whitelisted_host("google.com", DOMAINS)
    assert is_whitelisted_host("www.google.com", DOMAINS)
    assert is_whitelisted_host("GOOGLE.COM.", DOMAINS)


def test_subdomains_and_lookalikes_are_not_trusted():
    assert not is_whitelisted_host("login.google.com", DOMAINS)
    assert not is_whitelisted_host("google.com.evil.tk", DOMAINS)
    assert not is_whitelisted_host("g00gle.com", DOMAINS)
    assert not is_whitelisted_host("", DOMAINS)


def test_link_shorteners_are_never_trusted():
    domains = frozenset({"bit.ly", "t.co", "google.com"})
    assert not is_whitelisted_host("bit.ly", domains)
    assert not is_whitelisted_host("www.bit.ly", domains)
    assert apply_whitelist_guard(0.97, "https://bit.ly/3abc", domains) == (0.97, False)


def test_userinfo_trick_is_not_trusted():
    assert not is_whitelisted_url("https://google.com@evil.tk/login", DOMAINS)


def test_guard_caps_only_allowlisted_scores():
    assert apply_whitelist_guard(0.9, "https://www.gnu.org", DOMAINS) == (WHITELISTED_SCORE_CAP, True)
    assert apply_whitelist_guard(0.01, "https://gnu.org", DOMAINS) == (0.01, True)
    assert apply_whitelist_guard(0.9, "https://gnu.org.evil.tk", DOMAINS) == (0.9, False)


def test_load_whitelist_with_header(tmp_path):
    path = tmp_path / "sites.csv"
    path.write_text("rank,domain\n1,Example.com\n2,test.org.\n", encoding="utf-8")
    assert load_whitelist.__wrapped__(path) == frozenset({"example.com", "test.org"})


def test_load_whitelist_without_header(tmp_path):
    path = tmp_path / "sites.csv"
    path.write_text("1,example.com\n2,test.org\nbroken-row\n", encoding="utf-8")
    assert load_whitelist.__wrapped__(path) == frozenset({"example.com", "test.org"})


def test_missing_whitelist_disables_guard(tmp_path):
    assert load_whitelist.__wrapped__(tmp_path / "missing.csv") == frozenset()


def test_bundled_top_sites_list_loads():
    domains = load_whitelist.__wrapped__(None)
    assert "google.com" in domains
    assert len(domains) > 1000
