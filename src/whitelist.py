import csv
import os
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from src.core import normalize_url, strip_scheme
from src.url_checks import URL_SHORTENERS

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_WHITELIST_PATH = BASE_DIR / "data" / "top_sites.csv"
WHITELIST_ENV_VAR = "WHITELIST_PATH"
WHITELISTED_SCORE_CAP = 0.05


def host_from_url(url: str) -> str:
    """Return the lower-case hostname from a URL, or an empty string if unparseable."""
    no_scheme = strip_scheme(normalize_url(url))
    if not no_scheme:
        return ""
    try:
        host = urlsplit(f"http://{no_scheme}").hostname or ""
    except ValueError:
        return ""
    return host.lower().rstrip(".")


def is_whitelisted_host(host: str, domains: frozenset[str] | set[str]) -> bool:
    """True when the host is exactly listed or is the www. variant of a listed domain.

    Link shorteners are never trusted, even though popular ones appear in top-site
    lists: anyone can point bit.ly/... at a phishing page.
    """
    host = host.lower().rstrip(".")
    if not host:
        return False
    bare = host[4:] if host.startswith("www.") else host
    if bare in URL_SHORTENERS:
        return False
    return host in domains or bare in domains


@lru_cache(maxsize=1)
def load_whitelist(path: str | Path | None = None) -> frozenset[str]:
    """Load a rank,domain CSV. A missing or empty file disables the guard."""
    if path is None:
        path = os.environ.get(WHITELIST_ENV_VAR) or DEFAULT_WHITELIST_PATH
    csv_path = Path(path)
    if not csv_path.exists():
        return frozenset()

    domains: set[str] = set()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        first_line = f.readline()
        f.seek(0)
        first_token = first_line.lstrip("\ufeff").split(",", 1)[0].strip().lower()
        if first_token == "rank":
            reader = csv.DictReader(f)
            for row in reader:
                domain = (row.get("domain") or "").strip()
                if domain:
                    domains.add(domain.lower().rstrip("."))
        else:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 2:
                    domain = row[1].strip()
                    if domain:
                        domains.add(domain.lower().rstrip("."))
    return frozenset(domains)


def is_whitelisted_url(url: str, domains: frozenset[str] | set[str] | None = None) -> bool:
    if domains is None:
        domains = load_whitelist()
    return is_whitelisted_host(host_from_url(url), domains)


def apply_whitelist_guard(
    raw_score: float,
    url: str,
    domains: frozenset[str] | set[str] | None = None,
) -> tuple[float, bool]:
    """Return (display_score, whitelisted); whitelisted scores are capped at 0.05."""
    whitelisted = is_whitelisted_url(url, domains)
    if not whitelisted:
        return raw_score, False
    return min(float(raw_score), WHITELISTED_SCORE_CAP), True
