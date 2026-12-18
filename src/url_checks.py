"""Rule-based URL warnings shown next to the model score.

These checks never change the model score. They catch tricks that a lexical
model cannot reason about well (shorteners, lookalike Unicode hosts, userinfo
tricks), so the user gets an explicit, explainable reason to be careful.
"""

from urllib.parse import urlsplit

from src.core import normalize_url, strip_scheme

# Well-known public link shorteners. The real destination is hidden, and the app
# never follows links, so the score only describes the shortener itself.
URL_SHORTENERS = frozenset(
    {
        "bit.ly",
        "bitly.com",
        "buff.ly",
        "cutt.ly",
        "goo.gl",
        "is.gd",
        "lnkd.in",
        "ow.ly",
        "rb.gy",
        "rebrand.ly",
        "s.id",
        "shorturl.at",
        "t.co",
        "t.ly",
        "tiny.cc",
        "tinyurl.com",
        "v.gd",
    }
)

DEFAULT_PORTS = {80, 443}


def _split_authority(raw_url: str):
    """Parse a URL the same scheme-agnostic way as the feature extractor."""
    no_scheme = strip_scheme(normalize_url(raw_url))
    if not no_scheme:
        return None
    try:
        return urlsplit(f"http://{no_scheme}")
    except ValueError:
        return None


def url_warnings(raw_url: str) -> list[str]:
    """Return human-readable warnings for risky URL patterns (empty list = none found)."""
    parsed = _split_authority(raw_url)
    if parsed is None:
        return ["The URL could not be parsed."]

    try:
        host = (parsed.hostname or "").lower().rstrip(".")
        port = parsed.port
    except ValueError:
        return ["The URL has an invalid host or port."]

    if not host:
        return ["The URL has no host name."]

    warnings: list[str] = []

    if "@" in parsed.netloc:
        warnings.append(
            f"Contains '@' before the host: browsers ignore everything before it, so the real site is `{host}`."
        )

    if host in URL_SHORTENERS:
        warnings.append(
            f"`{host}` is a link shortener: the real destination is hidden, so this score does not describe it."
        )

    if any(label.startswith("xn--") for label in host.split(".")):
        warnings.append(
            "The host uses punycode (`xn--`): it may display as Unicode letters that imitate a familiar brand."
        )
    elif not host.isascii():
        warnings.append(
            "The host contains non-ASCII characters, which can imitate familiar letters (homograph attack)."
        )

    if port is not None and port not in DEFAULT_PORTS:
        warnings.append(f"Uses a non-standard port ({port}), which is unusual for public websites.")

    return warnings
