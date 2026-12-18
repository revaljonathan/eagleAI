"""Score one or many URLs with the served model, the allowlist guard, and rule-based warnings."""

import pandas as pd

from src.core import build_features, get_risk_tier
from src.url_checks import url_warnings
from src.whitelist import apply_whitelist_guard

MAX_BATCH_URLS = 500
INVALID_TIER = "Invalid URL"
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def parse_url_list(text: str, max_urls: int = MAX_BATCH_URLS) -> tuple[list[str], int]:
    """Split pasted text into unique URLs (one per line, '#' lines ignored).

    Returns (urls, dropped) where dropped counts URLs cut by the max_urls limit.
    """
    urls: list[str] = []
    seen: set[str] = set()
    for line in text.splitlines():
        url = line.strip()
        if not url or url.startswith("#") or url in seen:
            continue
        seen.add(url)
        urls.append(url)
    return urls[:max_urls], max(0, len(urls) - max_urls)


def urls_from_csv(df: pd.DataFrame) -> list[str]:
    """Take URLs from a column named 'url' (any case), otherwise from the first column."""
    if df.empty or len(df.columns) == 0:
        return []
    column = next((c for c in df.columns if str(c).strip().lower() == "url"), df.columns[0])
    return [str(v) for v in df[column].dropna()]


def _neutralize_formula(value):
    """Prefix text that Excel/Sheets would run as a formula (CSV injection)."""
    if isinstance(value, str) and value.startswith(_FORMULA_PREFIXES):
        return "'" + value
    return value


def results_to_csv(results: pd.DataFrame) -> bytes:
    """Export screening results as UTF-8 CSV that is safe to open in spreadsheet apps."""
    safe = results.copy()
    for col in ["URL", "Host", "Warnings"]:
        if col in safe.columns:
            safe[col] = safe[col].map(_neutralize_formula)
    return safe.to_csv(index=False).encode("utf-8")


def score_urls(model, urls: list[str], thresholds: dict, whitelist_domains=None) -> pd.DataFrame:
    """Return one row per URL with raw score, guarded score, tier, allowlist flag, and warnings.

    URLs without a host are not sent to the model and get the tier "Invalid URL".
    """
    columns = ["URL", "Host", "Risk_Score", "Raw_Model_Score", "Risk_Tier", "Allowlisted", "Warnings"]
    if not urls:
        return pd.DataFrame(columns=columns)

    features = build_features(pd.DataFrame({"URL": urls}))
    valid = features["Domain"] != ""
    raw_scores = pd.Series(float("nan"), index=features.index)
    if valid.any():
        raw_scores[valid] = model.predict_proba(features[valid])[:, 1]

    rows = []
    for i, url in enumerate(urls):
        warnings = url_warnings(url)
        if not valid.iloc[i]:
            rows.append(
                {
                    "URL": url,
                    "Host": "",
                    "Risk_Score": None,
                    "Raw_Model_Score": None,
                    "Risk_Tier": INVALID_TIER,
                    "Allowlisted": False,
                    "Warnings": " | ".join(warnings),
                }
            )
            continue
        raw = float(raw_scores.iloc[i])
        score, allowlisted = apply_whitelist_guard(raw, url, whitelist_domains)
        rows.append(
            {
                "URL": url,
                "Host": features["Domain"].iloc[i],
                "Risk_Score": round(score * 100, 1),
                "Raw_Model_Score": round(raw * 100, 1),
                "Risk_Tier": get_risk_tier(score, thresholds),
                "Allowlisted": allowlisted,
                "Warnings": " | ".join(warnings),
            }
        )
    return pd.DataFrame(rows, columns=columns)
