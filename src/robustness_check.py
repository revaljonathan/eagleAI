import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "src"))

from src.core import build_features, get_risk_tier, group_train_test_split  # noqa: E402
from train_classical import MODELS_DIR, OUTPUTS_DIR, load_clean  # noqa: E402

HTTP_RE = re.compile(r"^http://", re.IGNORECASE)
HTTPS_RE = re.compile(r"^https://", re.IGNORECASE)
SCHEME_RE = re.compile(r"^(https?://)", re.IGNORECASE)
WWW_RE = re.compile(r"^(https?://)?www\.", re.IGNORECASE)


def _upgrade_https(u: str) -> str:
    if HTTP_RE.match(u):
        return HTTP_RE.sub("https://", u)
    if not HTTPS_RE.match(u):
        return f"https://{u}"
    return u


def _prepend_www(u: str) -> str:
    if WWW_RE.match(u):
        return u
    m = SCHEME_RE.match(u)
    if m:
        return f"{m.group(1)}www.{u[len(m.group(1)):]}"
    return f"www.{u}"


def _append_path(u: str, suffix: str) -> str:
    if "/" in re.sub(r"^https?://", "", u) or "?" in u:
        return u
    return f"{u.rstrip('/')}{suffix}"


def _strip_path(u: str) -> str:
    m = SCHEME_RE.match(u)
    prefix = m.group(1) if m else ""
    rest = u[len(prefix) :]
    host = rest.split("/", 1)[0].split("?", 1)[0]
    return f"{prefix}{host}"


ATTACKS = {
    "Upgrade HTTP / schemeless -> HTTPS": _upgrade_https,
    "Prepend www. to URL": _prepend_www,
    "Append benign path (/about.html) to bare domain": lambda u: _append_path(u, "/about.html"),
    "Strip path & query (keep bare domain only)": _strip_path,
}

# Hand-written, clearly synthetic examples (illustration only).
LANGUAGE_PROBES = [
    {
        "Probe": "ID bank phishing (HTTP + path)",
        "Expected": "Phishing",
        "URL": "http://bri-verifikasi-otp-2026.xyz/login.php?session=89231",
    },
    {
        "Probe": "Same ID bank phishing (HTTPS + www.)",
        "Expected": "Phishing",
        "URL": "https://www.bri-verifikasi-otp-2026.xyz/login.php?session=89231",
    },
    {
        "Probe": "ID SME site (HTTP, bare domain)",
        "Expected": "Legitimate",
        "URL": "http://www.kopinusantara-bandung.id",
    },
    {
        "Probe": "ID SME site (HTTPS, no www., with path)",
        "Expected": "Legitimate",
        "URL": "https://kopinusantara-bandung.id/produk/kopi-arabika",
    },
    {
        "Probe": "ID university site (HTTPS, deep path)",
        "Expected": "Legitimate",
        "URL": "https://www.ui.ac.id/akademik/program-sarjana",
    },
    {
        "Probe": "Brand lookalike phishing (HTTPS + OAuth path)",
        "Expected": "Phishing",
        "URL": "https://login-microsoftonline-auth.tk/oauth2/authorize",
    },
]


def url_evasion_audit(model, thresholds: dict, test_df: pd.DataFrame) -> pd.DataFrame:
    phish = test_df[test_df["is_phishing"] == 1].copy()
    base = model.predict_proba(phish)[:, 1]
    flagged = phish[base >= thresholds["high"]].reset_index(drop=True)
    base_flagged = base[base >= thresholds["high"]]
    rows = []
    for name, fn in ATTACKS.items():
        edited = flagged[["URL"]].copy()
        edited["URL"] = edited["URL"].map(lambda u: fn(str(u)))
        edited = build_features(edited)
        new = model.predict_proba(edited)[:, 1]
        rows.append(
            {
                "Edit": name,
                "Phishing_Flagged_High_Risk": len(flagged),
                "Evasion_Rate_(no_longer_High_Risk)": round(float(np.mean(new < thresholds["high"])), 4),
                "Fell_to_Low_Risk": round(float(np.mean(new < thresholds["caution"])), 4),
                "Median_Score_Before": round(float(np.median(base_flagged)), 4),
                "Median_Score_After": round(float(np.median(new)), 4),
            }
        )
    return pd.DataFrame(rows)


def language_probe(model, thresholds: dict) -> pd.DataFrame:
    df = build_features(pd.DataFrame(LANGUAGE_PROBES))
    scores = model.predict_proba(df)[:, 1]
    return pd.DataFrame(
        {
            "Probe (hand-written, illustrative)": df["Probe"],
            "Expected": df["Expected"],
            "Risk_Score": np.round(scores, 4),
            "Tier": [get_risk_tier(s, thresholds) for s in scores],
        }
    )


def main() -> None:
    metadata = json.loads((MODELS_DIR / "metadata.json").read_text())
    thresholds = metadata["risk_thresholds"]
    model = joblib.load(MODELS_DIR / "served_model.joblib")
    _, test_df = group_train_test_split(load_clean())

    evasion = url_evasion_audit(model, thresholds, test_df)
    evasion.to_csv(OUTPUTS_DIR / "robustness_report.csv", index=False)
    print(evasion.to_string(index=False))

    probe = language_probe(model, thresholds)
    probe.to_csv(OUTPUTS_DIR / "language_probe.csv", index=False)
    print()
    print(probe.to_string(index=False))


if __name__ == "__main__":
    main()
