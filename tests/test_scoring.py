import io
import json
from pathlib import Path

import joblib
import pandas as pd
import pytest

from src.core import build_features
from src.scoring import INVALID_TIER, parse_url_list, results_to_csv, score_urls, urls_from_csv

BASE_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def served():
    return joblib.load(BASE_DIR / "models" / "served_model.joblib")


@pytest.fixture(scope="module")
def thresholds():
    return json.loads((BASE_DIR / "models" / "metadata.json").read_text())["risk_thresholds"]


def test_parse_url_list_skips_blanks_comments_and_duplicates():
    urls, dropped = parse_url_list("a.com\n\n# note\n  b.com  \na.com\n")
    assert urls == ["a.com", "b.com"]
    assert dropped == 0


def test_parse_url_list_applies_the_limit():
    urls, dropped = parse_url_list("\n".join(f"site{i}.com" for i in range(7)), max_urls=5)
    assert len(urls) == 5
    assert dropped == 2


def test_urls_from_csv_prefers_url_column():
    df = pd.DataFrame({"note": ["x", "y"], "URL": ["a.com", "b.com"]})
    assert urls_from_csv(df) == ["a.com", "b.com"]


def test_urls_from_csv_falls_back_to_first_column():
    df = pd.DataFrame({"links": ["a.com", None]})
    assert urls_from_csv(df) == ["a.com"]


def test_urls_from_uploaded_csv_bytes():
    """Same read path as the app's file uploader."""
    raw = io.BytesIO("Note,url\nhome,https://gnu.org\nempty,\nphish,=HYPERLINK(\"x\")\n".encode("utf-8"))
    df = pd.read_csv(raw, dtype=str, keep_default_na=False)
    urls, _ = parse_url_list("\n".join(urls_from_csv(df)))
    assert urls == ["https://gnu.org", '=HYPERLINK("x")']


def test_results_to_csv_neutralizes_formulas():
    results = pd.DataFrame(
        {"URL": ["=cmd|' /C calc'!A0", "+1", "https://gnu.org"], "Host": ["", "", "gnu.org"], "Risk_Score": [None, None, 5.0]}
    )
    lines = results_to_csv(results).decode("utf-8").splitlines()
    assert lines[1].startswith("'=cmd")
    assert lines[2].startswith("'+1")
    assert lines[3].startswith("https://gnu.org")


def test_score_urls_empty_list(served, thresholds):
    assert score_urls(served, [], thresholds).empty


def test_score_urls_matches_the_model_and_marks_invalid(served, thresholds):
    urls = ["http://secure-paypal-login-verify.tk/account/signin.php?user=8492&token=a1b2", "", "https://gnu.org"]
    out = score_urls(served, urls, thresholds, whitelist_domains=frozenset({"gnu.org"}))
    assert list(out["URL"]) == urls

    phishing = out.iloc[0]
    assert phishing["Risk_Tier"] == "High Risk"
    assert not phishing["Allowlisted"]

    empty = out.iloc[1]
    assert empty["Risk_Tier"] == INVALID_TIER
    assert pd.isna(empty["Risk_Score"])

    allowlisted = out.iloc[2]
    assert allowlisted["Allowlisted"]
    assert allowlisted["Risk_Score"] <= 5.0
    assert allowlisted["Risk_Tier"] == "Low Risk"


# Raw model scores recorded from the served model. Feature extraction in src/core.py must
# produce exactly these again, otherwise the app no longer matches the trained model.
REFERENCE_SCORES = {
    "https://gnu.org": 0.1801019895,
    "https://wiki.archlinux.org/title/Lenovo_ThinkPad_X1_Carbon_(Gen_6)#Power_management/Throttling": 0.0197444875,
    "http://www.kopinusantara-bandung.id": 0.2971611418,
    "bit.ly/abc": 0.9655682405,
    "http://192.168.1.1:8080/admin": 0.9999990362,
    "xn--pypal-4ve.com": 0.9322690143,
}


def test_served_model_scores_match_reference(served):
    """Guards against accidental changes to feature extraction (the model cannot be retrained here)."""
    urls = list(REFERENCE_SCORES)
    scores = served.predict_proba(build_features(pd.DataFrame({"URL": urls})))[:, 1]
    assert scores.tolist() == pytest.approx(list(REFERENCE_SCORES.values()), abs=1e-6)
