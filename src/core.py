import hashlib
import ipaddress
import math
import re
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

RANDOM_STATE = 42
CAUTION_RECALL = 0.95

# Scheme-invariant URL structural features (all computed from url_no_scheme so
# http://, https://, and schemeless URLs map to identical representations).
URL_NUM_COLS = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "CharContinuationRate",
    "has_url_path",
]

# Legacy PhiUSIIL page-metadata columns (kept only for PhiUSIIL-only ablation).
PAGE_FLAG_COLS = [
    "HasTitle",
    "HasFavicon",
    "HasDescription",
    "IsResponsive",
    "HasExternalFormSubmit",
    "HasSocialNet",
    "HasSubmitButton",
    "HasHiddenFields",
    "HasPasswordField",
    "HasCopyrightInfo",
    "Bank",
    "Pay",
    "Crypto",
]

# PhiUSIIL dataset-construction columns that leak ground-truth corpus info.
LEAKY_COLS = ["URLSimilarityIndex", "TLDLegitimateProb", "URLCharProb"]

_SCHEME_RE = re.compile(r"^https?://", re.IGNORECASE)
_ROOT_SLASH_RE = re.compile(r"^([^/?#]+)/+$")
_OBFUSCATION_RE = re.compile(r"%[0-9a-fA-F]{2}")
_IPV4_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")

# Common multi-part public suffixes for registered-domain (eTLD+1) grouping.
_SECOND_LEVEL_PREFIXES = {"co", "com", "org", "net", "edu", "gov", "ac", "go", "or", "sch", "mil"}


def normalize_url(val) -> str:
    """Normalize whitespace and stray wrapping quotes in URL strings."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    return str(val).strip().strip("'\"")


def strip_scheme(url: str) -> str:
    """Remove http(s):// scheme and redundant trailing slash on bare hosts."""
    no_scheme = _SCHEME_RE.sub("", url.strip())
    return _ROOT_SLASH_RE.sub(r"\1", no_scheme)


def _is_ip_host(host: str) -> int:
    clean = host.strip("[]")
    if not clean:
        return 0
    if _IPV4_RE.match(clean):
        try:
            ipaddress.ip_address(clean)
            return 1
        except ValueError:
            return 0
    if ":" in clean:
        try:
            ipaddress.ip_address(clean)
            return 1
        except ValueError:
            return 0
    return 0


def registered_domain(host: str) -> str:
    """Return an approximate eTLD+1 registered domain for leak-free group splitting."""
    if not host:
        return ""
    if _is_ip_host(host) or "." not in host:
        return host
    parts = host.split(".")
    if len(parts) <= 2:
        return host
    if len(parts[-1]) == 2 and parts[-2] in _SECOND_LEVEL_PREFIXES and len(parts) >= 3:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _char_continuation_rate(host: str) -> float:
    """Longest contiguous run of letters, digits, or special chars over host length."""
    if not host:
        return 0.0
    max_alpha = max_digit = max_spec = 0
    cur_alpha = cur_digit = cur_spec = 0
    for ch in host:
        if ch.isalpha():
            cur_alpha += 1
            cur_digit = cur_spec = 0
            if cur_alpha > max_alpha:
                max_alpha = cur_alpha
        elif ch.isdigit():
            cur_digit += 1
            cur_alpha = cur_spec = 0
            if cur_digit > max_digit:
                max_digit = cur_digit
        else:
            cur_spec += 1
            cur_alpha = cur_digit = 0
            if cur_spec > max_spec:
                max_spec = cur_spec
    return max(max_alpha, max_digit, max_spec) / len(host)


def extract_url_features(raw_url: str) -> dict:
    """Deterministically parse a URL into scheme-invariant features (zero network calls)."""
    url = normalize_url(raw_url)
    lower_url = url.lower()
    is_https = 1 if lower_url.startswith("https://") else 0
    url_no_scheme = strip_scheme(url)

    try:
        parsed = urlsplit(f"http://{url_no_scheme}")
        netloc = parsed.netloc
    except ValueError:
        netloc = ""

    host = netloc.split("@")[-1].split(":")[0].lower().strip(".")
    is_ip = _is_ip_host(host)
    if is_ip or "." not in host:
        tld = ""
        n_sub = 0
    else:
        tld = host.rsplit(".", 1)[-1]
        n_sub = max(0, host.count(".") - 1)

    url_len = len(url_no_scheme)
    denom = max(url_len, 1)
    n_obf = len(_OBFUSCATION_RE.findall(url_no_scheme))
    n_letters = sum(c.isalpha() for c in url_no_scheme)
    n_digits = sum(c.isdigit() for c in url_no_scheme)
    n_eq = url_no_scheme.count("=")
    n_q = url_no_scheme.count("?")
    n_amp = url_no_scheme.count("&")
    n_other_spec = sum((not c.isalnum()) and c not in "=?&" for c in url_no_scheme)
    total_spec = n_eq + n_q + n_amp + n_other_spec

    return {
        "URL": url,
        "url_no_scheme": url_no_scheme,
        "Domain": host,
        "RootDomain": registered_domain(host),
        "TLD": tld,
        "URLLength": url_len,
        "DomainLength": len(host),
        "IsDomainIP": is_ip,
        "TLDLength": len(tld),
        "NoOfSubDomain": n_sub,
        "HasObfuscation": int(n_obf > 0),
        "NoOfObfuscatedChar": n_obf,
        "ObfuscationRatio": n_obf / denom,
        "NoOfLettersInURL": n_letters,
        "LetterRatioInURL": n_letters / denom,
        "NoOfDegitsInURL": n_digits,
        "DegitRatioInURL": n_digits / denom,
        "NoOfEqualsInURL": n_eq,
        "NoOfQMarkInURL": n_q,
        "NoOfAmpersandInURL": n_amp,
        "NoOfOtherSpecialCharsInURL": n_other_spec,
        "SpacialCharRatioInURL": total_spec / denom,
        "IsHTTPS": is_https,
        "CharContinuationRate": _char_continuation_rate(host),
        "has_url_path": int("/" in url_no_scheme or "?" in url_no_scheme),
    }


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute scheme-invariant URL structural features for training and live inference."""
    df = df.copy()
    if "URL" not in df.columns:
        df["URL"] = ""
    extracted = pd.DataFrame([extract_url_features(u) for u in df["URL"]], index=df.index)
    for col in extracted.columns:
        df[col] = extracted[col]
    return df


def drop_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove rows with identical normalized scheme-stripped URLs (keeps the first)."""
    key = df["url_no_scheme"].str.lower().str.strip()
    mask = key.duplicated(keep="first")
    return df.loc[~mask].reset_index(drop=True), int(mask.sum())


def make_groups(df: pd.DataFrame) -> np.ndarray:
    """Group URLs by registered root domain so subdomains don't leak across splits."""
    if "RootDomain" in df.columns:
        root = df["RootDomain"].fillna("").astype(str).str.lower().str.strip()
    else:
        root = df["Domain"].fillna("").astype(str).map(registered_domain)
    fallback = df["url_no_scheme"].fillna("").astype(str).str.lower().str.strip()
    key = np.where(root != "", root, fallback)
    return np.array([hashlib.md5(k.encode("utf-8")).hexdigest() for k in key])


def group_train_test_split(df: pd.DataFrame, n_splits: int = 5, random_state: int = RANDOM_STATE):
    """Stratified, root-domain-grouped ~80/20 split. Returns (train_df, test_df)."""
    groups = make_groups(df)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(sgkf.split(df, df["is_phishing"].values, groups))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def evaluate_predictions(name: str, y_true, y_prob, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "Model": name,
        "Threshold": round(float(threshold), 4),
        "Phishing_Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Phishing_Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "Phishing_F1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Balanced_Accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "PR_AUC": round(float(average_precision_score(y_true, y_prob)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def threshold_max_f1(y_true, y_prob) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return float(thresholds[int(np.argmax(f1))])


def threshold_for_recall(y_true, y_prob, target_recall: float) -> float:
    _, recall, thresholds = precision_recall_curve(y_true, y_prob)
    ok = np.where(recall[:-1] >= target_recall)[0]
    if len(ok) == 0:
        return float(thresholds[0])
    return float(thresholds[ok[-1]])


def choose_risk_thresholds(y_true, y_prob, caution_recall: float = CAUTION_RECALL) -> dict:
    high = threshold_max_f1(y_true, y_prob)
    caution = min(threshold_for_recall(y_true, y_prob, caution_recall), high)
    return {"caution": round(caution, 4), "high": round(high, 4), "caution_target_recall": caution_recall}


def get_risk_tier(score: float, thresholds: dict) -> str:
    if score >= thresholds["high"]:
        return "High Risk"
    if score >= thresholds["caution"]:
        return "Caution"
    return "Low Risk"


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion (stable for small n)."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def site_fairness_audit(df_test: pd.DataFrame, y_prob, threshold: float) -> pd.DataFrame:
    """False positive rate on legitimate URLs across structural & source subgroups (95% Wilson CI)."""
    y_true = df_test["is_phishing"].values
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    legit = y_true == 0
    has_path = df_test["has_url_path"].values == 1
    no_www = ~df_test["url_no_scheme"].str.lower().str.startswith("www.").values
    niche_tld = ~df_test["TLD"].isin(["com", "org", "net"]).values
    multi_sub = df_test["NoOfSubDomain"].values >= 2
    long_or_query = (df_test["URLLength"].values >= 60) | (df_test["NoOfQMarkInURL"].values >= 1)

    subgroups = {
        "All Legitimate URLs": legit,
        "With URL Path / Query": legit & has_path,
        "Bare Homepage (no path)": legit & (~has_path),
        "No www. Prefix": legit & no_www,
        "Non-.com/.org/.net TLD": legit & niche_tld,
        "Multiple Subdomains (>=2)": legit & multi_sub,
        "Long / Query URL (>=60 chars or ?)": legit & long_or_query,
    }
    if "source" in df_test.columns:
        subgroups["Source: PhiUSIIL Legit"] = legit & (df_test["source"].values == "phiusiil")
        subgroups["Source: ealvaradob Legit"] = legit & (df_test["source"].values == "ealvaradob")

    rows = []
    for label, mask in subgroups.items():
        n = int(mask.sum())
        fp = int((y_pred[mask] == 1).sum()) if n else 0
        lo, hi = wilson_interval(fp, n)
        rows.append(
            {
                "Subgroup": label,
                "Legitimate_Count": n,
                "False_Positives": fp,
                "False_Positive_Rate": round(fp / n, 4) if n else 0.0,
                "FPR_95CI_Low": round(lo, 4),
                "FPR_95CI_High": round(hi, 4),
            }
        )
    return pd.DataFrame(rows)


def explain_linear_url(pipe, df_row: pd.DataFrame, min_abs: float = 0.05, top_k: int = 8):
    """Return top red-flag and green-flag URL character n-grams for a single URL row."""
    pre = pipe.named_steps["preprocessor"]
    clf = pipe.named_steps["classifier"]
    tfidf = pre.named_transformers_["url_tfidf"]
    url_col = pre.transformers_[0][2]
    vec = tfidf.transform(df_row[url_col]).toarray()[0]
    vocab = tfidf.get_feature_names_out()
    coefs = clf.coef_[0][: len(vocab)]
    idx = np.where(vec > 0)[0]
    if len(idx) == 0:
        empty = pd.DataFrame(columns=["URL_Pattern", "Contribution"])
        return empty, empty
    flags = pd.DataFrame({"URL_Pattern": vocab[idx], "Contribution": vec[idx] * coefs[idx]})
    red = flags[flags["Contribution"] >= min_abs].sort_values("Contribution", ascending=False).head(top_k)
    green = flags[flags["Contribution"] <= -min_abs].sort_values("Contribution").head(top_k)
    return red.reset_index(drop=True), green.reset_index(drop=True)
