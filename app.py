import json
import math
import os
import re
import sys
import threading
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.core import (  # noqa: E402
    CAUTION_RECALL,
    build_features,
    explain_linear_url,
    get_risk_tier,
)
from src.auth import AuthRateLimiter, verify_password  # noqa: E402
from src.scoring import (  # noqa: E402
    MAX_BATCH_URLS,
    parse_url_list,
    results_to_csv,
    score_urls,
    urls_from_csv,
)
from src.url_checks import url_warnings  # noqa: E402
from src.whitelist import apply_whitelist_guard  # noqa: E402

MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
TIER_ICONS = {"High Risk": "🔴", "Caution": "🟠", "Low Risk": "🟢"}
HTTP_RE = re.compile(r"^http://", re.IGNORECASE)
HTTPS_RE = re.compile(r"^https://", re.IGNORECASE)
SCHEME_RE = re.compile(r"^(https?://)", re.IGNORECASE)
WWW_RE = re.compile(r"^(https?://)?www\.", re.IGNORECASE)

st.set_page_config(page_title="Phishing URL Detection & Early Warning", layout="wide")

PRESETS = {
    "Legitimate Bare Site": {
        "URL": "https://github.com",
    },
    "Legitimate Deep Path": {
        "URL": "https://wiki.archlinux.org/title/Lenovo_ThinkPad_X1_Carbon_(Gen_6)#Power_management/Throttling",
    },
    "Phishing URL": {
        "URL": "http://secure-paypal-login-verify.tk/account/signin.php?user=8492&token=a1b2",
    },
    "Small SME / HTTP Site": {
        "URL": "http://www.kopinusantara-bandung.id",
    },
}
INPUT_KEYS = ("URL",)


@st.cache_resource
def load_artifacts():
    metadata = json.loads((MODELS_DIR / "metadata.json").read_text())
    served = joblib.load(MODELS_DIR / "served_model.joblib")
    summary_path = OUTPUTS_DIR / "data_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    return metadata, served, summary


def _flip_scheme(url_str: str) -> tuple[str, str]:
    if HTTPS_RE.match(url_str):
        return HTTPS_RE.sub("http://", url_str), "HTTPS"
    if HTTP_RE.match(url_str):
        return HTTP_RE.sub("https://", url_str), "HTTP"
    return f"https://{url_str}", "No scheme"


def _toggle_www(url_str: str) -> tuple[str, str]:
    if WWW_RE.match(url_str):
        return WWW_RE.sub(lambda m: m.group(1) or "", url_str), "Yes (has www.)"
    m = SCHEME_RE.match(url_str)
    if m:
        return f"{m.group(1)}www.{url_str[len(m.group(1)):]}", "No (no www.)"
    return f"www.{url_str}", "No (no www.)"


def _toggle_path(url_str: str) -> tuple[str, str]:
    no_scheme = SCHEME_RE.sub("", url_str)
    if "/" in no_scheme or "?" in no_scheme:
        m = SCHEME_RE.match(url_str)
        prefix = m.group(1) if m else ""
        host = no_scheme.split("/", 1)[0].split("?", 1)[0]
        return f"{prefix}{host}", "Has path / query"
    return f"{url_str.rstrip('/')}/login", "Bare domain"


def compute_url_sensitivity(url_str: str, base_score: float, pipe) -> pd.DataFrame:
    """How much flipping scheme, www. prefix, or URL path changes the risk score."""
    rows = []
    for label, fn in [
        ("URL Scheme (HTTP vs HTTPS — invariant)", _flip_scheme),
        ("www. Prefix", _toggle_www),
        ("URL Path (/login vs bare domain)", _toggle_path),
    ]:
        alt_url, cur_state = fn(url_str.strip())
        alt_score = float(pipe.predict_proba(build_features(pd.DataFrame([{"URL": alt_url}])))[:, 1][0])
        rows.append(
            {
                "Change": label,
                "Current State": cur_state,
                "Risk Impact (pts)": round((base_score - alt_score) * 100.0, 2),
            }
        )
    return pd.DataFrame(rows)


def apply_preset(preset_name: str) -> None:
    for key, value in PRESETS[preset_name].items():
        st.session_state[key] = value


SENSITIVE_SESSION_KEYS = ("authenticated", "has_run_once", *INPUT_KEYS)


@st.cache_resource
def _limiter_registry() -> tuple[dict, threading.Lock]:
    return {}, threading.Lock()


def get_auth_rate_limiter() -> AuthRateLimiter:
    try:
        client_key = st.context.ip_address or "shared"
    except AttributeError:
        client_key = "shared"
    registry, lock = _limiter_registry()
    with lock:
        return registry.setdefault(client_key, AuthRateLimiter())


def get_configured_password() -> str | None:
    env_pw = os.environ.get("APP_PASSWORD")
    if env_pw:
        return env_pw
    try:
        secret_pw = st.secrets.get("app_password")
    except (FileNotFoundError, KeyError, st.errors.StreamlitSecretNotFoundError):
        return None
    return str(secret_pw) if secret_pw else None


def logout_user() -> None:
    for key in SENSITIVE_SESSION_KEYS:
        st.session_state.pop(key, None)


def require_authentication() -> None:
    configured_pw = get_configured_password()
    if not configured_pw or st.session_state.get("authenticated", False):
        return

    st.title("Authentication Required")
    limiter = get_auth_rate_limiter()
    remaining = limiter.remaining_lockout_seconds()
    if remaining > 0:
        st.error(f"Too many failed attempts. Please wait {math.ceil(remaining)}s and try again.")
        st.stop()

    with st.form("login_form"):
        entered_pw = st.text_input("Password", type="password", key="login_password")
        submitted = st.form_submit_button("Unlock", type="primary")

    if submitted:
        if verify_password(entered_pw, configured_pw):
            limiter.record_success()
            st.session_state["authenticated"] = True
            st.session_state.pop("login_password", None)
            st.rerun()
        else:
            lockout = limiter.record_failure()
            st.error(f"Incorrect password. Locked out for {math.ceil(lockout)}s." if lockout > 0 else "Incorrect password.")
    st.stop()


def read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def render_detection_tab(metadata, served, thresholds: dict) -> None:
    st.subheader("Load Example Preset or Enter URL")
    p1, p2, p3, p4, _ = st.columns([1.2, 1.2, 1.1, 1.2, 1.3])
    if p1.button("🟢 Legit (Bare Site)", width="stretch"):
        apply_preset("Legitimate Bare Site")
    if p2.button("🟢 Legit (Deep Path)", width="stretch"):
        apply_preset("Legitimate Deep Path")
    if p3.button("🔴 Phishing URL", width="stretch"):
        apply_preset("Phishing URL")
    if p4.button("🟠 Small SME (HTTP)", width="stretch"):
        apply_preset("Small SME / HTTP Site")
    if "URL" not in st.session_state:
        apply_preset("Legitimate Bare Site")

    st.text_input("Target URL", key="URL", placeholder="https://example.com/login")
    preview_df = build_features(pd.DataFrame([{"URL": st.session_state["URL"]}]))
    p = preview_df.iloc[0]

    st.markdown("**Extracted Scheme-Normalized URL Structure (zero network calls)**")
    u1, u2, u3, u4, u5 = st.columns(5)
    u1.metric("Root Domain", p["RootDomain"] or "(empty)")
    u2.metric("TLD", f".{p['TLD']}" if p["TLD"] else "IP / none")
    u3.metric("Subdomains", int(p["NoOfSubDomain"]))
    u4.metric("Has Path / Query", "Yes" if p["has_url_path"] else "No")
    u5.metric("Digits / Special", f"{int(p['NoOfDegitsInURL'])} / {int(p['NoOfOtherSpecialCharsInURL'])}")
    st.caption(
        f"Normalized input scored by model: `{p['url_no_scheme'] or '(empty)'}` · "
        f"Length: {int(p['URLLength'])} chars · Obfuscated chars: {int(p['NoOfObfuscatedChar'])} · "
        f"Scheme ignored (`IsHTTPS` not used so HTTPS cannot spoof safety)"
    )

    analyze_btn = st.button("Analyze URL", type="primary")
    if not (analyze_btn or st.session_state.get("has_run_once", False)):
        return
    st.session_state["has_run_once"] = True

    # Without a host the model would still return a (meaningless) score, e.g. an empty
    # input scores as High Risk. Stop here instead of showing a misleading verdict.
    if not p["Domain"]:
        st.info("Enter a URL with a host name (for example `example.com/login`) to analyze it.")
        return

    input_df = preview_df
    raw_score = float(served.predict_proba(input_df)[:, 1][0])
    score, is_whitelisted = apply_whitelist_guard(raw_score, st.session_state["URL"])
    tier = get_risk_tier(score, thresholds)

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Phishing Risk Score", f"{score * 100:.1f} / 100")
    m2.metric("Risk Tier", f"{TIER_ICONS[tier]} {tier}")
    m3.metric("Model Mode", "Scheme-Normalized URL-Only")
    st.caption(
        "The risk score is a model score, not a calibrated probability. Tiers come from thresholds "
        "chosen on root-domain-grouped cross-validation (see Tab 2)."
    )
    if is_whitelisted:
        st.caption(
            f"Allowlist override: this exact host is on the trusted top-site list, so the displayed "
            f"score is capped at {score * 100:.1f}. Raw model score before the guard: {raw_score * 100:.1f}."
        )

    if is_whitelisted:
        st.success(
            "**Trusted top-site domain:** this exact host is on the allowlist. "
            f"Raw model score before the guard: {raw_score * 100:.1f} / 100. "
            "Only the exact host and its `www.` variant are trusted; subdomains are still scored normally."
        )
    elif tier == "High Risk":
        st.error("**High Risk:** Strong phishing indicators detected. Do not enter credentials or personal data.")
    elif tier == "Caution":
        st.warning("**Caution:** Some risk signals detected. Verify the exact domain before entering credentials.")
    else:
        st.success(
            "**Low Risk:** No strong phishing signals detected, but this is not a guarantee. "
            "Always verify the domain spelling and organization before entering sensitive data."
        )

    warnings = url_warnings(st.session_state["URL"])
    if warnings:
        st.markdown("#### Rule-Based Warnings")
        for message in warnings:
            st.warning(message)
        st.caption("These checks are fixed rules shown next to the model. They do not change the risk score.")

    red_flags, green_flags = explain_linear_url(served, input_df)
    exp_col1, exp_col2 = st.columns(2)
    with exp_col1:
        st.markdown("#### Red Flag URL Patterns")
        if red_flags.empty:
            st.caption("No strong red-flag character patterns in this URL.")
        else:
            st.dataframe(red_flags.round(4), width="stretch", hide_index=True)
    with exp_col2:
        st.markdown("#### Green Flag URL Patterns")
        if green_flags.empty:
            st.caption("No strong green-flag character patterns in this URL.")
        else:
            st.dataframe(green_flags.round(4), width="stretch", hide_index=True)
    st.caption(
        "Contribution = character n-gram weight in Logistic Regression × TF-IDF strength in the normalized URL."
        + (" The allowlist guard overrode the final tier; these patterns show the raw model evidence." if is_whitelisted else "")
    )

    st.markdown("#### URL Change Sensitivity (What-If Flip)")
    st.dataframe(
        compute_url_sensitivity(st.session_state["URL"], raw_score, served),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Scheme impact is always 0.00 pts because the model strips `http://`/`https://` to prevent HTTPS spoofing."
        + (" The sensitivity uses the raw model score, before the allowlist guard." if is_whitelisted else "")
    )

    st.markdown("#### Anti-Phishing Verification Checklist")
    st.markdown(
        "- **Inspect the Exact Domain:** Watch for lookalike spellings (e.g., `paypa1`, `bri-verifikasi`) and unexpected TLDs (`.tk`, `.xyz`, `.gq`).\n"
        "- **Never Trust HTTPS Padlocks Alone:** Attackers routinely deploy free HTTPS certificates on phishing domains.\n"
        "- **Guard Passwords, OTPs & IDs:** Never enter banking credentials, OTPs, or KTP/ID numbers via unsolicited links from SMS, email, or WhatsApp.\n"
        "- **Verify Independently:** Navigate to the organization's official domain via a saved bookmark or search engine rather than a message link."
    )


def render_batch_tab(served, thresholds: dict) -> None:
    st.subheader("Batch Screening")
    st.markdown(
        f"Paste up to **{MAX_BATCH_URLS}** URLs (one per line) or upload a CSV with a `url` column. "
        "Each URL gets the same model score, allowlist guard, and rule-based warnings as Tab 1."
    )
    pasted = st.text_area(
        "URLs (one per line, lines starting with # are ignored)",
        height=180,
        placeholder="https://example.com\nhttp://secure-login-verify.tk/account",
    )
    uploaded = st.file_uploader("Or upload a CSV file", type=["csv"])

    if not st.button("Screen URLs", type="primary"):
        return

    text = pasted
    if uploaded is not None:
        try:
            csv_urls = urls_from_csv(pd.read_csv(uploaded, dtype=str, keep_default_na=False))
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
            st.error("Could not read that CSV file. Check that it is a UTF-8 CSV with a header row.")
            return
        text = "\n".join([pasted, *csv_urls])

    urls, dropped = parse_url_list(text)
    if not urls:
        st.info("Add at least one URL to screen.")
        return
    if dropped:
        st.warning(f"Only the first {MAX_BATCH_URLS} unique URLs were screened ({dropped} skipped).")

    results = score_urls(served, urls, thresholds)
    tier_counts = results["Risk_Tier"].value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🔴 High Risk", int(tier_counts.get("High Risk", 0)))
    c2.metric("🟠 Caution", int(tier_counts.get("Caution", 0)))
    c3.metric("🟢 Low Risk", int(tier_counts.get("Low Risk", 0)))
    c4.metric("Invalid", int(tier_counts.get("Invalid URL", 0)))

    st.dataframe(results.sort_values("Risk_Score", ascending=False, na_position="last"), width="stretch", hide_index=True)
    st.download_button(
        "Download results (CSV)",
        data=results_to_csv(results),
        file_name="phishing_screening_results.csv",
        mime="text/csv",
        on_click="ignore",  # keep the results on screen instead of rerunning the app
    )
    st.caption(
        "Risk_Score is shown on a 0-100 scale after the allowlist guard; Raw_Model_Score is before it. "
        "Results stay in this browser session and are not saved by the app."
    )


def render_performance_tab(metadata, summary) -> None:
    st.subheader("LO 5: Model Performance (Root-Domain-Grouped Evaluation)")
    st.markdown(
        f"Merged **PhiUSIIL** (`{summary.get('phiusiil_rows_final', 0):,}` URLs) + **ealvaradob/urls.json** "
        f"(`{summary.get('ealvaradob_rows_final', 0):,}` URLs), deduplicated on normalized scheme-stripped URLs, "
        f"capped at `{summary.get('max_urls_per_root_domain', 5)}` URLs per root domain (`eTLD+1`), and split with "
        f"a **root-domain-grouped 80/20 split** (`{metadata.get('test_size', 0):,}` test URLs, "
        f"`{metadata.get('test_phishing', 0):,}` phishing). Models are compared by **{metadata.get('cv_folds', 5)}-fold group CV** "
        f"on the train set with thresholds chosen out-of-fold."
    )
    comp_df = pd.read_csv(OUTPUTS_DIR / "model_comparison.csv")
    st.dataframe(comp_df, width="stretch", hide_index=True)
    st.caption(
        "The app serves Logistic Regression (`C="
        f"{metadata.get('logreg_c', 4.0)}"
        "`) so every red/green URL pattern explanation directly matches the active score."
    )

    src_breakdown = metadata.get("test_source_breakdown")
    if src_breakdown:
        st.markdown("#### Test-Set Performance by Source Corpus")
        st.dataframe(pd.DataFrame(list(src_breakdown.values())), width="stretch", hide_index=True)

    ablation = read_csv_if_exists(OUTPUTS_DIR / "protocol_ablation.csv")
    if ablation is not None:
        st.markdown("#### Leakage & Cross-Dataset Protocol Ablation (Logistic Regression)")
        st.dataframe(ablation, width="stretch", hide_index=True)
        st.caption(
            "PhiUSIIL alone scores ~1.0 in-distribution because 100% of its legitimate URLs are bare `https://www.<host>` "
            "homepages, yet collapses (~0.52 ROC-AUC) on real-world URLs with paths (`ealvaradob`). Combining both corpora "
            "on `url_no_scheme` eliminates both datasets' scheme/homepage shortcuts."
        )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Confusion Matrix (Served Model, High-Risk Threshold)")
        cm_path = OUTPUTS_DIR / "confusion_matrix.png"
        if cm_path.exists():
            st.image(str(cm_path), width="stretch")
    with c2:
        st.markdown("#### Top Global Red & Green Flag Features")
        st.dataframe(pd.read_csv(OUTPUTS_DIR / "top_logreg_features.csv"), width="stretch", hide_index=True, height=340)

    st.divider()
    st.subheader("LO 6: AI Ethics, Website Fairness Audit, Robustness & Governance")
    fairness_df = pd.read_csv(OUTPUTS_DIR / "fairness_report.csv")
    fcol1, fcol2 = st.columns([1.25, 1])
    with fcol1:
        st.markdown("**False Positive Rate on legitimate URLs, with 95% Wilson confidence interval**")
        st.dataframe(fairness_df, width="stretch", hide_index=True)
    with fcol2:
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        fig.patch.set_alpha(0)
        ax.set_facecolor("none")
        fpr = fairness_df["False_Positive_Rate"] * 100
        err = np.vstack(
            [fpr - fairness_df["FPR_95CI_Low"] * 100, fairness_df["FPR_95CI_High"] * 100 - fpr]
        ).clip(min=0)
        ax.barh(fairness_df["Subgroup"], fpr, xerr=err, color="#f8b17f", ecolor="#d3dae6", capsize=3)
        ax.set_xlabel("False Positive Rate (%) with 95% CI", color="#b2bbca")
        ax.set_title("False Positive Rate by Legitimate URL Subgroup", color="#d3dae6")
        ax.tick_params(colors="#b2bbca")
        for spine in ax.spines.values():
            spine.set_color("#414650")
        ax.invert_yaxis()
        fig.tight_layout()
        st.pyplot(fig, width="stretch")

    robustness = read_csv_if_exists(OUTPUTS_DIR / "robustness_report.csv")
    if robustness is not None:
        st.markdown("#### Robustness: URL Change & Evasion Test")
        st.dataframe(robustness, width="stretch", hide_index=True)
        st.caption(
            "Test-set phishing URLs flagged High Risk, re-scored after upgrading to HTTPS, adding `www.`, "
            "appending `/about.html`, or stripping paths. HTTPS upgrades have 0.00% evasion."
        )

    probe = read_csv_if_exists(OUTPUTS_DIR / "language_probe.csv")
    if probe is not None:
        st.markdown("#### Illustrative Indonesian & Modern Phishing Probes (Synthetic Examples)")
        st.dataframe(probe, width="stretch", hide_index=True)

    st.info(
        "**Known dataset limitations:** Even after merging PhiUSIIL and `ealvaradob`, training URLs are predominantly "
        "English/global; Indonesian-specific domains (`.id`, `.co.id`) and brand lookalikes (e.g., local banks) are "
        "under-represented. Lexical URL screening also cannot inspect page content or shortener destinations.\n\n"
        "**Human-in-the-Loop & Governance:** This AI is an **early-warning triage signal** for users and security analysts, "
        "**never** an automated blocklist or takedown decision.\n\n"
        "**Input Privacy:** The app makes **zero** network requests to entered URLs, stores nothing, and calls no external API."
    )


def main():
    require_authentication()

    metadata, served, summary = load_artifacts()
    st.title("Phishing URL Detection & Early Warning")
    st.caption(
        "AI-powered phishing URL triage and explainability system (SDG-9 / SDG-8), trained on merged "
        f"PhiUSIIL + ealvaradob URLs ({summary.get('rows_final', 0):,} deduplicated URLs across "
        f"{summary.get('root_domain_groups', 0):,} root domains; scheme-normalized)."
    )

    thresholds = metadata["risk_thresholds"]
    st.sidebar.info(
        "**Risk Tiers** (risk score):\n"
        f"- 🟢 **Low Risk:** < {thresholds['caution'] * 100:.1f}\n"
        f"- 🟠 **Caution:** {thresholds['caution'] * 100:.1f} – {thresholds['high'] * 100:.1f}\n"
        f"- 🔴 **High Risk:** ≥ {thresholds['high'] * 100:.1f}\n\n"
        f"High Risk = max-F1 threshold on root-domain CV.\n"
        f"Caution = threshold catching {thresholds.get('caution_target_recall', CAUTION_RECALL):.1%} of phishing URLs out-of-fold."
    )
    if st.session_state.get("authenticated", False):
        st.sidebar.divider()
        if st.sidebar.button("Log out", width="stretch"):
            logout_user()
            st.rerun()

    tab1, tab2, tab3 = st.tabs(
        ["Tab 1: URL Screening & Explainability", "Tab 2: Model Performance & AI Ethics", "Tab 3: Batch Screening"]
    )
    with tab1:
        render_detection_tab(metadata, served, thresholds)
    with tab2:
        render_performance_tab(metadata, summary)
    with tab3:
        render_batch_tab(served, thresholds)


if __name__ == "__main__":
    main()
