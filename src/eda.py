import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.core import (  # noqa: E402
    RANDOM_STATE,
    URL_NUM_COLS,
    build_features,
    drop_exact_duplicates,
    make_groups,
)

PHIUSIIL_PATH = BASE_DIR / "PhiUSIIL_Phishing_URL_Dataset.csv"
EALVARADOB_PATH = BASE_DIR / "ealvaradob" / "urls.json"
OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

MAX_PER_ROOT_DOMAIN = 5
MAX_EALVARADOB_ROWS = 275_000

KEEP_COLS = [
    "URL",
    "url_no_scheme",
    "Domain",
    "RootDomain",
    "TLD",
    "source",
    "IsHTTPS",
    *URL_NUM_COLS,
    "is_phishing",
]


def load_phiusiil() -> pd.DataFrame:
    df = pd.read_csv(PHIUSIIL_PATH, usecols=["URL", "label"])
    # In PhiUSIIL, label=1 is legitimate and label=0 is phishing.
    df["is_phishing"] = (1 - pd.to_numeric(df["label"], errors="raise")).astype(int)
    df["source"] = "phiusiil"
    return df[["URL", "is_phishing", "source"]]


def load_ealvaradob() -> pd.DataFrame:
    with open(EALVARADOB_PATH, encoding="utf-8") as f:
        raw = json.load(f)
    df = pd.DataFrame(raw).rename(columns={"text": "URL", "label": "is_phishing"})
    df["is_phishing"] = pd.to_numeric(df["is_phishing"], errors="raise").astype(int)
    df["source"] = "ealvaradob"
    return df[["URL", "is_phishing", "source"]]


def cap_by_root_domain(df: pd.DataFrame, max_per_domain: int, random_state: int) -> pd.DataFrame:
    shuffled = df.sample(frac=1.0, random_state=random_state)
    capped = shuffled.groupby("RootDomain", sort=False, group_keys=False).head(max_per_domain)
    return capped.reset_index(drop=True)


def sample_domain_groups(df: pd.DataFrame, target_rows: int, random_state: int) -> pd.DataFrame:
    """Downsample whole RootDomain groups deterministically without breaking group integrity."""
    if len(df) <= target_rows:
        return df.reset_index(drop=True)
    rng = np.random.default_rng(random_state)
    group_sizes = df.groupby("RootDomain", sort=False).size()
    perm = rng.permutation(len(group_sizes))
    ordered_domains = group_sizes.index.to_numpy()[perm]
    ordered_sizes = group_sizes.to_numpy()[perm]
    cutoff = int(np.searchsorted(np.cumsum(ordered_sizes), target_rows, side="right"))
    keep_domains = set(ordered_domains[: max(cutoff, 1)])
    return df[df["RootDomain"].isin(keep_domains)].reset_index(drop=True)


def main() -> None:
    print(f"Loading PhiUSIIL ({PHIUSIIL_PATH.name}) and ealvaradob ({EALVARADOB_PATH.name})...")
    phi_raw = load_phiusiil()
    eal_raw = load_ealvaradob()
    raw_phi_n, raw_eal_n = len(phi_raw), len(eal_raw)
    print(f"Raw counts -> PhiUSIIL: {raw_phi_n:,} | ealvaradob: {raw_eal_n:,}")

    combined = pd.concat([phi_raw, eal_raw], ignore_index=True)
    combined = build_features(combined)

    valid_mask = (combined["Domain"] != "") & (combined["URLLength"] >= 4)
    invalid_removed = int((~valid_mask).sum())
    combined = combined.loc[valid_mask].reset_index(drop=True)

    combined, n_dupes = drop_exact_duplicates(combined)
    dedup_rows = len(combined)

    # Cap over-represented domains (e.g., en.wikipedia.org / youtube.com) within each source
    phi_clean = cap_by_root_domain(
        combined[combined["source"] == "phiusiil"], MAX_PER_ROOT_DOMAIN, RANDOM_STATE
    )
    eal_clean = cap_by_root_domain(
        combined[combined["source"] == "ealvaradob"], MAX_PER_ROOT_DOMAIN, RANDOM_STATE
    )
    eal_clean = sample_domain_groups(eal_clean, MAX_EALVARADOB_ROWS, RANDOM_STATE)

    final_df = (
        pd.concat([phi_clean, eal_clean], ignore_index=True)
        .sample(frac=1.0, random_state=RANDOM_STATE)
        .reset_index(drop=True)
    )
    groups = make_groups(final_df)

    clean_df = final_df[KEEP_COLS].copy()
    clean_path = OUTPUTS_DIR / "urls_clean.csv"
    clean_df.to_csv(clean_path, index=False)

    summary = {
        "raw_phiusiil_rows": raw_phi_n,
        "raw_ealvaradob_rows": raw_eal_n,
        "raw_total_rows": raw_phi_n + raw_eal_n,
        "invalid_domain_rows_removed": invalid_removed,
        "exact_url_no_scheme_duplicates_removed": n_dupes,
        "rows_after_dedup": dedup_rows,
        "max_urls_per_root_domain": MAX_PER_ROOT_DOMAIN,
        "rows_final": len(clean_df),
        "phiusiil_rows_final": int((clean_df["source"] == "phiusiil").sum()),
        "ealvaradob_rows_final": int((clean_df["source"] == "ealvaradob").sum()),
        "phishing_rows_final": int(clean_df["is_phishing"].sum()),
        "legit_rows_final": int((clean_df["is_phishing"] == 0).sum()),
        "phishing_rate_final": round(float(clean_df["is_phishing"].mean()), 4),
        "root_domain_groups": int(len(set(groups))),
    }
    (OUTPUTS_DIR / "data_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved cleaned merged dataset to {clean_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
