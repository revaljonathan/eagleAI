import sys
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "src"))

import eda  # noqa: E402
from src.core import (  # noqa: E402
    LEAKY_COLS,
    PAGE_FLAG_COLS,
    RANDOM_STATE,
    URL_NUM_COLS,
    build_features,
    drop_exact_duplicates,
    group_train_test_split,
)
from train_classical import LOGREG_C, OUTPUTS_DIR, build_preprocessor, load_clean  # noqa: E402


def load_raw_phiusiil() -> pd.DataFrame:
    df = pd.read_csv(eda.PHIUSIIL_PATH)
    df["is_phishing"] = (1 - pd.to_numeric(df["label"], errors="raise")).astype(int)
    for col in PAGE_FLAG_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    return build_features(df)


def eval_lr(train_df: pd.DataFrame, test_df: pd.DataFrame, preprocessor: ColumnTransformer) -> dict:
    clf = LogisticRegression(max_iter=2000, C=LOGREG_C, random_state=RANDOM_STATE)
    pipe = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
    pipe.fit(train_df, train_df["is_phishing"].values)
    prob = pipe.predict_proba(test_df)[:, 1]
    y = test_df["is_phishing"].values
    return {
        "Test_Rows": len(test_df),
        "Test_Phishing": int(y.sum()),
        "PR_AUC": round(float(average_precision_score(y, prob)), 4),
        "ROC_AUC": round(float(roc_auc_score(y, prob)), 4),
        "Phishing_F1_at_0.5": round(float(f1_score(y, prob >= 0.5)), 4),
    }


def main() -> None:
    print("Loading raw PhiUSIIL and merged clean dataset for protocol ablation...")
    phi_raw = load_raw_phiusiil()
    phi_dedup, _ = drop_exact_duplicates(phi_raw)
    clean = load_clean()

    rows = []

    # 1. Naive PhiUSIIL protocol: duplicates + corpus-leakage cols + raw URL + random split
    tr_raw, te_raw = train_test_split(phi_raw, test_size=0.2, stratify=phi_raw["is_phishing"], random_state=RANDOM_STATE)
    leaky_pre = ColumnTransformer(
        transformers=[
            (
                "url_tfidf",
                TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=6000, sublinear_tf=True),
                "URL",
            ),
            ("num", MinMaxScaler(), URL_NUM_COLS + ["IsHTTPS"] + PAGE_FLAG_COLS + LEAKY_COLS),
        ],
        sparse_threshold=0.3,
    )
    rows.append({"Protocol": "1. PhiUSIIL naive (corpus-leakage cols + dupes, random split)", **eval_lr(tr_raw, te_raw, leaky_pre)})

    # 2. PhiUSIIL cleaned: leaky cols dropped, deduped, domain-grouped, but still raw URL + page flags
    tr_phi, te_phi = group_train_test_split(phi_dedup)
    rows.append(
        {
            "Protocol": "2. PhiUSIIL cleaned (deduped, domain-grouped, URL + page flags)",
            **eval_lr(tr_phi, te_phi, build_preprocessor(url_col="URL", include_https=True, include_page_flags=True)),
        }
    )

    # 3. Cross-dataset test: train PhiUSIIL -> test ealvaradob (scheme-normalized URL-only)
    phi_clean_slice = clean[clean["source"] == "phiusiil"].reset_index(drop=True)
    eal_clean_slice = clean[clean["source"] == "ealvaradob"].reset_index(drop=True)
    rows.append(
        {
            "Protocol": "3. Cross-dataset: train PhiUSIIL -> test ealvaradob (url_no_scheme)",
            **eval_lr(phi_clean_slice, eal_clean_slice, build_preprocessor()),
        }
    )

    # 4. Cross-dataset test: train ealvaradob -> test PhiUSIIL (scheme-normalized URL-only)
    rows.append(
        {
            "Protocol": "4. Cross-dataset: train ealvaradob -> test PhiUSIIL (url_no_scheme)",
            **eval_lr(eal_clean_slice, phi_clean_slice, build_preprocessor()),
        }
    )

    # 5. Combined PhiUSIIL + ealvaradob (deduped, root-domain-grouped, scheme-normalized URL-only)
    tr_comb, te_comb = group_train_test_split(clean)
    rows.append(
        {
            "Protocol": "5. Combined PhiUSIIL + ealvaradob (root-domain-grouped, url_no_scheme)",
            **eval_lr(tr_comb, te_comb, build_preprocessor()),
        }
    )

    out = pd.DataFrame(rows)
    out.to_csv(OUTPUTS_DIR / "protocol_ablation.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
