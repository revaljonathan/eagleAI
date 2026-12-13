import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.core import (  # noqa: E402
    CAUTION_RECALL,
    PAGE_FLAG_COLS,
    RANDOM_STATE,
    URL_NUM_COLS,
    choose_risk_thresholds,
    evaluate_predictions,
    get_risk_tier,
    group_train_test_split,
    make_groups,
    site_fairness_audit,
    threshold_max_f1,
)

OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

N_FOLDS = 5
SERVED_MODEL = "Logistic Regression"
LOGREG_C = 4.0
TRADEOFF_TARGETS = [0.98, 0.97, 0.95, 0.92, 0.90]


def build_preprocessor(
    url_col: str = "url_no_scheme",
    include_https: bool = False,
    include_page_flags: bool = False,
) -> ColumnTransformer:
    num_cols = list(URL_NUM_COLS)
    if include_https and "IsHTTPS" not in num_cols:
        num_cols.append("IsHTTPS")
    if include_page_flags:
        num_cols.extend(PAGE_FLAG_COLS)
    return ColumnTransformer(
        transformers=[
            (
                "url_tfidf",
                TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=6000, sublinear_tf=True),
                url_col,
            ),
            ("num", MinMaxScaler(), num_cols),
        ],
        sparse_threshold=0.3,
    )


def build_models(logreg_c: float = LOGREG_C) -> dict:
    models = {
        SERVED_MODEL: LogisticRegression(max_iter=2000, C=logreg_c, random_state=RANDOM_STATE),
        "Multinomial NB": MultinomialNB(alpha=0.5),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=25,
            max_samples=0.4,
            n_jobs=8,
            random_state=RANDOM_STATE,
        ),
    }
    try:
        from lightgbm import LGBMClassifier
    except ImportError:
        print("lightgbm not installed: skipping LightGBM.")
    else:
        models["LightGBM"] = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.08,
            n_jobs=8,
            random_state=RANDOM_STATE,
            verbose=-1,
        )
    return models


def load_clean() -> pd.DataFrame:
    df = pd.read_csv(OUTPUTS_DIR / "urls_clean.csv", keep_default_na=False)
    int_cols = [
        "IsHTTPS",
        "URLLength",
        "DomainLength",
        "IsDomainIP",
        "TLDLength",
        "NoOfSubDomain",
        "HasObfuscation",
        "NoOfObfuscatedChar",
        "NoOfLettersInURL",
        "NoOfDegitsInURL",
        "NoOfEqualsInURL",
        "NoOfQMarkInURL",
        "NoOfAmpersandInURL",
        "NoOfOtherSpecialCharsInURL",
        "has_url_path",
        "is_phishing",
    ]
    float_cols = [
        "ObfuscationRatio",
        "LetterRatioInURL",
        "DegitRatioInURL",
        "SpacialCharRatioInURL",
        "CharContinuationRate",
    ]
    for col in int_cols:
        df[col] = df[col].astype(int)
    for col in float_cols:
        df[col] = df[col].astype(float)
    for col in ["URL", "url_no_scheme", "Domain", "RootDomain", "TLD", "source"]:
        df[col] = df[col].astype(str)
    return df


def prepare_cv_folds(train_df: pd.DataFrame):
    y = train_df["is_phishing"].values
    groups = make_groups(train_df)
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    folds = []
    for tr_idx, va_idx in cv.split(train_df, y, groups):
        pre = build_preprocessor()
        X_tr = pre.fit_transform(train_df.iloc[tr_idx], y[tr_idx])
        X_va = pre.transform(train_df.iloc[va_idx])
        folds.append((tr_idx, va_idx, X_tr, y[tr_idx], X_va, y[va_idx]))
    return folds


def out_of_fold_probs(clf, train_df: pd.DataFrame, folds) -> tuple[np.ndarray, list[float]]:
    oof = np.zeros(len(train_df))
    fold_pr_auc = []
    for _, va_idx, X_tr, y_tr, X_va, y_va in folds:
        est = clone(clf)
        est.fit(X_tr, y_tr)
        oof[va_idx] = est.predict_proba(X_va)[:, 1]
        fold_pr_auc.append(average_precision_score(y_va, oof[va_idx]))
    return oof, fold_pr_auc


def save_confusion_matrix(y_true, y_prob, threshold: float, model_name: str, out_path: Path) -> None:
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Legitimate (0)", "Phishing (1)"],
        yticklabels=["Legitimate (0)", "Phishing (1)"],
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"{model_name} @ threshold {threshold:.2f} (test set)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_top_features(lr_pipe: Pipeline, out_path: Path) -> None:
    pre = lr_pipe.named_steps["preprocessor"]
    coefs = lr_pipe.named_steps["classifier"].coef_[0]
    feat_df = pd.DataFrame({"Feature": pre.get_feature_names_out(), "Weight": coefs})
    feat_df["Clean_Feature"] = (
        feat_df["Feature"]
        .str.replace("url_tfidf__", "url: ", regex=False)
        .str.replace("num__", "signal: ", regex=False)
    )
    top_red = feat_df.nlargest(20, "Weight").assign(Direction="Red Flag (Phishing)")
    top_green = feat_df.nsmallest(20, "Weight").assign(Direction="Green Flag (Legitimate)")
    pd.concat([top_red, top_green], ignore_index=True)[["Clean_Feature", "Weight", "Direction"]].round(4).to_csv(
        out_path, index=False
    )


def tier_shares(y_true, scores, thresholds: dict) -> dict:
    tiers = np.array([get_risk_tier(s, thresholds) for s in scores])
    out = {}
    for label, name in [(0, "Legit"), (1, "Phishing")]:
        for tier in ["Low Risk", "Caution", "High Risk"]:
            out[f"{name}_{tier.replace(' ', '_')}"] = round(float(np.mean(tiers[y_true == label] == tier)), 4)
    return out


def main() -> None:
    df = load_clean()
    train_df, test_df = group_train_test_split(df)
    y_train, y_test = train_df["is_phishing"].values, test_df["is_phishing"].values
    print(f"Train {len(train_df):,} ({y_train.sum():,} phishing) | Test {len(test_df):,} ({y_test.sum():,} phishing)")

    print("Preparing 5-fold root-domain-grouped CV matrices...")
    folds = prepare_cv_folds(train_df)

    results, fitted, test_probs, oof_store = [], {}, {}, {}
    for name, clf in build_models().items():
        print(f"[{name}] {N_FOLDS}-fold group CV on train...")
        oof, fold_scores = out_of_fold_probs(clf, train_df, folds)
        threshold = threshold_max_f1(y_train, oof)

        pipe = Pipeline([("preprocessor", build_preprocessor()), ("classifier", clone(clf))])
        pipe.fit(train_df, y_train)
        prob = pipe.predict_proba(test_df)[:, 1]

        row = {
            "Model": name,
            "CV_PR_AUC_Mean": round(float(np.mean(fold_scores)), 4),
            "CV_PR_AUC_Std": round(float(np.std(fold_scores)), 4),
            **evaluate_predictions(name, y_test, prob, threshold),
        }
        print(f"  -> {row}")
        results.append(row)
        fitted[name], test_probs[name], oof_store[name] = pipe, prob, oof

    comp_df = pd.DataFrame(results).sort_values("CV_PR_AUC_Mean", ascending=False).reset_index(drop=True)
    comp_df.to_csv(OUTPUTS_DIR / "model_comparison.csv", index=False)

    served = fitted[SERVED_MODEL]
    oof_served = oof_store[SERVED_MODEL]
    tradeoff = []
    for target in TRADEOFF_TARGETS:
        t = choose_risk_thresholds(y_train, oof_served, target)
        tradeoff.append(
            {"Caution_Target_Recall": target, "Caution_Threshold": t["caution"], **tier_shares(y_train, oof_served, t)}
        )
    pd.DataFrame(tradeoff).to_csv(OUTPUTS_DIR / "tier_tradeoff.csv", index=False)

    thresholds = choose_risk_thresholds(y_train, oof_served, CAUTION_RECALL)
    pd.DataFrame([{"Split": "Test", **tier_shares(y_test, test_probs[SERVED_MODEL], thresholds)}]).to_csv(
        OUTPUTS_DIR / "tier_distribution_test.csv", index=False
    )

    joblib.dump(served, MODELS_DIR / "served_model.joblib")
    legacy_url_only = MODELS_DIR / "url_only_model.joblib"
    if legacy_url_only.exists():
        legacy_url_only.unlink()

    save_top_features(served, OUTPUTS_DIR / "top_logreg_features.csv")
    save_confusion_matrix(
        y_test, test_probs[SERVED_MODEL], thresholds["high"], SERVED_MODEL, OUTPUTS_DIR / "confusion_matrix.png"
    )
    site_fairness_audit(test_df, test_probs[SERVED_MODEL], thresholds["high"]).to_csv(
        OUTPUTS_DIR / "fairness_report.csv", index=False
    )

    # Also log source-slice test performance in metadata for transparency
    source_metrics = {}
    for src in ["phiusiil", "ealvaradob"]:
        m = test_df["source"].values == src
        if m.any():
            source_metrics[src] = evaluate_predictions(src, y_test[m], test_probs[SERVED_MODEL][m], thresholds["high"])

    metadata = {
        "served_model": SERVED_MODEL,
        "logreg_c": LOGREG_C,
        "risk_thresholds": thresholds,
        "url_num_cols": URL_NUM_COLS,
        "split": "StratifiedGroupKFold 80/20 (groups = RootDomain / eTLD+1)",
        "cv_folds": N_FOLDS,
        "train_size": int(len(train_df)),
        "test_size": int(len(test_df)),
        "test_phishing": int(y_test.sum()),
        "phishing_rate": round(float(df["is_phishing"].mean()), 4),
        "test_source_breakdown": source_metrics,
    }
    (MODELS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Risk thresholds ({SERVED_MODEL}): {thresholds}")
    print("Source breakdown on test set:", json.dumps(source_metrics, indent=2))
    print("Saved served model, comparison, confusion matrix, fairness audit, metadata.")


if __name__ == "__main__":
    main()
