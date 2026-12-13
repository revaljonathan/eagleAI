import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "src"))

from src.core import RANDOM_STATE, group_train_test_split, make_groups  # noqa: E402
from train_classical import N_FOLDS, OUTPUTS_DIR, build_preprocessor, load_clean  # noqa: E402

C_GRID = [0.5, 1.0, 2.0, 4.0, 8.0]


def main() -> None:
    train_df, _ = group_train_test_split(load_clean())
    y = train_df["is_phishing"].values
    groups = make_groups(train_df)
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    print(f"Preparing {N_FOLDS}-fold root-domain-grouped matrices on {len(train_df):,} train rows...")
    fold_data = []
    for tr_idx, va_idx in cv.split(train_df, y, groups):
        pre = build_preprocessor()
        X_tr = pre.fit_transform(train_df.iloc[tr_idx], y[tr_idx])
        X_va = pre.transform(train_df.iloc[va_idx])
        fold_data.append((X_tr, y[tr_idx], X_va, y[va_idx]))

    rows = []
    for c in C_GRID:
        fold_pr = []
        fold_f1 = []
        for X_tr, y_tr, X_va, y_va in fold_data:
            clf = LogisticRegression(max_iter=2000, C=c, random_state=RANDOM_STATE)
            clf.fit(X_tr, y_tr)
            prob = clf.predict_proba(X_va)[:, 1]
            fold_pr.append(average_precision_score(y_va, prob))
            fold_f1.append(f1_score(y_va, prob >= 0.5))
        row = {
            "C": c,
            "CV_PR_AUC_Mean": round(float(np.mean(fold_pr)), 4),
            "CV_PR_AUC_Std": round(float(np.std(fold_pr)), 4),
            "CV_F1_at_0.5_Mean": round(float(np.mean(fold_f1)), 4),
        }
        print(row)
        rows.append(row)

    out_path = OUTPUTS_DIR / "logreg_tuning.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
