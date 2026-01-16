import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    average_precision_score,
)

import joblib
from xgboost import XGBClassifier

from config import DATA_PATH, MODEL_DIR, FIG_DIR
from features import add_features


def to_zone(score: float) -> str:
    if pd.isna(score):
        return np.nan
    # (senin güncel mapping'in)
    if score >= 67:
        return "Green"
    if score >= 34:
        return "Yellow"
    return "Red"


def choose_threshold_for_recall(y_true, y_prob, target_recall=0.60):
    """
    PR curve'den target recall'i en az yakalayan threshold'u seç.
    Bu yöntem 'if/else' değil; veriye dayalı operating point seçimi.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve threshold sayısı len-1 olur
    # recall/precision dizileri thresholds'tan 1 daha uzundur.
    # thresholds -> y_prob >= t
    best_t = None
    best_idx = None

    # recall büyükten küçüğe gider (çoğunlukla). Target recall'i sağlayan en yüksek precision'ı seçelim.
    candidates = np.where(recall[:-1] >= target_recall)[0]
    if len(candidates) == 0:
        # target recall yoksa, en yüksek recall'e giden threshold
        best_idx = int(np.argmax(recall[:-1]))
        best_t = float(thresholds[best_idx])
        return best_t, precision, recall, thresholds

    # Candidates içinde precision'ı maksimize et
    best_idx = int(candidates[np.argmax(precision[:-1][candidates])])
    best_t = float(thresholds[best_idx])
    return best_t, precision, recall, thresholds


def main():
    df = pd.read_csv(DATA_PATH)
    df = add_features(df)

    df["recovery_zone"] = df["recovery_score"].apply(to_zone)
    df = df.dropna(subset=["recovery_zone", "user_id"])

    # Binary label: Red = 1 (risk), else 0
    df["risk"] = (df["recovery_zone"] == "Red").astype(int)

    # Feature set (benzer, ama recovery_score'yu input yapmıyoruz; leakage gibi düşün)
    numeric = [
        "day_strain",
        "sleep_hours","sleep_efficiency","sleep_performance",
        "light_sleep_hours","rem_sleep_hours","deep_sleep_hours",
        "wake_ups","time_to_fall_asleep_min",
        "hrv","resting_heart_rate","hrv_baseline","rhr_baseline",
        "respiratory_rate","skin_temp_deviation","calories_burned",
        "activity_duration_min","activity_strain","avg_heart_rate","max_heart_rate","activity_calories",
        "hrv_dev","rhr_dev","deep_ratio","rem_ratio","light_ratio","hr_zone_load",
        "dow"
    ]
    numeric = [c for c in numeric if c in df.columns]

    categorical = ["gender","fitness_level","primary_sport","activity_type","workout_time_of_day"]
    categorical = [c for c in categorical if c in df.columns]

    X = df[numeric + categorical]
    y = df["risk"].astype(int)
    groups = df["user_id"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    # imbalance ratio for scale_pos_weight
    pos = int(y_train.sum())
    neg = int(len(y_train) - pos)
    spw = (neg / max(pos, 1))

    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore"))
            ]), categorical),
        ]
    )

    # Cost-sensitive XGBoost (wow)
    clf = XGBClassifier(
        n_estimators=600,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        min_child_weight=2,
        objective="binary:logistic",
        eval_metric="aucpr",
        scale_pos_weight=spw,
        n_jobs=-1,
        random_state=42
    )

    pipe = Pipeline([("pre", pre), ("clf", clf)])
    pipe.fit(X_train, y_train)

    # Probabilities
    y_prob = pipe.predict_proba(X_test)[:, 1]

    # PR-AUC
    ap = average_precision_score(y_test, y_prob)
    print(f"\nPR-AUC (Average Precision): {ap:.4f}")

    # Choose threshold for a target recall (product choice)
    target_recall = 0.60
    thr, precision, recall, thresholds = choose_threshold_for_recall(y_test.values, y_prob, target_recall=target_recall)
    print(f"Chosen threshold for recall>={target_recall:.2f}: {thr:.3f}")

    # Predictions with chosen threshold
    y_pred = (y_prob >= thr).astype(int)

    print("\n=== Binary Risk Classification Report (Red vs Rest) ===")
    print(classification_report(y_test, y_pred, digits=3))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    plt.figure()
    plt.imshow(cm, aspect="auto")
    plt.title("Risk Confusion Matrix (0=Normal, 1=Red)")
    plt.xticks([0, 1], ["Normal", "Red"])
    plt.yticks([0, 1], ["Normal", "Red"])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.colorbar()
    path_cm = FIG_DIR / "12_risk_confusion_matrix.png"
    plt.tight_layout()
    plt.savefig(path_cm, dpi=180)
    plt.close()
    print("Saved:", path_cm)

    # PR Curve plot
    plt.figure()
    plt.plot(recall, precision)
    plt.title(f"Precision-Recall Curve (PR-AUC={ap:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    path_pr = FIG_DIR / "13_risk_precision_recall_curve.png"
    plt.tight_layout()
    plt.savefig(path_pr, dpi=180)
    plt.close()
    print("Saved:", path_pr)

    # Save model
    joblib.dump(pipe, MODEL_DIR / "risk_detector_binary.joblib")
    print("Saved model:", MODEL_DIR / "risk_detector_binary.joblib")


if __name__ == "__main__":
    main()

