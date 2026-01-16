import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix
from xgboost import XGBClassifier

import joblib

from config import DATA_PATH, MODEL_DIR, FIG_DIR
from features import add_features


def to_zone(score: float) -> str:
    if pd.isna(score):
        return np.nan
    if score >= 67:
        return "Green"
    if score >= 34:
        return "Yellow"
    return "Red"


def main():
    df = pd.read_csv(DATA_PATH)
    df = add_features(df)

    df["recovery_zone"] = df["recovery_score"].apply(to_zone)
    df = df.dropna(subset=["recovery_zone", "user_id"])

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
    y_str = df["recovery_zone"].astype(str)
    groups = df["user_id"]

    # XGBoost için label'ları integer'a çevir
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_str)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore"))
            ]), categorical),
        ]
    )

    clf = XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=3,  # Red'i bastır
        objective="multi:softprob",
        eval_metric="mlogloss",
        random_state=42
    )

    pipe = Pipeline([("pre", pre), ("clf", clf)])
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    
    # Prediction'ları tekrar string'e çevir
    y_test_str = label_encoder.inverse_transform(y_test)
    preds_str = label_encoder.inverse_transform(preds)
    
    print("\n=== Recovery Zone Classification Report ===")
    print(classification_report(y_test_str, preds_str, digits=3))

    # Confusion matrix plot
    labels = ["Red", "Yellow", "Green"]
    cm = confusion_matrix(y_test_str, preds_str, labels=labels)

    plt.figure()
    plt.imshow(cm, aspect="auto")
    plt.title("Recovery Zone Confusion Matrix")
    plt.xticks(range(len(labels)), labels)
    plt.yticks(range(len(labels)), labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.colorbar()
    path = FIG_DIR / "08_recovery_zone_confusion_matrix.png"
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()
    print("Saved:", path)

    joblib.dump(pipe, MODEL_DIR / "recovery_zone_model.joblib")
    print("Saved model:", MODEL_DIR / "recovery_zone_model.joblib")


if __name__ == "__main__":
    main()

