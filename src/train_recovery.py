import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
import joblib

from config import DATA_PATH, MODEL_DIR, FIG_DIR
from features import add_features

def main():
    df = pd.read_csv(DATA_PATH)
    df = add_features(df)

    target = "recovery_score"
    df = df.dropna(subset=[target, "user_id"])

    # Features: (başlangıç seti)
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
    y = df[target].astype(float)
    groups = df["user_id"]

    # Split by user (leakage azaltır)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
            ]), numeric),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore"))
            ]), categorical),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=400,
        random_state=42,
        n_jobs=-1,
        max_depth=None
    )

    pipe = Pipeline([("pre", pre), ("model", model)])
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print(f"Recovery Model -> MAE: {mae:.3f} | R2: {r2:.3f}")

    # Plot: true vs pred
    plt.figure()
    plt.scatter(y_test, preds, s=8)
    plt.title("Recovery: Gercek vs Tahmin")
    plt.xlabel("True recovery_score")
    plt.ylabel("Pred recovery_score")
    plt.tight_layout()
    path = FIG_DIR / "07_recovery_true_vs_pred.png"
    plt.savefig(path, dpi=180)
    plt.close()
    print("Saved:", path)

    joblib.dump(pipe, MODEL_DIR / "recovery_model.joblib")
    print("Saved model:", MODEL_DIR / "recovery_model.joblib")

if __name__ == "__main__":
    main()

