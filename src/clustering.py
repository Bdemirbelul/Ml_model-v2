import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

from config import DATA_PATH, FIG_DIR
from features import add_features


def main():
    df = pd.read_csv(DATA_PATH)
    df = add_features(df)

    # user-level aggregation (kullanıcı profili çıkar)
    agg = df.groupby("user_id").agg(
        mean_recovery=("recovery_score", "mean"),
        mean_strain=("day_strain", "mean"),
        mean_sleep=("sleep_hours", "mean"),
        mean_eff=("sleep_efficiency", "mean"),
        mean_hrv=("hrv", "mean"),
        mean_rhr=("resting_heart_rate", "mean"),
        workout_rate=("workout_completed", "mean"),
        mean_hr_zone_load=("hr_zone_load", "mean"),
        mean_deep_ratio=("deep_ratio", "mean"),
        mean_rem_ratio=("rem_ratio", "mean"),
    ).reset_index()

    # bazı kolonlar yoksa dropna olabilir, güvenli olalım
    feature_cols = [c for c in agg.columns if c not in ["user_id"]]
    X = agg[feature_cols]

    prep = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    Xp = prep.fit_transform(X)

    # KMeans cluster
    k = 4
    km = KMeans(n_clusters=k, random_state=42, n_init="auto")
    labels = km.fit_predict(Xp)
    agg["cluster"] = labels

    # PCA 2D visualize
    pca = PCA(n_components=2, random_state=42)
    X2 = pca.fit_transform(Xp)

    plt.figure()
    plt.scatter(X2[:, 0], X2[:, 1], s=10, c=labels)
    plt.title("User Segmentation (KMeans) - PCA 2D")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    path = FIG_DIR / "10_user_clusters_pca.png"
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()
    print("Saved:", path)

    # Cluster summary table printed
    summary = agg.groupby("cluster")[feature_cols].mean().round(3)
    print("\n=== Cluster Summary (means) ===")
    print(summary)


if __name__ == "__main__":
    main()

