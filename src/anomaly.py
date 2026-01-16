import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from config import DATA_PATH, FIG_DIR
from features import add_features


def main():
    df = pd.read_csv(DATA_PATH)
    df = add_features(df)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["user_id", "date"])

    # Baseline-based anomaly score: hrv_dev dusuk, rhr_dev yuksek, sleep_performance dusuk
    # (Bu dataset'te gerçek "hastalık" label yok; bu yüzden kural + score)
    for col in ["hrv_dev", "rhr_dev", "sleep_performance", "recovery_score"]:
        if col not in df.columns:
            df[col] = np.nan

    # normalize-like components (robust)
    def robust_z(x):
        med = np.nanmedian(x)
        mad = np.nanmedian(np.abs(x - med)) + 1e-6
        return (x - med) / (1.4826 * mad)

    # kullanıcı bazlı robust z-score
    df["z_hrv_dev"] = df.groupby("user_id")["hrv_dev"].transform(robust_z)
    df["z_rhr_dev"] = df.groupby("user_id")["rhr_dev"].transform(robust_z)
    df["z_sleep_perf"] = df.groupby("user_id")["sleep_performance"].transform(robust_z)

    # anomaly score (yüksek = daha kötü)
    # hrv_dev düşükse kötü -> (-z_hrv_dev)
    df["anomaly_score"] = (-df["z_hrv_dev"]) + (df["z_rhr_dev"]) + (-df["z_sleep_perf"])

    # Eşik: user bazlı %97.5 quantile
    thr = df.groupby("user_id")["anomaly_score"].transform(lambda s: np.nanquantile(s, 0.975))
    df["is_anomaly"] = (df["anomaly_score"] >= thr).astype(int)

    # Tek kullanıcı seçip timeline çizelim (en çok anomaly olan kullanıcı)
    anomalies_per_user = df.groupby("user_id")["is_anomaly"].sum().sort_values(ascending=False)
    target_user = anomalies_per_user.index[0]
    d = df[df["user_id"] == target_user].sort_values("date").tail(120)  # son 120 gün gibi

    plt.figure()
    plt.plot(d["date"], d["anomaly_score"])
    plt.title(f"Anomaly Timeline (user_id={target_user})")
    plt.xlabel("date")
    plt.ylabel("anomaly_score")

    # anomaly noktaları işaretle
    ad = d[d["is_anomaly"] == 1]
    plt.scatter(ad["date"], ad["anomaly_score"], s=30)

    path = FIG_DIR / "11_anomaly_timeline_single_user.png"
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()
    print("Saved:", path)

    print("\nTarget user:", target_user)
    print("Anomaly count (in plotted window):", int(d["is_anomaly"].sum()))

if __name__ == "__main__":
    main()
