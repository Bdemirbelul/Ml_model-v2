import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from config import DATA_PATH, FIG_DIR

def load_data():
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df

def savefig(name: str):
    path = FIG_DIR / f"{name}.png"
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()
    print(f"Saved: {path}")

def main():
    df = load_data()

    # Basic sanity
    print("Shape:", df.shape)
    print(df.dtypes.head(20))
    print(df.isna().mean().sort_values(ascending=False).head(10))

    # ---------- 1) Recovery distribution by fitness_level (box) ----------
    tmp = df.dropna(subset=["recovery_score", "fitness_level"])
    levels = ["Beginner", "Intermediate", "Advanced", "Elite"]
    data = [tmp.loc[tmp["fitness_level"] == lvl, "recovery_score"].values for lvl in levels if lvl in tmp["fitness_level"].unique()]

    plt.figure()
    plt.boxplot(data, labels=[lvl for lvl in levels if lvl in tmp["fitness_level"].unique()], showfliers=False)
    plt.title("Recovery Score Dagilimi (Fitness Level)")
    plt.ylabel("recovery_score")
    savefig("01_recovery_by_fitness_level")

    # ---------- 2) Sleep hours by day_of_week (bar) ----------
    tmp = df.dropna(subset=["sleep_hours", "day_of_week"])
    order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    means = tmp.groupby("day_of_week")["sleep_hours"].mean().reindex(order)

    plt.figure()
    plt.bar(means.index, means.values)
    plt.title("Gunlere Gore Ortalama Uyku Suresi")
    plt.ylabel("sleep_hours (avg)")
    plt.xticks(rotation=30)
    savefig("02_sleep_hours_by_dow")

    # ---------- 3) Average day_strain by activity_type (bar) ----------
    tmp = df.dropna(subset=["day_strain", "activity_type"])
    means = tmp.groupby("activity_type")["day_strain"].mean().sort_values(ascending=False)

    plt.figure()
    plt.bar(means.index, means.values)
    plt.title("Aktivite Turune Gore Ortalama Day Strain")
    plt.ylabel("day_strain (avg)")
    plt.xticks(rotation=35, ha="right")
    savefig("03_day_strain_by_activity_type")

    # ---------- 4) HR Zone distribution (stacked) by activity_type ----------
    zone_cols = ["hr_zone_1_min","hr_zone_2_min","hr_zone_3_min","hr_zone_4_min","hr_zone_5_min"]
    tmp = df.dropna(subset=["activity_type"] + zone_cols).copy()
    tmp = tmp[tmp["activity_type"].ne("Rest Day")]
    zone_means = tmp.groupby("activity_type")[zone_cols].mean()

    plt.figure()
    bottom = np.zeros(len(zone_means))
    x = np.arange(len(zone_means))
    for col in zone_cols:
        plt.bar(x, zone_means[col].values, bottom=bottom, label=col)
        bottom += zone_means[col].values

    plt.title("Aktivite Bazli Ortalama HR Zone Dagilimi (Dakika)")
    plt.ylabel("minutes (avg)")
    plt.xticks(x, zone_means.index, rotation=35, ha="right")
    plt.legend()
    savefig("04_hr_zone_stacked_by_activity_type")

    # ---------- 5) Sleep stage ratios (stacked) ----------
    stage_cols = ["light_sleep_hours","rem_sleep_hours","deep_sleep_hours"]
    tmp = df.dropna(subset=stage_cols).copy()
    stage_means = tmp[stage_cols].mean()

    plt.figure()
    plt.bar(stage_means.index, stage_means.values)
    plt.title("Ortalama Uyku Evreleri (Saat)")
    plt.ylabel("hours (avg)")
    plt.xticks(rotation=20)
    savefig("05_sleep_stages_avg")

    # ---------- 6) Correlation heatmap (manual) ----------
    corr_cols = [
        "recovery_score","day_strain",
        "sleep_hours","sleep_efficiency","sleep_performance",
        "hrv","resting_heart_rate",
        "respiratory_rate","calories_burned"
    ]
    tmp = df[corr_cols].dropna()
    corr = tmp.corr(numeric_only=True)

    plt.figure()
    plt.imshow(corr.values, aspect="auto")
    plt.title("Korelasyon Matrisi (Secili Metrikler)")
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    plt.yticks(range(len(corr.columns)), corr.columns)
    plt.colorbar()
    savefig("06_corr_matrix_selected")

    print("EDA done. Figures saved to outputs/figures")

if __name__ == "__main__":
    main()

