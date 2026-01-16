import pandas as pd
import numpy as np

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Baseline deviations (personalization-friendly)
    if "hrv_baseline" in df.columns and "hrv" in df.columns:
        df["hrv_dev"] = df["hrv"] - df["hrv_baseline"]
    if "rhr_baseline" in df.columns and "resting_heart_rate" in df.columns:
        df["rhr_dev"] = df["resting_heart_rate"] - df["rhr_baseline"]

    # Sleep stage ratios
    sleep_stages = ["light_sleep_hours", "rem_sleep_hours", "deep_sleep_hours"]
    if all(c in df.columns for c in sleep_stages + ["sleep_hours"]):
        eps = 1e-6
        df["deep_ratio"] = df["deep_sleep_hours"] / (df["sleep_hours"] + eps)
        df["rem_ratio"] = df["rem_sleep_hours"] / (df["sleep_hours"] + eps)
        df["light_ratio"] = df["light_sleep_hours"] / (df["sleep_hours"] + eps)

    # HR zone intensity score
    zone_cols = ["hr_zone_1_min","hr_zone_2_min","hr_zone_3_min","hr_zone_4_min","hr_zone_5_min"]
    if all(c in df.columns for c in zone_cols):
        # higher zones weighted more
        df["hr_zone_load"] = (
            1*df["hr_zone_1_min"] +
            2*df["hr_zone_2_min"] +
            3*df["hr_zone_3_min"] +
            4*df["hr_zone_4_min"] +
            5*df["hr_zone_5_min"]
        )

    # Day-of-week encoding (simple)
    if "day_of_week" in df.columns:
        order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
        df["dow"] = pd.Categorical(df["day_of_week"], categories=order, ordered=True).codes

    return df

