"""Cleaning and feature engineering shared by experiments and the final run."""
import numpy as np
import pandas as pd

CAT = ["equipment", "pickup", "delivery"]
HOLIDAYS = pd.to_datetime(["2025-01-01", "2025-01-20", "2025-02-17", "2025-05-26", "2025-07-04",
                           "2025-09-01", "2025-10-13", "2025-11-11", "2025-11-27", "2025-12-25"])


def load(path):
    df = pd.read_csv(path, parse_dates=["date"])
    return df


def clean_weight(w):
    """Weights are clipped at +-47,500, some are sign-flipped, some floored at 5,000.
    Take abs() to repair the sign flips; flag the clipped/floored values."""
    return w.abs()


def daily_market(frames):
    """market_index is a daily series (row noise ~0.025). Use the per-date median to fix
    missing values and to de-noise. Built only from feature columns, never from labels."""
    all_rows = pd.concat([f[["date", "market_index"]] for f in frames])
    return all_rows.groupby("date").market_index.median()


def build(df, daily_mi, city_ref):
    x = pd.DataFrame(index=df.index)
    x["distance"] = df["distance"]
    x["log_dist"] = np.log(df["distance"])
    x["inv_dist"] = 1.0 / df["distance"]
    w = clean_weight(df["weight"])
    x["weight"] = w
    x["weight_missing"] = df["weight"].isna().astype(int)
    x["weight_clipped"] = (w == 47500).astype(int)
    x["weight_floor"] = (w == 5000).astype(int)
    x["mi_missing"] = df["market_index"].isna().astype(int)
    mi_day = df["date"].map(daily_mi)
    x["market_index"] = mi_day.fillna(df["market_index"])
    x["quote_signal"] = df["quote_signal"]
    x["dow"] = df["date"].dt.dayofweek
    x["dom"] = df["date"].dt.day
    x["near_holiday"] = df["date"].apply(lambda d: int(np.min(np.abs((HOLIDAYS - d).days)) <= 2))
    x["dlat"] = df["delivery_lat"] - df["pickup_lat"]
    x["dlon"] = df["delivery_lon"] - df["pickup_lon"]
    for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        x[c] = df[c]
    x["equipment"] = pd.Categorical(df["equipment"], categories=["Dry Van", "Flatbed", "Reefer"])
    for c in ["pickup", "delivery"]:
        x[c] = pd.Categorical(df[c], categories=city_ref)
    return x
