"""Freight rate prediction: train, validate (time-based), predict validation + December.

Run:  python train.py
Outputs: validation_predictions.csv, data/december_chart_inputs.csv,
         reports/metrics.json, reports/*.png
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

from features import build, daily_market, load

ROOT = Path(__file__).parent
OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)

FEATURES = ["distance", "log_dist", "weight", "weight_missing", "weight_clipped", "weight_floor",
            "mi_missing", "market_index", "quote_signal", "dow", "dom", "near_holiday", "dlat", "dlon",
            "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "equipment", "pickup", "delivery"]
# (max_iter, learning_rate, max_leaf_nodes, min_samples_leaf, seed)
CONFIGS = [(800, 0.05, 63, 20, 0), (1000, 0.03, 31, 20, 1), (1500, 0.02, 31, 40, 2)]
OUTLIER_LOG_RESID = 0.25   # |log residual| above this is ~10 sigma of the normal noise (sigma ~0.024)


def make_model(it, lr, leaf, msl, seed):
    return HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=it, learning_rate=lr, max_leaf_nodes=leaf,
        min_samples_leaf=msl, l2_regularization=1.0, categorical_features="from_dtype",
        early_stopping=False, random_state=seed)


def flag_outliers(X, rpm):
    """Out-of-fold residuals from a fast model; rows whose label is off by more than ~35% are
    treated as corrupted labels (their errors are multiplicative factors 0.2-0.4x or 2.5-5x)."""
    oof = np.zeros(len(X))
    t = np.log(rpm)
    for a, b in KFold(5, shuffle=True, random_state=0).split(X):
        oof[b] = make_model(400, 0.06, 31, 40, 0).fit(X.iloc[a], t[a]).predict(X.iloc[b])
    return np.abs(t - oof) > OUTLIER_LOG_RESID


def metrics(pred, true):
    err = pred - true
    return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "MAPE_pct": float(np.mean(np.abs(err) / true) * 100), "n": int(len(true))}


FAST = [(500, 0.05, 31, 40, 0)]   # single model used inside the validation folds to keep runtime short
TAU_WINDOW = 56                    # days of recent history used to carry the market level forward


def main():
    from levelmodel import CORE, fit_level_model, predict
    d = load(ROOT / "data/train_test.csv")
    v = load(ROOT / "data/validation.csv")
    dec = pd.read_csv(ROOT / "data/december_chart_inputs.csv", parse_dates=["date"])
    tmpl = pd.read_csv(ROOT / "data/validation_predictions_template.csv")

    cities = sorted(set(d.pickup) | set(d.delivery) | set(v.pickup) | set(v.delivery))
    daily_mi = daily_market([d, v])               # features only, never labels
    X = build(d, daily_mi, cities)[FEATURES]
    y = d["posted_rate"].values
    dist = d["distance"].values
    rpm = y / dist
    t = np.log(rpm)

    # ---- 1. label outliers -------------------------------------------------------------
    bad = flag_outliers(X, rpm)
    print(f"flagged {bad.sum()} corrupted labels ({bad.mean():.2%})")
    report = {"outliers_flagged": int(bad.sum()), "folds": {}}

    # ---- 2. time-based validation: always train on the past, test on the next 2 months ----
    folds = [("2025-09-01", "2025-11-01"), ("2025-07-01", "2025-09-01"), ("2025-05-01", "2025-07-01")]
    for s, e in folds:
        trm = (d.date < s).values
        tem = ((d.date >= s) & (d.date < e)).values
        Xtr = X[trm].reset_index(drop=True)
        fit = fit_level_model(Xtr, t[trm], d.date[trm].reset_index(drop=True), ~bad[trm], daily_mi,
                              tau_window=TAU_WINDOW, configs=FAST)
        p = np.exp(predict(fit, X[tem], d.date[tem], daily_mi)) * dist[tem]
        # baseline: median rate per mile by equipment x distance bucket
        bucket = pd.cut(d.distance, [0, 150, 300, 500, 800, 1200, 1800, 2500, 4000])
        keep_tr = trm & ~bad
        base = (pd.DataFrame({"b": bucket[keep_tr].astype(str), "e": d.equipment[keep_tr], "r": rpm[keep_tr]})
                .groupby(["b", "e"]).r.median())
        pb = np.array([base.get(k, np.median(rpm[keep_tr])) for k in zip(bucket[tem].astype(str), d.equipment[tem])]) * dist[tem]
        # plain GBM on the same features with no date-level handling (what a naive random-feature model does)
        naive = make_model(*FAST[0]).fit(X[keep_tr], t[keep_tr])
        pn = np.exp(naive.predict(X[tem])) * dist[tem]
        cl = ~bad[tem]
        res = {"final_model": {"raw": metrics(p, y[tem]), "clean": metrics(p[cl], y[tem][cl])},
               "baseline_bucket_median": {"raw": metrics(pb, y[tem]), "clean": metrics(pb[cl], y[tem][cl])},
               "naive_gbm_all_features": {"raw": metrics(pn, y[tem]), "clean": metrics(pn[cl], y[tem][cl])},
               "beta": fit["beta"], "tau": fit["tau"]}
        report["folds"][f"test {s} to {e}"] = res
        print(f"test {s}..{e}  beta={fit['beta']:.3f} tau={fit['tau']:.4f}")
        for k in ["final_model", "baseline_bucket_median", "naive_gbm_all_features"]:
            print("   ", k, {m: round(x, 2) for m, x in res[k]["raw"].items() if m != "n"}, "| clean", round(res[k]["clean"]["MAE"], 1), round(res[k]["clean"]["MAPE_pct"], 2))

    # ---- 3. final fit on all cleaned development data -------------------------------------
    keep = ~bad
    Xr = X.reset_index(drop=True)
    fit = fit_level_model(Xr, t, d.date.reset_index(drop=True), keep, daily_mi, tau_window=TAU_WINDOW, configs=CONFIGS)
    print(f"final: beta={fit['beta']:.3f} tau={fit['tau']:.4f} (tau_end={fit['tau_end']:.4f}, tau_mean={fit['tau_mean']:.4f})")
    Xv = build(v, daily_mi, cities)[FEATURES]
    pv = np.exp(predict(fit, Xv, v.date, daily_mi)) * v.distance.values
    out = pd.DataFrame({"load_id": v["load_id"], "predicted_rate": np.round(pv, 2)})
    assert list(out.load_id) == list(tmpl.load_id) and (out.predicted_rate > 0).all() and out.predicted_rate.notna().all()
    out.to_csv(ROOT / "validation_predictions.csv", index=False)
    report["final"] = {"beta": fit["beta"], "tau": fit["tau"], "tau_end": fit["tau_end"], "tau_mean": fit["tau_mean"]}

    # ---- 4. December chart: fixed lane, only the date varies ------------------------------
    # market_index is not in the December file; use the per-date market_index from validation.csv
    # (feature column only, no labels) for the same dates.
    coords = pd.concat([d[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["c", "lat", "lon"], axis=1),
                        d[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["c", "lat", "lon"], axis=1)])
    coords = coords.drop_duplicates("c").set_index("c")
    z = dec.copy()
    z["pickup_lat"], z["pickup_lon"] = coords.loc["Lexington", ["lat", "lon"]].values
    z["delivery_lat"], z["delivery_lon"] = coords.loc["Fort Wayne", ["lat", "lon"]].values
    z["market_index"] = np.nan
    z["quote_signal"] = np.nan
    z["load_id"] = "DEC"
    Xd = build(z, daily_mi, cities)[FEATURES]
    pdec = np.exp(predict(fit, Xd, z.date, daily_mi)) * z.distance.values
    dec_out = dec.copy()
    dec_out["date"] = dec_out["date"].dt.strftime("%Y-%m-%d")
    dec_out["predicted_rate"] = np.round(pdec, 2)
    dec_out.to_csv(ROOT / "data/december_chart_inputs.csv", index=False)
    print(dec_out.predicted_rate.describe().round(1).to_string())
    json.dump(report, open(OUT / "metrics.json", "w"), indent=2)


if __name__ == "__main__":
    main()
