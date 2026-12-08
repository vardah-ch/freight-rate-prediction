"""Two-part model of log(rate per mile):
   log rpm = structure(lane, distance, equipment, weight)  +  level(date)
   level(date) = tau + beta * log(market_index_date)
The structure part is a gradient-boosted model trained on date-demeaned targets. The daily level is
estimated from the data; beta (market-index elasticity) is estimated from within-window co-movement and
tau (everything else that moves the market slowly, e.g. season) is carried forward from the most recent
weeks, because there is no label information about Nov/Dec to extrapolate it."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from train import make_model

CORE = ["distance", "log_dist", "equipment", "weight", "weight_missing", "weight_clipped", "weight_floor",
        "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "pickup", "delivery"]


def estimate_levels(X, t, dates, keep, iters=2, quick=(300, 0.06, 31, 40, 0)):
    """Alternate between (a) out-of-fold structure predictions and (b) the per-date median residual."""
    days = pd.Index(sorted(dates.unique()))
    lvl = pd.Series(0.0, index=days)
    for _ in range(iters):
        tt = t - dates.map(lvl).values
        oof = np.zeros(len(X))
        for a, b in KFold(4, shuffle=True, random_state=0).split(X):
            a = a[keep[a]]
            oof[b] = make_model(*quick).fit(X.iloc[a][CORE], tt[a]).predict(X.iloc[b][CORE])
        r = pd.Series((t - oof)[keep], index=dates[keep].values).groupby(level=0).median()
        lvl = r.reindex(days).interpolate().bfill().ffill()
    return lvl


def estimate_beta(lvl, lmi, window=31):
    a = lvl - lvl.rolling(window, center=True, min_periods=window // 2).mean()
    b = lmi - lmi.rolling(window, center=True, min_periods=window // 2).mean()
    ok = a.notna() & b.notna()
    return float((a[ok] * b[ok]).sum() / (b[ok] ** 2).sum())


def fit_level_model(X, t, dates, keep, daily_mi, tau_window=28, shrink=0.0, configs=None):
    lvl = estimate_levels(X, t, dates, keep)
    lmi = np.log(daily_mi.reindex(lvl.index))
    beta = estimate_beta(lvl, lmi)
    tau = lvl - beta * lmi
    tau_end = float(tau.iloc[-tau_window:].mean())
    tau_mean = float(tau.mean())
    tau_use = (1 - shrink) * tau_end + shrink * tau_mean
    tt = t - dates.map(lvl).values
    models = [make_model(*c).fit(X[keep][CORE], tt[keep]) for c in configs]
    return {"models": models, "beta": beta, "tau": tau_use, "tau_end": tau_end, "tau_mean": tau_mean, "lvl": lvl}


def predict(fit, Xnew, dates_new, daily_mi):
    struct = np.mean([m.predict(Xnew[CORE]) for m in fit["models"]], axis=0)
    lvl_new = fit["tau"] + fit["beta"] * np.log(dates_new.map(daily_mi).values)
    return struct + lvl_new
