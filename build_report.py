"""Builds reports/report.docx from reports/metrics.json and the scorer chart."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt

ROOT = Path(__file__).parent
m = json.load(open(ROOT / "reports/metrics.json"))
d = pd.read_csv(ROOT / "data/train_test.csv", parse_dates=["date"])
v = pd.read_csv(ROOT / "data/validation.csv", parse_dates=["date"])
dec = pd.read_csv(ROOT / "data/december_chart_inputs.csv")

rpm = d.posted_rate / d.distance
new_cities = (set(v.pickup) | set(v.delivery)) - (set(d.pickup) | set(d.delivery))
share_new = (v.pickup.isin(new_cities) | v.delivery.isin(new_cities)).mean()
w = d.weight
hv = lambda a, b, c, e: 3958.8 * 2 * np.arcsin(np.sqrt(np.sin(np.radians(c - a) / 2) ** 2 + np.cos(np.radians(a)) * np.cos(np.radians(c)) * np.sin(np.radians(e - b) / 2) ** 2))
ratio = d.distance / hv(d.pickup_lat, d.pickup_lon, d.delivery_lat, d.delivery_lon)

doc = Document()
doc.styles["Normal"].font.name = "Calibri"
doc.styles["Normal"].font.size = Pt(10.5)
doc.add_heading("Freight rate prediction: validation approach and results", 1)
doc.add_paragraph("Vardah Ahmad  |  Machine Learning Engineer assessment, Spotter")

doc.add_heading("1. The problem as the data presents it", 2)
doc.add_paragraph(
    f"The labeled data (train_test.csv) has {len(d):,} loads from {d.date.min():%d %b} to {d.date.max():%d %b %Y}. "
    f"The 12,000 loads to predict (validation.csv) run from {v.date.min():%d %b} to {v.date.max():%d %b %Y}, so they sit entirely "
    "after the labeled data. That decides the validation design: a random split would let the model see the same weeks it is "
    "tested on, and would report an error that Spotter's scorer will not reproduce.")
doc.add_paragraph(
    f"{share_new:.0%} of the validation loads touch a city that never appears in the labeled data "
    f"({', '.join(sorted(new_cities))}), and the validation market_index range ({v.market_index.min():.2f} to {v.market_index.max():.2f}) "
    f"is lower than much of the training period ({d.market_index.min():.2f} to {d.market_index.max():.2f}).")

doc.add_heading("2. Data quality issues and how they were handled", 2)
rows = [
    ("Corrupted posted_rate", f"{m['outliers_flagged']} rows ({m['outliers_flagged']/len(d):.1%}) have a rate per mile 0.2-0.4x or 2.5-5x the model's out-of-fold estimate, while normal noise is about 2.4% (log). Removed from training; absolute-error loss keeps the rest robust."),
    ("weight", f"{int(w.isna().sum())} missing, {int((w < 0).sum())} negative (sign flips, fixed with abs), {int((w.abs() == 47500).sum())} at exactly 47,500 (a clip, flagged), 31 at 5,000 (a floor, flagged)."),
    ("market_index", f"{int(d.market_index.isna().sum())} missing. It is a daily series with row noise of about 0.025, so each row uses the median for its date."),
    ("Coordinates", "Lat/lon do not match real city locations (for example the San Francisco coordinates sit near 35.2, -121.7). They are consistent per city, so they are used only as relative location features, not for distance."),
    ("distance", f"Median road distance is {ratio.median():.2f}x the straight-line distance; {int((ratio > 2).sum())} rows exceed 2x and were left as given."),
    ("quote_signal", "Its daily mean shifts in blocks (about 1.9 in May, 2.3 in late June) without a matching move in rates. Within a day it has only a small effect, so it is not used as a model input."),
]
t = doc.add_table(rows=1, cols=2); t.style = "Light Grid Accent 1"
t.rows[0].cells[0].text, t.rows[0].cells[1].text = "Issue", "Handling"
for a, b in rows:
    c = t.add_row().cells; c[0].text, c[1].text = a, b

doc.add_heading("3. Split and validation approach", 2)
doc.add_paragraph(
    "Every fold trains on the past and tests on the following two months, which matches the real task (train on Jan-Oct, predict Nov-Dec). "
    "Folds: train Jan-Apr / test May-Jun, train Jan-Jun / test Jul-Aug, train Jan-Aug / test Sep-Oct. Outlier flags and the level estimate "
    "are recomputed inside each fold from training rows only. I report MAE, RMSE and MAPE on the raw labels, because the real validation "
    "labels will contain the same corrupted rows, and MAE on the clean labels to show the error that is actually modelable.")

doc.add_heading("4. Model", 2)
doc.add_paragraph(
    "Rate is modeled as log(rate per mile) = structure + level(date). The structure part is a gradient boosted model "
    "(absolute-error loss, ensemble of three configurations) on distance, equipment, weight with its flags, city and coordinates; "
    "it is trained on targets with the daily level removed, so lane effects are not mixed up with market swings. "
    f"The level part is tau + beta x log(market_index): beta = {m['final']['beta']:.3f} is estimated from how the daily level moves with market_index "
    f"inside rolling windows (it was stable at 0.13 in every fold), and tau = {m['final']['tau']:.3f} is the average of the last 56 days, carried forward.")
doc.add_paragraph(
    "Why not simply feed market_index and date features to a boosted model: it fit the training months well but was unstable on later months. "
    "Across feature variants I tried, the clean-label MAE of a plain boosted model ranged from about 31 to 177 depending on the test fold, because the "
    "relation between market_index and rate drifted (market_index of 0.9 meant a -5% level in January but about 0% in October). "
    "Separating the elasticity from the slowly-moving level removed that instability.")

doc.add_heading("5. Results", 2)
t = doc.add_table(rows=1, cols=7); t.style = "Light Grid Accent 1"
h = ["Test period", "Model", "MAE (raw)", "MAPE % (raw)", "RMSE (raw)", "MAE (clean)", "MAPE % (clean)"]
for i, x in enumerate(h): t.rows[0].cells[i].text = x
names = {"final_model": "Final model", "baseline_bucket_median": "Baseline: median $/mile by distance x equipment", "naive_gbm_all_features": "Naive GBM, all features"}
for period, res in m["folds"].items():
    for k, label in names.items():
        c = t.add_row().cells
        r, cl = res[k]["raw"], res[k]["clean"]
        vals = [period.replace("test ", ""), label, f"{r['MAE']:.0f}", f"{r['MAPE_pct']:.2f}", f"{r['RMSE']:.0f}", f"{cl['MAE']:.0f}", f"{cl['MAPE_pct']:.2f}"]
        for i, x in enumerate(vals): c[i].text = x
doc.add_paragraph(
    "RMSE on raw labels is about 630 for every model because a handful of corrupted labels dominate it; it cannot be improved by modeling. "
    "On clean labels the final model's MAPE is 1.6-2.6%, close to the 2.4% noise level of the data, and it beats the baseline in every fold. "
    "The naive model is better than the final model only in the May-Jun fold, where the market_index relation had not yet drifted.")

doc.add_heading("6. December chart (fixed lane, only the date changes)", 2)
doc.add_picture(str(ROOT / "scorer_results/candidate_december.png"), width=Inches(6.4))
doc.add_paragraph(
    f"The predicted rate for Lexington to Fort Wayne (360 mi, Dry Van, 32,000 lb) stays between ${dec.predicted_rate.min():.0f} and ${dec.predicted_rate.max():.0f}. "
    "The chart is generated by the provided score.py. The December file has no market_index column, so the per-date market_index "
    "from validation.csv (a feature column, no labels) is used; the weekly rhythm in the chart comes from that series.")

doc.add_heading("7. Limitations", 2)
for s in [
    "Seasonality cannot be learned from ten months of data. tau is carried forward from September-October, so any real November/December holiday shift in rates is not captured. If tau moves by 3%, a load at the average rate is off by about $70.",
    "Loads in the eight new cities rely on distance, coordinates and equipment only.",
    "The weight effect is small (under 1% across its range) and the model may under-use it.",
    "Corrupted labels in the validation data will inflate any raw error metric by roughly the same amount for every model.",
]:
    doc.add_paragraph(s, style="List Bullet")
doc.save(ROOT / "reports/report.docx")
print("saved")
