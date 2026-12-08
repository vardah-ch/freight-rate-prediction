# Freight rate prediction

Predicts `posted_rate` for truckload freight. Validation loads (Nov-Dec 2025) all fall after the labeled
data (Jan-Oct 2025), so every check in this repo is time-based: train on the past, test on the next two months.

## Run

```bash
python -m pip install -r requirements.txt
python train.py                      # ~10 minutes on 2 cores
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python build_report.py               # optional: rebuilds reports/report.docx
```

`train.py` prints the fold metrics, writes `validation_predictions.csv` (`load_id,predicted_rate`),
fills `predicted_rate` in `data/december_chart_inputs.csv`, and saves `reports/metrics.json`.

## Method

1. **Cleaning** (`features.py`): negative weights fixed with `abs`, clipped (47,500) and floored (5,000) weights flagged,
   missing weights flagged, `market_index` replaced by its per-date median.
2. **Label outliers** (`train.py: flag_outliers`): rows whose rate per mile is more than ~28% away from an out-of-fold
   estimate (1.4% of rows, usually 0.2-0.4x or 2.5-5x) are dropped from training.
3. **Model** (`levelmodel.py`): `log(rate/mile) = structure + tau + beta * log(market_index)`.
   The structure part is a histogram gradient boosting ensemble with absolute-error loss, trained on targets with the daily
   level removed. `beta` is estimated from within-window co-movement of the daily level and market_index. `tau` is the
   average level of the last 56 training days, carried forward.
4. **December chart**: the December file has no `market_index`, so the per-date value from `validation.csv`
   (a feature column) is used.

## Files

| File | Purpose |
|---|---|
| `features.py` | cleaning and feature building |
| `levelmodel.py` | structure + level model |
| `train.py` | validation folds, final fit, predictions |
| `build_report.py` | builds the Word report |
| `reports/` | `metrics.json`, `report.docx` |
