# Rossmann Store Sales Forecast — Top 15% Solution

**Walk-forward CV RMSPE: 0.12519** | **Ensemble: 53.6% XGBoost + 46.4% LightGBM** | **[🚀 Live Streamlit Dashboard](https://rossmann-sales-forecastt.streamlit.app/)**

## Key Differentiators
- **Origin-safe lag features** — No leakage for 6-week horizon (`lag_364`, rolling stats shifted by 42 days)
- **Model comparison** — LightGBM vs. XGBoost vs. CatBoost on 3-fold expanding walk-forward CV
- **RMSPE-optimal ensemble** — SciPy SLSQP on out-of-fold predictions
- **Per-StoreType analysis** — `StoreType 'a'` identified as biggest opportunity (RMSPE `0.13241`)

## Quick Start
```bash
pip install -r requirements.txt
streamlit run dashboard.py
```

## Results
| Model | Holdout RMSPE (Fold 3) | Walk-Forward Mean (3 Folds) |
|---|---|---|
| Phase 1 Baseline LightGBM | `0.12802` | — |
| Phase 2 Tuned LightGBM | **`0.11868`** | `0.12638` |
| Phase 2 XGBoost | `0.12219` | **`0.12546`** |
| Phase 2 CatBoost | `0.12678` | `0.12990` |
| **Weighted Ensemble (53.6% XGB + 46.4% LGBM)** | — | **`0.12519`** |

## Notebooks
- [`01_eda_and_features.ipynb`](01_eda_and_features.ipynb) — EDA + feature engineering + baseline LightGBM
- [`02_model_comparison_ensemble.ipynb`](02_model_comparison_ensemble.ipynb) — Origin-safe lags, Optuna on RMSPE, 3-model walk-forward CV, ensemble

## Dashboard
Interactive per-store explorer (`dashboard.py`) with actual vs. predicted sales, promo calendar heatmap, holiday table, and competition metadata.
