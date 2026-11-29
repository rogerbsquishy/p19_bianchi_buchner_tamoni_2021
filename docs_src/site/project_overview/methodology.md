# Methodology

The pipeline is a `doit` task graph (`dodo.py`):

1. **Pull** the yield curves and the macro panel.
2. **Build** forward rates, excess returns, and the transformed macro panel
   (`src/build_bbt_dataset.py`).
3. **Validate** the data (`src/validate_data.py`): reconcile Liu-Wu against
   GSW, check the forward-rate and excess-return identities, plausibility,
   and coverage. A failed check stops the pipeline.
4. **Forecast** recursively out of sample with every model in Tables 1 and 2
   (`src/forecast_oos.py`), under the corrigendum's training window and the
   original look-ahead window. Forecasts are restored from the committed
   cache unless `BBT_RETRAIN=True`.
5. **Evaluate**: R2OOS with Clark-West tests (`src/evaluate_oos.py`),
   certainty-equivalent returns and Sharpe ratios (`src/portfolio.py`),
   variable importance (`src/variable_importance.py`), and the
   reconciliation of both timings with both papers (`src/reconciliation.py`).
6. **Test** (`pytest`), then build this notebook, the LaTeX report, and this
   site.

Analysis settings (sample window, out-of-sample start, yield source, timing,
ensemble size) are committed constants in `src/settings.py` and cannot be set
from `.env`.
