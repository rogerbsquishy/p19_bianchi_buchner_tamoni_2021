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
   The update compares windows of origins on the extended sample
   (`src/compare_samples.py`) and scores the 2022 drawdown
   (`src/drawdown_2022.py`); the extension builds the credit-stress indicator
   and runs its two tests (`src/calc_crisis_measure.py`,
   `src/calc_crisis_regimes.py`, `src/calc_stress_regression.py`).
6. **Test** (`pytest`), then build the deliverable notebooks, the LaTeX report, and this
   site.

Analysis settings (sample window, out-of-sample start, yield source, timing,
ensemble size) are committed constants in `src/settings.py` and cannot be set
from `.env`.

**Network ensemble size.** For each network we train 20 networks from
different random seeds and average the 5 with the lowest validation loss at
each forecast origin (`nMC=20`, `nAvg=5`); the paper uses 100 and 10. The
smaller ensemble keeps training feasible, and all committed forecasts (both
timings of the paper sample and the extended sample) use it. Network R²OOS
moves by a few percentage points between training runs at this size.
