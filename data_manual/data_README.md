# data_manual

Data that cannot be regenerated quickly. Everything here is under version
control; everything in `_data/` and `_output/` is generated and gitignored.

- `forecasts/oos_forecasts/` and `forecasts/oos_forecasts_lookahead/`: the
  out-of-sample forecasts of every model under the corrigendum and the
  original timing. Re-estimating them takes hours (21 networks x 348
  forecast origins x 2 timings), so `doit` restores them from here unless
  `BBT_RETRAIN=True`. `manifest.json` records the sample settings, data
  sources, and ensemble size; the cache is used only when the settings in
  `src/settings.py` match. Refresh with `python src/forecast_cache.py save`.
  These are model outputs, not source data.
- `forecasts/realized_excess_returns.parquet`: the realized excess returns
  the cached forecasts are evaluated against in the replication tests, so
  those tests are deterministic and need no download. `forecast_cache.py
  save` refreshes it together with the forecasts.

Optional hand-downloaded source files (not committed unless their terms
allow it):

- `LW_monthly.xlsx`: the Liu-Wu monthly yields, if the Google Drive download
  fails (`src/pull_liu_wu.py`).
- `fred_md.csv`: the 2019-01 or 2019-02 FRED-MD vintage. The St. Louis Fed
  blocks scripted downloads, so it must be saved from a browser
  (`src/pull_fred_md.py`). Without it the panel is rebuilt from FRED.
