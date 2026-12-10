# Data sources

| Data | Source | Script |
|------|--------|--------|
| Zero-coupon yields (used in the paper) | Liu and Wu (2021), authors' website | `src/pull_liu_wu.py` |
| Zero-coupon yields (validation, robustness) | Gurkaynak, Sack, and Wright (2007), Federal Reserve | `src/pull_fed_yield_curve.py` |
| Macro panel | FRED-MD (McCracken and Ng, 2016), rebuilt series by series from FRED because the vintage files cannot be downloaded by script | `src/pull_fred_md.py` |
| NBER recession indicator | FRED (`USREC`) | `src/pull_fred_md.py` |

**Macro data limitation.** The St. Louis Fed's file server rejects automated
downloads of the FRED-MD vintages (HTTP 403), so the pipeline cannot fetch
the 2019 vintage the paper uses. Every result uses the panel rebuilt from
FRED: 110 series in 7 McCracken-Ng groups for the paper sample (109 for the
extended sample, because MZMSL was discontinued in 2021) against the paper's
128 in 8 (the stock-market group is not on FRED with full history). We also do not substitute a copy saved by hand: `doit` must rebuild everything from scratch, which a hand-downloaded file breaks, and the 2019 vintage ends in early 2019, so it could not cover the extended sample through 2024 anyway.

**How the rebuilt panel differs from the paper's vintage (issue #4).** Run
`uv run doit vintage_differences` for a series-by-series table
(`_output/vintage_differences.csv`). Of the 144 series in
`src/fred_md_metadata.py`:

- 26 are not in the rebuild: 25 have no FRED series with enough history (the 6
  stock-market series, the ISM/NAPM survey series, the Help-Wanted index, the
  producer price index groups, commercial paper rates, and a few others), and
  `AMDMNOx` has a FRED id but is absent from the pulled panel.
- 8 more are rebuilt but dropped from the paper sample because they have gaps
  between 1971-08 and 2017-12 (for example `RETAILx`, `UMCSENTx`, and the
  inventory series). That leaves 110 series.
- `MZMSL` is dropped from the extended sample because it ends before 2024-12,
  leaving 109.

Two things this does not measure, because they need the 2019 file: which of the
metadata's series are among the paper's 128, and how later revisions changed the
values of the series we share. The rebuild serves the latest available revised
observations for the whole sample, including 1971-2017, so even the paper-window
values differ from the paper's by every revision made since 2019. The `vintage`
column of `_data/fred_md_tcodes.parquet` records the day the panel was pulled.
The forecast caches were trained on the rebuilt panel, so adding the 2019 file
would require retraining.

**Macroeconomic publication lag.** Macroeconomic data for month *t* is used at
the forecast origin at the end of month *t*, with no delay; FRED-MD publishes
month *t* early in month *t+1*. Our macroeconomic predictors can therefore be up
to one month ahead of what a forecaster would have had. A lagged version was not
run because it would require retraining every network, so the effect is
untested.

Raw downloads go to `_data/` and are never committed. The only committed
data are the out-of-sample forecasts in `data_manual/forecasts/`, which take
hours to re-estimate (see the README).
