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

Raw downloads go to `_data/` and are never committed. The only committed
data are the out-of-sample forecasts in `data_manual/forecasts/`, which take
hours to re-estimate (see the README).
