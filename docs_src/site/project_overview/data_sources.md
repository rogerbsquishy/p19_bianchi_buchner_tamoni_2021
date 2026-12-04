# Data sources

| Data | Source | Script |
|------|--------|--------|
| Zero-coupon yields (used in the paper) | Liu and Wu (2021), authors' website | `src/pull_liu_wu.py` |
| Zero-coupon yields (validation, robustness) | Gurkaynak, Sack, and Wright (2007), Federal Reserve | `src/pull_fed_yield_curve.py` |
| Macro panel | FRED-MD (McCracken and Ng, 2016); rebuilt from FRED if the vintage file is not supplied | `src/pull_fred_md.py` |
| NBER recession indicator | FRED (`USREC`) | `src/pull_fred_md.py` |

Raw downloads go to `_data/` and are never committed. The only committed
data are the out-of-sample forecasts in `data_manual/forecasts/`, which take
hours to re-estimate (see the README).
