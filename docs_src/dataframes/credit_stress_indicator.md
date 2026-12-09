# Credit-stress indicator

Monthly, from the first month with 120 past three-month changes. `spread` is
the Baa-Treasury spread (pp), `change_3m` its three-month change, `threshold`
the expanding 90th percentile of past changes, and `stress` the flag. A subset
of `_data/crisis_measure.parquet`, built by `src/calc_crisis_measure.py`.
