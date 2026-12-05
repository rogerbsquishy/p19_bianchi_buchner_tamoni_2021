# Transformed macro panel

FRED-MD series after the McCracken-Ng transformation codes, keeping series
with a McCracken-Ng group and no gaps inside the sample.

The paper uses 128 series from the 2019 vintage. **The FRED-MD vintage files
cannot be obtained by script** (the St. Louis Fed's file server rejects
automated downloads), so the panel is rebuilt from FRED series by series
(`src/pull_fred_md.py`), and every result on this site uses the rebuilt
panel: 110 series in 7 McCracken-Ng groups for the paper sample, and 109 for
the extended sample (MZMSL was discontinued in 2021). The stock-market group
and most orders and inventories series are not on FRED with full history.
See the data validation table for the count.

We also do not substitute a copy saved by hand: `doit` must rebuild everything from scratch, which a hand-downloaded file breaks, and the 2019 vintage ends in early 2019, so it could not cover the extended sample through 2024 anyway.
