# Transformed macro panel

FRED-MD series after the McCracken-Ng transformation codes, keeping series
with a McCracken-Ng group and no gaps inside the sample.

The paper uses 128 series from the 2019 vintage. **The FRED-MD vintage files
cannot be obtained by script** (the St. Louis Fed's file server rejects
automated downloads), so the panel is rebuilt from FRED series by series
(`src/pull_fred_md.py`), and every result on this site uses the rebuilt
panel: 110 series in 7 McCracken-Ng groups. The stock-market group and most
orders and inventories series are not on FRED with full history. See the
data validation table for the count.
