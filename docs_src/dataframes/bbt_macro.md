# Transformed macro panel

FRED-MD series after the McCracken-Ng transformation codes, keeping series
with a McCracken-Ng group and no gaps inside the sample. The paper uses 128
series from the 2019 vintage; scripted downloads of that vintage are blocked,
so unless `data_manual/fred_md.csv` is provided the panel is rebuilt from FRED
series by series (`src/pull_fred_md.py`) and has fewer series. See the data
validation table for the count.
