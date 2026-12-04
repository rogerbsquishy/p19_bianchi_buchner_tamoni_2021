# Goals

Rebuild the dataset of Bianchi, Büchner, and Tamoni (2021) from its original
sources and reproduce the exhibits that carry its main result:

- the data panel (summary table and coverage figure);
- out-of-sample R2 by maturity and method (Tables 1/R1 and 2/R2), against the
  Cochrane-Piazzesi and yields-only benchmarks;
- the economic value for a mean-variance bond investor (Tables 5/R3 and 6);
- the variable-importance evidence (Figure 5);
- a reconciliation against the corrigendum: which published numbers does the
  pipeline match, and why;
- an update through the latest data, including the 2022 bond drawdown.

## Success criteria

A replicated row matches the paper if its mean absolute R2OOS gap over the
six maturities is at most 5 percentage points (`REPLICATION_TOLERANCE_PP` in
`src/paper_tables.py`). `src/test_replication_vs_paper.py` checks every row
and lists the rows that do not yet match, with the reason.
