# Goals

Rebuild the dataset of Bianchi, Büchner, and Tamoni (2021) from its original
sources and reproduce the exhibits that carry its main result, then update
and extend them. Each goal has its own notebook page (see the Project
Overview) and a section of the report.

1. **Data panel.** Treasury excess returns by maturity, the yield-curve
   factors (forward rates), and the macro panel, with a summary table and a
   coverage figure. *Done.*
2. **Out-of-sample R².** Tables 1/R1 and 2/R2 by maturity and method, against
   the Cochrane-Piazzesi and forward-rate-only benchmarks. *Done; the networks are
   below the corrigendum's values under its timing (goal 5).*
3. **Economic value.** Certainty-equivalent gains and Sharpe ratios for a
   mean-variance bond investor (Tables 5/R3, Panel A, and 6). *Done for the
   single-bond allocations; the multivariate column is diagnosed but not
   replicated, and Panel B needs an Internet Appendix we do not have.*
4. **Variable importance.** Which macro groups the models use (Figure 5).
   *Done; our ranking differs from the paper's, with reasons.*
5. **Reconciliation with the corrigendum.** Which published numbers the
   pipeline matches, and why. *Done: the original timing matches the original
   paper, the corrected timing matches the corrigendum except for the
   networks, so the reconciliation is qualitative rather than a complete
   numerical replication.*
6. **Update.** Extend the sample through the latest data, including the 2022
   bond drawdown. *Done: origins through 2024:12, the last whose 12-month
   return is observed in the Liu-Wu data.*
7. **Extension.** Does bond return predictability differ in periods of credit
   stress? Two pre-registered tests on both samples. *Done.*

## Success criteria

A replicated row matches the paper if its mean absolute R2OOS gap over the
six maturities is at most 5 percentage points (`REPLICATION_TOLERANCE_PP` in
`src/paper_tables.py`). `src/test_replication_vs_paper.py` checks every row
and lists the rows that do not yet match, with the reason.
