# Project Overview

## Bond Risk Premiums with Machine Learning: A Replication

FINM 32800 final project, group P19: Lance Emry, Ivy Chan, Luke Harris, and Samuel Garcia Villar. We rebuild the dataset of Bianchi,
Büchner, and Tamoni (2021), "Bond Risk Premiums with Machine Learning,"
*Review of Financial Studies*, from its original sources, reproduce its
out-of-sample forecasts of Treasury excess returns, reconcile them with the
paper's corrigendum, extend the sample through the latest data, and test a
credit-stress extension. `uv run doit` rebuilds everything from a clean
clone; the full write-up is the LaTeX report, `reports/bbt_report.pdf`.

## Deliverables

Each deliverable has its own notebook page. The numbers in the notebooks are
read from the same pipeline outputs as the report, so the two always agree.

| # | Deliverable | Status | Notebook | Report section |
|---|-------------|--------|----------|----------------|
| 1 | Bond return and predictor panel: excess returns, yield-curve factors, macro panel, summary table, coverage figure | Done | [1. Data panel](cb/notebooks/rogerbsquishy--p19_bianchi_buchner_tamoni_2021/01_data_panel.html) | Data; Data Validation |
| 2 | Out-of-sample R² by maturity and method, against the Cochrane-Piazzesi and yields-only benchmarks | Done (networks below R1/R2; see 5) | [2. Out-of-sample R²](cb/notebooks/rogerbsquishy--p19_bianchi_buchner_tamoni_2021/02_out_of_sample_r2.html) | Out-of-Sample R² |
| 3 | Economic value: utility gains and portfolio performance for a mean-variance investor | Done for single bonds; multivariate column diagnosed, not replicated | [3. Economic value](cb/notebooks/rogerbsquishy--p19_bianchi_buchner_tamoni_2021/03_economic_value.html) | Economic Value |
| 4 | Variable importance: which macro groups the models use | Done; ranking differs, reasons given | [4. Variable importance](cb/notebooks/rogerbsquishy--p19_bianchi_buchner_tamoni_2021/04_variable_importance.html) | Which Macro Variables Matter |
| 5 | Reconciliation with the corrigendum: which published numbers we match, and why | Done | [5. Reconciliation](cb/notebooks/rogerbsquishy--p19_bianchi_buchner_tamoni_2021/05_reconciliation.html) | Reconciliation with the Corrigendum |
| 6 | Update through the latest data, including the 2022 bond drawdown | Done (origins through 2024:12) | [6. Update and 2022 drawdown](cb/notebooks/rogerbsquishy--p19_bianchi_buchner_tamoni_2021/06_update_through_2024.html) | Update |
| 7 | Extension: credit stress and bond return predictability (pre-registered) | Done, both samples | [7. Credit-stress extension](cb/notebooks/rogerbsquishy--p19_bianchi_buchner_tamoni_2021/07_credit_stress_extension.html) | Extension: Credit Stress |

### Interactive charts

| Chart | Deliverable |
|-------|-------------|
| [Treasury excess returns](cb/charts/rogerbsquishy--p19_bianchi_buchner_tamoni_2021.excess_returns.html) | 1 |
| [Liu-Wu minus GSW yields](cb/charts/rogerbsquishy--p19_bianchi_buchner_tamoni_2021.yield_gap_liu_wu_gsw.html) | 1 (validation) |
| [Out-of-sample R2: ours vs. published](cb/charts/rogerbsquishy--p19_bianchi_buchner_tamoni_2021.r2oos_vs_published.html) | 2, 5 |
| [Out-of-sample R2 by sample window](cb/charts/rogerbsquishy--p19_bianchi_buchner_tamoni_2021.r2oos_by_window.html) | 6 |
| [Forecasts through the 2022 bond drawdown](cb/charts/rogerbsquishy--p19_bianchi_buchner_tamoni_2021.drawdown_2022.html) | 6 |
| [Credit-stress indicator](cb/charts/rogerbsquishy--p19_bianchi_buchner_tamoni_2021.credit_stress_indicator.html) | 7 |

## Project details

| Section | Description |
|---------|-------------|
| Goals | The deliverables and the success criterion |
| Data Sources | The datasets, how they are obtained, and how the macro panel differs from the paper's |
| Methodology | The pipeline, the forecasting setup, and the ensemble size |
| Credit-stress pre-registration | The extension's tests, fixed before they were run |

```{toctree}
:maxdepth: 1
:caption: Project Details

project_overview/goals
project_overview/data_sources
project_overview/methodology
project_overview/crisis_prereg
```

## Known gaps

The README's "Replication status" and "Known gaps" list what does not match
the paper and why: the networks under the corrected timing (Deliverable 5),
the multivariate allocation (Deliverable 3), Panel B of Table 5 (power
utility, whose solution is in an Internet Appendix we do not have), and the
macro panel rebuilt from FRED because the FRED-MD vintage files cannot be
downloaded by script.
