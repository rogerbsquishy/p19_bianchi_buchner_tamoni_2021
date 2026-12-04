# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Bond Risk Premiums with Machine Learning: a tour of the data and results
#
# This notebook walks through the cleaned dataset and the main results of our
# replication of Bianchi, Büchner, and Tamoni (2021). It only *loads* what the
# pipeline produced (`doit` builds everything it reads); the computation lives
# in the modules in `src/`.
#
# 1. The dataset: forward rates, excess returns, and the macro panel
# 2. Data validation against the GSW curve
# 3. Out-of-sample $R^2$ against the paper and the corrigendum
# 4. Economic value

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Image, display

from build_bbt_dataset import load_dataset
from settings import config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
data = load_dataset()

# %% [markdown]
# ## 1. The dataset
#
# One row per forecast origin $t$ (month-end). Forward rates $f^{(n)}_t$ are
# built from the Liu-Wu zero-coupon curve; the target $rx^{(n)}_{t+12}$ is the
# excess log return from $t$ to $t+12$ (percent).

# %%
fwd, xr, macro = data["forwards"], data["excess_returns"], data["macro"]
print(f"{len(fwd)} months, {fwd.index[0]:%Y-%m} to {fwd.index[-1]:%Y-%m}")
print(f"{macro.shape[1]} macro series after the balanced-panel filter")
display(xr.describe().round(2))

# %%
fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
fwd[["f1", "f5", "f10"]].plot(ax=axes[0], lw=0.8)
axes[0].set_ylabel("Forward rate (%)")
xr[["xr2", "xr10"]].plot(ax=axes[1], lw=0.8)
axes[1].axhline(0, color="black", lw=0.5)
axes[1].set_ylabel("12-month excess return (%)")
fig.tight_layout()

# %%
display(pd.read_csv(OUTPUT_DIR / "data_summary_macro.csv", index_col=0))

# %%
display(Image(OUTPUT_DIR / "data_coverage.png", width=800))

# %% [markdown]
# ## 2. Data validation
#
# `validate_data.py` runs before any model. A failed *stop* check halts the
# pipeline; a *flag* only warns. The Liu-Wu curve agrees with the
# independently fitted GSW curve to within a few basis points.

# %%
checks = pd.read_csv(OUTPUT_DIR / "validation_checks.csv")
display(checks)

# %%
display(Image(OUTPUT_DIR / "validation_yield_reconciliation.png", width=900))

# %% [markdown]
# ## 3. Out-of-sample $R^2$
#
# Our pipeline runs both training windows: the corrigendum's (default) and
# the original paper's look-ahead window. Each row below is one row of
# Tables 1/R1 and 2/R2, with the equal-weighted portfolio's $R^2_{OOS}$ and
# the mean absolute gap (MAG) to the published values across maturities.

# %%
rec = pd.read_csv(OUTPUT_DIR / "reconciliation_r2oos.csv")
cols = [
    "table", "label", "orig_paper_EW", "orig_ours_EW", "orig_mean_abs_gap",
    "corr_paper_EW", "corr_ours_EW", "corr_mean_abs_gap",
]  # fmt: skip
display(rec[cols].round(1))

# %%
rec["family"] = (
    rec["model"]
    .str.match(r"^(NN|Ensem)")
    .map({True: "neural networks", False: "linear and trees"})
)
display(
    rec.groupby("family")[["orig_mean_abs_gap", "corr_mean_abs_gap"]].median().round(1)
)

# %%
display(Image(OUTPUT_DIR / "reconciliation_scatter.png", width=900))

# %%
display(Image(OUTPUT_DIR / "figure_r1_sse.png", width=900))

# %% [markdown]
# ## 4. Economic value
#
# Certainty-equivalent return gains (annualized %) for a mean-variance
# investor with $\gamma = 5$, original timing, next to the published values.

# %%
cer = pd.read_csv(OUTPUT_DIR / "table5_cer_lookahead.csv", index_col=0)
display(cer[[c for c in cer.columns if not c.endswith("_p")]].round(2))

# %%
display(pd.read_csv(OUTPUT_DIR / "table6_sharpe.csv", index_col=0).round(2))

# %%
display(Image(OUTPUT_DIR / "figure5_variable_importance.png", width=900))
