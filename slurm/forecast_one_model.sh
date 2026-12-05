#!/bin/bash
# Estimate the extended-sample (--BBT_SAMPLE=extended) forecasts of ONE model.
#
# Usage (called by the .sbatch files, from the project root):
#     bash slurm/forecast_one_model.sh <model>
#
# Idempotent, as the course notes recommend: if the model's forecasts already
# exist the script exits at once, so a whole array can be resubmitted safely.
# Compute nodes have no internet, so everything this needs (src/ and the four
# _data/bbt_*_ext.parquet files) must already be on the cluster; see
# slurm/README.md.
set -euo pipefail

model="${1:?usage: forecast_one_model.sh <model>}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"

out="_data/oos_forecasts_ext/${model}.parquet"
if [[ -f "$out" ]]; then
    echo "${model}: ${out} already exists, skipping"
    exit 0
fi

# Python environment built on a login node (slurm/README.md, step 2)
source .venv/bin/activate

# One worker process per allocated core (forecast_oos.py defaults to every core
# of the node, which would oversubscribe a shared machine), and one math thread
# per worker so the workers do not fight over the cores.
export BBT_N_JOBS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

echo "${model}: starting on $(hostname) with ${BBT_N_JOBS} workers at $(date)"
# nMC=20, nAvg=5 matches the replication's cache. BBT_RETRAIN skips the cache
# lookup (there is no cache for the extension yet).
python -u src/forecast_oos.py --models "$model" \
    --BBT_SAMPLE=extended --BBT_RETRAIN=True \
    --BBT_NN_NMC=20 --BBT_NN_NAVG=5
echo "${model}: finished at $(date)"
