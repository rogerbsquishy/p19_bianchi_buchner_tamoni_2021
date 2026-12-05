#!/bin/bash
# Extended-sample forecasts of the 26 linear and tree models: one array task per
# model (line N of slurm/tasks_sklearn.txt). Submit from the project root:
#
#     mkdir -p slurm/logs
#     sbatch slurm/forecast_sklearn.sbatch
#
# These are far cheaper than the networks. The time limit is a guess: look at
# `sacct` after the first tasks finish and adjust if any time out.
#
# CHANGE --account if the course account is not the right allocation for this.
#SBATCH --job-name=bbt-sk-ext
#SBATCH --account=finm32800
#SBATCH --partition=caslake
#SBATCH --array=1-26%13
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/%x_%A_%a.out

model=$(sed -n "${SLURM_ARRAY_TASK_ID}p" slurm/tasks_sklearn.txt)
bash slurm/forecast_one_model.sh "$model"
