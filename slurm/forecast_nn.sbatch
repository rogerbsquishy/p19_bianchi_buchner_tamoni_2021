#!/bin/bash
# Extended-sample forecasts of the 21 neural-network models: one array task per
# network (line N of slurm/tasks_nn.txt). Submit from the project root:
#
#     mkdir -p slurm/logs
#     sbatch slurm/forecast_nn.sbatch
#
# Each network is an ensemble of nMC=20 seeds, one per core, so 20 cores keep
# every seed busy. Resubmit only failed tasks with e.g.
#     sbatch --array=3,7 slurm/forecast_nn.sbatch
#
# CHANGE --account if the course account is not the right allocation for this
# (check with `rcchelp balance` and `groups`).
#SBATCH --job-name=bbt-nn-ext
#SBATCH --account=finm32800
#SBATCH --partition=caslake
#SBATCH --array=1-21%7
#SBATCH --cpus-per-task=20
#SBATCH --mem-per-cpu=2G
#SBATCH --time=36:00:00
#SBATCH --output=slurm/logs/%x_%A_%a.out

model=$(sed -n "${SLURM_ARRAY_TASK_ID}p" slurm/tasks_nn.txt)
bash slurm/forecast_one_model.sh "$model"
