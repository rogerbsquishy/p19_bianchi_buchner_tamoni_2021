# Training the extension on RCC Midway

The extension (`--BBT_SAMPLE=extended`, forecast origins 1989-01 to 2024-12)
re-estimates 47 models. The 21 neural networks dominate: each is 20 seeds
re-trained at all 432 origins. That is slow on a laptop, so it runs here as two
SLURM job arrays, one task per model, following the course's job-array pattern
(`SLURM_ARRAY_TASK_ID` picks a line of a task file).

| File | What it is |
|------|------------|
| `tasks_nn.txt`, `tasks_sklearn.txt` | One model name per line |
| `forecast_nn.sbatch` | Array of 21 tasks, 20 cores each (one core per seed) |
| `forecast_sklearn.sbatch` | Array of 26 tasks, 8 cores each |
| `forecast_one_model.sh` | What each task runs. Skips a model whose output already exists |

Compute nodes have **no internet**, so the data are built on your laptop and
copied up. Nothing here downloads anything.

Settings are `nMC=20`, `nAvg=5`, the same as the replication's cache, so the
extension and the replication differ only in their sample. Note the extended
dataset has 109 macro series, not 110: `MZMSL` was discontinued in 2021.

The paths and module names below come from my reading of the RCC documentation
and were **not tested on the cluster**. Where something is marked *check*, run
the command and adjust.

## 1. On your laptop: build the dataset and copy the project up

These laptop steps are written for Windows **cmd**. (In PowerShell, replace the
`^` line continuations with backticks; in Git Bash, with `\`.) Run them from the
project root.

```bat
python src/build_bbt_dataset.py --BBT_SAMPLE=extended   :: writes _data/bbt_*_ext.parquet
```

Use your own CNetID. *Check* the login host in the RCC docs. `/scratch` is
visible from both login and compute nodes (home may not be). Each `ssh`/`scp`
asks you to log in again (Windows' built-in OpenSSH cannot reuse a connection),
so the file copy is one `scp` call:

```bat
ssh <cnetid>@midway3.rcc.uchicago.edu "mkdir -p /scratch/midway3/<cnetid>/bbt_ext/_data"
scp -r src slurm <cnetid>@midway3.rcc.uchicago.edu:/scratch/midway3/<cnetid>/bbt_ext/
scp _data/bbt_forward_rates_ext.parquet _data/bbt_macro_ext.parquet ^
    _data/bbt_excess_returns_ext.parquet _data/bbt_macro_groups_ext.parquet ^
    <cnetid>@midway3.rcc.uchicago.edu:/scratch/midway3/<cnetid>/bbt_ext/_data/
```

Scratch is not backed up. Your laptop keeps the sources; only results need
copying back.

## 2. On a login node: build the Python environment (needs internet)

Everything from here to the end of section 3 runs on the cluster, in bash. From
your laptop, log in first (this is the one command you type in cmd):

```bat
ssh <cnetid>@midway3.rcc.uchicago.edu
```

Once the prompt changes to Midway's, type the commands below one block at a
time. `exit` returns you to your laptop.

```bash
cd /scratch/midway3/$USER/bbt_ext
module avail python                  # list the Python modules
module load python/3.11.9            # not 3.13: the pinned numpy/scipy have no 3.13 builds
python3 -m venv .venv
source .venv/bin/activate
# The versions the committed extension forecasts were trained with; torch is the CPU build
pip install numpy==1.26.4 pandas==2.2.3 scipy==1.12.0 scikit-learn==1.5.2 \
    joblib "pyarrow==18.1.0" python-decouple   # newer pyarrow needs NumPy 2
pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
```

Check that the environment works, on a compute node, not the login node:

```bash
sinteractive --account=finm32800 --partition=caslake --cpus-per-task=2 --time=00:10:00
cd /scratch/midway3/$USER/bbt_ext && source .venv/bin/activate
python -c "import sys; sys.path.insert(0,'src'); import pyarrow.parquet, torch, bbt_nn, forecast_oos; print('ok')"
exit
```

## 3. Pilot one network, then submit everything

```bash
cd /scratch/midway3/$USER/bbt_ext
mkdir -p slurm/logs

# Pilot: task 1 with a 10-minute limit. The log should show "432 forecast
# origins 1989-01 to 2024-12; 109 macro series". NN1L3_fwd (the smallest
# network) finished in 235 s in the first run, so the pilot is a real run and
# its output is kept; heavier networks may still time out at 10 minutes.
sbatch --array=1 --time=00:10:00 slurm/forecast_nn.sbatch
cat slurm/logs/bbt-nn-ext_<jobid>_1.out
```

If that looks right (and `rcchelp balance` shows enough units), submit
everything; task 1 skips itself if its output exists:

```bash
sbatch slurm/forecast_nn.sbatch        # 21 networks, 20 cores each, 7 at a time
sbatch slurm/forecast_sklearn.sbatch   # 26 other models
```

The script skips any model whose output exists, so resubmitting the whole array
is safe. To rerun only failed or timed-out tasks: `sbatch --array=3,7 ...`.

Watch progress:

```bash
squeue --user=$USER
sacct -X -j <jobid> --format=JobID%16,JobName,State,Elapsed,NodeList
ls _data/oos_forecasts_ext | wc -l     # models finished so far (networks write 2 files)
```

`--time=36:00:00` is the longest the shared partitions allow. A task that
times out loses that model's work, because a model is saved only when it
finishes. If a heavy network times out, tell me and we will split its seeds.

### Allocation

Jobs cost service units. The array above is roughly 20 cores x the hours each
network takes x 21 networks. Run `rcchelp balance` first, and confirm that
`finm32800` (the course account from the class notes) is the right allocation
for the project. If it is not, change `--account` in both `.sbatch` files.

## 4. Copy the results back and commit them to the cache

On your laptop, in cmd, from the project root:

```bat
scp -r <cnetid>@midway3.rcc.uchicago.edu:/scratch/midway3/<cnetid>/bbt_ext/_data/oos_forecasts_ext _data/
python src/forecast_cache.py save --BBT_SAMPLE=extended --BBT_NN_NMC=20 --BBT_NN_NAVG=5
git add data_manual/forecasts/oos_forecasts_ext
```

That writes `data_manual/forecasts/oos_forecasts_ext/` with a manifest. From
then on `doit` restores the extension's forecasts from the cache and builds its
tables, like the replication's. Before that folder exists, `dodo.py` does not
define the extension's forecast tasks, so a plain `doit` cannot start a
multi-day retrain by accident.

Floating-point results on Linux differ slightly from the Windows-made
replication cache. This is expected and negligible next to the seed-to-seed
variation.
