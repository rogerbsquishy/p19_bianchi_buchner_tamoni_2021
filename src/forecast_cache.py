"""Committed cache of out-of-sample forecasts, so ``doit`` need not retrain.

Training all 21 networks under both timings (``nMC=20``, ``nAvg=5``, set in
``settings.py``) takes many hours. The forecasts are small, so the
repository ships them in ``data_manual/forecasts/``:

    data_manual/forecasts/
        oos_forecasts/              # default (corrigendum) timing
            manifest.json           # settings the forecasts were made with
            <model>.parquet         # averaged forecasts, one per model
            <model>_members.npz     # networks only: ensemble validation loss
                                    # (for the inverse-loss combination) and,
                                    # for Ensem1L_net, the Figure 5 gradients
        oos_forecasts_lookahead/    # original paper's timing
        oos_forecasts_ext/          # extended sample (--BBT_SAMPLE=extended)
        realized_excess_returns.parquet  # realized returns the cache is
                                    # evaluated against (see below)
        realized_excess_returns_ext.parquet  # the same for the extended sample

``forecast_oos.py`` restores a model from the cache instead of estimating it
when all of these hold:

- ``BBT_RETRAIN`` is False (the default);
- the cache has that model for the current timing;
- the manifest matches the current sample settings (``BBT_SAMPLE_START``,
  ``BBT_SAMPLE_END``, ``BBT_OOS_START``, ``BBT_YIELD_SOURCE``,
  ``BBT_HYPER_FREQ``). For example, changing ``BBT_SAMPLE_END`` for the 2026
  extension retrains instead of reusing stale forecasts.

The realized excess returns are stored with the forecasts so that the
replication tests (``test_replication_vs_paper.py``) are self-contained: they
need no download, and a later revision of the published Liu-Wu file cannot
change their outcome. ``save`` refreshes them from the local dataset.

To refresh the cache after a new run:

    python src/forecast_cache.py save                     # default timing
    python src/forecast_cache.py save --BBT_NO_LOOKAHEAD=False
"""

import json
import shutil
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from settings import config

BASE_DIR = Path(config("BASE_DIR"))
MANUAL_DATA_DIR = Path(config("MANUAL_DATA_DIR"))
CACHE_ROOT = MANUAL_DATA_DIR / "forecasts"
RETRAIN = config(
    "BBT_RETRAIN",
    default=False,
    cast=lambda v: str(v).lower() in ("1", "true", "yes"),
)
# Settings that must match for cached forecasts to be valid
KEY_SETTINGS = (
    "BBT_SAMPLE_START",
    "BBT_SAMPLE_END",
    "BBT_OOS_START",
    "BBT_YIELD_SOURCE",
    "BBT_HYPER_FREQ",
)
# Arrays kept from the full ``<model>_members.npz`` (member-level forecasts
# are dropped to keep the repository small)
KEPT_ARRAYS = ("origins", "agg_val_loss", "grads", "series", "n_mc", "n_avg")
SAMPLE_SUFFIX = config("BBT_SAMPLE_SUFFIX")  # "" for the paper, "_ext" for the extension


def realized_file(suffix=SAMPLE_SUFFIX):
    """File name of the realized returns for a sample (``suffix`` as in ``SAMPLES``).

    >>> realized_file("")
    'realized_excess_returns.parquet'
    >>> realized_file("_ext")
    'realized_excess_returns_ext.parquet'
    """
    return f"realized_excess_returns{suffix}.parquet"


def current_settings():
    """Sample settings of this run, as strings (keys of ``KEY_SETTINGS``)."""
    from build_bbt_dataset import SAMPLE_END, SAMPLE_START, YIELD_SOURCE
    from forecast_oos import HYPER_FREQ, OOS_START

    return {
        "BBT_SAMPLE_START": str(SAMPLE_START),
        "BBT_SAMPLE_END": str(SAMPLE_END),
        "BBT_OOS_START": str(OOS_START),
        "BBT_YIELD_SOURCE": str(YIELD_SOURCE),
        "BBT_HYPER_FREQ": str(HYPER_FREQ),
    }


def cache_dir(forecast_dir, root=CACHE_ROOT):
    """Cache folder for a forecast folder (same name, under ``root``)."""
    return Path(root) / Path(forecast_dir).name


def read_manifest(directory):
    path = Path(directory) / "manifest.json"
    return json.loads(path.read_text()) if path.exists() else None


def manifest_matches(manifest, settings):
    """True if every key setting in the manifest equals the current one.

    >>> manifest_matches({"settings": {"BBT_SAMPLE_END": "2017-12"}},
    ...                  {"BBT_SAMPLE_END": "2017-12"})
    True
    >>> manifest_matches({"settings": {"BBT_SAMPLE_END": "2017-12"}},
    ...                  {"BBT_SAMPLE_END": "2024-12"})
    False
    >>> manifest_matches(None, {})
    False
    """
    if not manifest:
        return False
    saved = manifest.get("settings", {})
    return all(saved.get(k) == v for k, v in settings.items())


def restore(model, forecast_dir, settings=None, root=CACHE_ROOT, retrain=RETRAIN):
    """Copy a cached model's forecasts into ``forecast_dir``.

    Returns True if the cache was used, False if the model must be estimated.
    """
    if retrain:
        return False
    src = cache_dir(forecast_dir, root)
    if not (src / f"{model}.parquet").exists():
        return False
    settings = current_settings() if settings is None else settings
    if not manifest_matches(read_manifest(src), settings):
        return False
    dst = Path(forecast_dir)
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / f"{model}.parquet", dst / f"{model}.parquet")
    members = src / f"{model}_members.npz"
    if members.exists():
        shutil.copy2(members, dst / f"{model}_members.npz")
    return True


def save(forecast_dir, run_info, settings=None, root=CACHE_ROOT, series=None):
    """Copy every model in ``forecast_dir`` into the cache and write a manifest.

    ``run_info`` is recorded in the manifest (timing, data sources). The
    ensemble size of each network is read from its ``_members.npz``; for
    files written before that was recorded, ``run_info["BBT_NN_NMC"]`` and
    ``run_info["BBT_NN_NAVG"]`` are used. ``series`` (macro column names) is
    stored with the Figure 5 gradients if the file lacks it.
    """
    src = Path(forecast_dir)
    dst = cache_dir(forecast_dir, root)
    dst.mkdir(parents=True, exist_ok=True)
    models = {}
    for p in sorted(src.glob("*.parquet")):
        model = p.stem
        shutil.copy2(p, dst / p.name)
        models[model] = {}
        members = src / f"{model}_members.npz"
        if members.exists():
            z = np.load(members, allow_pickle=False)
            kept = {k: z[k] for k in KEPT_ARRAYS if k in z.files}
            kept.setdefault("n_mc", np.array(run_info.get("BBT_NN_NMC")))
            kept.setdefault("n_avg", np.array(run_info.get("BBT_NN_NAVG")))
            if "grads" in kept and "series" not in kept and series is not None:
                kept["series"] = np.array(series, dtype=str)
            for k in ("agg_val_loss", "grads"):
                if k in kept:
                    kept[k] = kept[k].astype(np.float32)
            np.savez_compressed(dst / f"{model}_members.npz", **kept)
            models[model] = {"n_mc": int(kept["n_mc"]), "n_avg": int(kept["n_avg"])}
    manifest = {
        "created": date.today().isoformat(),
        "settings": current_settings() if settings is None else settings,
        "run": run_info,
        "models": models,
    }
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def save_realized(realized, root=CACHE_ROOT, suffix=SAMPLE_SUFFIX):
    """Store the realized excess returns the cached forecasts are tested on.

    Each sample has its own file, so saving the extension never overwrites the
    paper's returns.
    """
    Path(root).mkdir(parents=True, exist_ok=True)
    realized.to_parquet(Path(root) / realized_file(suffix))


def load_realized(root=CACHE_ROOT, suffix=SAMPLE_SUFFIX):
    """Realized excess returns stored with the cache, or None if absent."""
    path = Path(root) / realized_file(suffix)
    return pd.read_parquet(path) if path.exists() else None


def main(argv):
    from forecast_oos import FORECAST_DIR, NN_NAVG, NN_NMC, NO_LOOKAHEAD
    from pull_fred_md import load_fred_md

    if len(argv) < 2 or argv[1] != "save":
        print(__doc__)
        return
    from build_bbt_dataset import DATASET_FILES

    _, info = load_fred_md()
    macro_cols = pd.read_parquet(
        Path(config("DATA_DIR")) / DATASET_FILES["macro"]
    ).columns
    run_info = {
        "BBT_NO_LOOKAHEAD": NO_LOOKAHEAD,
        "BBT_NN_NMC": NN_NMC,  # fallback for files that do not record it
        "BBT_NN_NAVG": NN_NAVG,
        "macro_source": str(info["source"].iloc[0]),
        # Informational only: manifest_matches() compares just the sample
        # settings, so this label can never invalidate a cache.
        "macro_vintage": str(info["vintage"].iloc[0]) if "vintage" in info else "unlabelled",
        "n_macro_series": len(macro_cols),
    }
    m = save(FORECAST_DIR, run_info, series=list(macro_cols))
    save_realized(
        pd.read_parquet(Path(config("DATA_DIR")) / DATASET_FILES["excess_returns"])
    )
    print(f"Cached {len(m['models'])} models in {cache_dir(FORECAST_DIR)}")


if __name__ == "__main__":
    main(sys.argv)
