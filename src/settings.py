"""Project configuration: paths, credentials, and the analysis settings.

Meant to be used as an imported module (``from settings import config``).
Run on its own, it creates the data and output directories.

There are two kinds of settings:

- **Machine facts and secrets** (``DATA_DIR``, ``OUTPUT_DIR``,
  ``MANUAL_DATA_DIR``, ``WRDS_USERNAME``) and **operational switches** that
  do not change what is computed (``BBT_RETRAIN``, ``BBT_N_JOBS``,
  ``LIU_WU_URL``, ``FRED_MD_URL``). These may be set in ``.env``; see
  ``.env.example``.
- **Analysis settings** (``ANALYSIS_SETTINGS`` below): the sample window,
  the out-of-sample start, the yield source, the training-window timing, and
  the network ensemble size. They change the results, so they are committed
  constants in this file and are **never read from** ``.env`` or the
  environment: ``config()`` raises if one is set there. To change one for a
  single run, pass it on the command line (``--BBT_NO_LOOKAHEAD=False``),
  which is how ``dodo.py`` builds the original paper's timing; to change it
  for the project, edit this file and commit.

For information about decouple, see https://pypi.org/project/python-decouple/


Example
-------
Create a file called `myexample.py` with the following content:
```
from settings import config
DATA_DIR = config("DATA_DIR")

print(f"Using DATA_DIR: {DATA_DIR}")
```
and run
```
$ python myexample.py --DATA_DIR=/path/to/data
/path/to/data
```
and compare to
```
$ export DATA_DIR=/path/to/other
$ python myexample.py
/path/to/other
```

"""

import sys
from pathlib import Path
from platform import system

from decouple import config as _config


def find_all_caps_cli_vars(argv=sys.argv):
    """Find all command line arguments that are all caps.

    Find all command line arguments that are all caps and defined
    with a long option, for example, --DATA_DIR or --MANUAL_DATA_DIR.
    When that option is found, the value of the option is returned.

    For example, if the command line is:
    ```
    python settings.py --DATA_DIR=/path/to/data --MANUAL_DATA_DIR=/path/to/manual_data
    ```
    Then the function will return:
    ```
    {'DATA_DIR': '/path/to/data', 'MANUAL_DATA_DIR': '/path/to/manual_data'}
    ```

    For example:

    >>> argv = ["ipykernel_launcher.py", "--f=kernel.json",
    ...         "--DATA_DIR=/path/to/data", "--MANUAL_DATA_DIR", "/path/to/manual"]
    >>> find_all_caps_cli_vars(argv)
    {'DATA_DIR': '/path/to/data', 'MANUAL_DATA_DIR': '/path/to/manual'}
    """
    result = {}
    i = 0
    while i < len(argv):
        arg = argv[i]
        # Handle --VAR=value format
        if arg.startswith("--") and "=" in arg and arg[2:].split("=")[0].isupper():
            var_name, value = arg[2:].split("=", 1)
            result[var_name] = value
        # Handle --VAR value format (where value is the next argument)
        elif arg.startswith("--") and arg[2:].isupper() and i + 1 < len(argv):
            var_name = arg[2:]
            value = argv[i + 1]
            # Only use this value if it doesn't look like another option
            if not value.startswith("--"):
                result[var_name] = value
                i += 1  # Skip the next argument since we used it as a value
        i += 1
    return result


cli_vars = find_all_caps_cli_vars()

########################################################
## Define defaults
########################################################
defaults = {}

# Absolute path to root directory of the project
if "BASE_DIR" in cli_vars:
    defaults["BASE_DIR"] = Path(cli_vars["BASE_DIR"])
else:
    defaults["BASE_DIR"] = Path(__file__).absolute().parent.parent


# OS type
def get_os():
    os_name = system()
    if os_name == "Windows":
        return "windows"
    if os_name in ("Darwin", "Linux"):
        return "nix"
    return "unknown"


if "OS_TYPE" in cli_vars:
    defaults["OS_TYPE"] = cli_vars["OS_TYPE"]
else:
    defaults["OS_TYPE"] = get_os()


########################################################
## Analysis settings (committed constants, never read from .env)
########################################################
# These change what is computed, so they live here and are under version
# control. ``config()`` raises if any of them is set in ``.env`` or the
# environment. Override one for a single run on the command line, e.g.
# ``python src/forecast_oos.py --BBT_NO_LOOKAHEAD=False``.
ANALYSIS_SETTINGS = {
    # Sample window: first and last forecast origin (YYYY-MM). With 12-month
    # holding periods, returns are realized through BBT_SAMPLE_END + 12
    # months. The paper's last origin is 2017-12 (returns through 2018-12).
    "BBT_SAMPLE_START": "1971-08",
    "BBT_SAMPLE_END": "2017-12",
    # First out-of-sample forecast origin
    "BBT_OOS_START": "1989-01",
    # Zero-coupon yields: "liu_wu" (as in the paper) or "gsw" (robustness)
    "BBT_YIELD_SOURCE": "liu_wu",
    # Months between hyperparameter searches
    "BBT_HYPER_FREQ": 48,
    # Networks trained per model (nMC) and best networks averaged (nAvg).
    # The paper uses 100 and 10; we use 20 and 5 to keep training feasible
    # (21 networks x 348-432 origins x 3 forecast sets). Every committed
    # forecast set in data_manual/forecasts/ was made with these values.
    "BBT_NN_NMC": 20,
    "BBT_NN_NAVG": 5,
    # True: training window ends 12 months before the origin (corrigendum).
    # False: the original paper's look-ahead training window.
    "BBT_NO_LOOKAHEAD": True,
    # Multiplier on the network targets (1 = percent returns, 0.01 = decimal)
    "BBT_NN_TARGET_SCALE": 1.0,
    # Which sample window to run: "paper" (the replication, through 2017-12) or
    # "extended" (the post-publication extension, see SAMPLES). "paper" is the
    # default and its files keep their original names; the extension writes
    # every file with an ``_ext`` suffix so that it never overwrites them.
    # Select the extension with ``--BBT_SAMPLE=extended`` on the command line.
    "BBT_SAMPLE": "paper",
    # Extension: credit-stress flag (issue #13). A month is flagged when the
    # change in the Baa-Treasury spread over the last CRISIS_CHANGE_MONTHS
    # months is above the CRISIS_THRESHOLD_QUANTILE quantile of every such
    # change up to that month. No flag is given until CRISIS_MIN_HISTORY_MONTHS
    # changes exist. Fixed before running #14 and #15; see
    # docs_src/CRISIS_PREREG.md.
    "CRISIS_CHANGE_MONTHS": 3,
    "CRISIS_THRESHOLD_QUANTILE": 0.90,
    "CRISIS_MIN_HISTORY_MONTHS": 120,
    # Robustness splits for Test 1 (#14), from 1990: months with VIX above
    # CRISIS_VIX_LEVEL, and the safe-haven score (rolling correlation of
    # monthly changes in VIX and the 10-year yield). A month is in the
    # safe-haven regime when the score is below SAFE_HAVEN_CUTOFF.
    "CRISIS_VIX_LEVEL": 30.0,
    "SAFE_HAVEN_WINDOW_MONTHS": 36,
    "SAFE_HAVEN_CUTOFF": 0.0,
}

# Sample windows. ``end`` is the last forecast origin; with 12-month holding
# periods the returns are realized 12 months later. ``suffix`` is appended to
# every dataset, forecast, and output file name of that sample.
#
# The extension ends at 2024-12 because the Liu-Wu yields end in 2025-12, so
# 2024-12 is the last origin whose 12-month return is observed. Macro series
# that have gaps inside the window are dropped (see ``build_dataset``), so the
# extended panel can have fewer series than the paper's: MZMSL, discontinued in
# 2021-02, is dropped from the extension.
SAMPLES = {
    "paper": {"end": ANALYSIS_SETTINGS["BBT_SAMPLE_END"], "suffix": ""},
    "extended": {"end": "2024-12", "suffix": "_ext"},
}
_sample = cli_vars.get("BBT_SAMPLE", ANALYSIS_SETTINGS["BBT_SAMPLE"])
if _sample not in SAMPLES:
    raise ValueError(
        f"BBT_SAMPLE must be one of {sorted(SAMPLES)}, not {_sample!r}"
    )
# Derived from BBT_SAMPLE: the window end and the file-name suffix. They follow
# the selected sample; an explicit ``--BBT_SAMPLE_END=...`` still wins.
DERIVED_SETTINGS = {
    "BBT_SAMPLE_END": SAMPLES[_sample]["end"],
    "BBT_SAMPLE_SUFFIX": SAMPLES[_sample]["suffix"],
}

# Names that must never come from the environment. START_DATE and END_DATE are
# the course template's names for a data window; this project's window is
# BBT_SAMPLE_START / BBT_SAMPLE_END.
NOT_FROM_ENV = set(ANALYSIS_SETTINGS) | set(DERIVED_SETTINGS) | {"START_DATE", "END_DATE"}
defaults.update(ANALYSIS_SETTINGS)
defaults.update(DERIVED_SETTINGS)


## File paths
def if_relative_make_abs(path):
    """If a relative path is given, make it absolute, assuming
    that it is relative to the project root directory (BASE_DIR)

    Example
    -------
    ```
    >>> if_relative_make_abs(Path("_data")) == defaults["BASE_DIR"].resolve() / "_data"
    True
    >>> p = Path(__file__).absolute()
    >>> if_relative_make_abs(p) == p.resolve()
    True
    """
    path = Path(path)
    if path.is_absolute():
        abs_path = path.resolve()
    else:
        abs_path = (defaults["BASE_DIR"] / path).resolve()
    return abs_path


defaults = {
    "DATA_DIR": if_relative_make_abs(Path("_data")),
    "MANUAL_DATA_DIR": if_relative_make_abs(Path("data_manual")),
    "OUTPUT_DIR": if_relative_make_abs(Path("_output")),
    **defaults,
}


def config(
    var_name,
    default=None,
    cast=None,
    settings_py_defaults=defaults,
    cli_vars=cli_vars,
    convert_dir_vars_to_abs_path=True,
):
    """Config defines a variable that can be used in the project. The definition of variables follows
    an order of precedence:
    1. Command line arguments
    2. Environment variables (raises for names in NOT_FROM_ENV)
    3. Settings.py file
    4. Defaults defined in-line in the local file
    5. Error
    """

    # 1. Command line arguments (highest priority)
    if var_name in cli_vars and cli_vars[var_name] is not None:
        value = cli_vars[var_name]
        # Apply cast if provided
        if cast is not None:
            value = cast(value)
        if "DIR" in var_name and convert_dir_vars_to_abs_path:
            value = if_relative_make_abs(Path(value))
        return value

    # 2. Environment variables through decouple
    # Use decouple but with a sentinel default to detect if it was found
    env_sentinel = object()
    env_value = _config(var_name, default=env_sentinel)
    if env_value is not env_sentinel and var_name in NOT_FROM_ENV:
        raise ValueError(
            f"'{var_name}' changes what the pipeline computes, so it must not be "
            f"set in .env or the environment. Remove it there; the committed "
            f"value is in src/settings.py (ANALYSIS_SETTINGS). For a one-off "
            f"run, pass --{var_name}=value on the command line."
        )
    if env_value is not env_sentinel:
        # Found in environment
        if cast is not None:
            env_value = cast(env_value)
        if "DIR" in var_name and convert_dir_vars_to_abs_path:
            env_value = if_relative_make_abs(Path(env_value))
        return env_value

    # 3. Settings.py defaults dictionary
    if var_name in defaults:
        default_value = defaults[var_name]
        # If default_value is directly usable (not a dict with metadata)
        if cast is not None:
            default_value = cast(default_value)
        return default_value

    # 4. Use the default value provided in the local file. Error if not found
    try:
        if cast is None:
            # decouple treats cast=None as a callable; omit it to get the raw value
            return _config(var_name, default=default)
        return _config(var_name, default=default, cast=cast)
    except Exception as e:
        raise ValueError(
            f"Configuration variable '{var_name}' is not defined. "
            f"Please set it via:\n"
            f"  1. Command line: --{var_name}=value\n"
            f"  2. Environment variable: export {var_name}=value\n"
            f"  3. .env file: {var_name}=value\n"
            f"Original error: {e}"
        ) from e


def create_directories():
    config("DATA_DIR").mkdir(parents=True, exist_ok=True)
    config("OUTPUT_DIR").mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    create_directories()
