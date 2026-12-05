"""pytest start-up: runs before any test module imports numpy or torch."""

import os
import sys

# See the same setting in dodo.py. conda-forge's MKL on Windows can load an
# OpenMP runtime that is too old for it, which crashes numpy.linalg and then
# blocks `import torch`. Sequential MKL avoids both.
if sys.platform == "win32":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
