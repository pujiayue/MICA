#!/usr/bin/env python3
import sys
import types
from importlib.machinery import ModuleSpec

import numpy as np

if not hasattr(np, "long"):
    np.long = np.int_
if not hasattr(np, "ulong"):
    np.ulong = np.uint

try:
    from scipy.optimize import linear_sum_assignment as _linear_sum_assignment  # noqa: F401
except Exception:
    scipy = types.ModuleType("scipy")
    optimize = types.ModuleType("scipy.optimize")
    scipy.__spec__ = ModuleSpec("scipy", loader=None)
    optimize.__spec__ = ModuleSpec("scipy.optimize", loader=None)

    def linear_sum_assignment(*args, **kwargs):
        raise ImportError("scipy.optimize.linear_sum_assignment is unavailable in this vLLM service")

    optimize.linear_sum_assignment = linear_sum_assignment
    scipy.optimize = optimize
    sys.modules["scipy"] = scipy
    sys.modules["scipy.optimize"] = optimize

sklearn = types.ModuleType("sklearn")
metrics = types.ModuleType("sklearn.metrics")
sklearn.__spec__ = ModuleSpec("sklearn", loader=None)
metrics.__spec__ = ModuleSpec("sklearn.metrics", loader=None)

def roc_curve(*args, **kwargs):
    raise ImportError("sklearn.metrics.roc_curve is unavailable in this vLLM service")

metrics.roc_curve = roc_curve
sklearn.metrics = metrics
sys.modules["sklearn"] = sklearn
sys.modules["sklearn.metrics"] = metrics

from vllm.entrypoints.cli.main import main

if __name__ == "__main__":
    sys.exit(main())
