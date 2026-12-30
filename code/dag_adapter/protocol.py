"""R1 shared protocol access.

Reuses the frozen Protocol-C-Aligned loader implemented in P38.0 without
duplicating it: the module is loaded by file path so the two `baseline_adapters`
packages can never shadow each other.
"""
import importlib.util
import sys
from pathlib import Path

from .paths import R1_ROOT, R1_REPO_ROOT as _R1_REPO_ROOT, REPO_ROOT as _REPO_ROOT
_P38_0 = R1_ROOT.parent
FROZEN_PY = Path(__file__).resolve().parent / "frozen_protocol.py"

_spec = importlib.util.spec_from_file_location("p38_frozen_protocol", FROZEN_PY)
fp = importlib.util.module_from_spec(_spec)
sys.modules["p38_frozen_protocol"] = fp
_spec.loader.exec_module(fp)

load_frozen = fp.load_frozen
make_batch = fp.make_batch
evaluate_physical = fp.evaluate_physical
verify_frozen = fp.verify_frozen
EXPECTED = fp.EXPECTED
R1_REPO_ROOT = _R1_REPO_ROOT
REPO_ROOT = _REPO_ROOT

HISTORY = 24
HORIZON = 24


def dataset_shape(dataset):
    spec = EXPECTED[dataset]
    return spec["nodes"], spec["channels"]


def batch_list(frozen, anchors, batch_size, device, dataset):
    for i in range(0, len(anchors), batch_size):
        yield make_batch(frozen["data"], anchors[i:i + batch_size],
                         frozen["scaler"], device=device, dataset=dataset)
