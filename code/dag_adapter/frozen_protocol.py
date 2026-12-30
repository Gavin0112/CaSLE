"""P38 read-only access layer for the frozen Protocol-C-Aligned data.

This module never loads Test targets. It reads the P36-prepared Train/Val
arrays (hash-verified against P36 manifests/DATA_LOCK.json) and exposes a
unified input interface:

    hist      [B, 24, N, C]    historical all-channel window (normalized)
    fut_cov   [B, 24, N, C-1]  legal future non-target covariates (normalized)
    target    [B, 24, N, 1]    future PM2.5 in physical ug/m3
    last_obs  [B, N, 1]        last historical PM2.5 in physical ug/m3

Metrics are taken from the P36 evaluator modules themselves (hash-verified),
so every baseline is scored with exactly the CauAir/V30 aggregation rule.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
P38_ROOT = HERE.parent

DEFAULT_DATA_ROOT = "/root/gpufree-data/lost+found/AirForecast-TPF/data"
DEFAULT_OFFICIAL_ROOT = "/root/gpufree-data/lost+found/AirForecast-TPF/src_raw/CauAir_official"
P36_ROOT = Path("/root/gpufree-data/lost+found/SQRNet_V30_Aligned_Server_Code_P36")

# Frozen from P36 manifests/DATA_LOCK.json; any mismatch aborts.
EXPECTED = {
    "knowair": {
        "trainval_sha256": "46eb04cfaa20b261c2628bf45c4d40092445be640154e6be6b81420a37e71d66",
        "idx_train_sha256": "93173cde0f592530d9e9c6246a4aaf9cf04ad0305afe344ef349f4493a71c6ac",
        "idx_val_sha256": "24d2f1f3622cf04025219555a11ff69906807b3a3ad15dbb5867f0a7ca547d73",
        "nodes": 184, "channels": 13, "step_hours": 3, "tod": 8,
        "train_windows": 6962, "val_windows": 2305,
        "scaler": {"mean": 57.300297133499164, "std": 49.15580617258201},
    },
    "ccaq": {
        "trainval_sha256": "996005690d79eecc983e201ec42d553dd82840975033821c729e3d354199fb0d",
        "idx_train_sha256": "4741a89cdf5e9141021f938bb6155e6da7b65686879b3ca074834eb2577d0727",
        "idx_val_sha256": "3483efedef41b0a9548f5472f64b25c258b10f0162a6ab1d6fc676612f45f102",
        "nodes": 209, "channels": 10, "step_hours": 1, "tod": 24,
        "train_windows": 12173, "val_windows": 4042,
        "scaler": {"mean": 70.90641841361327, "std": 47.93137872653378},
    },
}

P36_METRIC_FILES = {
    "src/utils/metrics.py": "a1ee3e5cbf619d49c17da0edb51a8067a9c9316c77927c9dd26547cbc8eda995",
    "src/metric_coverage.py": None,
}

X_OFF = np.arange(-23, 1)
Y_OFF = np.arange(1, 25)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _data_root(data_root=None):
    return Path(data_root or os.environ.get("P38_DATA_ROOT", DEFAULT_DATA_ROOT))


def verify_frozen(dataset, data_root=None):
    root = _data_root(data_root) / dataset
    spec = EXPECTED[dataset]
    checks = {}
    for name, key in (("trainval.npy", "trainval_sha256"),
                      ("idx_train.npy", "idx_train_sha256"),
                      ("idx_val.npy", "idx_val_sha256")):
        actual = sha256(root / name)
        if actual != spec[key]:
            raise ValueError(f"{dataset}/{name} SHA-256 mismatch: {actual}")
        checks[name] = actual
    meta = json.loads((root / "metadata.json").read_text())
    if meta["train_windows"] != spec["train_windows"] or meta["val_windows"] != spec["val_windows"]:
        raise ValueError(f"{dataset}: window count mismatch")
    if meta["target_scaler"]["mean"] != spec["scaler"]["mean"] or \
            meta["target_scaler"]["std"] != spec["scaler"]["std"]:
        raise ValueError(f"{dataset}: train-only scaler mismatch")
    return checks


def load_frozen(dataset, data_root=None, verify=True):
    """Load Train/Val-only arrays for one dataset."""
    spec = EXPECTED[dataset]
    root = _data_root(data_root) / dataset
    checks = verify_frozen(dataset, data_root) if verify else {}
    data = np.load(root / "trainval.npy", mmap_mode="r")
    if data.shape[1:] != (spec["nodes"], spec["channels"]):
        raise ValueError(f"{dataset}: unexpected data shape {data.shape}")
    train = np.load(root / "idx_train.npy").reshape(-1)
    val = np.load(root / "idx_val.npy").reshape(-1)
    if len(train) != spec["train_windows"] or len(val) != spec["val_windows"]:
        raise ValueError(f"{dataset}: index length mismatch")
    adjacency = np.load(root / "adjacency.npy")
    scaler = dict(spec["scaler"])
    if np.intersect1d((train[:, None] + Y_OFF).ravel(), (val[:, None] + Y_OFF).ravel()).size:
        raise ValueError(f"{dataset}: Train/Val target overlap")
    return dict(dataset=dataset, data=data, train=train, val=val, adjacency=adjacency,
                scaler=scaler, spec=spec, hashes=checks)


def make_batch(data, anchors, scaler, device="cpu", dataset=None):
    """One unified batch; target/last_obs are restored to physical ug/m3."""
    hist = np.asarray(data[anchors[:, None] + X_OFF], dtype=np.float32)
    fut = np.asarray(data[anchors[:, None] + Y_OFF], dtype=np.float32)
    t = torch.from_numpy(np.ascontiguousarray(hist)).to(device)
    target_norm = torch.from_numpy(np.ascontiguousarray(fut[..., 0:1])).to(device)
    fut_cov = torch.from_numpy(np.ascontiguousarray(fut[..., 1:])).to(device)
    mean, std = float(scaler["mean"]), float(scaler["std"])
    return dict(hist=t, fut_cov=fut_cov, target=target_norm * std + mean,
                last_obs=(t[:, -1, :, 0:1] * std + mean),
                anchors=torch.from_numpy(np.asarray(anchors)).long(),
                dataset=dataset)


def time_features(anchors, dataset, offset_start=1, length=24):
    """Fraction-of-day and day-of-week for the target horizon (index-derived only)."""
    spec = EXPECTED[dataset]
    steps_per_day = spec["tod"]
    pos = anchors[:, None] + np.arange(offset_start, offset_start + length)[None, :]
    return ((pos % steps_per_day) / steps_per_day).astype(np.float32), \
           ((pos // steps_per_day) % 7).astype(np.float32)


def time_features_history(anchors, dataset, length=24):
    spec = EXPECTED[dataset]
    steps_per_day = spec["tod"]
    pos = anchors[:, None] + np.arange(-(length - 1), 1)[None, :]
    return ((pos % steps_per_day) / steps_per_day).astype(np.float32), \
           ((pos // steps_per_day) % 7).astype(np.float32)


_METRICS = None
_EVALUATOR = None


def _load_p36_metrics():
    global _METRICS, _EVALUATOR
    if _METRICS is not None:
        return _METRICS, _EVALUATOR
    for rel, expected in P36_METRIC_FILES.items():
        if not (P36_ROOT / rel).is_file():
            raise FileNotFoundError(P36_ROOT / rel)
        if expected is not None and sha256(P36_ROOT / rel) != expected:
            raise ValueError(f"P36 frozen source changed: {rel}")
    if str(P36_ROOT) not in sys.path:
        sys.path.insert(0, str(P36_ROOT))
    import importlib
    _METRICS = importlib.import_module("src.utils.metrics")
    _EVALUATOR = importlib.import_module("src.metric_coverage")
    return _METRICS, _EVALUATOR


def evaluate_physical(pred, truth, batch_size=64):
    """Same call the P36 Test evaluator uses; arrays are [windows, 24, stations]."""
    _, evaluator = _load_p36_metrics()
    return evaluator.evaluate(pred, truth, batch_size=batch_size)


def official_scores_physical(pred, truth, batch_size=64):
    """Official loader-truncated CauAir aggregation (the Val checkpoint rule)."""
    metrics, _ = _load_p36_metrics()
    n = len(pred) // batch_size * batch_size
    p = torch.from_numpy(np.asarray(pred[:n]))
    y = torch.from_numpy(np.asarray(truth[:n]))
    null = y.min() if y.min() < 1 else torch.tensor(0., dtype=y.dtype)
    mae, mape, rmse = metrics.compute_all_metrics(p, y, null)
    return {"MAE": float(mae), "RMSE": float(rmse), "MAPE_percent": float(mape) * 100,
            "scored_windows": n}


def masked_mae_physical(pred, truth):
    metrics, _ = _load_p36_metrics()
    null = truth.min() if truth.min() < 1 else torch.tensor(0., device=truth.device, dtype=truth.dtype)
    return metrics.masked_mae(pred, truth, null)
