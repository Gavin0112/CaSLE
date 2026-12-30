"""Fail-closed Train/Val, source, and epsilon checks before formal training."""
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.calibrate_epsilon import calibrate
from src.data import Y_OFF, load_dataset


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def verify_training_inputs(data_root, dataset, model, package_root, official_root=None):
    package_root, data_root = Path(package_root), Path(data_root)
    lock = json.loads((package_root / "manifests/DATA_LOCK.json").read_text())[dataset]
    sources = json.loads((package_root / "manifests/MODEL_SOURCE_HASHES.json").read_text())
    for item in sources.values():
        if sha(package_root / item["path"]) != item["sha256"]:
            raise ValueError(f"model/data source hash mismatch: {item['path']}")
    folder = data_root / dataset
    for name, key in (("trainval.npy", "trainval_sha256"),
                      ("idx_train.npy", "idx_train_sha256"), ("idx_val.npy", "idx_val_sha256")):
        if sha(folder / name) != lock[key]:
            raise ValueError(f"{dataset}/{name} hash mismatch")
    metadata = json.loads((folder / "metadata.json").read_text())
    for key, expected in (("dataset", dataset), ("source_his_sha256", lock["source_his_sha256"]),
                          ("source_adj_sha256", lock["source_adj_sha256"]),
                          ("trainval_sha256", lock["trainval_sha256"]),
                          ("prefix_length", lock["prefix_length"]),
                          ("train_windows", lock["train_windows"]),
                          ("val_windows", lock["val_windows"]),
                          ("target_scaler", lock["train_only_scaler"])):
        if metadata.get(key) != expected:
            raise ValueError(f"{dataset}/metadata.json field mismatch: {key}")
    if official_root is not None:
        source = Path(official_root) / lock["server_source_path_relative_to_official_root"]
        if sha(source) != lock["source_his_sha256"]:
            raise ValueError(f"{dataset} official his.npz hash mismatch")
        adjacency = source.parents[2] / "adj_mx.npy"
        if sha(adjacency) != lock["source_adj_sha256"]:
            raise ValueError(f"{dataset} official adjacency hash mismatch")
    data, train, val, scaler = load_dataset(data_root, dataset)
    if np.intersect1d((train[:, None] + Y_OFF).ravel(), (val[:, None] + Y_OFF).ravel()).size:
        raise ValueError("Train/Val target timestamps overlap")
    if len(train) != lock["train_windows"] or len(val) != lock["val_windows"]:
        raise ValueError("window count mismatch")
    if scaler != lock["train_only_scaler"]:
        raise ValueError("Train-only target scaler mismatch")
    epsilon_result = None
    if model == "sqrnet_v300":
        epsilon_result = calibrate(data_root, dataset, check_forward=True)
        eps_lock = json.loads((package_root / "manifests/EPSILON_FINAL_LOCK.json").read_text())[dataset]
        if abs(epsilon_result["eps_raw"] - eps_lock["eps_raw"]) > 1e-6:
            raise ValueError("physical epsilon q05 mismatch")
        if abs(epsilon_result["eps_normalized"] - eps_lock["eps_normalized"]) > 1e-8:
            raise ValueError("model-space epsilon q05 mismatch")
        if epsilon_result["path_difference"] > 1e-10:
            raise ValueError("physical and model-space epsilon paths disagree")
        if epsilon_result["forward"]["history_project_target_max_abs"] > 1e-6:
            raise ValueError("forward LDA epsilon hook mismatch")
    return {"dataset": dataset, "model": model, "train_windows": len(train), "val_windows": len(val),
            "source_his_hash_verified": official_root is not None,
            "prepared_hash_verified": True, "scaler_verified": True,
            "target_timestamp_overlap": 0, "epsilon": epsilon_result}
