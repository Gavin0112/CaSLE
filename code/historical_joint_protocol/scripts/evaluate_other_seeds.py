"""Future-only, explicitly gated single-checkpoint Test evaluation. Do not run during packaging."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.preflight import sha
from scripts.train import make_model
from src.data import X_OFF, Y_OFF
from src.metric_coverage import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-test-after-training-freeze", action="store_true", required=True)
    parser.add_argument("--dataset", choices=("knowair", "ccaq"), required=True)
    parser.add_argument("--model", choices=("cauair", "sqrnet_v300"), required=True)
    parser.add_argument("--official-root", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--infer-batch", type=int, default=32)
    args = parser.parse_args()
    if not args.allow_test_after_training_freeze:
        raise ValueError("explicit Test permission flag required")
    run_dir = Path(args.run_dir)
    cfg = json.loads((run_dir / "config_resolved.json").read_text())
    summary = json.loads((run_dir / "summary.json").read_text())
    if cfg["dataset"] != args.dataset or cfg["model"] != args.model or cfg["seed"] not in (42, 2026, 3407):
        raise ValueError("run identity mismatch")
    if summary["best_epoch"] < 1:
        raise ValueError("no Val-selected checkpoint")
    ckpt = run_dir / "checkpoints/best_val_mae.pt"
    data_lock = json.loads((ROOT / "manifests/DATA_LOCK.json").read_text())[args.dataset]
    index_lock = json.loads((ROOT / "manifests/TEST_INDEX_LOCK.json").read_text())[args.dataset]
    source = Path(args.official_root) / data_lock["server_source_path_relative_to_official_root"]
    index = source.with_name("idx_test.npy")
    if sha(source) != data_lock["source_his_sha256"] or sha(index) != index_lock["index_sha256"]:
        raise ValueError("Test source/index hash mismatch")
    anchors = np.load(index).reshape(-1)
    if len(anchors) != index_lock["full_count"]:
        raise ValueError("Test index count mismatch")
    with np.load(source) as archive:
        data = archive["data"].astype(np.float32)
        source_mean, source_std = float(archive["mean"]), float(archive["std"])
    scaler = data_lock["train_only_scaler"]
    physical = data[..., 0] * source_std + source_mean
    data[..., 0] = (physical - scaler["mean"]) / scaler["std"]
    del physical
    model = make_model(args.dataset, args.model, 42).to(args.device).eval()
    model.load_state_dict(torch.load(ckpt, map_location=args.device, weights_only=True), strict=True)
    pred_rows, truth_rows = [], []
    with torch.inference_mode():
        for start in range(0, len(anchors), args.infer_batch):
            ix = anchors[start:start + args.infer_batch]
            hist = np.ascontiguousarray(data[ix[:, None] + X_OFF])
            future = np.ascontiguousarray(data[ix[:, None] + Y_OFF])
            x = torch.from_numpy(hist).to(args.device)
            cov = torch.from_numpy(future[..., 1:]).to(args.device)
            pred = model(x, cov).squeeze(-1).cpu().numpy() * scaler["std"] + scaler["mean"]
            truth = future[..., 0] * scaler["std"] + scaler["mean"]
            pred_rows.append(pred.astype(np.float32))
            truth_rows.append(truth.astype(np.float32))
    pred, truth = np.concatenate(pred_rows), np.concatenate(truth_rows)
    metrics = evaluate(pred, truth, batch_size=64)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "same_checkpoint_full_test_predictions.npz", pred=pred, truth=truth, anchors=anchors)
    result = {"dataset": args.dataset, "model": args.model, "seed": cfg["seed"],
              "best_epoch_selected_only_on_val": summary["best_epoch"], "checkpoint_sha256": sha(ckpt),
              "source_sha256": data_lock["source_his_sha256"], "test_index_sha256": index_lock["index_sha256"],
              "horizon_hours": 72 if args.dataset == "knowair" else 24,
              "metrics_from_one_prediction_array": metrics}
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "full_windows": len(pred), "best_epoch": summary["best_epoch"]}))


if __name__ == "__main__":
    main()
