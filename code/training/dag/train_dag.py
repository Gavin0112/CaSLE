#!/usr/bin/env python3
"""P39.6 DAG under P39.0-R2 official perturbation protocol (KnowAir/CCAQ, 3 seeds).

Strict P39.0-R2 data/protocol:
  - official his.npz, official splits, full-data scaler
  - official loader drop_last semantics (per-model batch size 2; eval official
    loader uses 64-window truncation as in P39.0/P38)
  - future weather covariates (exclude last two time channels) get multiplicative
    Gaussian noise sigma=0.025, clipped +/-0.05
  - Train dynamic per epoch/window; Val/Test fixed per window; RNG keyed by
    (seed, stream, ... , 0x39), independent of batch partition/model
  - select best checkpoint on noisy official Val pooled masked MAE
  - report noisy/clean Test, full and official-loader coverage

P38 DAG model/training config is kept (batch=2, epochs=50, patience=5,
lr=0.001, wd=0, dag_type3 gamma=0.9, aux causality loss beta=0.1, arch).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/root/gpufree-data/lost+found')
BASE = ROOT / 'P39_6_Baseline_Perturbation_Comparison'
P38_CODE = ROOT / 'P38_1_Final_Baseline_Comparison' / 'baseline_code'
P36_ROOT = ROOT / 'SQRNet_V30_Aligned_Server_Code_P36'
P39_0 = ROOT / 'P39_0_CauAir_Original_Protocol'
P39_2 = ROOT / 'P39_2_Multiseed_Significance'
P38_ADAPTER = P38_CODE / 'adapters' / 'dag.py'
DAG_MODEL_SRC = ROOT / 'P38_0_Baseline_Reproduction_Preparation' / 'P38_0_R1_Directed_Baseline_Preparation' / 'official_repositories' / 'DAG' / 'ts_benchmark' / 'baselines' / 'dag' / 'models' / 'dag_model.py'
TEST_INDEX_LOCK = ROOT / 'SQRNet_V30_Aligned_Server_Code_P36' / 'manifests' / 'TEST_INDEX_LOCK.json'
OFFICIAL_IDX = ROOT / 'AirForecast-TPF' / 'deployment_audit' / 'P8_2_1_Paper_Protocol_Audit' / 'official_cauair_ref' / 'idx'
sys.path.insert(0, str(P38_CODE))
sys.path.insert(0, str(P36_ROOT))

from adapters.dag import DAGAdapter  # noqa: E402
from src.utils.metrics import compute_all_metrics, masked_mae, masked_rmse, masked_mape  # noqa: E402

DATASETS = {
    'knowair': {
        'name': 'KnowAir',
        'his': ROOT / 'AirForecast-TPF/src_raw/CauAir_official/data_knowair/24_24/all/his.npz',
        'idx_prefix': 'data_knowair', 'nodes': 184, 'features': 13, 'input_dim': 13,
        'step_hours': 3,
    },
    'ccaq': {
        'name': 'CCAQ',
        'his': ROOT / 'AirForecast-TPF/src_raw/CauAir_official/datagagnn/24_24/all/his.npz',
        'idx_prefix': 'datagagnn', 'nodes': 209, 'features': 10, 'input_dim': 10,
        'step_hours': 1,
    },
}
SEQ_LEN = 24
HORIZON = 24
NOISE_SIGMA = 0.025
NOISE_CLIP = 0.05
# P38 DAG config (kept)
DAG_CFG = {
    'batch': 2,
    'epochs': 50,
    'patience': 5,
    'min_delta': 0.0,
    'lr': 0.001,
    'weight_decay': 0.0,
    'scheduler': {'type': 'dag_type3', 'gamma': 0.9},
    'grad_clip': None,
    'val_batch': 16,
    'loss': {'type': 'masked_mae_normalized', 'aux_causality': True, 'beta': 0.1},
    'arch': {'d_model': 64, 'd_ff': 128, 'n_heads': 4, 'e_layers': 1,
             'dropout': 0.0, 'patch_len': 8, 'stride': 8},
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def rel_or_abs(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False


class OfficialOrderLoader:
    """Replicates P39.0/P39.2 official IndexedDataLoader shuffle/drop_last order."""
    def __init__(self, data, idx, bs, input_dim):
        self.data = data
        self.idx = idx.copy()
        self.orig_idx = idx.copy()
        self.anchor_to_pos = {int(a): i for i, a in enumerate(self.orig_idx)}
        self.size = len(idx)
        self.bs = bs
        self.num_batch = int(self.size // bs)
        self.input_dim = input_dim

    def shuffle(self):
        perm = np.random.permutation(self.size)
        self.idx = self.idx[perm]

    def batches(self):
        for bi in range(self.num_batch):
            anchors = self.idx[bi * self.bs:(bi + 1) * self.bs]
            X, Y = build_batch(self.data, anchors, self.input_dim)
            positions = np.array([self.anchor_to_pos[int(a)] for a in anchors], dtype=np.int64)
            yield bi, anchors, positions, X, Y


def make_rng(seed, stream, *keys):
    return np.random.default_rng(
        np.random.SeedSequence([int(seed), int(stream)] + [int(k) for k in keys] + [0x39]))


def weather_noise(rng, shape):
    d = rng.standard_normal(shape, dtype=np.float32) * np.float32(NOISE_SIGMA)
    np.clip(d, -NOISE_CLIP, NOISE_CLIP, out=d)
    return d


def train_noise_batch(zf, positions, epoch, seed):
    B, T, N, C = zf.shape
    Cw = C - 2
    delta = np.zeros_like(zf, dtype=np.float32)
    for j, pos in enumerate(positions):
        rng = make_rng(seed, 1, int(epoch), int(pos))
        delta[j, ..., :Cw] = weather_noise(rng, (T, N, Cw))
    return (zf * (np.float32(1.0) + delta)).astype(np.float32)


def fixed_noise_array(n_windows, T, N, C, split, seed):
    Cw = C - 2
    out = np.zeros((n_windows, T, N, C), dtype=np.float32)
    split_id = 2 if split == 'val' else 3
    for pos in range(n_windows):
        rng = make_rng(seed, split_id, pos)
        out[pos, ..., :Cw] = weather_noise(rng, (T, N, Cw))
    return out


def apply_fixed_noise(zf, positions, noise_arr):
    return (zf * (np.float32(1.0) + noise_arr[positions])).astype(np.float32)


def build_batch(data, anchors, input_dim):
    x_off = np.arange(-23, 1, 1)
    y_off = np.arange(1, 25, 1)
    X = data[anchors[:, None] + x_off[None, :], :, :min(data.shape[-1], input_dim)].astype(np.float32)
    Y = data[anchors[:, None] + y_off[None, :], :, :min(data.shape[-1], input_dim)].astype(np.float32)
    return X, Y


def dag_batch_from_arrays(X, Y, mean, std, device, fut_noisy=None):
    hist = torch.from_numpy(X).to(device)
    fut_cov_np = Y[..., 1:].copy() if fut_noisy is None else fut_noisy
    target_norm = torch.from_numpy(Y[..., 0:1]).to(device)
    return {
        'hist': hist,
        'fut_cov': torch.from_numpy(np.ascontiguousarray(fut_cov_np)).to(device),
        'target': target_norm * std + mean,
        'last_obs': hist[:, -1, :, 0:1] * std + mean,
        'anchors': torch.from_numpy(np.arange(len(X), dtype=np.int64)),
    }


def masked_mae_normalized(pred, target_phys, mean, std):
    tgt = (target_phys - mean) / std
    mask = (target_phys > 1e-3).float()
    diff = (pred - tgt).abs() * mask
    return diff.sum() / mask.sum().clamp_min(1.0)


def compute_metrics_np(pred, truth):
    """Official metric definitions; pred/truth [N,24,Nstation] physical."""
    mask_value = 0.0
    if truth.min() < 1:
        mask_value = float(truth.min())
    mask_t = torch.tensor(mask_value, dtype=torch.float32)
    p = torch.from_numpy(np.asarray(pred, dtype=np.float32))
    y = torch.from_numpy(np.asarray(truth, dtype=np.float32))
    horizon_metrics = []
    for h in range(p.shape[1]):
        mae, mape, rmse = compute_all_metrics(p[:, h, :], y[:, h, :], mask_t)
        horizon_metrics.append({'horizon': h + 1, 'MAE': float(mae),
                                'RMSE': float(rmse), 'MAPE_pct': float(mape) * 100.0})
    pooled = {
        'MAE': float(masked_mae(p, y, mask_t).item()),
        'RMSE': float(masked_rmse(p, y, mask_t).item()),
        'MAPE_pct': float(masked_mape(p, y, mask_t).item()) * 100.0,
    }
    ha = {
        'MAE_HA': float(np.mean([h['MAE'] for h in horizon_metrics])),
        'RMSE_HA': float(np.mean([h['RMSE'] for h in horizon_metrics])),
        'MAPE_HA_pct': float(np.mean([h['MAPE_pct'] for h in horizon_metrics])),
    }
    return {'mask_value': float(mask_value), 'HA': ha, 'pooled': pooled, 'horizons': horizon_metrics}


@torch.no_grad()
def evaluate_arrays(net, data, idx, input_dim, mean, std, device, noise_arr, noise_mode,
                    full, eval_bs=16, official_trunc=64):
    net.eval()
    n = len(idx) if full else (len(idx) // official_trunc) * official_trunc
    anchors_all = idx[:n]
    preds, truths = [], []
    with torch.inference_mode():
        for start in range(0, n, eval_bs):
            anchors = anchors_all[start:start + eval_bs]
            X, Y = build_batch(data, anchors, input_dim)
            fut = Y[..., 1:].copy()
            if noise_mode == 'noisy':
                fut = apply_fixed_noise(fut, np.arange(start, start + len(anchors)), noise_arr)
            batch = dag_batch_from_arrays(X, Y, mean, std, device, fut_noisy=fut)
            pred = DAGAdapter.forward(net, batch)
            pred_phys = pred * std + mean
            label_phys = torch.from_numpy(Y[..., 0:1]).to(device) * std + mean
            preds.append(pred_phys.squeeze(-1).cpu().numpy())
            truths.append(label_phys.squeeze(-1).cpu().numpy())
    return np.concatenate(preds), np.concatenate(truths), anchors_all


def compute_loss(net, batch, mean, std):
    pred = DAGAdapter.forward(net, batch)
    main = masked_mae_normalized(pred, batch['target'], mean, std)
    cl = getattr(net, '_p38_cl', None)
    aux = cl if (cl is not None and torch.is_tensor(cl)) else torch.zeros((), device=pred.device)
    return main + aux, main, aux


def reference_noise_shas(ds_key, seed):
    if seed == 42:
        cfg = json.load(open(P39_0 / 'runs' / ds_key / 'config.json', encoding='utf-8'))
        val_sha = cfg.get('noise', {}).get('val_fixed_noise_sha256')
        tm = P39_0 / 'runs' / ds_key / 'test_noise_manifest.json'
        test_sha = json.load(open(tm, encoding='utf-8')).get('sha256') if tm.exists() else None
        return val_sha, test_sha, 'P39.0-R2 CauAir seed42'
    cfg_path = P39_2 / 'runs' / ds_key / 'v30' / f'seed_{seed}' / 'config.json'
    cfg = json.load(open(cfg_path, encoding='utf-8')) if cfg_path.exists() else {}
    return (cfg.get('noise', {}).get('val_fixed_noise_sha256'),
            cfg.get('noise', {}).get('test_fixed_noise_sha256'),
            f'P39.2 V30 seed{seed}')


def cpu_model_name():
    try:
        with open('/proc/cpuinfo', encoding='utf-8') as f:
            for line in f:
                if line.lower().startswith('model name'):
                    return line.split(':', 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or 'unknown'


def collect_hardware(device_str, batch_size, val_batch):
    has_cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else None
    props = torch.cuda.get_device_properties(0) if has_cuda else None
    return {
        'phase': 'P39.6',
        'recorded_at': datetime.now().isoformat(timespec='seconds'),
        'hostname': platform.node(),
        'platform': platform.platform(),
        'python': sys.version.split()[0],
        'torch': torch.__version__,
        'torch_cuda_version': torch.version.cuda,
        'cudnn_version': torch.backends.cudnn.version(),
        'numpy': np.__version__,
        'cpu': {'logical_count': os.cpu_count(), 'model': cpu_model_name()},
        'gpu': {
            'requested_device': device_str,
            'device_count': torch.cuda.device_count() if has_cuda else 0,
            'device_name': gpu_name,
            'total_memory_MiB': float(props.total_memory / (2 ** 20)) if props is not None else None,
            'multi_gpu_used': False,
        },
        'precision': {
            'training': 'FP32; AMP off (no GradScaler/autocast)',
            'inference': 'FP32; torch.inference_mode; no autocast',
        },
        'batch': {'train': batch_size, 'val': val_batch, 'official_loader_truncation': 64},
        'timing': {
            'epoch_train_seconds': 'time.perf_counter with torch.cuda.synchronize at epoch start/end; includes batch construction/data transfer, forward/backward/optimizer, excludes validation',
            'step_update_ms': 'torch.cuda.synchronize + time.perf_counter around forward/backward/optimizer step',
            'peak_train_memory': 'torch.cuda.max_memory_allocated()/2**20',
            'latency_benchmark': 'not run in P39.6; only training and Test evaluation',
        },
    }


def verify_future_target_isolation(net, data, anchors, input_dim, mean, std, device):
    """Changing future target channel must not change DAG forward output."""
    X, Y = build_batch(data, anchors, input_dim)
    fut = Y[..., 1:].copy()
    batch1 = dag_batch_from_arrays(X, Y, mean, std, device, fut_noisy=fut)
    Y2 = Y.copy()
    Y2[..., 0] = 123.456
    fut2 = Y2[..., 1:].copy()
    batch2 = dag_batch_from_arrays(X, Y2, mean, std, device, fut_noisy=fut2)
    was_training = net.training
    net.eval()
    with torch.inference_mode():
        out1 = DAGAdapter.forward(net, batch1)
        out2 = DAGAdapter.forward(net, batch2)
    if was_training:
        net.train()
    return {
        'output_shape': list(out1.shape),
        'future_target_changed_max_abs': float(np.max(np.abs(Y2[..., 0] - Y[..., 0]))),
        'output_max_abs_diff': float((out1 - out2).abs().max()),
        'isolated': bool(float((out1 - out2).abs().max()) == 0.0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['knowair', 'ccaq'])
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out-dir', default='')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--max-epochs', type=int, default=0)
    ap.add_argument('--smoke-batches', type=int, default=0)
    ap.add_argument('--skip-test', action='store_true')
    args = ap.parse_args()
    ds_key = args.dataset
    ds = DATASETS[ds_key]
    seed = int(args.seed)
    out_dir = Path(args.out_dir) if args.out_dir else BASE / 'runs' / 'dag' / ds_key / f'seed_{seed}'
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'logs').mkdir(exist_ok=True)
    (out_dir / 'predictions').mkdir(exist_ok=True)
    log_f = open(out_dir / 'logs' / 'train.log', 'a')

    def log(msg):
        line = f'{datetime.now().isoformat(timespec="seconds")} {msg}'
        print(line, flush=True)
        log_f.write(line + '\n'); log_f.flush()

    set_seed(seed)
    torch.set_num_threads(3)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    z = np.load(ds['his'])
    data = z['data']
    mean = float(z['mean']); std = float(z['std'])
    mean_t = torch.tensor(mean, dtype=torch.float32, device=device)
    std_t = torch.tensor(std, dtype=torch.float32, device=device)
    idx_train = np.load(OFFICIAL_IDX / f"{ds['idx_prefix']}_idx_train.npy")
    idx_val = np.load(OFFICIAL_IDX / f"{ds['idx_prefix']}_idx_val.npy")
    idx_test = np.load(OFFICIAL_IDX / f"{ds['idx_prefix']}_idx_test.npy")

    epochs = int(args.max_epochs) if args.max_epochs else DAG_CFG['epochs']
    batch_size = int(DAG_CFG['batch'])
    val_batch = int(DAG_CFG['val_batch'])
    hardware = collect_hardware(args.device, batch_size, val_batch)
    (out_dir / 'hardware.json').write_text(json.dumps(hardware, ensure_ascii=False, indent=2), encoding='utf-8')
    log(f'P39.6 DAG start dataset={ds["name"]} seed={seed} data={data.shape} '
        f'splits={len(idx_train)}/{len(idx_val)}/{len(idx_test)} mean={mean} std={std} device={device}')
    log(f'hardware gpu={hardware["gpu"]["device_name"]} count={hardware["gpu"]["device_count"]} '
        f'cpu={hardware["cpu"]["model"]} logical={hardware["cpu"]["logical_count"]} '
        f'torch={hardware["torch"]} cuda={hardware["torch_cuda_version"]}')

    # verify P38.1 fixed/recovered official Test index lock and P39 reference alignment
    test_index_sha = sha256_file(OFFICIAL_IDX / f"{ds['idx_prefix']}_idx_test.npy")
    index_lock = json.load(open(TEST_INDEX_LOCK, encoding='utf-8'))[ds_key]
    index_lock_match = bool(test_index_sha == index_lock['index_sha256']
                            and len(idx_test) == int(index_lock['full_count']))
    if not index_lock_match:
        raise ValueError(f'{ds_key}: official Test index does not match TEST_INDEX_LOCK')
    ref_npz = P39_0 / 'runs' / ds_key / 'predictions' / 'test_noisy_full.npz'
    with np.load(ref_npz) as rz:
        ref_anchors = rz['anchors'].astype(np.int64)
        ref_truth = rz['truth'].astype(np.float32)
    anchors_equal_p39 = bool(np.array_equal(idx_test, ref_anchors))
    if not anchors_equal_p39:
        raise ValueError(f'{ds_key}: DAG idx_test differs from frozen P39.0 Test anchors')
    log(f'test index lock match={index_lock_match} sha={test_index_sha} '
        f'anchors_equal_p39={anchors_equal_p39} n={len(idx_test)}')

    # fixed noise arrays
    log('precomputing fixed val/test noise ...')
    t0 = time.time()
    val_noise = fixed_noise_array(len(idx_val), HORIZON, ds['nodes'], ds['input_dim'] - 1, 'val', seed)
    val_sha = sha256_bytes(val_noise.tobytes())
    test_noise = fixed_noise_array(len(idx_test), HORIZON, ds['nodes'], ds['input_dim'] - 1, 'test', seed)
    test_sha = sha256_bytes(test_noise.tobytes())
    ref_val_sha, ref_test_sha, ref_name = reference_noise_shas(ds_key, seed)
    log(f'noise precomputed in {time.time()-t0:.2f}s val_sha={val_sha} test_sha={test_sha} '
        f'shared_val_with_{ref_name}={val_sha == ref_val_sha} '
        f'shared_test_with_{ref_name}={test_sha == ref_test_sha}')

    # build model after set_seed; adapter also seeds torch
    net = DAGAdapter.build(ds_key, seed, device)
    isolation = verify_future_target_isolation(
        net, data, idx_test[:2], ds['input_dim'], mean_t, std_t, device)
    if not isolation['isolated']:
        raise RuntimeError(f'{ds_key}: future target channel affects DAG output: {isolation}')
    log(f'future-target isolation check: {json.dumps(isolation)}')
    config = {
        'status': 'RUNNING',
        'phase': 'P39.6',
        'comparison_role': 'DAG-Adapted seed42 vs frozen P39.0/P39.1 seed42 (no V30/CauAir changes)',
        'dataset': ds['name'], 'dataset_key': ds_key, 'seed': seed,
        'protocol': 'P39.0-R2 official data/splits/scaler/noise/task/eval + P38.1 accepted DAG adapter/config',
        'adapter_source': {
            'adapter_path': str(P38_ADAPTER.relative_to(ROOT)),
            'adapter_sha256': sha256_file(P38_ADAPTER),
            'dag_model_path': str(DAG_MODEL_SRC.relative_to(ROOT)) if DAG_MODEL_SRC.exists() else '',
            'dag_model_sha256': sha256_file(DAG_MODEL_SRC) if DAG_MODEL_SRC.exists() else '',
        },
        'prediction_index_protocol': {
            'history_offsets': 'anchor-23..anchor',
            'target_offsets': 'anchor+1..anchor+24',
            'target_indices': 'anchors + 1..24',
            'adapter_output_slice': 'last H steps when out.shape[1] != H (P38.1 adapters/dag.py)',
            'official_test_index_path': str((OFFICIAL_IDX / f"{ds['idx_prefix']}_idx_test.npy").relative_to(ROOT)),
            'official_test_index_sha256': test_index_sha,
            'test_index_lock_match': index_lock_match,
            'anchors_equal_frozen_p39_reference': anchors_equal_p39,
        },
        'future_covariate_branch': {
            'input': 'fut_cov = Y[...,1:] normalized future non-target channels; target channel 0 excluded',
            'future_target_used_as_input': False,
            'weather_noise_channels': 'first C-2 channels of fut_cov; last two time-encoding channels unperturbed',
            'history_branch': 'hist = X (anchor-23..anchor), all channels unchanged by noise',
            'isolation_check': isolation,
        },
        'hardware_record': rel_or_abs(out_dir / 'hardware.json'),
        'data': {
            'his_path': str(ds['his'].relative_to(ROOT)),
            'mean': mean, 'std': std, 'shape': list(data.shape),
            'split_paths': {
                'train': str((OFFICIAL_IDX / f"{ds['idx_prefix']}_idx_train.npy").relative_to(ROOT)),
                'val': str((OFFICIAL_IDX / f"{ds['idx_prefix']}_idx_val.npy").relative_to(ROOT)),
                'test': str((OFFICIAL_IDX / f"{ds['idx_prefix']}_idx_test.npy").relative_to(ROOT)),
            },
            'split_counts': {'train': len(idx_train), 'val': len(idx_val), 'test': len(idx_test)},
            'official_val_keep': (len(idx_val) // 64) * 64,
            'official_test_keep': (len(idx_test) // 64) * 64,
            'train_keep_batch2': (len(idx_train) // batch_size) * batch_size,
        },
        'model': {
            'name': 'DAG', 'adapter': 'P38 adapters.dag.DAGAdapter',
            'params': int(sum(p.numel() for p in net.parameters())),
            'arch': DAG_CFG['arch'],
            'loss': DAG_CFG['loss'],
        },
        'training': {
            'batch_size': batch_size, 'epochs': epochs, 'patience': DAG_CFG['patience'],
            'min_delta': DAG_CFG['min_delta'], 'lr': DAG_CFG['lr'],
            'weight_decay': DAG_CFG['weight_decay'], 'scheduler': DAG_CFG['scheduler'],
            'grad_clip': DAG_CFG['grad_clip'], 'val_batch': val_batch,
            'optimizer': 'Adam', 'selection': 'noisy official Val pooled masked MAE',
            'data_order': 'P39.0/P39.2 official IndexedDataLoader np.random.permutation, seeded run seed',
        },
        'noise': {
            'formula': 'zf_noisy = zf * (1 + delta); delta ~ N(0, 0.025^2), clipped [-0.05,+0.05]',
            'space': 'official standardized covariate space',
            'channels': 'future real meteorological covariates only; exclude last two time-encoding channels',
            'history_and_target': 'unchanged',
            'train_rng': f'SeedSequence([{seed},1,epoch,window_pos,0x39]); dynamic per epoch/window',
            'val_rng': f'SeedSequence([{seed},2,window_pos,0x39]); fixed per window',
            'test_rng': f'SeedSequence([{seed},3,window_pos,0x39]); fixed per window',
            'val_fixed_noise_shape': list(val_noise.shape),
            'val_fixed_noise_sha256': val_sha,
            'test_fixed_noise_shape': list(test_noise.shape),
            'test_fixed_noise_sha256': test_sha,
            'reference_name': ref_name,
            'reference_val_sha256': ref_val_sha,
            'reference_test_sha256': ref_test_sha,
            'shared_val_noise_with_reference': val_sha == ref_val_sha,
            'shared_test_noise_with_reference': test_sha == ref_test_sha,
        },
    }
    (out_dir / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    (out_dir / 'noise_manifest.json').write_text(json.dumps({
        'seed': seed, 'sigma_pct': NOISE_SIGMA, 'clip_pct': NOISE_CLIP,
        'train_rule': f'SeedSequence([{seed},1,epoch,window_pos,0x39])',
        'val_rule': f'SeedSequence([{seed},2,window_pos,0x39])',
        'test_rule': f'SeedSequence([{seed},3,window_pos,0x39])',
        'val_fixed_noise_sha256': val_sha, 'test_fixed_noise_sha256': test_sha,
        'shared_val_noise_with_reference': val_sha == ref_val_sha,
        'shared_test_noise_with_reference': test_sha == ref_test_sha,
        'reference_name': ref_name,
    }, ensure_ascii=False, indent=2), encoding='utf-8')

    optimizer = torch.optim.Adam(net.parameters(), lr=float(DAG_CFG['lr']),
                                 weight_decay=float(DAG_CFG['weight_decay']))
    lr0 = float(DAG_CFG['lr'])
    gamma = float(DAG_CFG['scheduler']['gamma'])
    loader = OfficialOrderLoader(data[..., :ds['input_dim']], idx_train, batch_size, ds['input_dim'])

    best_path = out_dir / 'best_val_mae.pt'
    last_path = out_dir / 'last.pt'
    epochs_path = out_dir / 'epochs.jsonl'
    progress_path = out_dir / 'progress.json'
    best_val = float('inf'); best_epoch = 0; wait = 0; epochs_completed = 0; updates = 0
    stop_reason = 'max_epochs'
    patience = int(DAG_CFG['patience']); min_delta = float(DAG_CFG['min_delta'])

    for epoch0 in range(epochs):
        net.train()
        loader.shuffle()
        lr_used = optimizer.param_groups[0]['lr']
        losses, mains, auxs, grads, step_ms = [], [], [], [], []
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        t_epoch = time.perf_counter()
        n_batches = 0
        for bi, anchors, positions, X, Y in loader.batches():
            if args.smoke_batches and n_batches >= args.smoke_batches:
                break
            fut = Y[..., 1:].copy()
            fut_noisy = train_noise_batch(fut, positions, epoch0, seed)
            batch = dag_batch_from_arrays(X, Y, mean_t, std_t, device, fut_noisy=fut_noisy)
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            ts = time.perf_counter()
            total, main_loss, aux_loss = compute_loss(net, batch, mean_t, std_t)
            if not torch.isfinite(total):
                raise RuntimeError('nonfinite loss')
            total.backward()
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), float('inf'))
            if not torch.isfinite(gn):
                raise RuntimeError('nonfinite gradient')
            optimizer.step()
            updates += 1; n_batches += 1
            torch.cuda.synchronize(device)
            step_ms.append((time.perf_counter() - ts) * 1000.0)
            losses.append(float(total.detach())); mains.append(float(main_loss.detach()))
            auxs.append(float(aux_loss.detach())); grads.append(float(gn))
        torch.cuda.synchronize(device)
        train_time = time.perf_counter() - t_epoch
        peak = torch.cuda.max_memory_allocated(device) / (2 ** 20)
        torch.cuda.synchronize(device)
        t_val = time.perf_counter()
        val_pred, val_truth, val_anchors = evaluate_arrays(
            net, data, idx_val, ds['input_dim'], mean, std, device, val_noise, 'noisy',
            full=False, eval_bs=val_batch, official_trunc=64)
        val_metrics = compute_metrics_np(val_pred, val_truth)
        val_time = time.perf_counter() - t_val
        val_loss = val_metrics['pooled']['MAE']
        improved = val_loss < best_val - min_delta
        if improved:
            best_val = val_loss; best_epoch = epoch0 + 1; wait = 0
            state = {
                'model_state_dict': net.state_dict(), 'epoch': best_epoch,
                'val_loss': best_val, 'config': config,
                'dataset': ds['name'], 'seed': seed,
            }
            tmp = best_path.with_suffix('.pt.tmp')
            torch.save(state, tmp); os.replace(tmp, best_path)
        else:
            wait += 1
        epochs_completed = epoch0 + 1
        row = {
            'epoch': epochs_completed, 'global_step': updates,
            'train_loss': float(np.mean(losses)), 'train_main': float(np.mean(mains)),
            'train_aux': float(np.mean(auxs)), 'grad_norm_preclip': float(np.mean(grads)),
            'train_time_s': train_time, 'val_time_s': val_time,
            'val_loss_pooled_mae': val_loss,
            'val_MAE_HA': val_metrics['HA']['MAE_HA'],
            'val_RMSE_HA': val_metrics['HA']['RMSE_HA'],
            'val_MAPE_HA_pct': val_metrics['HA']['MAPE_HA_pct'],
            'update_median_ms': float(np.median(step_ms)) if step_ms else '',
            'peak_allocated_MiB': float(peak),
            'train_windows_per_second': (n_batches * batch_size) / train_time if train_time > 0 else '',
            'lr_used': lr_used, 'improved': bool(improved), 'best_val': best_val,
            'best_epoch': best_epoch, 'wait': wait,
        }
        with open(epochs_path, 'a') as f:
            f.write(json.dumps(row) + '\n')
        progress = {
            'dataset': ds['name'], 'seed': seed, 'epochs_completed': epochs_completed,
            'global_updates': updates, 'best_epoch': best_epoch, 'best_val_loss': best_val,
            'wait': wait, 'done': False, 'stop_reason': '', 'last_row': row,
        }
        progress_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding='utf-8')
        # P38 dag_type3 lr schedule
        new_lr = lr0 if epochs_completed < 3 else lr0 * (gamma ** (epochs_completed - 3))
        for g in optimizer.param_groups:
            g['lr'] = new_lr
        log(f'epoch={epochs_completed} lr={lr_used:.6g} train_loss={row["train_loss"]:.4f} '
            f'val_pooled_MAE={val_loss:.4f} val_MAE_HA={row["val_MAE_HA"]:.4f} '
            f'best={best_val:.4f}@{best_epoch} wait={wait} train_s={train_time:.1f}')
        if wait >= patience:
            stop_reason = 'early_stopping'
            break

    progress = {
        'dataset': ds['name'], 'seed': seed, 'epochs_completed': epochs_completed,
        'global_updates': updates, 'best_epoch': best_epoch, 'best_val_loss': best_val,
        'wait': wait, 'done': True, 'stop_reason': stop_reason, 'last_row': row,
    }
    progress_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding='utf-8')
    config['status'] = 'TRAINED'; config['actual_epochs'] = epochs_completed
    config['stop_reason'] = stop_reason; config['best_epoch'] = best_epoch
    config['best_val_loss'] = best_val
    (out_dir / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    log(f'training done stop_reason={stop_reason} best_epoch={best_epoch} best_val={best_val:.4f}')

    if args.skip_test:
        log('skip-test set; exit')
        return

    # load best checkpoint and evaluate Test
    state = torch.load(best_path, map_location=device, weights_only=False)
    net.load_state_dict(state['model_state_dict'])
    test_results = {}
    combos = [
        ('noisy_full', 'noisy', True),
        ('clean_full', 'clean', True),
        ('noisy_official_loader', 'noisy', False),
        ('clean_official_loader', 'clean', False),
    ]
    truth_alignment = {}
    for combo, mode, full in combos:
        pred, truth, anchors = evaluate_arrays(
            net, data, idx_test, ds['input_dim'], mean, std, device, test_noise, mode,
            full=full, eval_bs=val_batch, official_trunc=64)
        metrics = compute_metrics_np(pred, truth)
        coverage = 'full' if full else 'official_loader'
        n_ref = len(anchors)
        anchors_equal = bool(np.array_equal(anchors, ref_anchors[:n_ref]))
        truth_diff = float(np.max(np.abs(truth - ref_truth[:n_ref])))
        truth_equal = bool(truth_diff <= 1e-5)
        truth_alignment[combo] = {
            'anchors_equal_frozen_p39_reference': anchors_equal,
            'truth_max_abs_diff_vs_frozen_p39_reference': truth_diff,
            'truth_equal_frozen_p39_reference': truth_equal,
            'pred_shape': list(pred.shape),
        }
        if not anchors_equal or not truth_equal:
            raise ValueError(f'{ds_key} {combo}: prediction index/truth not aligned with frozen P39 reference: {truth_alignment[combo]}')
        test_results[combo] = {
            'coverage': coverage, 'noise_mode': mode, 'n_windows': int(pred.shape[0]),
            'metrics': metrics,
            'alignment_with_frozen_p39_reference': truth_alignment[combo],
        }
        mask_value = metrics['mask_value']
        valid_mask = np.isfinite(truth) & (truth != mask_value)
        target_indices = anchors[:, None] + np.arange(1, 25, dtype=np.int64)[None, :]
        np.savez_compressed(
            out_dir / 'predictions' / f'test_{mode}_{coverage}.npz',
            pred=pred.astype(np.float32), truth=truth.astype(np.float32),
            anchors=anchors.astype(np.int64),
            sample_indices=np.arange(len(anchors), dtype=np.int64),
            valid_mask=valid_mask, target_indices=target_indices,
            noise_seed=np.int64(seed), noise_stream=np.int64(3 if mode == 'noisy' else 0),
            noise_mode=np.array(mode),
        )
        log(f'test {combo}: n={pred.shape[0]} MAE_HA={metrics["HA"]["MAE_HA"]:.4f} '
            f'RMSE_HA={metrics["HA"]["RMSE_HA"]:.4f} MAPE_HA={metrics["HA"]["MAPE_HA_pct"]:.4f}% '
            f'pooled_MAE={metrics["pooled"]["MAE"]:.4f}')
    (out_dir / 'test_results.json').write_text(
        json.dumps(test_results, ensure_ascii=False, indent=2), encoding='utf-8')
    (out_dir / 'test_noise_manifest.json').write_text(json.dumps({
        'seed': seed, 'rule': f'SeedSequence([{seed},3,window_pos,0x39])',
        'shape': list(test_noise.shape), 'sha256': test_sha,
        'reference_name': ref_name, 'reference_sha256': ref_test_sha,
        'shared_with_reference': test_sha == ref_test_sha,
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    checks = {
        'test_index_lock_match': index_lock_match,
        'anchors_equal_frozen_p39_reference': anchors_equal_p39,
        'truth_equal_frozen_p39_reference_all_combos': all(
            v['truth_equal_frozen_p39_reference'] for v in truth_alignment.values()),
        'anchors_equal_frozen_p39_reference_all_combos': all(
            v['anchors_equal_frozen_p39_reference'] for v in truth_alignment.values()),
        'future_target_isolation_verified': isolation['isolated'],
        'future_target_used_as_input': False,
        'val_noise_shared_with_reference': val_sha == ref_val_sha,
        'test_noise_shared_with_reference': test_sha == ref_test_sha,
        'best_checkpoint_selected_on_noisy_val': True,
        'single_best_checkpoint_for_all_test_combos': True,
    }
    verification = {
        'phase': 'P39.6',
        'dataset': ds['name'], 'dataset_key': ds_key, 'seed': seed,
        'adapter_source': config['adapter_source'],
        'prediction_index_protocol': config['prediction_index_protocol'],
        'future_covariate_branch': config['future_covariate_branch'],
        'test_alignment': truth_alignment,
        'noise': {
            'val_sha256': val_sha, 'test_sha256': test_sha,
            'reference_name': ref_name, 'reference_val_sha256': ref_val_sha,
            'reference_test_sha256': ref_test_sha,
            'val_shared': val_sha == ref_val_sha, 'test_shared': test_sha == ref_test_sha,
        },
        'training': {
            'best_epoch': best_epoch, 'best_val_loss': best_val,
            'actual_epochs': epochs_completed, 'stop_reason': stop_reason,
            'checkpoint_path': rel_or_abs(best_path),
        },
        'checks': checks,
        'all_ok': bool(all(v for k, v in checks.items() if k != 'future_target_used_as_input')
                       and not checks['future_target_used_as_input']),
    }
    (out_dir / 'verification.json').write_text(
        json.dumps(verification, ensure_ascii=False, indent=2), encoding='utf-8')
    config['status'] = 'COMPLETED'
    config['verification'] = {'path': rel_or_abs(out_dir / 'verification.json'),
                              'all_ok': verification['all_ok'], 'checks': checks}
    config['test_results_summary'] = {
        k: {'n_windows': v['n_windows'], 'coverage': v['coverage'], 'noise_mode': v['noise_mode'],
            'MAE_HA': v['metrics']['HA']['MAE_HA'], 'RMSE_HA': v['metrics']['HA']['RMSE_HA'],
            'MAPE_HA_pct': v['metrics']['HA']['MAPE_HA_pct'],
            'pooled_MAE': v['metrics']['pooled']['MAE']}
        for k, v in test_results.items()
    }
    (out_dir / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    log('P39.6 DAG run COMPLETED')


if __name__ == '__main__':
    main()
