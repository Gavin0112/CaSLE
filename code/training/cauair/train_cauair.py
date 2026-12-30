#!/usr/bin/env python3
"""P39.0-R2 official CauAir reproduction with confirmed future-weather noise.

Confirmed protocol (command side, P39.0-R2):
- sigma=0.025, clip +/-5%, multiplicative Gaussian in official standardized space
- perturb only future real meteorological covariates; exclude time-encoding
  channels (last two channels of Zf); history X and PM2.5 target unchanged
- Train: dynamic per-window noise, fresh each epoch; keyed by (seed, epoch, window_pos)
  independent of batch partition and model
- Val/Test: fixed per-window noise, keyed by (seed, split_id, window_pos),
  independent of batch partition and model; seeds/indices saved
- official splits (with 23-window target overlap), official his.npz/scaler,
  official DataLoader drop_last semantics, official CauAir config
- lr=0.01, wd=0.0001, dropout=0.3 (actual official model default)
- select best checkpoint by noisy Val masked MAE (official Val loader)
- report noisy & clean Test, full coverage and official-loader coverage
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path('/root/gpufree-data/lost+found')
OUT_BASE = ROOT / 'P39_0_CauAir_Original_Protocol'
OFFICIAL_REPO = ROOT / 'P38_0_Baseline_Reproduction_Preparation/official_repositories/CauAir'
OFFICIAL_SRC = ROOT / 'AirForecast-TPF/src_raw/CauAir_official'
OFFICIAL_IDX = ROOT / 'AirForecast-TPF/deployment_audit/P8_2_1_Paper_Protocol_Audit/official_cauair_ref/idx'
sys.path.insert(0, str(OFFICIAL_REPO))
sys.path.insert(0, str(OUT_BASE))

from src.models.cauair import CauAir
from src.utils.metrics import masked_mae, masked_rmse, masked_mape, compute_all_metrics, masked_f1_score
from candidate_noise import NoiseConfig, make_rng

DATASETS = {
    'knowair': {
        'name': 'KnowAir',
        'his': OFFICIAL_SRC / 'data_knowair/24_24/all/his.npz',
        'idx_prefix': 'data_knowair',
        'nodes': 184, 'input_dim': 13, 'dim': 128, 'head': 2, 'rank': 10, 'tod': 8,
    },
    'ccaq': {
        'name': 'CCAQ',
        'his': OFFICIAL_SRC / 'datagagnn/24_24/all/his.npz',
        'idx_prefix': 'datagagnn',
        'nodes': 209, 'input_dim': 10, 'dim': 128, 'head': 4, 'rank': 108, 'tod': 24,
    },
}
NOISE_SIGMA = 0.025
NOISE_CLIP = 0.05
SEED = 42
BS = 64
SEQ_LEN = 24
HORIZON = 24
LR = 0.01
WD = 0.0001
MAX_EPOCHS = 100
PATIENCE = 30
CLIP_GRAD = 5.0


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False


class IndexedDataLoader:
    """Replicates official DataLoader batching/shuffle, but also yields anchors."""
    def __init__(self, data, idx, seq_len, horizon, bs, input_dim):
        self.data = data
        self.idx = idx.copy()
        self.orig_idx = idx.copy()
        self.anchor_to_pos = {int(a): i for i, a in enumerate(self.orig_idx)}
        self.size = len(idx)
        self.bs = bs
        self.num_batch = int(self.size // self.bs)
        self.current_ind = 0
        self.x_offsets = np.arange(-(seq_len - 1), 1, 1)
        self.y_offsets = np.arange(1, horizon + 1, 1)
        self.seq_len = seq_len
        self.horizon = horizon
        self.input_dim = input_dim

    def shuffle(self):
        # official: perm = np.random.permutation(self.size); idx = self.idx[perm]
        perm = np.random.permutation(self.size)
        self.idx = self.idx[perm]

    def get_iterator(self):
        import multiprocessing as mp
        import threading
        self.current_ind = 0

        def write_to_shared_array(x, y, idx_ind, start_idx, end_idx):
            for i in range(start_idx, end_idx):
                x[i] = self.data[idx_ind[i] + self.x_offsets, :, :min(self.data.shape[-1], self.input_dim)]
                y[i] = self.data[idx_ind[i] + self.y_offsets, :, :min(self.data.shape[-1], self.input_dim)]

        def _wrapper():
            while self.current_ind < self.num_batch:
                start_ind = self.bs * self.current_ind
                end_ind = min(self.size, self.bs * (self.current_ind + 1))
                idx_ind = self.idx[start_ind:end_ind, ...]
                x_shape = (len(idx_ind), self.seq_len, self.data.shape[1], min(self.data.shape[-1], self.input_dim))
                x_shared = mp.RawArray('f', int(np.prod(x_shape)))
                x = np.frombuffer(x_shared, dtype='f').reshape(x_shape)
                y_shape = (len(idx_ind), self.horizon, self.data.shape[1], min(self.data.shape[-1], self.input_dim))
                y_shared = mp.RawArray('f', int(np.prod(y_shape)))
                y = np.frombuffer(y_shared, dtype='f').reshape(y_shape)
                array_size = len(idx_ind)
                num_threads = len(idx_ind) if array_size == 1 else len(idx_ind) // 2
                chunk_size = array_size // num_threads
                threads = []
                for i in range(num_threads):
                    start_index = i * chunk_size
                    end_index = start_index + chunk_size if i < num_threads - 1 else array_size
                    thread = threading.Thread(target=write_to_shared_array, args=(x, y, idx_ind, start_index, end_index))
                    thread.start()
                    threads.append(thread)
                for thread in threads:
                    thread.join()
                yield (x, y, idx_ind)
                self.current_ind += 1
        return _wrapper()


def weather_noise(delta_rng, shape_weather, cfg: NoiseConfig) -> np.ndarray:
    d = delta_rng.standard_normal(shape_weather, dtype=np.float32) * np.float32(cfg.sigma_pct)
    np.clip(d, -cfg.clip_pct, cfg.clip_pct, out=d)
    return d


def train_noise_batch(zf: np.ndarray, window_positions, epoch: int, cfg: NoiseConfig) -> np.ndarray:
    """zf [B,T,N,C]; perturb first C-2 (weather) channels; independent of batch split."""
    B, T, N, C = zf.shape
    Cw = C - 2
    delta = np.zeros_like(zf, dtype=np.float32)
    for j, pos in enumerate(window_positions):
        rng = make_rng(cfg.seed, 1, int(epoch), int(pos))
        delta[j, ..., :Cw] = weather_noise(rng, (T, N, Cw), cfg)
    return (zf * (np.float32(1.0) + delta)).astype(np.float32)


def fixed_noise_array(n_windows: int, T: int, N: int, C: int, split: str,
                      cfg: NoiseConfig) -> np.ndarray:
    """Fixed per-window noise for val/test; shape [N, T, Nnodes, C] with only weather channels."""
    Cw = C - 2
    out = np.zeros((n_windows, T, N, C), dtype=np.float32)
    split_id = 2 if split == 'val' else 3
    for pos in range(n_windows):
        rng = make_rng(cfg.seed, split_id, int(pos))
        out[pos, ..., :Cw] = weather_noise(rng, (T, N, Cw), cfg)
    return out


def apply_fixed_noise(zf: np.ndarray, window_positions, noise_arr: np.ndarray) -> np.ndarray:
    d = noise_arr[window_positions]
    return (zf * (np.float32(1.0) + d)).astype(np.float32)


def build_batch(data, anchors, input_dim):
    x_off = np.arange(-23, 1, 1)
    y_off = np.arange(1, 25, 1)
    X = data[anchors[:, None] + x_off[None, :], :, :min(data.shape[-1], input_dim)].astype(np.float32)
    Y = data[anchors[:, None] + y_off[None, :], :, :min(data.shape[-1], input_dim)].astype(np.float32)
    return X, Y


def compute_test_metrics(preds: torch.Tensor, labels: torch.Tensor):
    """Official metric definitions; preds/labels [N,24,Nstation,1] physical."""
    preds = preds.squeeze(-1)
    labels = labels.squeeze(-1)
    mask_value = torch.tensor(0.0)
    if labels.min() < 1:
        mask_value = labels.min()
    horizon_metrics = []
    for h in range(preds.shape[1]):
        mae, mape, rmse = compute_all_metrics(preds[:, h, :], labels[:, h, :], mask_value)
        horizon_metrics.append({'horizon': h + 1, 'MAE': float(mae), 'RMSE': float(rmse), 'MAPE_pct': float(mape) * 100.0})
    pooled = {
        'MAE': float(masked_mae(preds, labels, mask_value).item()),
        'RMSE': float(masked_rmse(preds, labels, mask_value).item()),
        'MAPE_pct': float(masked_mape(preds, labels, mask_value).item()) * 100.0,
    }
    ha = {
        'MAE_HA': float(np.mean([h['MAE'] for h in horizon_metrics])),
        'RMSE_HA': float(np.mean([h['RMSE'] for h in horizon_metrics])),
        'MAPE_HA_pct': float(np.mean([h['MAPE_pct'] for h in horizon_metrics])),
    }
    return {'mask_value': float(mask_value), 'HA': ha, 'pooled': pooled, 'horizons': horizon_metrics}


@torch.no_grad()
def evaluate_arrays(model, data, idx, input_dim, scaler, device, noise_arr, noise_mode: str,
                    full: bool, batch_size=64):
    """Evaluate idx order; full=False replicates official DataLoader drop_last."""
    model.eval()
    n = len(idx)
    if not full:
        n = (n // batch_size) * batch_size
    anchors_all = idx[:n]
    preds_list, labels_list = [], []
    for start in range(0, n, batch_size):
        anchors = anchors_all[start:start + batch_size]
        X, Y = build_batch(data, anchors, input_dim)
        zf = Y[..., 1:].copy()
        if noise_mode == 'noisy':
            zf = apply_fixed_noise(zf, np.arange(start, start + len(anchors)), noise_arr)
        x_t = torch.from_numpy(X).to(device)
        zf_t = torch.from_numpy(zf).to(device)
        pred = model(x_t, zf_t)
        # inverse transform
        pred = scaler.inverse_transform(pred)
        label = scaler.inverse_transform(torch.from_numpy(Y[..., 0:1]).to(device))
        preds_list.append(pred.detach().cpu())
        labels_list.append(label.detach().cpu())
    preds = torch.cat(preds_list, dim=0)
    labels = torch.cat(labels_list, dim=0)
    return preds, labels, anchors_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['knowair', 'ccaq'])
    ap.add_argument('--out-dir', default='')
    ap.add_argument('--max-epochs', type=int, default=MAX_EPOCHS)
    ap.add_argument('--smoke-batches', type=int, default=0)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    global SEED
    SEED = int(args.seed)
    ds_key = args.dataset
    cfg_ds = DATASETS[ds_key]
    out_dir = Path(args.out_dir) if args.out_dir else OUT_BASE / 'runs' / ds_key
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'logs').mkdir(exist_ok=True)
    (out_dir / 'predictions').mkdir(exist_ok=True)

    set_seed(SEED)
    torch.set_num_threads(3)
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable: refusing silent CPU fallback')
    device = torch.device(args.device)
    log_path = out_dir / 'logs' / 'train.log'
    log_f = open(log_path, 'a')

    def log(msg):
        line = f'{datetime.now().isoformat(timespec="seconds")} {msg}'
        print(line, flush=True)
        log_f.write(line + '\n'); log_f.flush()

    # load official data/splits
    z = np.load(cfg_ds['his'])
    data = z['data']
    scaler = type('Scaler', (), {
        'mean': torch.tensor(z['mean']), 'std': torch.tensor(z['std'])
    })()
    def inverse_transform(t):
        return t * scaler.std.to(t.device) + scaler.mean.to(t.device)
    # attach method
    scaler.inverse_transform = inverse_transform
    idx_train = np.load(OFFICIAL_IDX / f"{cfg_ds['idx_prefix']}_idx_train.npy")
    idx_val = np.load(OFFICIAL_IDX / f"{cfg_ds['idx_prefix']}_idx_val.npy")
    idx_test = np.load(OFFICIAL_IDX / f"{cfg_ds['idx_prefix']}_idx_test.npy")
    log(f'P39.0-R2 start dataset={cfg_ds["name"]} seed={SEED} data={data.shape} '
        f'splits={len(idx_train)}/{len(idx_val)}/{len(idx_test)} device={device}')

    # model
    model = CauAir(node_num=cfg_ds['nodes'], input_dim=cfg_ds['input_dim'], output_dim=1,
                   seq_len=SEQ_LEN, horizon=HORIZON, dim=cfg_ds['dim'], rank=cfg_ds['rank'], head=cfg_ds['head'])
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[1, 38, 46, 54, 62, 70, 80], gamma=0.5)
    noise_cfg = NoiseConfig(mode='multiplicative', sigma_pct=NOISE_SIGMA, clip_pct=NOISE_CLIP,
                            channels='exclude_last2_time', train_noise=True, val_noise=True,
                            test_noise=True, seed=SEED)
    noise_cfg.validate()

    train_loader = IndexedDataLoader(data[..., :cfg_ds['input_dim']], idx_train, SEQ_LEN, HORIZON, BS, cfg_ds['input_dim'])
    val_loader = IndexedDataLoader(data[..., :cfg_ds['input_dim']], idx_val, SEQ_LEN, HORIZON, BS, cfg_ds['input_dim'])

    # fixed val noise for full val positions; official val uses first floor(N/BS)*BS
    val_keep = (len(idx_val) // BS) * BS
    log(f'precomputing fixed val noise: full={len(idx_val)} official_keep={val_keep} '
        f'sigma={NOISE_SIGMA} clip={NOISE_CLIP} channels=weather_excluding_last2')
    t0 = time.time()
    val_noise = fixed_noise_array(len(idx_val), HORIZON, cfg_ds['nodes'], cfg_ds['input_dim'] - 1, 'val', noise_cfg)
    log(f'val noise precomputed in {time.time()-t0:.2f}s shape={val_noise.shape}')

    # save config/noise manifest
    config = {
        'status': 'RUNNING',
        'dataset': cfg_ds['name'], 'dataset_key': ds_key, 'seed': SEED,
        'protocol': 'P39.0-R2 confirmed',
        'data': {
            'his_path': str(cfg_ds['his'].relative_to(ROOT)),
            'his_sha256': sha256_file(cfg_ds['his']),
            'mean': float(z['mean']), 'std': float(z['std']),
            'shape': list(data.shape),
            'split_paths': {
                k: str((OFFICIAL_IDX / f"{cfg_ds['idx_prefix']}_idx_{k}.npy").relative_to(ROOT))
                for k in ['train', 'val', 'test']
            },
            'split_sha256': {
                k: sha256_file(OFFICIAL_IDX / f"{cfg_ds['idx_prefix']}_idx_{k}.npy")
                for k in ['train', 'val', 'test']
            },
            'split_counts': {'train': int(len(idx_train)), 'val': int(len(idx_val)), 'test': int(len(idx_test))},
            'official_split_target_overlap': 23,
            'data_leakage_risk_note': 'Official splits retain 23-window target overlap between Train/Val and Val/Test, as in original CauAir protocol; disclosed as data leakage risk per P39.0-R2.',
        },
        'model': {
            'name': 'official CauAir', 'nodes': cfg_ds['nodes'], 'input_dim': cfg_ds['input_dim'],
            'dim': cfg_ds['dim'], 'head': cfg_ds['head'], 'rank': cfg_ds['rank'], 'tod': cfg_ds['tod'],
            'seq_len': SEQ_LEN, 'horizon': HORIZON, 'output_dim': 1, 'dropout_actual': 0.3,
            'params': int(sum(p.numel() for p in model.parameters())),
        },
        'training': {
            'optimizer': 'Adam', 'lr': LR, 'weight_decay': WD,
            'scheduler': 'MultiStepLR', 'milestones': [1, 38, 46, 54, 62, 70, 80], 'gamma': 0.5,
            'clip_grad_norm': CLIP_GRAD, 'loss': 'official masked_mae (physical)',
            'max_epochs': args.max_epochs, 'patience': PATIENCE, 'batch_size': BS,
            'fp32': True, 'amp': False, 'selection': 'best noisy Val masked MAE (official Val loader)',
        },
        'noise': {
            'formula': 'zf_noisy = zf * (1 + delta); delta ~ N(0, 0.025^2), clipped [-0.05,+0.05]',
            'space': 'official standardized covariate space',
            'channels': 'future real meteorological covariates only; exclude last two time-encoding channels',
            'weather_channels_original': 'KnowAir 1..10; CCAQ 1..7' if ds_key == 'knowair' else 'CCAQ 1..7',
            'history_and_target': 'unchanged',
            'train_rng': 'dynamic per-window per-epoch; SeedSequence([42,1,epoch,window_pos,0x39]); independent of batch partition',
            'val_rng': 'fixed per-window; SeedSequence([42,2,window_pos,0x39]); independent of batch partition/model',
            'test_rng': 'fixed per-window; SeedSequence([42,3,window_pos,0x39]); independent of batch partition/model',
            'val_fixed_noise_shape': list(val_noise.shape),
            'val_fixed_noise_sha256': hashlib.sha256(val_noise.tobytes()).hexdigest(),
        },
        'official_loader': {
            'train_keep': int((len(idx_train) // BS) * BS), 'train_drop': int(len(idx_train) - (len(idx_train) // BS) * BS),
            'val_keep': int((len(idx_val) // BS) * BS), 'val_drop': int(len(idx_val) - (len(idx_val) // BS) * BS),
            'test_keep': int((len(idx_test) // BS) * BS), 'test_drop': int(len(idx_test) - (len(idx_test) // BS) * BS),
        },
    }
    (out_dir / 'config.json').write_text(json.dumps(config, indent=2))
    (out_dir / 'noise_manifest.json').write_text(json.dumps({
        'seed': SEED, 'sigma_pct': NOISE_SIGMA, 'clip_pct': NOISE_CLIP,
        'train_rule': 'SeedSequence([seed,1,epoch,window_pos,0x39])',
        'val_rule': 'SeedSequence([seed,2,window_pos,0x39])',
        'test_rule': 'SeedSequence([seed,3,window_pos,0x39])',
        'window_pos_definition': 'position in official split idx array (original order), independent of batch partition/model',
        'val_sample_indices': list(range(len(idx_val))),
        'test_sample_indices': list(range(len(idx_test))),
        'val_anchors': idx_val.tolist(),
        'test_anchors': idx_test.tolist(),
        'val_fixed_noise_sha256': hashlib.sha256(val_noise.tobytes()).hexdigest(),
    }, indent=2))

    best_path = out_dir / 'best_val_mae.pt'
    last_path = out_dir / 'last.pt'
    epoch_log_path = out_dir / 'epochs.jsonl'
    progress_path = out_dir / 'progress.json'
    best_val = float('inf'); best_epoch = 0; wait = 0; epochs_completed = 0
    train_times = []; val_times = []
    global_step = 0
    val_fingerprint = None

    for epoch in range(args.max_epochs):
        model.train()
        train_loader.shuffle()
        train_losses, train_maes, train_rmses = [], [], []
        t1 = time.time()
        for batch_idx, (X, Y, anchors) in enumerate(tqdm(train_loader.get_iterator(), desc=f'{ds_key} ep{epoch+1} train')):
            if args.smoke_batches and batch_idx >= args.smoke_batches:
                break
            optimizer.zero_grad()
            window_positions = [train_loader.anchor_to_pos[int(a)] for a in anchors]
            zf = Y[..., 1:].copy()
            zf_noisy = train_noise_batch(zf, window_positions, epoch, noise_cfg)
            X_t = torch.from_numpy(X).to(device)
            zf_t = torch.from_numpy(zf_noisy).to(device)
            pred = model(X_t, zf_t)
            pred_phys = scaler.inverse_transform(pred)
            label_phys = scaler.inverse_transform(torch.from_numpy(Y[..., 0:1]).to(device))
            mask_value = torch.tensor(0.0, device=device)
            if label_phys.min() < 1:
                mask_value = label_phys.min()
            loss = masked_mae(pred_phys, label_phys, mask_value)
            mape = masked_mape(pred_phys, label_phys, mask_value).item()
            rmse = masked_rmse(pred_phys, label_phys, mask_value).item()
            loss.backward()
            if CLIP_GRAD != 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)
            optimizer.step()
            train_losses.append(loss.item()); train_maes.append(mape); train_rmses.append(rmse)
            global_step += 1
        t2 = time.time()
        train_time = t2 - t1
        train_times.append(train_time)
        # validation: official val loader subset (first val_keep), fixed noisy future covariates
        t3 = time.time()
        val_preds, val_labels, val_anchors = evaluate_arrays(
            model, data, idx_val, cfg_ds['input_dim'], scaler, device, val_noise, 'noisy', full=False, batch_size=BS)
        val_metrics = compute_test_metrics(val_preds, val_labels)
        # official validation selection uses pooled masked_mae
        val_loss = val_metrics['pooled']['MAE']
        val_time = time.time() - t3
        val_times.append(val_time)
        cur_lr = scheduler.get_last_lr()[0]
        scheduler.step()
        improved = val_loss < best_val
        if improved:
            best_val = val_loss; best_epoch = epoch + 1; wait = 0
            state = {
                'model_state_dict': model.state_dict(),
                'epoch': best_epoch, 'val_loss': best_val, 'config': config,
                'dataset': cfg_ds['name'], 'seed': SEED,
            }
            tmp = best_path.with_suffix('.pt.tmp')
            torch.save(state, tmp); os.replace(tmp, best_path)
        else:
            wait += 1
        epochs_completed = epoch + 1
        row = {
            'epoch': epochs_completed, 'global_step': global_step,
            'train_loss': float(np.mean(train_losses)), 'train_mape': float(np.mean(train_maes)),
            'train_rmse': float(np.mean(train_rmses)), 'train_time_s': train_time,
            'val_loss_pooled_mae': val_loss, 'val_MAE_HA': val_metrics['HA']['MAE_HA'],
            'val_RMSE_HA': val_metrics['HA']['RMSE_HA'], 'val_MAPE_HA_pct': val_metrics['HA']['MAPE_HA_pct'],
            'val_time_s': val_time, 'lr_used': cur_lr, 'improved': improved,
            'best_val': best_val, 'best_epoch': best_epoch, 'wait': wait,
        }
        with open(epoch_log_path, 'a') as f:
            f.write(json.dumps(row) + '\n')
        progress = {
            'dataset': cfg_ds['name'], 'seed': SEED, 'epochs_completed': epochs_completed,
            'global_updates': global_step, 'best_epoch': best_epoch, 'best_val_loss': best_val,
            'wait': wait, 'done': False, 'stop_reason': '',
            'last_row': row,
        }
        progress_path.write_text(json.dumps(progress, indent=2))
        last_state = {
            'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(), 'epoch': epochs_completed,
            'global_step': global_step, 'best_epoch': best_epoch, 'best_val': best_val,
            'config': config, 'torch_rng_state': torch.get_rng_state(),
            'cuda_rng_state': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            'numpy_rng_state': np.random.get_state(),
        }
        tmp = last_path.with_suffix('.pt.tmp')
        torch.save(last_state, tmp); os.replace(tmp, last_path)
        log(f'epoch={epochs_completed} train_loss={row["train_loss"]:.4f} val_pooled_mae={val_loss:.4f} '
            f'val_HA_MAE={row["val_MAE_HA"]:.4f} lr={cur_lr:.4g} best={best_val:.4f}@{best_epoch} wait={wait}')
        if args.smoke_batches:
            log(f'SMOKE_DONE batches={args.smoke_batches}'); break
        if wait >= PATIENCE:
            progress['done'] = True; progress['stop_reason'] = 'early_stopping_patience_30'
            progress_path.write_text(json.dumps(progress, indent=2))
            log(f'Early stop at epoch {epochs_completed}, best_val={best_val:.6f}@{best_epoch}')
            break

    if args.smoke_batches:
        log('smoke run complete'); log_f.close(); return

    # final test evaluation with best checkpoint
    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck['model_state_dict'])
    model.eval()
    log(f'loaded best checkpoint epoch={ck["epoch"]} val_loss={ck["val_loss"]:.6f}')
    # fixed test noise full test
    t0 = time.time()
    test_noise = fixed_noise_array(len(idx_test), HORIZON, cfg_ds['nodes'], cfg_ds['input_dim'] - 1, 'test', noise_cfg)
    log(f'test noise precomputed in {time.time()-t0:.2f}s shape={test_noise.shape}')

    test_results = {}
    for full, coverage in [(True, 'full'), (False, 'official_loader')]:
        for mode in ['noisy', 'clean']:
            key = f'{mode}_{coverage}'
            preds, labels, anchors = evaluate_arrays(
                model, data, idx_test, cfg_ds['input_dim'], scaler, device,
                test_noise, mode, full=full, batch_size=BS)
            metrics = compute_test_metrics(preds, labels)
            test_results[key] = {
                'coverage': coverage, 'noise_mode': mode,
                'n_windows': int(preds.shape[0]), 'anchors': [int(x) for x in anchors[:5]] + ['...'],
                'metrics': metrics,
            }
            npz_path = out_dir / 'predictions' / f'test_{key}.npz'
            truth_np = labels.squeeze(-1).numpy().astype(np.float32)
            pred_np = preds.squeeze(-1).numpy().astype(np.float32)
            mask_value_np = float(metrics['mask_value'])
            valid_mask = np.isfinite(truth_np) & (truth_np != mask_value_np)
            target_indices = np.asarray(anchors, dtype=np.int64)[:, None] + np.arange(1, 25, dtype=np.int64)[None, :]
            np.savez_compressed(npz_path,
                                pred=pred_np, truth=truth_np,
                                anchors=np.asarray(anchors),
                                sample_indices=np.arange(len(anchors), dtype=np.int64),
                                valid_mask=valid_mask.astype(bool),
                                target_indices=target_indices,
                                noise_seed=np.int64(SEED),
                                noise_stream=np.int64(3 if mode == 'noisy' else 0),
                                noise_mode=np.array(mode))
            test_results[key]['prediction_file'] = str(npz_path.resolve().relative_to(ROOT))
            test_results[key]['prediction_sha256'] = sha256_file(npz_path)
            log(f'test {key}: n={preds.shape[0]} MAE_HA={metrics["HA"]["MAE_HA"]:.4f} '
                f'RMSE_HA={metrics["HA"]["RMSE_HA"]:.4f} MAPE_HA={metrics["HA"]["MAPE_HA_pct"]:.4f}% '
                f'pooled_MAE={metrics["pooled"]["MAE"]:.4f}')
    (out_dir / 'test_results.json').write_text(json.dumps(test_results, indent=2))
    progress['done'] = True; progress['stop_reason'] = 'completed'
    progress['epochs_completed'] = epochs_completed
    progress_path.write_text(json.dumps(progress, indent=2))
    (out_dir / 'test_noise_manifest.json').write_text(json.dumps({
        'seed': SEED, 'rule': 'SeedSequence([seed,3,window_pos,0x39])',
        'shape': list(test_noise.shape), 'sha256': hashlib.sha256(test_noise.tobytes()).hexdigest(),
        'test_sample_indices': list(range(len(idx_test))), 'test_anchors': idx_test.tolist(),
    }, indent=2))
    config['status'] = 'COMPLETED'
    (out_dir / 'config.json').write_text(json.dumps(config, indent=2))
    log(f'DONE dataset={cfg_ds["name"]} epochs={epochs_completed} best={best_val:.6f}@{best_epoch}')
    log_f.close()


if __name__ == '__main__':
    main()
