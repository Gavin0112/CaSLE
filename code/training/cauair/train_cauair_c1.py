#!/usr/bin/env python3
"""P39.8 CauAir+C1 under frozen P39.0-R2 protocol.

Base model/config/data/noise/eval: P39.0-R2 CauAir (official CauAir, batch 64, lr 0.01,
wd 1e-4, MultiStepLR [1,38,46,54,62,70,80], clip 5, max 100, patience 30, FP32).
Training strategy from accepted P37/P38.1 C1 and P39.1/P39.2 V30:
  - EMA beta=0.995, parameter lerp after every optimizer step, buffers copied from
    model after each epoch; EMA is evaluator for validation/checkpoint/Test.
  - Trend loss: SmoothL1(beta=10) on first differences in physical units, mask pair
    valid + last_history finite >0, weight 0.1, microbatch 32 with exact global
    valid/pair count scaling and effective batch 64.
Initialization: same seed convention as P39.0-R2 CauAir (torch.manual_seed(seed));
training sample order and perturbation stream are identical to CauAir same seed.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, os, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch

ROOT = Path('/root/gpufree-data/lost+found')
BASE = ROOT / 'P39_8_Final_Three_Seed_Completion'
P37 = ROOT / 'SQRNet_V30_Ablation_Server_Code_P37'
P39_0 = ROOT / 'P39_0_CauAir_Original_Protocol'
P39_2 = ROOT / 'P39_2_Multiseed_Significance'
OFFICIAL_IDX = ROOT / 'AirForecast-TPF/deployment_audit/P8_2_1_Paper_Protocol_Audit/official_cauair_ref/idx'
OFFICIAL_SRC = ROOT / 'AirForecast-TPF/src_raw/CauAir_official'
sys.path.insert(0, str(P37))
from src.models.cauair import CauAir
from src.losses import losses
from src.utils.metrics import masked_mae, masked_rmse, masked_mape, compute_all_metrics

DATASETS = {
    'knowair': {
        'name': 'KnowAir', 'his': OFFICIAL_SRC / 'data_knowair/24_24/all/his.npz',
        'idx_prefix': 'data_knowair', 'nodes': 184, 'input_dim': 13, 'dim': 128, 'head': 2, 'rank': 10,
    },
    'ccaq': {
        'name': 'CCAQ', 'his': OFFICIAL_SRC / 'datagagnn/24_24/all/his.npz',
        'idx_prefix': 'datagagnn', 'nodes': 209, 'input_dim': 10, 'dim': 128, 'head': 4, 'rank': 108,
    },
}
SEED = 42
BS = 64
MICRO = 32
SEQ_LEN = 24
HORIZON = 24
LR = 0.01
WD = 0.0001
MAX_EPOCHS = 100
PATIENCE = 30
CLIP_GRAD = 5.0
EMA_BETA = 0.995
TREND_WEIGHT = 0.1
TREND_BETA = 10.0
NOISE_SIGMA = 0.025
NOISE_CLIP = 0.05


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
    def __init__(self, data, idx, seq_len, horizon, bs, input_dim):
        self.data = data; self.idx = idx.copy(); self.orig_idx = idx.copy()
        self.anchor_to_pos = {int(a): i for i, a in enumerate(self.orig_idx)}
        self.size = len(idx); self.bs = bs; self.num_batch = int(self.size // self.bs)
        self.current_ind = 0
        self.x_offsets = np.arange(-(seq_len - 1), 1, 1)
        self.y_offsets = np.arange(1, horizon + 1, 1)
        self.seq_len = seq_len; self.horizon = horizon; self.input_dim = input_dim

    def shuffle(self):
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
                x = np.frombuffer(mp.RawArray('f', int(np.prod(x_shape))), dtype='f').reshape(x_shape)
                y_shape = (len(idx_ind), self.horizon, self.data.shape[1], min(self.data.shape[-1], self.input_dim))
                y = np.frombuffer(mp.RawArray('f', int(np.prod(y_shape))), dtype='f').reshape(y_shape)
                n = len(idx_ind)
                nt = n if n == 1 else n // 2
                cs = n // nt
                threads = []
                for i in range(nt):
                    a = i * cs; b = a + cs if i < nt - 1 else n
                    th = threading.Thread(target=write_to_shared_array, args=(x, y, idx_ind, a, b))
                    th.start(); threads.append(th)
                for th in threads:
                    th.join()
                yield (x, y, idx_ind)
                self.current_ind += 1
        return _wrapper()


def make_rng(seed, stream, *keys):
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(stream)] + [int(k) for k in keys] + [0x39]))


def weather_noise(rng, shape, sigma, clip):
    d = rng.standard_normal(shape, dtype=np.float32) * np.float32(sigma)
    np.clip(d, -clip, clip, out=d)
    return d


def train_noise_batch(zf, window_positions, epoch):
    B, T, N, C = zf.shape; Cw = C - 2
    delta = np.zeros_like(zf, dtype=np.float32)
    for j, pos in enumerate(window_positions):
        rng = make_rng(SEED, 1, epoch, pos)
        delta[j, ..., :Cw] = weather_noise(rng, (T, N, Cw), NOISE_SIGMA, NOISE_CLIP)
    return (zf * (np.float32(1.0) + delta)).astype(np.float32)


def fixed_noise_array(n_windows, T, N, C, split):
    Cw = C - 2; out = np.zeros((n_windows, T, N, C), dtype=np.float32)
    split_id = 2 if split == 'val' else 3
    for pos in range(n_windows):
        rng = make_rng(SEED, split_id, pos)
        out[pos, ..., :Cw] = weather_noise(rng, (T, N, Cw), NOISE_SIGMA, NOISE_CLIP)
    return out


def apply_fixed_noise(zf, positions, noise_arr):
    return (zf * (np.float32(1.0) + noise_arr[positions])).astype(np.float32)


def compute_metrics(preds, labels):
    p = preds.squeeze(-1); y = labels.squeeze(-1)
    mask_value = torch.tensor(0.0)
    if y.min() < 1:
        mask_value = y.min()
    hs = []
    for h in range(p.shape[1]):
        mae, mape, rmse = compute_all_metrics(p[:, h, :], y[:, h, :], mask_value)
        hs.append({'horizon': h + 1, 'MAE': float(mae), 'RMSE': float(rmse), 'MAPE_pct': float(mape) * 100.0})
    ha = {'MAE_HA': float(np.mean([x['MAE'] for x in hs])),
          'RMSE_HA': float(np.mean([x['RMSE'] for x in hs])),
          'MAPE_HA_pct': float(np.mean([x['MAPE_pct'] for x in hs]))}
    pooled = {'MAE': float(masked_mae(p, y, mask_value).item()),
              'RMSE': float(masked_rmse(p, y, mask_value).item()),
              'MAPE_pct': float(masked_mape(p, y, mask_value).item()) * 100.0}
    return {'mask_value': float(mask_value), 'HA': ha, 'pooled': pooled, 'horizons': hs}


@torch.no_grad()
def evaluate_split(model, data, idx, input_dim, mean_t, std_t, device, noise_arr, noise_mode, full, batch_size=BS):
    model.eval(); n = len(idx) if full else (len(idx) // batch_size) * batch_size
    anchors_all = idx[:n]; preds_list = []; labels_list = []
    x_off = np.arange(-23, 1); y_off = np.arange(1, 25)
    for s in range(0, n, batch_size):
        anchors = anchors_all[s:s + batch_size]
        X = data[anchors[:, None] + x_off[None, :], :, :input_dim].astype(np.float32)
        Y = data[anchors[:, None] + y_off[None, :], :, :input_dim].astype(np.float32)
        c = Y[..., 1:].copy()
        if noise_mode == 'noisy':
            c = apply_fixed_noise(c, np.arange(s, s + len(anchors)), noise_arr)
        x_t = torch.from_numpy(X).to(device); c_t = torch.from_numpy(c).to(device)
        pred = model(x_t, c_t) * std_t + mean_t
        label = torch.from_numpy(Y[..., 0:1]).to(device) * std_t + mean_t
        preds_list.append(pred.detach().cpu()); labels_list.append(label.detach().cpu())
    return torch.cat(preds_list, 0), torch.cat(labels_list, 0), anchors_all


def build_model(cfg_ds):
    return CauAir(node_num=cfg_ds['nodes'], input_dim=cfg_ds['input_dim'], output_dim=1,
                  seq_len=SEQ_LEN, horizon=HORIZON, dim=cfg_ds['dim'], rank=cfg_ds['rank'], head=cfg_ds['head'])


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
    ds_key = args.dataset; cfg_ds = DATASETS[ds_key]
    out_dir = Path(args.out_dir) if args.out_dir else BASE / 'runs' / ds_key / 'cauair_c1' / f'seed_{SEED}'
    out_dir.mkdir(parents=True, exist_ok=True); (out_dir / 'logs').mkdir(exist_ok=True); (out_dir / 'predictions').mkdir(exist_ok=True)
    log_f = open(out_dir / 'logs' / 'train.log', 'a')
    def log(msg):
        line = f'{datetime.now().isoformat(timespec="seconds")} {msg}'
        print(line, flush=True); log_f.write(line + '\n'); log_f.flush()

    set_seed(SEED)
    torch.set_num_threads(3)
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable: refusing silent CPU fallback')
    device = torch.device(args.device)

    z = np.load(cfg_ds['his']); data = z['data']
    mean = float(z['mean']); std = float(z['std'])
    mean_t = torch.tensor(mean, dtype=torch.float32, device=device)
    std_t = torch.tensor(std, dtype=torch.float32, device=device)
    idx_train = np.load(OFFICIAL_IDX / f"{cfg_ds['idx_prefix']}_idx_train.npy")
    idx_val = np.load(OFFICIAL_IDX / f"{cfg_ds['idx_prefix']}_idx_val.npy")
    idx_test = np.load(OFFICIAL_IDX / f"{cfg_ds['idx_prefix']}_idx_test.npy")
    log(f'P39.8 CauAir+C1 start dataset={cfg_ds["name"]} run_seed={SEED} init_seed={SEED} '
        f'data={data.shape} splits={len(idx_train)}/{len(idx_val)}/{len(idx_test)}')

    model = build_model(cfg_ds).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [1, 38, 46, 54, 62, 70, 80], gamma=0.5)
    train_loader = IndexedDataLoader(data[..., :cfg_ds['input_dim']], idx_train, SEQ_LEN, HORIZON, BS, cfg_ds['input_dim'])
    val_keep = (len(idx_val) // BS) * BS
    log('precomputing fixed val noise ...')
    val_noise = fixed_noise_array(len(idx_val), HORIZON, cfg_ds['nodes'], cfg_ds['input_dim'] - 1, 'val')
    val_noise_sha = hashlib.sha256(val_noise.tobytes()).hexdigest()
    # frozen V30 reference noise for this dataset/seed
    ref_cfg_path = (P39_0 / 'runs' / ds_key / 'config.json') if SEED == 42 else (
        P39_2 / 'runs' / ds_key / 'v30' / f'seed_{SEED}' / 'config.json')
    ref_cfg = json.load(open(ref_cfg_path))
    ref_val_sha = ref_cfg['noise']['val_fixed_noise_sha256']
    shared_val = (val_noise_sha == ref_val_sha)
    log(f'val_noise_sha={val_noise_sha} frozen_v30_ref_sha={ref_val_sha} shared={shared_val}')
    if not shared_val:
        raise RuntimeError(f'VAL_NOISE_HASH_MISMATCH seed={SEED} dataset={ds_key}')

    config = {
        'status': 'RUNNING',
        'protocol': 'P39.8 CauAir+C1 under P39.0-R2 frozen protocol + accepted C1/V30 EMA and trend loss',
        'dataset': cfg_ds['name'], 'dataset_key': ds_key, 'run_seed': SEED,
        'model_init_seed': SEED,
        'data': {
            'his_path': str(cfg_ds['his'].relative_to(ROOT)), 'his_sha256': sha256_file(cfg_ds['his']),
            'mean': mean, 'std': std, 'shape': list(data.shape),
            'split_counts': {'train': int(len(idx_train)), 'val': int(len(idx_val)), 'test': int(len(idx_test))},
            'official_split_target_overlap': 23,
            'data_leakage_risk_note': 'Official splits retain 23-window target overlap; inherited from P39.0-R2, disclosed.',
            'split_paths': {k: str((OFFICIAL_IDX / f"{cfg_ds['idx_prefix']}_idx_{k}.npy").relative_to(ROOT)) for k in ['train', 'val', 'test']},
            'split_sha256': {k: sha256_file(OFFICIAL_IDX / f"{cfg_ds['idx_prefix']}_idx_{k}.npy") for k in ['train', 'val', 'test']},
        },
        'model': {
            'name': 'CauAir+C1', 'base_model': 'official CauAir', 'nodes': cfg_ds['nodes'],
            'input_dim': cfg_ds['input_dim'], 'output_dim': 1, 'seq_len': SEQ_LEN, 'horizon': HORIZON,
            'dim': cfg_ds['dim'], 'head': cfg_ds['head'], 'rank': cfg_ds['rank'],
            'dropout_actual': 0.3, 'params': int(sum(p.numel() for p in model.parameters())),
            'evaluator': 'EMA', 'ema_beta': EMA_BETA,
            'trend_loss': {'type': 'SmoothL1 first-difference', 'beta': TREND_BETA, 'weight': TREND_WEIGHT,
                           'microbatch': MICRO, 'effective_batch': BS},
        },
        'training': {
            'optimizer': 'Adam', 'lr': LR, 'weight_decay': WD,
            'scheduler': 'MultiStepLR', 'milestones': [1, 38, 46, 54, 62, 70, 80], 'gamma': 0.5,
            'clip_grad_norm': CLIP_GRAD, 'batch_size': BS, 'microbatch': MICRO,
            'max_epochs': args.max_epochs, 'patience': PATIENCE,
            'fp32': True, 'amp': False,
            'selection': 'best noisy Val masked MAE (official Val loader)',
            'init_convention': 'same as P39.0-R2 CauAir: torch.manual_seed(seed)',
            'data_order': 'same official IndexedDataLoader np.random.permutation seeded as P39.0-R2 CauAir',
            'loss': 'official masked_mae (physical) + 0.1 * trend SmoothL1(beta=10)',
        },
        'noise': {
            'formula': 'zf_noisy = zf * (1 + delta); delta ~ N(0, 0.025^2), clipped [-0.05,+0.05]',
            'space': 'official standardized covariate space',
            'channels': 'future real weather only; exclude last two time-encoding channels',
            'train_rng': 'SeedSequence([seed,1,epoch,window_pos,0x39]); dynamic per epoch/window; independent of batch partition',
            'val_rng': 'SeedSequence([seed,2,window_pos,0x39]); fixed per window; independent of batch partition/model',
            'test_rng': 'SeedSequence([seed,3,window_pos,0x39]); fixed per window; independent of batch partition/model',
            'val_fixed_noise_shape': list(val_noise.shape), 'val_fixed_noise_sha256': val_noise_sha,
            'shared_val_noise_with_frozen_v30': shared_val,
            'frozen_v30_ref_config': str(ref_cfg_path.relative_to(ROOT)),
            'frozen_v30_ref_val_sha256': ref_val_sha,
        },
        'official_loader': {
            'train_keep': int((len(idx_train) // BS) * BS), 'train_drop': int(len(idx_train) - (len(idx_train) // BS) * BS),
            'val_keep': int(val_keep), 'val_drop': int(len(idx_val) - val_keep),
            'test_keep': int((len(idx_test) // BS) * BS), 'test_drop': int(len(idx_test) - (len(idx_test) // BS) * BS),
        },
        'strategy_audit': {
            'base_cauair_config': 'P39.0-R2 official CauAir (same model/data/optimizer/scheduler/clip/epochs/patience/noise/eval)',
            'added_strategies': ['EMA beta=0.995', 'trend loss SmoothL1 beta=10 weight=0.1 microbatch=32'],
            'accepted_sources': [
                'SQRNet_V30_Ablation_Server_Code_P37/scripts/train.py',
                'SQRNet_V30_Ablation_Server_Code_P37/src/losses.py',
                'P39_1_V30_Paired_Original_Protocol/scripts/train_v30_r2.py',
                'P39_2_Multiseed_Significance/scripts/train_v30_p39_2.py',
            ],
        },
    }
    (out_dir / 'config.json').write_text(json.dumps(config, indent=2))
    (out_dir / 'noise_manifest.json').write_text(json.dumps({
        'seed': SEED, 'sigma_pct': NOISE_SIGMA, 'clip_pct': NOISE_CLIP,
        'train_rule': 'SeedSequence([seed,1,epoch,window_pos,0x39])',
        'val_rule': 'SeedSequence([seed,2,window_pos,0x39])',
        'test_rule': 'SeedSequence([seed,3,window_pos,0x39])',
        'val_fixed_noise_sha256': val_noise_sha,
        'shared_val_noise_with_frozen_v30': shared_val,
        'val_sample_indices': list(range(len(idx_val))), 'val_anchors': idx_val.tolist(),
        'test_sample_indices': list(range(len(idx_test))), 'test_anchors': idx_test.tolist(),
    }, indent=2))

    best_path = out_dir / 'best_val_mae.pt'; last_path = out_dir / 'last.pt'
    epoch_log_path = out_dir / 'epochs.jsonl'; progress_path = out_dir / 'progress.json'
    best_val = float('inf'); best_epoch = 0; wait = 0; epochs_completed = 0; global_step = 0
    for epoch in range(args.max_epochs):
        model.train(); train_loader.shuffle()
        lr_used = optimizer.param_groups[0]['lr']
        train_losses = []; main_losses = []; trend_losses = []; t1 = time.time()
        for batch_idx, (X, Y, anchors) in enumerate(train_loader.get_iterator()):
            if args.smoke_batches and batch_idx >= args.smoke_batches:
                break
            window_positions = [train_loader.anchor_to_pos[int(a)] for a in anchors]
            X_t = torch.from_numpy(X).to(device)
            Y_t = torch.from_numpy(Y).to(device)
            truth = Y_t[..., 0:1] * std_t + mean_t
            last = (X_t[:, -1, :, 0:1] * std_t + mean_t)
            c = Y[..., 1:].copy()
            c = train_noise_batch(c, window_positions, epoch)
            c_t = torch.from_numpy(c).to(device)
            null = truth.min() if truth.min() < 1 else torch.tensor(0.0, device=device, dtype=truth.dtype)
            valid = torch.isfinite(truth) & (truth != null); total = valid.sum()
            pairs = valid.clone(); pairs[:, 1:] &= valid[:, :-1]; pairs[:, 0] &= torch.isfinite(last) & (last > 0)
            pair_total = pairs.sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            main_sum = 0.0; trend_sum = 0.0
            for j in range(0, BS, MICRO):
                pred = model(X_t[j:j + MICRO], c_t[j:j + MICRO]) * std_t + mean_t
                lm, lt, pm = losses(pred, truth[j:j + MICRO], last[j:j + MICRO], beta=TREND_BETA, null_value=null)
                wt = lt * (pm.sum() / pair_total)
                wm = lm * (valid[j:j + MICRO].sum() / total)
                loss = wm + TREND_WEIGHT * wt
                if not torch.isfinite(loss):
                    raise RuntimeError('nonfinite loss')
                loss.backward()
                main_sum += float(wm.detach()); trend_sum += float(wt.detach())
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)
            if not torch.isfinite(gn):
                raise RuntimeError('nonfinite gradient')
            optimizer.step(); global_step += 1
            with torch.no_grad():
                torch._foreach_lerp_(tuple(ema.parameters()), tuple(model.parameters()), 1 - EMA_BETA)
            main_losses.append(main_sum); trend_losses.append(trend_sum)
            train_losses.append(main_sum + TREND_WEIGHT * trend_sum)
        train_time = time.time() - t1
        scheduler.step()
        with torch.no_grad():
            for eb, ob in zip(ema.buffers(), model.buffers()):
                eb.copy_(ob)
        t2 = time.time()
        val_preds, val_labels, val_anchors = evaluate_split(ema, data, idx_val, cfg_ds['input_dim'], mean_t, std_t,
                                                            device, val_noise, 'noisy', full=False)
        val_metrics = compute_metrics(val_preds, val_labels)
        val_loss = val_metrics['pooled']['MAE']
        val_time = time.time() - t2
        improved = val_loss < best_val
        if improved:
            best_val = val_loss; best_epoch = epoch + 1; wait = 0
            state = {'ema_state_dict': ema.state_dict(), 'model_state_dict': model.state_dict(),
                     'epoch': best_epoch, 'val_loss': best_val, 'val_metrics': val_metrics,
                     'config': config, 'dataset': cfg_ds['name'], 'seed': SEED, 'evaluator': 'EMA'}
            tmp = best_path.with_suffix('.pt.tmp'); torch.save(state, tmp); os.replace(tmp, best_path)
        else:
            wait += 1
        epochs_completed = epoch + 1
        row = {'epoch': epochs_completed, 'global_step': global_step,
               'train_loss': float(np.mean(train_losses)), 'train_main': float(np.mean(main_losses)),
               'train_trend': float(np.mean(trend_losses)),
               'train_time_s': train_time,
               'val_loss_pooled_mae': val_loss, 'val_MAE_HA': val_metrics['HA']['MAE_HA'],
               'val_RMSE_HA': val_metrics['HA']['RMSE_HA'], 'val_MAPE_HA_pct': val_metrics['HA']['MAPE_HA_pct'],
               'val_time_s': val_time, 'lr_used': lr_used, 'improved': improved, 'best_val': best_val,
               'best_epoch': best_epoch, 'wait': wait}
        with open(epoch_log_path, 'a') as f:
            f.write(json.dumps(row) + '\n')
        progress = {'dataset': cfg_ds['name'], 'seed': SEED, 'epochs_completed': epochs_completed,
                    'global_updates': global_step, 'best_epoch': best_epoch, 'best_val_loss': best_val,
                    'wait': wait, 'done': False, 'stop_reason': '', 'last_row': row}
        progress_path.write_text(json.dumps(progress, indent=2))
        last_state = {'model_state_dict': model.state_dict(), 'ema_state_dict': ema.state_dict(),
                      'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict(),
                      'epoch': epochs_completed, 'global_step': global_step, 'best_epoch': best_epoch,
                      'best_val': best_val, 'config': config,
                      'torch_rng_state': torch.get_rng_state(),
                      'cuda_rng_state': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                      'numpy_rng_state': np.random.get_state()}
        tmp = last_path.with_suffix('.pt.tmp'); torch.save(last_state, tmp); os.replace(tmp, last_path)
        log(f'epoch={epochs_completed} train_loss={row["train_loss"]:.4f} main={row["train_main"]:.4f} '
            f'trend={row["train_trend"]:.4f} val_pooled_mae={val_loss:.4f} val_HA_MAE={row["val_MAE_HA"]:.4f} '
            f'best={best_val:.4f}@{best_epoch} wait={wait}')
        if args.smoke_batches:
            log(f'SMOKE_DONE batches={args.smoke_batches}'); break
        if wait >= PATIENCE:
            progress['done'] = True; progress['stop_reason'] = 'early_stopping_patience_30'
            progress_path.write_text(json.dumps(progress, indent=2)); log(f'Early stop at epoch {epochs_completed}')
            break
    if args.smoke_batches:
        log('smoke run complete'); log_f.close(); return

    ck = torch.load(best_path, map_location=device, weights_only=False)
    ema.load_state_dict(ck['ema_state_dict']); ema.eval()
    log(f'loaded best EMA checkpoint epoch={ck["epoch"]} val_loss={ck["val_loss"]:.6f}')
    test_noise = fixed_noise_array(len(idx_test), HORIZON, cfg_ds['nodes'], cfg_ds['input_dim'] - 1, 'test')
    test_noise_sha = hashlib.sha256(test_noise.tobytes()).hexdigest()
    ref_test_sha = None
    if SEED == 42:
        ref_test_manifest = json.load(open(P39_0 / 'runs' / ds_key / 'test_noise_manifest.json'))
        ref_test_sha = ref_test_manifest['sha256']
    else:
        ref_test_sha = ref_cfg['noise'].get('test_fixed_noise_sha256')
    shared_test = (test_noise_sha == ref_test_sha)
    log(f'test_noise_sha={test_noise_sha} frozen_v30_ref_sha={ref_test_sha} shared={shared_test}')
    if not shared_test:
        raise RuntimeError(f'TEST_NOISE_HASH_MISMATCH seed={SEED} dataset={ds_key}')
    test_results = {}
    for full, coverage in [(True, 'full'), (False, 'official_loader')]:
        for mode in ['noisy', 'clean']:
            key = f'{mode}_{coverage}'
            preds, labels, anchors = evaluate_split(ema, data, idx_test, cfg_ds['input_dim'], mean_t, std_t,
                                                    device, test_noise, mode, full=full)
            metrics = compute_metrics(preds, labels)
            test_results[key] = {'coverage': coverage, 'noise_mode': mode, 'n_windows': int(preds.shape[0]), 'metrics': metrics}
            npz_path = out_dir / 'predictions' / f'test_{key}.npz'
            truth_np = labels.squeeze(-1).numpy().astype(np.float32)
            pred_np = preds.squeeze(-1).numpy().astype(np.float32)
            mask_value_np = float(metrics['mask_value'])
            valid_mask = np.isfinite(truth_np) & (truth_np != mask_value_np)
            target_indices = np.asarray(anchors, dtype=np.int64)[:, None] + np.arange(1, 25, dtype=np.int64)[None, :]
            np.savez_compressed(npz_path, pred=pred_np, truth=truth_np,
                                anchors=np.asarray(anchors), sample_indices=np.arange(len(anchors), dtype=np.int64),
                                valid_mask=valid_mask.astype(bool), target_indices=target_indices,
                                noise_seed=np.int64(SEED), noise_stream=np.int64(3 if mode == 'noisy' else 0),
                                noise_mode=np.array(mode))
            test_results[key]['prediction_file'] = str(npz_path.resolve().relative_to(ROOT))
            test_results[key]['prediction_sha256'] = sha256_file(npz_path)
            log(f'test {key}: n={preds.shape[0]} MAE_HA={metrics["HA"]["MAE_HA"]:.4f} '
                f'RMSE_HA={metrics["HA"]["RMSE_HA"]:.4f} MAPE_HA={metrics["HA"]["MAPE_HA_pct"]:.4f}% '
                f'pooled_MAE={metrics["pooled"]["MAE"]:.4f}')
    (out_dir / 'test_results.json').write_text(json.dumps(test_results, indent=2))
    (out_dir / 'test_noise_manifest.json').write_text(json.dumps({
        'seed': SEED, 'rule': 'SeedSequence([seed,3,window_pos,0x39])', 'shape': list(test_noise.shape),
        'sha256': test_noise_sha, 'shared_test_noise_with_frozen_v30': shared_test,
        'frozen_v30_ref_test_sha256': ref_test_sha,
        'test_sample_indices': list(range(len(idx_test))), 'test_anchors': idx_test.tolist(),
    }, indent=2))
    progress['done'] = True; progress['stop_reason'] = progress.get('stop_reason') or 'completed'
    progress['epochs_completed'] = epochs_completed; progress_path.write_text(json.dumps(progress, indent=2))
    config['status'] = 'COMPLETED'
    config['noise']['test_fixed_noise_sha256'] = test_noise_sha
    config['noise']['shared_test_noise_with_frozen_v30'] = shared_test
    config['noise']['frozen_v30_ref_test_sha256'] = ref_test_sha
    (out_dir / 'config.json').write_text(json.dumps(config, indent=2))
    log(f'DONE dataset={cfg_ds["name"]} epochs={epochs_completed} best={best_val:.6f}@{best_epoch}')
    log_f.close()


if __name__ == '__main__':
    main()
