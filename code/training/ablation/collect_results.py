#!/usr/bin/env python3
"""P39.3 finalization: 18 ablation runs + reused P39.2 A0; stats, paired degradation, horizons, package."""
from __future__ import annotations
import csv, hashlib, json, os, zipfile
from pathlib import Path
import numpy as np
import torch

ROOT = Path('/root/gpufree-data/lost+found')
BASE = ROOT / 'P39_3_Ablation_Formal'
P39_2 = ROOT / 'P39_2_Multiseed_Significance'
P39_1 = ROOT / 'P39_1_V30_Paired_Original_Protocol'
P37 = ROOT / 'SQRNet_V30_Ablation_Server_Code_P37'
SEEDS = [42, 2026, 3407]
VARIANTS = ['a0', 'a1', 'a2', 'a3']
DATASETS = {'knowair': 'KnowAir', 'ccaq': 'CCAQ'}
COMBOS = ['noisy_full', 'clean_full', 'noisy_official_loader', 'clean_official_loader']
METRICS = [('MAE_HA', 'MAE_HA'), ('RMSE_HA', 'RMSE_HA'), ('MAPE_HA_pct', 'MAPE_HA_pct')]


def sha(p: Path):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def rd(p): return list(csv.DictReader(open(p)))
def wr(p, rows):
    if not rows: return
    with open(p, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def run_dir(ds_key, variant, seed):
    if variant == 'a0':
        if seed == 42:
            return P39_1 / 'runs' / ds_key
        return P39_2 / 'runs' / ds_key / 'v30' / f'seed_{seed}'
    return BASE / 'runs' / ds_key / variant / f'seed_{seed}'


def load_run(ds_key, variant, seed):
    rd_dir = run_dir(ds_key, variant, seed)
    p = rd_dir / 'progress.json'
    tr = rd_dir / 'test_results.json'
    cfgp = rd_dir / 'config.json'
    if not (p.exists() and tr.exists() and cfgp.exists()):
        return None
    progress = json.load(open(p)); trd = json.load(open(tr)); cfg = json.load(open(cfgp))
    train_s = val_s = 0.0
    ep = rd_dir / 'epochs.jsonl'
    if ep.exists():
        for line in ep.read_text().splitlines():
            try:
                r = json.loads(line); train_s += float(r.get('train_time_s', 0)); val_s += float(r.get('val_time_s', 0))
            except Exception: pass
    return {'dir': rd_dir, 'progress': progress, 'test': trd, 'config': cfg, 'train_s': train_s, 'val_s': val_s}


run_rows = []
horizon_rows = []
h6_per_run = []
all_runs = {}
for ds_key, ds_name in DATASETS.items():
    for variant in VARIANTS:
        for seed in SEEDS:
            d = load_run(ds_key, variant, seed)
            if d is None:
                print('MISSING', ds_name, variant, seed); continue
            all_runs[(ds_name, variant, seed)] = d
            prog = d['progress']; cfg = d['config']; trd = d['test']
            m_nf = trd['noisy_full']['metrics']
            m_cf = trd['clean_full']['metrics']
            m_no = trd['noisy_official_loader']['metrics']
            m_co = trd['clean_official_loader']['metrics']
            row = {
                'dataset': ds_name, 'variant': variant.upper(), 'seed': seed,
                'model': cfg.get('model', {}).get('name', ''),
                'best_epoch': prog.get('best_epoch'), 'stop_epoch': prog.get('epochs_completed'),
                'stop_reason': prog.get('stop_reason'), 'best_val_masked_mae': prog.get('best_val_loss'),
                'params': cfg.get('model', {}).get('params'),
                'train_time_s': round(d['train_s'], 2), 'val_time_s': round(d['val_s'], 2),
                'total_time_s': round(d['train_s'] + d['val_s'], 2),
                'noisy_full_MAE_HA': m_nf['HA']['MAE_HA'], 'noisy_full_RMSE_HA': m_nf['HA']['RMSE_HA'], 'noisy_full_MAPE_HA_pct': m_nf['HA']['MAPE_HA_pct'],
                'clean_full_MAE_HA': m_cf['HA']['MAE_HA'], 'clean_full_RMSE_HA': m_cf['HA']['RMSE_HA'], 'clean_full_MAPE_HA_pct': m_cf['HA']['MAPE_HA_pct'],
                'noisy_official_loader_MAE_HA': m_no['HA']['MAE_HA'], 'clean_official_loader_MAE_HA': m_co['HA']['MAE_HA'],
                'n_windows_full': trd['noisy_full']['n_windows'],
                'run_dir': str(d['dir'].relative_to(ROOT)),
            }
            run_rows.append(row)
            for combo in COMBOS:
                for hrow in trd[combo]['metrics']['horizons']:
                    horizon_rows.append({'dataset': ds_name, 'variant': variant.upper(), 'seed': seed, 'combo': combo,
                                         'horizon': hrow['horizon'], 'MAE': hrow['MAE'], 'RMSE': hrow['RMSE'], 'MAPE_pct': hrow['MAPE_pct']})
                for hname, idx in [('H6', 5), ('H12', 11), ('H24', 23)]:
                    hrow = trd[combo]['metrics']['horizons'][idx]
                    h6_per_run.append({'dataset': ds_name, 'variant': variant.upper(), 'seed': seed, 'combo': combo,
                                       'horizon_name': hname, 'horizon_index_zero_based': idx,
                                       'MAE': hrow['MAE'], 'RMSE': hrow['RMSE'], 'MAPE_pct': hrow['MAPE_pct']})
wr(BASE / 'P39_3_ALL_RUN_RESULTS.csv', run_rows)
wr(BASE / 'P39_3_HORIZON_METRICS.csv', horizon_rows)
wr(BASE / 'P39_3_H6_H12_H24_PER_RUN.csv', h6_per_run)

# Mean ± sample SD
mean_rows = []
for ds_name in DATASETS.values():
    for variant in VARIANTS:
        for combo in COMBOS:
            for metric, key in METRICS:
                vals = [float(r[f'{combo}_{key}']) for r in run_rows if r['dataset'] == ds_name and r['variant'] == variant.upper() and f'{combo}_{key}' in r]
                if not vals: continue
                mean_rows.append({'dataset': ds_name, 'variant': variant.upper(), 'combo': combo, 'metric': metric,
                                  'n_seeds': len(vals), 'mean': float(np.mean(vals)),
                                  'sample_sd': float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                                  'min': float(np.min(vals)), 'max': float(np.max(vals))})
wr(BASE / 'P39_3_MEAN_SD.csv', mean_rows)

# Paired degradation vs A0 (same dataset/seed/combo); positive = worse than A0
per_seed_deg = []
for ds_name in DATASETS.values():
    for variant in ['a1', 'a2', 'a3']:
        for seed in SEEDS:
            a0 = all_runs.get((ds_name, 'a0', seed)); vv = all_runs.get((ds_name, variant, seed))
            if not a0 or not vv: continue
            for combo in COMBOS:
                for metric, key in METRICS:
                    a0v = a0['test'][combo]['metrics']['HA'][key]
                    vv_val = vv['test'][combo]['metrics']['HA'][key]
                    deg = (vv_val - a0v) / a0v * 100.0
                    per_seed_deg.append({'dataset': ds_name, 'variant': variant.upper(), 'seed': seed, 'combo': combo,
                                         'metric': metric, 'a0_v30_value': a0v, 'variant_value': vv_val,
                                         'degradation_pct_positive_worse': deg,
                                         'relative_change_pct_positive_better': -deg})
wr(BASE / 'P39_3_PAIRED_DEGRADATION_PER_SEED.csv', per_seed_deg)

deg_summary = []
for ds_name in DATASETS.values():
    for variant in ['a1', 'a2', 'a3']:
        for combo in COMBOS:
            for metric, key in METRICS:
                rr = [r for r in per_seed_deg if r['dataset'] == ds_name and r['variant'] == variant.upper() and r['combo'] == combo and r['metric'] == metric]
                if not rr: continue
                vals = [r['degradation_pct_positive_worse'] for r in rr]
                deg_summary.append({'dataset': ds_name, 'variant': variant.upper(), 'combo': combo, 'metric': metric,
                                    'n_seeds': len(vals), 'degradation_mean_pct': float(np.mean(vals)),
                                    'degradation_sample_sd_pct': float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                                    'n_seeds_degraded_positive': int(sum(v > 0 for v in vals)),
                                    'n_seeds_improved_negative': int(sum(v < 0 for v in vals)),
                                    'min_degradation_pct': float(np.min(vals)), 'max_degradation_pct': float(np.max(vals))})
wr(BASE / 'P39_3_PAIRED_DEGRADATION.csv', deg_summary)

# H6/H12/H24 mean±sd
h6_mean = []
for ds_name in DATASETS.values():
    for variant in VARIANTS:
        for combo in COMBOS:
            for hname in ['H6', 'H12', 'H24']:
                for met in ['MAE', 'RMSE', 'MAPE_pct']:
                    vals = [float(r[met]) for r in h6_per_run if r['dataset'] == ds_name and r['variant'] == variant.upper() and r['combo'] == combo and r['horizon_name'] == hname]
                    if not vals: continue
                    h6_mean.append({'dataset': ds_name, 'variant': variant.upper(), 'combo': combo, 'horizon_name': hname,
                                    'metric': met, 'n_seeds': len(vals), 'mean': float(np.mean(vals)),
                                    'sample_sd': float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0})
wr(BASE / 'P39_3_H6_H12_H24_MEAN_SD.csv', h6_mean)

# Verification
ver = {'phase': 'P39.3', 'n_runs_expected': 24, 'n_runs_found': len(run_rows), 'runs': {}, 'all_ok': True}
# import model for strict load check
import sys
sys.path.insert(0, str(P37))
from src.models.sqrnet_v300 import SQRNetV300
for (ds_name, variant, seed), d in all_runs.items():
    key = f'{ds_name}_{variant.upper()}_{seed}'
    checks = {}
    try:
        trd = d['test']; ok_keys = all(k in trd for k in COMBOS)
        checks['test_keys_ok'] = ok_keys
        pred_ok = True
        for combo in COMBOS:
            npz = d['dir'] / 'predictions' / f'test_{combo}.npz'
            if not npz.exists(): pred_ok = False; break
            z = np.load(npz)
            if not (np.isfinite(z['pred']).all() and np.isfinite(z['truth']).all()): pred_ok = False; break
            # anchor/truth match A0 same ds/combo
            a0 = all_runs.get((ds_name, 'a0', seed))
            if a0:
                za = np.load(a0['dir'] / 'predictions' / f'test_{combo}.npz')
                if not (np.array_equal(z['anchors'], za['anchors']) and np.array_equal(z['truth'], za['truth'])): pred_ok = False; break
        checks['predictions_ok'] = pred_ok
        # strict load best checkpoint
        ck = torch.load(d['dir'] / 'best_val_mae.pt', map_location='cpu', weights_only=False)
        cfg = d['config']; ds_key = 'knowair' if ds_name == 'KnowAir' else 'ccaq'
        nodes = 184 if ds_key == 'knowair' else 209; features = 13 if ds_key == 'knowair' else 10
        step = 3 if ds_key == 'knowair' else 1; heads = 2 if ds_key == 'knowair' else 4; rank = 10 if ds_key == 'knowair' else 108
        eps_raw = 6.668750252843586 if ds_key == 'knowair' else 4.4315788787947925
        std = cfg['data']['std']; eps_norm = eps_raw / std
        var = 'full' if variant == 'a0' else variant
        model = SQRNetV300(nodes, features - 1, step, eps_normalized=eps_norm, dim=128, heads=heads, rank=rank, variant=var)
        if variant == 'a0':
            sd = ck['ema_state_dict']
        else:
            sd = ck['ema_state_dict']
        model.load_state_dict(sd, strict=True)
        checks['strict_load_ok'] = True
        checks['best_epoch'] = ck.get('epoch')
    except Exception as e:
        checks['error'] = str(e)
        checks['strict_load_ok'] = False
    ver['runs'][key] = checks
    if not (checks.get('test_keys_ok') and checks.get('predictions_ok') and checks.get('strict_load_ok')):
        ver['all_ok'] = False
with open(BASE / 'P39_3_VERIFICATION.json', 'w') as f:
    json.dump(ver, f, indent=2)

print('FINALIZE_TABLES_DONE', len(run_rows), 'all_ok', ver['all_ok'])
