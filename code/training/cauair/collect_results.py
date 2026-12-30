#!/usr/bin/env python3
"""P39.8 harvest: paper tables, paired improvements, per-node errors, verification.

Reads only already-produced artifacts (test_results.json, prediction NPZ,
epochs.jsonl, progress.json, config.json, noise manifests, driver.log and the
external resource samples). Never modifies a run directory.

Sources
  CauAir seed42   : P39_0_CauAir_Original_Protocol/runs/{ds}
  CauAir s2026/3407, CauAir+C1 s42/2026/3407 : this phase's runs/ directory
  SQRNet V30 s42  : P39_1_V30_Paired_Original_Protocol/runs/{ds}
  SQRNet V30 s2026/3407 : P39_2_Multiseed_Significance/runs/{ds}/v30/seed_{s}
  DAG-Adapted     : P39_6_Baseline_Perturbation_Comparison/runs/dag/{ds}/seed_{s}

Legacy seed42 NPZ files carry only pred/truth/anchors/sample_indices, so the
valid mask is reconstructed as (truth != mask_value) & isfinite(truth) using the
mask_value recorded in that run's own test_results.json. This reconstruction is
verified bit-identical to the native valid_mask of the newer NPZ files.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, subprocess, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path('/root/gpufree-data/lost+found')
BASE = ROOT / 'P39_8_Final_Three_Seed_Completion'
TABLES = BASE / 'tables'
ANALYSIS = BASE / 'analysis'
RESULTS = BASE / 'results'
for d in (TABLES, ANALYSIS, RESULTS):
    d.mkdir(parents=True, exist_ok=True)

P39_0 = ROOT / 'P39_0_CauAir_Original_Protocol'
P39_1 = ROOT / 'P39_1_V30_Paired_Original_Protocol'
P39_2 = ROOT / 'P39_2_Multiseed_Significance'
P39_6 = ROOT / 'P39_6_Baseline_Perturbation_Comparison'

MODELS = ['cauair', 'cauair_c1', 'v30', 'dag']
MODEL_LABEL = {'cauair': 'CauAir', 'cauair_c1': 'CauAir+C1', 'v30': 'SQRNet V30', 'dag': 'DAG-Adapted'}
SEEDS = [42, 2026, 3407]
NEW_RUNS = [('cauair', 2026), ('cauair', 3407),
            ('cauair_c1', 42), ('cauair_c1', 2026), ('cauair_c1', 3407)]
COMBOS = ['noisy_full', 'clean_full', 'noisy_official_loader', 'clean_official_loader']
METRICS = ['MAE_HA', 'RMSE_HA', 'MAPE_HA_pct']
DATASETS = {'knowair': {'name': 'KnowAir', 'hours_per_step': 3, 'nodes': 184},
            'ccaq': {'name': 'CCAQ', 'hours_per_step': 1, 'nodes': 209}}
PAIRS = [('cauair_c1', 'cauair', 'CauAir+C1 vs CauAir'),
         ('v30', 'cauair_c1', 'SQRNet V30 vs CauAir+C1'),
         ('v30', 'cauair', 'SQRNet V30 vs CauAir')]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def run_dir(model: str, ds: str, seed: int) -> Path:
    if model == 'cauair':
        return (P39_0 / 'runs' / ds) if seed == 42 else (BASE / 'runs' / ds / 'cauair' / f'seed_{seed}')
    if model == 'cauair_c1':
        return BASE / 'runs' / ds / 'cauair_c1' / f'seed_{seed}'
    if model == 'v30':
        return (P39_1 / 'runs' / ds) if seed == 42 else (P39_2 / 'runs' / ds / 'v30' / f'seed_{seed}')
    return P39_6 / 'runs' / 'dag' / ds / f'seed_{seed}'


def is_new(model: str, seed: int) -> bool:
    return (model, seed) in NEW_RUNS


def load_results(model: str, ds: str, seed: int):
    p = run_dir(model, ds, seed) / 'test_results.json'
    if not p.exists():
        return None
    return json.loads(p.read_text())


def load_pred(model: str, ds: str, seed: int, combo: str):
    d = run_dir(model, ds, seed)
    p = d / 'predictions' / f'test_{combo}.npz'
    if not p.exists():
        return None
    res = load_results(model, ds, seed)
    if res is None:
        return None
    z = np.load(p)
    mv = np.float32(res[combo]['metrics']['mask_value'])
    out = {'pred': z['pred'], 'truth': z['truth'], 'anchors': z['anchors'],
           'sample_indices': z['sample_indices'], 'mask_value': float(mv)}
    if 'valid_mask' in z.files:
        out['valid_mask'] = z['valid_mask'].astype(bool)
        out['mask_source'] = 'native'
    else:
        out['valid_mask'] = (z['truth'] != mv) & np.isfinite(z['truth'])
        out['mask_source'] = 'derived(truth!=mask_value)'
    out['target_indices'] = z['target_indices'] if 'target_indices' in z.files else \
        (z['anchors'][:, None] + np.arange(1, 25, dtype=np.int64)[None, :])
    out['noise_seed'] = int(z['noise_seed']) if 'noise_seed' in z.files else None
    out['noise_stream'] = int(z['noise_stream']) if 'noise_stream' in z.files else None
    out['noise_mode'] = str(z['noise_mode']) if 'noise_mode' in z.files else None
    return out


def mean_sd(vals):
    a = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    if a.size == 0:
        return None, None
    return float(a.mean()), (float(a.std(ddof=1)) if a.size > 1 else None)


def write_csv(path: Path, rows, header=None):
    rows = list(rows)
    if not rows:
        path.write_text('')
        return
    header = header or list(rows[0].keys())
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ---------------------------------------------------------------- A: per-seed
def section_per_seed():
    rows, status = [], []
    for ds in DATASETS:
        for model in MODELS:
            for seed in SEEDS:
                d = run_dir(model, ds, seed)
                res = load_results(model, ds, seed)
                prog = None
                pp = d / 'progress.json'
                if pp.exists():
                    prog = json.loads(pp.read_text())
                status.append({
                    'dataset': DATASETS[ds]['name'], 'model': MODEL_LABEL[model], 'model_key': model,
                    'seed': seed, 'new_in_p39_8': is_new(model, seed),
                    'run_dir': str(d.relative_to(ROOT)), 'exists': d.exists(),
                    'test_results': res is not None,
                    'done': (prog or {}).get('done'), 'epochs_completed': (prog or {}).get('epochs_completed'),
                    'best_epoch': (prog or {}).get('best_epoch'),
                    'best_val_mae': (prog or {}).get('best_val_loss'),
                    'stop_reason': (prog or {}).get('stop_reason'),
                })
                if res is None:
                    continue
                for combo in COMBOS:
                    m = res[combo]['metrics']
                    rows.append({
                        'dataset': DATASETS[ds]['name'], 'model': MODEL_LABEL[model], 'model_key': model,
                        'seed': seed, 'combo': combo, 'n_windows': res[combo]['n_windows'],
                        'MAE_HA': m['HA']['MAE_HA'], 'RMSE_HA': m['HA']['RMSE_HA'], 'MAPE_HA_pct': m['HA']['MAPE_HA_pct'],
                        'pooled_MAE': m['pooled']['MAE'], 'pooled_RMSE': m['pooled']['RMSE'],
                        'pooled_MAPE_pct': m['pooled']['MAPE_pct'],
                        'best_epoch': (prog or {}).get('best_epoch'),
                        'epochs_completed': (prog or {}).get('epochs_completed'),
                        'stop_reason': (prog or {}).get('stop_reason'),
                        'best_val_noisy_MAE': (prog or {}).get('best_val_loss'),
                    })
    write_csv(TABLES / 'P39_8_PER_SEED_RESULTS.csv', rows)
    write_csv(TABLES / 'P39_8_RUN_STATUS.csv', status)
    return rows, status


# ------------------------------------------------------- B: three-seed table
def section_three_seed(per_seed):
    idx = defaultdict(dict)
    for r in per_seed:
        idx[(r['dataset'], r['model_key'], r['combo'])][r['seed']] = r
    rows = []
    for (dsn, model, combo), byseed in idx.items():
        row = {'dataset': dsn, 'model': MODEL_LABEL[model], 'model_key': model, 'combo': combo,
               'n_seeds': len(byseed), 'seeds': '|'.join(str(s) for s in sorted(byseed))}
        for metric in METRICS + ['pooled_MAE', 'pooled_RMSE', 'pooled_MAPE_pct']:
            mu, sd = mean_sd([v[metric] for v in byseed.values()])
            row[f'{metric}_mean'] = mu
            row[f'{metric}_sample_sd'] = sd
        rows.append(row)
    rows.sort(key=lambda r: (r['dataset'], MODELS.index(r['model_key']), COMBOS.index(r['combo'])))
    write_csv(TABLES / 'P39_8_THREE_SEED_MAIN_TABLE.csv', rows)
    return rows


# ------------------------------------------- C: paired improvements per seed
def section_paired(per_seed):
    idx = defaultdict(dict)
    for r in per_seed:
        idx[(r['dataset'], r['model_key'], r['combo'], r['seed'])] = r
    per_rows, agg_rows = [], []
    for ds in DATASETS:
        dsn = DATASETS[ds]['name']
        for a, b, label in PAIRS:
            for combo in COMBOS:
                for metric in METRICS:
                    vals = []
                    for seed in SEEDS:
                        ra = idx.get((dsn, a, combo, seed))
                        rb = idx.get((dsn, b, combo, seed))
                        if not ra or not rb:
                            continue
                        va, vb = ra[metric], rb[metric]
                        # Sign convention: POSITIVE means model_a has the lower
                        # (better) error, matching the bootstrap table where
                        # observed_paired_improvement_pct > 0 means the challenger
                        # wins. The previous (va-vb)/va form produced negative
                        # numbers for improvements, which contradicted bootstrap.
                        imp = (vb - va) / va * 100.0
                        vals.append(imp)
                        per_rows.append({'dataset': dsn, 'pair': label, 'model_a': a, 'model_b': b,
                                         'seed': seed, 'combo': combo, 'metric': metric,
                                         'value_a': va, 'value_b': vb,
                                         'improvement_pct': imp,
                                         'a_better': bool(va < vb)})
                    if vals:
                        mu, sd = mean_sd(vals)
                        agg_rows.append({'dataset': dsn, 'pair': label, 'combo': combo, 'metric': metric,
                                         'n_seeds': len(vals), 'mean_improvement_pct': mu,
                                         'sample_sd_improvement_pct': sd,
                                         'min_improvement_pct': float(np.min(vals)),
                                         'max_improvement_pct': float(np.max(vals)),
                                         'n_seeds_a_better': int(sum(1 for v in vals if v > 0))})
    write_csv(TABLES / 'P39_8_PAIRED_IMPROVEMENT_PER_SEED.csv', per_rows)
    write_csv(TABLES / 'P39_8_PAIRED_IMPROVEMENT_THREE_SEED.csv', agg_rows)
    return per_rows, agg_rows


# ------------------------------------------------------------- D: H1-H24
def section_horizons():
    per_rows, agg = [], defaultdict(lambda: defaultdict(list))
    for ds in DATASETS:
        dsn = DATASETS[ds]['name']
        for model in MODELS:
            for seed in SEEDS:
                res = load_results(model, ds, seed)
                if res is None:
                    continue
                for combo in COMBOS:
                    for h in res[combo]['metrics']['horizons']:
                        per_rows.append({'dataset': dsn, 'model': MODEL_LABEL[model], 'model_key': model,
                                         'seed': seed, 'combo': combo, 'horizon': h['horizon'],
                                         'MAE': h['MAE'], 'RMSE': h['RMSE'], 'MAPE_pct': h['MAPE_pct']})
                        for k in ('MAE', 'RMSE', 'MAPE_pct'):
                            agg[(dsn, model, combo, h['horizon'])][k].append(h[k])
    agg_rows = []
    for (dsn, model, combo, hz), d in sorted(agg.items(), key=lambda kv: (kv[0][0], MODELS.index(kv[0][1]), COMBOS.index(kv[0][2]), kv[0][3])):
        row = {'dataset': dsn, 'model': MODEL_LABEL[model], 'model_key': model, 'combo': combo,
               'horizon': hz, 'n_seeds': len(d['MAE'])}
        for k in ('MAE', 'RMSE', 'MAPE_pct'):
            mu, sd = mean_sd(d[k])
            row[f'{k}_mean'] = mu
            row[f'{k}_sample_sd'] = sd
        agg_rows.append(row)
    write_csv(TABLES / 'P39_8_HORIZON_PER_SEED.csv', per_rows)
    write_csv(TABLES / 'P39_8_HORIZON_THREE_SEED.csv', agg_rows)
    return per_rows, agg_rows


# ------------------------------------------------ E: clean/noisy sensitivity
def per_window_ha(pred, truth, mask):
    diff = np.abs(pred - truth)
    cnt = mask.sum(axis=(1, 2)).astype(np.float64)
    s = (diff * mask).sum(axis=(1, 2))
    return np.where(cnt > 0, s / np.maximum(cnt, 1.0), np.nan)


def section_sensitivity(per_seed):
    idx = {(r['dataset'], r['model_key'], r['seed'], r['combo']): r for r in per_seed}
    rows, win_rows = [], []
    for ds in DATASETS:
        dsn = DATASETS[ds]['name']
        for model in MODELS:
            for seed in SEEDS:
                for loader, cn in (('full', ('noisy_full', 'clean_full')),
                                   ('official_loader', ('noisy_official_loader', 'clean_official_loader'))):
                    rn = idx.get((dsn, model, seed, cn[0]))
                    rc = idx.get((dsn, model, seed, cn[1]))
                    if not rn or not rc:
                        continue
                    rows.append({'dataset': dsn, 'model': MODEL_LABEL[model], 'model_key': model, 'seed': seed,
                                 'loader': loader,
                                 'noisy_MAE_HA': rn['MAE_HA'], 'clean_MAE_HA': rc['MAE_HA'],
                                 'delta_MAE_HA': rn['MAE_HA'] - rc['MAE_HA'],
                                 'delta_MAE_HA_pct': (rn['MAE_HA'] - rc['MAE_HA']) / rc['MAE_HA'] * 100.0,
                                 'noisy_RMSE_HA': rn['RMSE_HA'], 'clean_RMSE_HA': rc['RMSE_HA'],
                                 'delta_RMSE_HA': rn['RMSE_HA'] - rc['RMSE_HA'],
                                 'noisy_MAPE_HA_pct': rn['MAPE_HA_pct'], 'clean_MAPE_HA_pct': rc['MAPE_HA_pct'],
                                 'delta_MAPE_HA_pct': rn['MAPE_HA_pct'] - rc['MAPE_HA_pct']})
                    zn = load_pred(model, ds, seed, cn[0])
                    zc = load_pred(model, ds, seed, cn[1])
                    if zn is None or zc is None:
                        continue
                    mn, mc = per_window_ha(zn['pred'], zn['truth'], zn['valid_mask']), \
                        per_window_ha(zc['pred'], zc['truth'], zc['valid_mask'])
                    ok = np.isfinite(mn) & np.isfinite(mc)
                    d = mn[ok] - mc[ok]
                    win_rows.append({'dataset': dsn, 'model': MODEL_LABEL[model], 'model_key': model, 'seed': seed,
                                     'loader': loader, 'n_windows_paired': int(ok.sum()),
                                     'paired_mean_delta_MAE_HA': float(d.mean()),
                                     'paired_sd_delta_MAE_HA': float(d.std(ddof=1)) if d.size > 1 else None,
                                     'share_windows_noisy_worse': float((d > 0).mean()),
                                     'max_window_delta_MAE_HA': float(d.max()),
                                     'min_window_delta_MAE_HA': float(d.min())})
    write_csv(TABLES / 'P39_8_CLEAN_NOISY_SENSITIVITY.csv', rows)
    write_csv(TABLES / 'P39_8_CLEAN_NOISY_PER_WINDOW_PAIRED.csv', win_rows)
    return rows, win_rows


# ------------------------------------------------------ F: per-node errors
def section_nodes():
    rows = []
    for ds, meta in DATASETS.items():
        dsn = meta['name']
        for model in MODELS:
            for seed in SEEDS:
                for combo in ('noisy_full', 'clean_full'):
                    z = load_pred(model, ds, seed, combo)
                    if z is None:
                        continue
                    p, y, m = z['pred'].astype(np.float64), z['truth'].astype(np.float64), z['valid_mask']
                    diff = np.abs(p - y)
                    cnt = m.sum(axis=(0, 1)).astype(np.float64)
                    sabs = (diff * m).sum(axis=(0, 1))
                    ssq = ((p - y) ** 2 * m).sum(axis=(0, 1))
                    safe_t = np.where(np.abs(y) > 0, y, 1.0)
                    sape = ((diff / np.where(np.abs(y) > 0, np.abs(y), 1.0)) * m).sum(axis=(0, 1))
                    for node in range(cnt.shape[0]):
                        c = cnt[node]
                        if c <= 0:
                            continue
                        rows.append({'dataset': dsn, 'model': MODEL_LABEL[model], 'model_key': model,
                                     'seed': seed, 'combo': combo, 'node_index': node,
                                     'n_valid_cells': int(c),
                                     'MAE': sabs[node] / c,
                                     'RMSE': float(np.sqrt(ssq[node] / c)),
                                     'MAPE_pct': sape[node] / c * 100.0})
    write_csv(TABLES / 'P39_8_NODE_ERROR.csv', rows)
    return rows


# -------------------------------------------------------- G: case predictions
def section_cases():
    manifest = []
    for ds, meta in DATASETS.items():
        dsn = meta['name']
        base = load_pred('cauair', ds, 42, 'noisy_full')
        if base is None:
            continue
        n = len(base['anchors'])
        picks = sorted(set([0, n // 4, n // 2, (3 * n) // 4, n - 1]))
        out = {'dataset': np.array(dsn), 'case_positions': np.array(picks),
               'anchors': base['anchors'][picks], 'truth': base['truth'][picks],
               'valid_mask': base['valid_mask'][picks],
               'target_indices': base['target_indices'][picks]}
        for model in MODELS:
            for seed in SEEDS:
                z = load_pred(model, ds, seed, 'noisy_full')
                if z is None:
                    continue
                if not np.array_equal(z['anchors'], base['anchors']):
                    raise RuntimeError(f'anchor order mismatch {ds} {model} {seed}')
                out[f'pred__{model}__seed{seed}'] = z['pred'][picks]
                manifest.append({'dataset': dsn, 'model': MODEL_LABEL[model], 'model_key': model,
                                 'seed': seed, 'combo': 'noisy_full', 'n_cases': len(picks),
                                 'anchors': '|'.join(str(int(a)) for a in base['anchors'][picks])})
        np.savez_compressed(ANALYSIS / f'P39_8_CASE_PREDICTIONS_{ds}.npz', **out)
    write_csv(ANALYSIS / 'P39_8_CASE_PREDICTION_MANIFEST.csv', manifest)
    return manifest


# ---------------------------------------------------------- H: verification
def section_verification(status_rows):
    ver = {'phase': 'P39.8', 'checks': {}, 'runs': {}, 'failures': []}
    for ds, meta in DATASETS.items():
        dsn = meta['name']
        for seed in SEEDS:
            for combo in COMBOS:
                # Reference must be per (dataset, seed, combo): official_loader combos are
                # drop_last-truncated (KnowAir 2304 vs 2328, CCAQ 4032 vs 4065), so
                # coverage types are NOT interchangeable and must never be cross-compared.
                ref = None
                ref_key = None
                for model in MODELS:
                    z = load_pred(model, ds, seed, combo)
                    key = f'{dsn}_seed{seed}_{model}_{combo}'
                    if z is None:
                        ver['failures'].append({'check': 'missing_prediction', 'run': key})
                        continue
                    # Y_OFF = 1..24
                    yoff_ok = np.array_equal(z['target_indices'],
                                             z['anchors'][:, None] + np.arange(1, 25)[None, :])
                    if not yoff_ok:
                        ver['failures'].append({'check': 'Y_OFF_not_1_24', 'run': key})
                    if ref is None:
                        ref = z
                        ref_key = key
                        ver['runs'][key] = {'n_windows': int(len(z['anchors'])),
                                            'mask_source': z['mask_source'],
                                            'mask_valid_fraction': float(z['valid_mask'].mean()),
                                            'Y_OFF_equals_anchors_plus_1_24': bool(yoff_ok),
                                            'noise_seed': z['noise_seed'], 'noise_stream': z['noise_stream'],
                                            'noise_mode': z['noise_mode'],
                                            'anchors_first_last': [int(z['anchors'][0]), int(z['anchors'][-1])]}
                    else:
                        same = (np.array_equal(z['anchors'], ref['anchors'])
                                and np.array_equal(z['truth'], ref['truth'])
                                and np.array_equal(z['valid_mask'], ref['valid_mask']))
                        ver['runs'][key] = {'n_windows': int(len(z['anchors'])),
                                            'mask_source': z['mask_source'],
                                            'mask_valid_fraction': float(z['valid_mask'].mean()),
                                            'Y_OFF_equals_anchors_plus_1_24': bool(yoff_ok),
                                            'anchors_equal_ref': bool(np.array_equal(z['anchors'], ref['anchors'])),
                                            'truth_equal_ref': bool(np.array_equal(z['truth'], ref['truth'])),
                                            'valid_mask_equal_ref': bool(np.array_equal(z['valid_mask'], ref['valid_mask'])),
                                            'reference': ref_key}
                        if not same:
                            ver['failures'].append({'check': 'anchors_truth_mask_mismatch', 'run': key, 'ref': ref_key})
            # fixed-noise hash agreement (test noise depends only on dataset x seed)
            hashes = {}
            for model in MODELS:
                p = run_dir(model, ds, seed) / 'test_noise_manifest.json'
                if p.exists():
                    hashes[MODEL_LABEL[model]] = json.loads(p.read_text())['sha256']
            uniq = set(hashes.values())
            ver['checks'][f'{dsn}_seed{seed}_test_noise_sha256'] = {
                'hashes': hashes, 'all_equal': len(uniq) == 1}
            if len(uniq) != 1:
                ver['failures'].append({'check': 'test_noise_hash_mismatch', 'dataset': dsn, 'seed': seed,
                                        'hashes': hashes})
            vh = {}
            for model in MODELS:
                p = run_dir(model, ds, seed) / 'noise_manifest.json'
                if p.exists():
                    m = json.loads(p.read_text())
                    vh[MODEL_LABEL[model]] = m.get('val_fixed_noise_sha256')
            ver['checks'][f'{dsn}_seed{seed}_val_noise_sha256'] = {'hashes': vh,
                                                                  'all_equal': len(set(vh.values())) == 1}
    # run status / completeness of the 10 new runs
    new_rows = [r for r in status_rows if r['new_in_p39_8']]
    ver['new_runs_completed'] = sum(1 for r in new_rows if r['test_results'])
    ver['new_runs_expected'] = len(new_rows)
    ver['new_runs'] = [{k: r[k] for k in ('dataset', 'model', 'seed', 'run_dir', 'test_results',
                                          'done', 'epochs_completed', 'best_epoch', 'stop_reason')} for r in new_rows]
    if ver['new_runs_completed'] != ver['new_runs_expected']:
        ver['failures'].append({'check': 'incomplete_new_runs',
                                'completed': ver['new_runs_completed'],
                                'expected': ver['new_runs_expected']})
    ver['n_failures'] = len(ver['failures'])
    ver['all_checks_passed'] = ver['n_failures'] == 0
    (BASE / 'P39_8_VERIFICATION.json').write_text(json.dumps(ver, indent=2))
    return ver


# ------------------------------------------------------------ I: config lock
def section_config_lock():
    scripts = {}
    for name in ('train_cauair_p39_8.py', 'train_cauair_c1_p39_8.py', 'run_p39_8_training.sh',
                 'bootstrap_p39_8.py', 'harvest_p39_8.py'):
        p = BASE / 'scripts' / name
        if p.exists():
            scripts[name] = sha256_file(p)
    runs = {}
    for ds in DATASETS:
        for model, seed in NEW_RUNS:
            d = run_dir(model, ds, seed)
            cp = d / 'config.json'
            if cp.exists():
                cfg = json.loads(cp.read_text())
                runs[f'{ds}/{model}/seed_{seed}'] = {
                    'config_sha256': sha256_file(cp), 'config': cfg}
    lock = {
        'phase': 'P39.8-S-R1',
        'scope': '10 new runs only; frozen P39.0-R2 CauAir protocol; SQRNet V30 and DAG-Adapted untouched',
        'frozen_protocol': {
            'perturbation': 'future meteorological multiplicative Gaussian, sigma=0.025, clip +/-0.05, '
                            'standardised channels only, last two time-encoding channels excluded',
            'noise_rule': 'SeedSequence([seed, stream, window_pos, 0x39]); stream 1=train(epoch), 2=val, 3=test',
            'selection': 'best noisy Val masked MAE (official Val loader); no Test-based selection or tuning',
            'eval_combos': COMBOS,
            'train_config': 'lr=0.01, wd=1e-4, dropout=0.3, Adam, MultiStepLR[1,38,46,54,62,70,80], '
                            'clip=5, batch=64, seq24->horizon24, max_epochs=100, patience=30, FP32 (no AMP)',
            'cauair_c1_additions': 'EMA beta=0.995 (per-step parameter lerp, buffers copied after each epoch, '
                                   'EMA used for val/checkpoint/Test); trend loss SmoothL1(beta=10) on first '
                                   'differences in physical units, mask = pair valid & last-history finite>0, '
                                   'weight 0.1, microbatch 32 with global valid/pair scaling, effective batch 64',
            'same_seed_consistency': 'identical initialisation, training sample order and perturbation stream '
                                     'between CauAir and CauAir+C1 of the same seed',
        },
        'datasets': {DATASETS[k]['name']: {'hours_per_step': v['hours_per_step'], 'nodes': v['nodes']}
                     for k, v in DATASETS.items()},
        'seeds': SEEDS,
        'new_runs': [f'{m}/seed_{s}' for m, s in NEW_RUNS],
        'reused_frozen_runs': {
            'CauAir seed42': 'P39_0_CauAir_Original_Protocol/runs/{ds}',
            'SQRNet V30 seed42': 'P39_1_V30_Paired_Original_Protocol/runs/{ds}',
            'SQRNet V30 seed2026/3407': 'P39_2_Multiseed_Significance/runs/{ds}/v30/seed_{s}',
            'DAG-Adapted all seeds': 'P39_6_Baseline_Perturbation_Comparison/runs/dag/{ds}/seed_{s}',
        },
        'script_sha256': scripts,
        'run_configs': runs,
    }
    (BASE / 'P39_8_CONFIG_LOCK.json').write_text(json.dumps(lock, indent=2))
    return lock


# ------------------------------------------- J: hardware & efficiency record
def driver_windows():
    """START/END timestamps per run from the serial driver log."""
    wins = {}
    p = BASE / 'logs' / 'driver.log'
    if not p.exists():
        return wins
    cur = None
    for line in p.read_text().splitlines():
        parts = line.split()
        if line.startswith('START'):
            cur = {'key': f"{parts[2]}/{parts[1]}/seed_{parts[3].split('=')[1]}", 'start': parts[-1]}
        elif line.startswith('END') and cur is not None:
            cur['end'] = parts[-1]
            cur['rc'] = parts[4].split('=')[1] if len(parts) > 4 else None
            wins[cur['key']] = cur
            cur = None
    return wins


def section_hardware():
    def nv(query):
        try:
            r = subprocess.run(['nvidia-smi', f'--query-gpu={query}', '--format=csv,noheader,nounits'],
                               capture_output=True, text=True, timeout=20)
            return [x.strip() for x in r.stdout.strip().splitlines()[0].split(',')]
        except Exception:
            return [None, None]

    gname, gmem = nv('name,memory.total')
    samples = []
    sp = ANALYSIS / 'P39_8_RESOURCE_SAMPLES.csv'
    if sp.exists():
        with open(sp) as f:
            samples = list(csv.DictReader(f))
    wins = driver_windows()
    rows = []
    for ds in DATASETS:
        for model, seed in NEW_RUNS:
            key = f'{ds}/{model}/seed_{seed}'
            d = run_dir(model, ds, seed)
            ep = d / 'epochs.jsonl'
            prog = json.loads((d / 'progress.json').read_text()) if (d / 'progress.json').exists() else {}
            ttr, tva, steps = [], [], []
            if ep.exists():
                for line in ep.read_text().splitlines():
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    ttr.append(r['train_time_s'])
                    tva.append(r['val_time_s'])
                    steps.append(r.get('global_step'))
            w = wins.get(key, {})
            inwin = [s for s in samples
                     if w.get('start') and w.get('end') and w['start'] <= s['timestamp'] <= w['end']]
            mems = [int(s['proc_mem_mib_total']) for s in inwin if s['proc_mem_mib_total'].isdigit()]
            utils = [int(s['gpu_util_pct']) for s in inwin if s['gpu_util_pct'].isdigit()]
            rows.append({
                'dataset': DATASETS[ds]['name'], 'model': MODEL_LABEL[model], 'model_key': model, 'seed': seed,
                'gpu': gname, 'gpu_total_mem_MiB': gmem,
                'started_at': w.get('start'), 'ended_at': w.get('end'), 'driver_rc': w.get('rc'),
                'best_epoch': prog.get('best_epoch'), 'epochs_completed': prog.get('epochs_completed'),
                'stop_reason': prog.get('stop_reason'), 'best_val_noisy_MAE': prog.get('best_val_loss'),
                'global_updates': prog.get('global_updates'),
                'epoch_train_s_mean': float(np.mean(ttr)) if ttr else None,
                'epoch_train_s_sd': float(np.std(ttr, ddof=1)) if len(ttr) > 1 else None,
                'epoch_train_s_min': float(np.min(ttr)) if ttr else None,
                'epoch_train_s_max': float(np.max(ttr)) if ttr else None,
                'epoch_val_s_mean': float(np.mean(tva)) if tva else None,
                'total_train_wall_s': float(np.sum(ttr) + np.sum(tva)) if ttr else None,
                'per_iter_s_mean': float(np.mean(ttr) / 109) if ttr and ds == 'knowair' else (
                    float(np.mean(ttr) / 190) if ttr else None),
                'n_resource_samples': len(inwin),
                'gpu_mem_proc_MiB_max': max(mems) if mems else None,
                'gpu_mem_proc_MiB_mean': float(np.mean(mems)) if mems else None,
                'gpu_util_pct_mean': float(np.mean(utils)) if utils else None,
                'gpu_util_pct_max': max(utils) if utils else None,
            })
    write_csv(ANALYSIS / 'P39_8_HARDWARE_AND_EFFICIENCY.csv', rows)
    hw = {
        'recorded_at': __import__('datetime').datetime.now().isoformat(timespec='seconds'),
        'gpu': {'name': gname, 'total_mem_MiB': gmem},
        'container_cpu_quota': 'cpu.max = 1400000/100000 (14 cores)',
        'serial_execution': 'one training process at a time (flock-guarded driver); no GPU/CPU contention',
        'measurement_notes': {
            'epoch timings': 'time.perf_counter inside the trainer (epochs.jsonl train_time_s / val_time_s)',
            'per-iter estimate': 'mean epoch train_time_s / number of iterations (KnowAir 109, CCAQ 190 at batch 64)',
            'gpu memory & utilisation': 'external nvidia-smi sampling every 20 s (analysis/P39_8_RESOURCE_SAMPLES.csv); '
                                        'trainer itself does not record torch.cuda.max_memory_allocated',
            'gpu_mem_proc_MiB': 'per-process used_memory of the single training process (host PID namespace)',
        },
        'runs': rows,
    }
    (ANALYSIS / 'P39_8_HARDWARE_AND_EFFICIENCY.json').write_text(json.dumps(hw, indent=2))
    return rows


# --------------------------------------------------- K: checkpoint SHA-256
def section_checkpoints():
    rows = []
    for ds in DATASETS:
        for model, seed in NEW_RUNS:
            d = run_dir(model, ds, seed)
            for name in ('best_val_mae.pt', 'last.pt', 'config.json', 'noise_manifest.json',
                         'test_noise_manifest.json', 'test_results.json', 'epochs.jsonl', 'progress.json'):
                p = d / name
                if p.exists():
                    rows.append({'dataset': DATASETS[ds]['name'], 'model': MODEL_LABEL[model], 'model_key': model,
                                 'seed': seed, 'file': name, 'bytes': p.stat().st_size,
                                 'sha256': sha256_file(p)})
            for combo in COMBOS:
                p = d / 'predictions' / f'test_{combo}.npz'
                if p.exists():
                    rows.append({'dataset': DATASETS[ds]['name'], 'model': MODEL_LABEL[model], 'model_key': model,
                                 'seed': seed, 'file': f'predictions/test_{combo}.npz',
                                 'bytes': p.stat().st_size, 'sha256': sha256_file(p)})
    write_csv(ANALYSIS / 'P39_8_CHECKPOINT_SHA256.csv', rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-heavy', action='store_true', help='skip per-node / per-window / case sections')
    args = ap.parse_args()
    per_seed, status = section_per_seed()
    print(f'per-seed rows: {len(per_seed)}; runs with results: {sum(1 for r in status if r["test_results"])}')
    three = section_three_seed(per_seed)
    print(f'three-seed rows: {len(three)}')
    pair_seed, pair_agg = section_paired(per_seed)
    print(f'paired rows: {len(pair_seed)} / aggregate {len(pair_agg)}')
    hz_seed, hz_agg = section_horizons()
    print(f'horizon rows: {len(hz_seed)} / aggregate {len(hz_agg)}')
    if not args.skip_heavy:
        sens, sens_win = section_sensitivity(per_seed)
        print(f'sensitivity rows: {len(sens)} / per-window {len(sens_win)}')
        nodes = section_nodes()
        print(f'node rows: {len(nodes)}')
        cases = section_cases()
        print(f'case manifest rows: {len(cases)}')
    ver = section_verification(status)
    print(f'verification failures: {ver["n_failures"]}; new runs complete {ver["new_runs_completed"]}/{ver["new_runs_expected"]}')
    section_config_lock()
    hw = section_hardware()
    print(f'hardware rows: {len(hw)}')
    ck = section_checkpoints()
    print(f'checkpoint rows: {len(ck)}')


if __name__ == '__main__':
    main()
