#!/usr/bin/env python3
"""P39.8: paired time-block bootstrap for CauAir vs SQRNet V30, seeds 2026 and 3407.

Reuses the accepted P39.2-R1 implementation verbatim in semantics:
10,000 circular moving-block bootstrap replicates, block lengths in days
(3 / 7 / 14) converted by frozen dataset time step (KnowAir 3h, CCAQ 1h),
four evaluation combos (noisy/clean x full/official_loader), three HA metrics,
paired by identical window index, Holm correction within dataset x block
(12 tests) and within combo (3 tests).

Seed 42 results are NOT recomputed here; the accepted P39.2-R1 CSV is the source.
Each seed is reported independently; no pooling of predictions across seeds.
"""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np

ROOT = Path('/root/gpufree-data/lost+found')
BASE = ROOT / 'P39_8_Final_Three_Seed_Completion'
OUT = BASE / 'results'
OUT.mkdir(parents=True, exist_ok=True)
P39_0 = ROOT / 'P39_0_CauAir_Original_Protocol'
P39_1 = ROOT / 'P39_1_V30_Paired_Original_Protocol'
P39_2 = ROOT / 'P39_2_Multiseed_Significance'
N_BOOT = 10000
BOOT_SEED = 20261222  # same seed as accepted P39.2-R1
COMBOS = ['noisy_full', 'clean_full', 'noisy_official_loader', 'clean_official_loader']
DATASETS = {
    'knowair': {'name': 'KnowAir', 'hours_per_step': 3},
    'ccaq': {'name': 'CCAQ', 'hours_per_step': 1},
}
BLOCK_DAYS = [3, 7, 14]
MAIN_DAYS = 7
NEW_SEEDS = [2026, 3407]


def run_dir(ds_key, model, seed):
    if model == 'cauair':
        return (P39_0 / 'runs' / ds_key) if seed == 42 else (BASE / 'runs' / ds_key / 'cauair' / f'seed_{seed}')
    return (P39_1 / 'runs' / ds_key) if seed == 42 else (P39_2 / 'runs' / ds_key / 'v30' / f'seed_{seed}')


def contrib(pred, truth, mask):
    diff = np.abs(pred - truth)
    sq = diff * diff
    safe_t = np.where(np.abs(truth) > 0, truth, 1.0)
    ape = diff / safe_t
    m = mask.astype(np.float64)
    cnt = m.sum(axis=2)
    sabs = (diff * m).sum(axis=2)
    ssq = (sq * m).sum(axis=2)
    sape = (ape * m).sum(axis=2)
    return cnt, sabs, ssq, sape


def block_sums(a, L):
    n = a.shape[0]
    aa = np.concatenate([a, a], axis=0)
    pref = np.vstack([np.zeros((1, a.shape[1]), dtype=np.float64), np.cumsum(aa, axis=0)])
    return pref[L:L + n] - pref[0:n]


def ha_metrics(cnt, sabs, ssq, sape):
    safe = np.where(cnt > 0, cnt, 1.0)
    mae = (sabs / safe).mean(axis=1)
    rmse = np.sqrt(ssq / safe).mean(axis=1)
    mape = (sape / safe).mean(axis=1) * 100.0
    return {'MAE_HA': mae, 'RMSE_HA': rmse, 'MAPE_HA_pct': mape}


def boot_metric_distributions(c, v, L, starts):
    n = c[0].shape[0]
    nb = starts.shape[1]
    full_blocks = nb - 1
    rem = n - full_blocks * L
    bc = [block_sums(x, L) for x in c]
    bv = [block_sums(x, L) for x in v]
    rc = [block_sums(x, rem) for x in c] if rem > 0 else None
    rv = [block_sums(x, rem) for x in v] if rem > 0 else None
    B = starts.shape[0]
    chunk = 500
    dist_c = {m: [] for m in ['MAE_HA', 'RMSE_HA', 'MAPE_HA_pct']}
    dist_v = {m: [] for m in ['MAE_HA', 'RMSE_HA', 'MAPE_HA_pct']}
    for s in range(0, B, chunk):
        st = starts[s:s + chunk]

        def stats(blocks_list, rem_list):
            vals = []
            for i in range(4):
                t = blocks_list[i][st[:, :full_blocks]].sum(axis=1) if full_blocks > 0 else np.zeros((st.shape[0], 24), dtype=np.float64)
                if rem > 0:
                    t = t + rem_list[i][st[:, nb - 1]]
                vals.append(t)
            return vals

        if rem > 0:
            cstats = stats(bc, rc); vstats = stats(bv, rv)
        else:
            cstats = [b[st[:, :full_blocks]].sum(axis=1) for b in bc]
            vstats = [b[st[:, :full_blocks]].sum(axis=1) for b in bv]
        for m, arr in ha_metrics(*cstats).items():
            dist_c[m].append(arr)
        for m, arr in ha_metrics(*vstats).items():
            dist_v[m].append(arr)
    out = {}
    for m in dist_c:
        out[m] = (np.concatenate(dist_c[m]), np.concatenate(dist_v[m]))
    return out


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    prev = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * p[i])
        val = max(prev, val)
        adj[i] = val
        prev = val
    return adj


def main():
    seeds = [int(a) for a in sys.argv[1:]] or NEW_SEEDS
    rows = []
    verification = {'n_boot': N_BOOT, 'bootstrap_seed': BOOT_SEED, 'block_days': BLOCK_DAYS,
                    'seeds_computed': seeds, 'seeds_reused_from_p39_2_r1': [42],
                    'block_windows': {}, 'paired_runs': {}, 'implementation': 'P39.2-R1 accepted (identical functions)'}
    for ds_key, ds in DATASETS.items():
        hours = ds['hours_per_step']
        for days in BLOCK_DAYS:
            verification['block_windows'][f'{ds["name"]}_{days}d'] = days * 24 // hours
    for seed in seeds:
        for ds_key, ds in DATASETS.items():
            hours = ds['hours_per_step']
            for combo in COMBOS:
                zc_path = run_dir(ds_key, 'cauair', seed) / 'predictions' / f'test_{combo}.npz'
                zv_path = run_dir(ds_key, 'v30', seed) / 'predictions' / f'test_{combo}.npz'
                if not zc_path.exists() or not zv_path.exists():
                    print('SKIP missing', ds_key, seed, combo, flush=True)
                    continue
                zc = np.load(zc_path); zv = np.load(zv_path)
                if not np.array_equal(zc['anchors'], zv['anchors']):
                    raise RuntimeError(f'anchor mismatch {ds_key} {seed} {combo}')
                if not np.array_equal(zc['truth'], zv['truth']):
                    raise RuntimeError(f'truth mismatch {ds_key} {seed} {combo}')
                mc = zc['valid_mask'].astype(bool); mv = zv['valid_mask'].astype(bool)
                if not np.array_equal(mc, mv):
                    raise RuntimeError(f'mask mismatch {ds_key} {seed} {combo}')
                if not np.array_equal(zc['target_indices'], zv['target_indices']):
                    raise RuntimeError(f'target_indices mismatch {ds_key} {seed} {combo}')
                n = len(zc['anchors'])
                cc = contrib(zc['pred'], zc['truth'], mc)
                cv = contrib(zv['pred'], zv['truth'], mv)
                obs_c = {k: float(v[0]) for k, v in ha_metrics(*(x.sum(axis=0, keepdims=True) for x in cc)).items()}
                obs_v = {k: float(v[0]) for k, v in ha_metrics(*(x.sum(axis=0, keepdims=True) for x in cv)).items()}
                verification['paired_runs'][f'{ds["name"]}_seed{seed}_{combo}'] = {
                    'n_windows': n, 'anchors_equal': True, 'truth_equal': True, 'valid_mask_equal': True,
                    'target_indices_equal': True, 'mask_valid_fraction': float(mc.mean()),
                    'observed_cauair': obs_c, 'observed_v30': obs_v}
                for days in BLOCK_DAYS:
                    L = days * 24 // hours
                    nb = int(np.ceil(n / L))
                    rng = np.random.default_rng(np.random.SeedSequence([BOOT_SEED, seed,
                        0 if ds_key == 'knowair' else 1,
                        0 if combo == 'noisy_full' else (1 if combo == 'clean_full' else (2 if combo == 'noisy_official_loader' else 3)),
                        days]))
                    starts = rng.integers(0, n, size=(N_BOOT, nb))
                    dist = boot_metric_distributions(cc, cv, L, starts)
                    for m, (dc, dv) in dist.items():
                        imp = (dc - dv) / dc * 100.0
                        diff = dv - dc
                        p = 2.0 * min((np.sum(imp <= 0) + 1) / (N_BOOT + 1), (np.sum(imp >= 0) + 1) / (N_BOOT + 1))
                        p = min(1.0, float(p))
                        rows.append({
                            'dataset': ds['name'], 'seed': seed, 'combo': combo, 'metric': m,
                            'block_days': days, 'block_windows': L, 'hours_per_window': hours,
                            'n_windows': n, 'n_boot': N_BOOT,
                            'observed_cauair': obs_c[m], 'observed_v30': obs_v[m],
                            'observed_paired_improvement_pct': (obs_c[m] - obs_v[m]) / obs_c[m] * 100.0,
                            'bootstrap_improvement_mean_pct': float(imp.mean()),
                            'bootstrap_improvement_sd_pct': float(imp.std(ddof=1)),
                            'ci95_low_pct': float(np.percentile(imp, 2.5)),
                            'ci95_high_pct': float(np.percentile(imp, 97.5)),
                            'diff_mean': float(diff.mean()),
                            'diff_ci95_low': float(np.percentile(diff, 2.5)),
                            'diff_ci95_high': float(np.percentile(diff, 97.5)),
                            'p_two_sided_bootstrap': p,
                            'n_boot_improvement_positive': int(np.sum(imp > 0)),
                        })
                    print(f'seed={seed} {ds["name"]} {combo} {days}d L={L} done', flush=True)
    if not rows:
        print('NO_ROWS'); return

    # Holm corrections computed per seed independently (never pooled across seeds)
    for r in rows:
        r['p_holm_within_combo_3metrics'] = None
        r['p_holm_within_dataset_block_12tests'] = None
    for seed in seeds:
        for ds_name in [d['name'] for d in DATASETS.values()]:
            for days in BLOCK_DAYS:
                fam12 = [r for r in rows if r['seed'] == seed and r['dataset'] == ds_name and r['block_days'] == days]
                if not fam12: continue
                ph = holm([r['p_two_sided_bootstrap'] for r in fam12])
                for r, pv in zip(fam12, ph): r['p_holm_within_dataset_block_12tests'] = float(pv)
                for combo in COMBOS:
                    fam3 = [r for r in rows if r['seed'] == seed and r['dataset'] == ds_name and r['block_days'] == days and r['combo'] == combo]
                    if not fam3: continue
                    ph3 = holm([r['p_two_sided_bootstrap'] for r in fam3])
                    for r, pv in zip(fam3, ph3): r['p_holm_within_combo_3metrics'] = float(pv)

    fields = list(rows[0].keys())
    all_path = OUT / 'P39_8_BOOTSTRAP_10000_NEW_SEEDS.csv'
    with open(all_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    for seed in seeds:
        sub = [r for r in rows if r['seed'] == seed]
        if sub:
            with open(OUT / f'P39_8_BOOTSTRAP_10000_SEED{seed}.csv', 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(sub)
    main7 = [r for r in rows if r['block_days'] == MAIN_DAYS]
    with open(OUT / 'P39_8_BOOTSTRAP_MAIN_7D_NEW_SEEDS.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(main7)
    with open(OUT / 'P39_8_BOOTSTRAP_VERIFICATION.json', 'w') as f:
        json.dump(verification, f, indent=2)
    print('P39_8_BOOTSTRAP_DONE', len(rows))


if __name__ == '__main__':
    main()
