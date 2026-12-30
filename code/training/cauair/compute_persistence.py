#!/usr/bin/env python3
"""Compute P39-protocol Persistence (last observed PM2.5) Test results without training.

Protocol:
  - official his.npz, official idx_test, full-data scaler
  - P39 24->24 task: anchors = official idx_test; history anchor-23..anchor; targets anchor+1..anchor+24
  - Persistence prediction: last observed PM2.5 at anchor, broadcast to H1..H24
  - P39 official metric definitions (HA = mean of H1..H24; pooled over all valid elements)
  - noisy/clean future-covariate perturbations do not affect Persistence (it uses no future covariates)
"""
from __future__ import annotations
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np

ROOT = Path('/root/gpufree-data/lost+found')
OUT = ROOT / 'P39_7_Lightweight_Paper_Evidence' / '04_persistence'
OUT.mkdir(parents=True, exist_ok=True)
P39_0 = ROOT / 'P39_0_CauAir_Original_Protocol'
OFFICIAL_IDX = ROOT / 'AirForecast-TPF' / 'deployment_audit' / 'P8_2_1_Paper_Protocol_Audit' / 'official_cauair_ref' / 'idx'

DATASETS = {
    'knowair': {
        'name': 'KnowAir',
        'his': ROOT / 'AirForecast-TPF/src_raw/CauAir_official/data_knowair/24_24/all/his.npz',
        'idx_prefix': 'data_knowair',
    },
    'ccaq': {
        'name': 'CCAQ',
        'his': ROOT / 'AirForecast-TPF/src_raw/CauAir_official/datagagnn/24_24/all/his.npz',
        'idx_prefix': 'datagagnn',
    },
}
HORIZON = 24
X_OFF = np.arange(-23, 1, 1)
Y_OFF = np.arange(1, 25, 1)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _masked_metrics(pred: np.ndarray, truth: np.ndarray, mask_value: float):
    """Exact numpy equivalent of P36 masked_mae/rmse/mape (mask = truth != null_val)."""
    p = pred.astype(np.float64); y = truth.astype(np.float64)
    mask = (y != mask_value)
    n = int(mask.sum())
    if n == 0:
        return float('nan'), float('nan'), float('nan')
    diff = np.abs(p - y)
    mae = float(diff[mask].mean())
    rmse = float(np.sqrt(((p - y) ** 2)[mask].mean()))
    mape = float((diff[mask] / y[mask]).mean())
    return mae, mape, rmse


def compute_metrics_np(pred: np.ndarray, truth: np.ndarray):
    """Same metric definition as P39.0/P39.6: pred/truth [N,24,Nstation] physical."""
    mask_value = 0.0
    if truth.min() < 1:
        mask_value = float(truth.min())
    horizons = []
    for h in range(pred.shape[1]):
        mae, mape, rmse = _masked_metrics(pred[:, h, :], truth[:, h, :], mask_value)
        horizons.append({'horizon': h + 1, 'MAE': mae, 'RMSE': rmse,
                         'MAPE_pct': mape * 100.0})
    p_mae, p_mape, p_rmse = _masked_metrics(pred, truth, mask_value)
    pooled = {'MAE': p_mae, 'RMSE': p_rmse, 'MAPE_pct': p_mape * 100.0}
    ha = {
        'MAE_HA': float(np.mean([h['MAE'] for h in horizons])),
        'RMSE_HA': float(np.mean([h['RMSE'] for h in horizons])),
        'MAPE_HA_pct': float(np.mean([h['MAPE_pct'] for h in horizons])),
    }
    return {'mask_value': float(mask_value), 'HA': ha, 'pooled': pooled, 'horizons': horizons}


def main():
    all_rows, horizon_rows = [], []
    results = {'phase': 'P39.7', 'model': 'Persistence', 'protocol': 'P39.0-R2 official 24->24',
               'prediction': 'last observed PM2.5 at anchor (history anchor-23..anchor), broadcast H1..H24',
               'uses_future_covariates': False, 'training_required': False,
               'datasets': {}}
    verification = {'phase': 'P39.7', 'model': 'Persistence', 'datasets': {}, 'all_ok': True}
    for ds_key, ds in DATASETS.items():
        z = np.load(ds['his'])
        data = z['data']
        mean = float(z['mean']); std = float(z['std'])
        idx_test = np.load(OFFICIAL_IDX / f"{ds['idx_prefix']}_idx_test.npy")
        ref_npz_path = P39_0 / 'runs' / ds_key / 'predictions' / 'test_noisy_full.npz'
        ref = np.load(ref_npz_path)
        anchors = idx_test
        anchors_equal = bool(np.array_equal(anchors, ref['anchors']))
        truth = (data[anchors[:, None] + Y_OFF[None, :], :, 0].astype(np.float32) * np.float32(std)
                 + np.float32(mean))
        truth_equal = bool(np.allclose(truth, ref['truth'], atol=1e-5))
        max_truth_diff = float(np.max(np.abs(truth - ref['truth'])))
        # Persistence: last observed target at anchor, in physical units
        last = (data[anchors, :, 0].astype(np.float32) * np.float32(std) + np.float32(mean))
        pred_full = np.broadcast_to(last[:, None, :], (len(anchors), HORIZON, data.shape[1])).astype(np.float32)

        ds_results = {}
        for combo, mode, full in [
            ('noisy_full', 'noisy', True),
            ('clean_full', 'clean', True),
            ('noisy_official_loader', 'noisy', False),
            ('clean_official_loader', 'clean', False),
        ]:
            n = len(anchors) if full else (len(anchors) // 64) * 64
            coverage = 'full' if full else 'official_loader'
            metrics = compute_metrics_np(pred_full[:n], truth[:n])
            ds_results[combo] = {
                'coverage': coverage, 'noise_mode': mode, 'n_windows': int(n),
                'metrics': metrics,
            }
            all_rows.append({
                'dataset': ds['name'], 'model': 'Persistence', 'split': 'test',
                'combo': combo, 'coverage': coverage, 'noise_mode': mode,
                'n_windows': n, 'MAE_HA': metrics['HA']['MAE_HA'],
                'RMSE_HA': metrics['HA']['RMSE_HA'],
                'MAPE_HA_pct': metrics['HA']['MAPE_HA_pct'],
                'pooled_MAE': metrics['pooled']['MAE'],
                'pooled_RMSE': metrics['pooled']['RMSE'],
                'pooled_MAPE_pct': metrics['pooled']['MAPE_pct'],
                'mask_value': metrics['mask_value'],
            })
            for h in metrics['horizons']:
                horizon_rows.append({
                    'dataset': ds['name'], 'model': 'Persistence', 'combo': combo,
                    'horizon': h['horizon'], 'MAE': h['MAE'], 'RMSE': h['RMSE'],
                    'MAPE_pct': h['MAPE_pct'],
                })
        results['datasets'][ds['name']] = {
            'dataset_key': ds_key, 'n_test_windows': int(len(anchors)),
            'his_path': str(ds['his'].relative_to(ROOT)),
            'his_sha256': sha256_file(ds['his']),
            'idx_test_path': str((OFFICIAL_IDX / f"{ds['idx_prefix']}_idx_test.npy").relative_to(ROOT)),
            'idx_test_sha256': sha256_file(OFFICIAL_IDX / f"{ds['idx_prefix']}_idx_test.npy"),
            'combos': ds_results,
        }
        checks = {
            'anchors_equal_frozen_p39_reference': anchors_equal,
            'truth_equal_frozen_p39_reference': truth_equal,
            'truth_max_abs_diff_vs_frozen_p39_reference': max_truth_diff,
            'noisy_clean_identical_by_construction': bool(
                ds_results['noisy_full']['metrics']['HA'] == ds_results['clean_full']['metrics']['HA']),
            'official_loader_truncation_64': True,
            'no_future_covariates_used': True,
            'no_training_performed': True,
        }
        ok = bool(anchors_equal and truth_equal and checks['noisy_clean_identical_by_construction'])
        if not ok:
            verification['all_ok'] = False
        verification['datasets'][ds['name']] = {
            'checks': checks, 'all_ok': ok,
            'reference_prediction_npz': str(ref_npz_path.relative_to(ROOT)),
            'reference_prediction_npz_sha256': sha256_file(ref_npz_path),
        }

    fields = ['dataset', 'model', 'split', 'combo', 'coverage', 'noise_mode', 'n_windows',
              'MAE_HA', 'RMSE_HA', 'MAPE_HA_pct', 'pooled_MAE', 'pooled_RMSE', 'pooled_MAPE_pct', 'mask_value']
    with open(OUT / 'P39_PERSISTENCE_TEST_ALL_COMBOS.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in all_rows:
            w.writerow(r)
    hfields = ['dataset', 'model', 'combo', 'horizon', 'MAE', 'RMSE', 'MAPE_pct']
    with open(OUT / 'P39_PERSISTENCE_HORIZON_H1_H24.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=hfields); w.writeheader()
        for r in horizon_rows:
            w.writerow(r)
    (OUT / 'P39_PERSISTENCE_RESULTS.json').write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    (OUT / 'P39_PERSISTENCE_VERIFICATION.json').write_text(
        json.dumps(verification, ensure_ascii=False, indent=2), encoding='utf-8')
    print('P39_PERSISTENCE_DONE all_ok=', verification['all_ok'])
    for r in all_rows:
        print(r['dataset'], r['combo'], 'n=', r['n_windows'],
              f"MAE_HA={r['MAE_HA']:.4f} RMSE_HA={r['RMSE_HA']:.4f} MAPE_HA={r['MAPE_HA_pct']:.4f}%")


if __name__ == '__main__':
    main()
