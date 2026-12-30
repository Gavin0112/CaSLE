#!/usr/bin/env python3
"""Candidate future-covariate noise for CauAir P39.0-R1.

REPRODUCTION ASSUMPTION (not a published formula):
- Author reply in GitHub issue #1: future weather covariates get percentage
  perturbation; upper bound of perturbation percentage is 5%.
- Candidate: zero-mean Gaussian percentage perturbation, clipped to +/-5%,
  applied multiplicatively to future non-target covariates Zf only:
      delta ~ N(0, sigma_pct^2), delta = clip(delta, -clip_pct, +clip_pct)
      zf_noisy = zf * (1 + delta)
- History X and PM2.5 target channel are never modified.
- Official his.npz covariates are already standardized; physical per-channel
  covariate mean/std are not stored, so this candidate operates in the
  official standardized covariate space. This is explicitly an assumption.

The noise RNG is separate from the official DataLoader shuffle RNG so that
official shuffle semantics are not perturbed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

NoiseMode = Literal['multiplicative', 'none']
ChannelMode = Literal['all_non_target', 'exclude_last2_time']


@dataclass(frozen=True)
class NoiseConfig:
    mode: NoiseMode = 'multiplicative'
    sigma_pct: float = 0.025       # candidate assumption: 2.5 percentage points
    clip_pct: float = 0.05         # author-confirmed upper bound: 5%
    channels: ChannelMode = 'all_non_target'
    train_noise: bool = True       # candidate: training set only
    val_noise: bool = False        # candidate: clean validation (deterministic selection)
    test_noise: bool = False       # candidate: clean full Test (comparable with Table 4)
    seed: int = 42

    def validate(self):
        if self.mode not in ('multiplicative', 'none'):
            raise ValueError(self.mode)
        if self.sigma_pct < 0 or self.clip_pct <= 0:
            raise ValueError('sigma_pct must be >=0 and clip_pct > 0')
        if self.channels not in ('all_non_target', 'exclude_last2_time'):
            raise ValueError(self.channels)


def make_rng(seed: int, *keys: int) -> np.random.Generator:
    """Dedicated deterministic RNG stream, independent of global np.random."""
    return np.random.default_rng(np.random.SeedSequence([int(seed), *[int(k) for k in keys], 0x39]))


def _channel_slice(n_channels: int, channels: ChannelMode) -> slice:
    if channels == 'all_non_target':
        return slice(0, n_channels)
    if channels == 'exclude_last2_time':
        return slice(0, max(0, n_channels - 2))
    raise ValueError(channels)


def perturb_future_covariates(zf: np.ndarray, rng: np.random.Generator,
                              cfg: NoiseConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return (zf_noisy, delta_applied) for Zf shape [B, T, N, C] or [T, N, C]."""
    cfg.validate()
    if cfg.mode == 'none' or cfg.sigma_pct == 0.0:
        delta = np.zeros_like(zf, dtype=np.float32)
        return zf.copy(), delta
    if zf.ndim not in (3, 4):
        raise ValueError(f'expected Zf shape [B,T,N,C] or [T,N,C], got {zf.shape}')
    delta = rng.standard_normal(zf.shape, dtype=np.float32) * np.float32(cfg.sigma_pct)
    np.clip(delta, -cfg.clip_pct, cfg.clip_pct, out=delta)
    if zf.ndim == 4:
        c = zf.shape[-1]
        sl = _channel_slice(c, cfg.channels)
        if sl != slice(0, c):
            delta[..., sl.stop:] = 0.0
    else:
        c = zf.shape[-1]
        sl = _channel_slice(c, cfg.channels)
        if sl != slice(0, c):
            delta[..., sl.stop:] = 0.0
    zf_noisy = (zf.astype(np.float32, copy=False) * (np.float32(1.0) + delta)).astype(np.float32)
    return zf_noisy, delta


def train_batch_rng(cfg: NoiseConfig, epoch: int, batch_idx: int) -> np.random.Generator:
    """Fresh noise per epoch and batch, deterministic for a given seed/epoch/batch."""
    return make_rng(cfg.seed, 1, epoch, batch_idx)


def fixed_eval_rng(cfg: NoiseConfig, split: Literal['val', 'test'], window_idx: int) -> np.random.Generator:
    """Fixed per-window noise for val/test if enabled; same every epoch."""
    split_id = 2 if split == 'val' else 3
    return make_rng(cfg.seed, split_id, window_idx)
