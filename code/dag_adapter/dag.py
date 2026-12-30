"""DAG (ICML 2026) adapter for the frozen Protocol-C task.

Official model: ts_benchmark/baselines/dag/models/dag_model.DAGModel
Official default pipeline (ts_benchmark/baselines/deep_forecasting_model_base.py):
    data      = endo (first series_dim channels) + exog (remaining channels)
    exog_future = target[:, -horizon:, series_dim:]      <-- real future covariates
    output    = model(data, exog_future)[:, -horizon:, :series_dim]

Task mapping (declared, minimal):
    [B, T, N, C]  ->  [(B*N), T, C]   with series_dim = 1
    exog_future   ->  [(B*N), H, C-1]
    output        ->  [B, H, N, 1]

This is a *per-station, shared-parameter independent forecast*: the channel-
correlation branch operates across the C channels of one station, never across
stations. No cross-station spatial module is added and none exists upstream.
"""
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from . import protocol

REPO = protocol.R1_REPO_ROOT / "DAG"


def _cfg(dataset, C):
    return SimpleNamespace(
        seq_len=protocol.HISTORY,
        pred_len=protocol.HORIZON,
        patch_len=8,
        stride=8,
        enc_in=C,
        series_dim=1,
        d_model=64,
        d_ff=128,
        n_heads=4,
        e_layers=1,
        dropout=0.0,
        factor=1,
        activation="gelu",
        use_c=True,
        use_t=True,
        use_c_exog=True,
        use_t_exog=True,
        alpha=0.5,
        beta=0.1,
        infer_use_future=True,
        criterion=nn.L1Loss(),
        dataset=dataset,
    )


def _model_cls():
    import sys
    root = str(REPO)
    if root not in sys.path:
        sys.path.insert(0, root)
    from ts_benchmark.baselines.dag.models.dag_model import DAGModel
    return DAGModel


class DAGAdapter:
    name = "DAG"
    info_condition = "C (history target + history exog + real future exog)"

    @staticmethod
    def build(dataset, seed, device="cpu"):
        nodes, channels = protocol.dataset_shape(dataset)
        torch.manual_seed(seed)
        cfg = _cfg(dataset, channels)
        net = _model_cls()(cfg)
        return net.to(device)

    @staticmethod
    def forward(net, batch):
        hist = batch["hist"]                      # [B, T, N, C]
        fut = batch["fut_cov"]                    # [B, H, N, C-1]
        B, T, N, _ = hist.shape
        H = fut.shape[1]
        x = hist.permute(0, 2, 1, 3).reshape(B * N, T, hist.shape[-1])
        ef = fut.permute(0, 2, 1, 3).reshape(B * N, H, fut.shape[-1])
        out, _cl = net(x, ef)
        net._p38_cl = _cl
        if out.shape[1] != H:
            out = out[:, -H:, :]
        return out.reshape(B, N, H, 1).permute(0, 2, 1, 3).contiguous()

    @staticmethod
    def describe():
        nodes, channels = protocol.dataset_shape("knowair")
        return dict(
            official="https://github.com/decisionintelligence/DAG @ MIT",
            model_file="ts_benchmark/baselines/dag/models/dag_model.py",
            input="[(B*N), 24, C] with series_dim=1",
            exog_future="[(B*N), 24, C-1] real future non-target channels",
            output="[B, 24, N, 1]",
            cross_station_modeling="NONE (per-station shared-parameter)",
            patch_len=8, stride=8, d_model=64, d_ff=128, n_heads=4, e_layers=1,
            alpha=0.5, beta=0.1, loss="L1 (official)",
        )
