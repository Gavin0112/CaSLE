"""SQRNet V5.0: cached station context and future-conditioned dynamics.

An independent SQRNet graph. Input is legal Protocol-C history [B,24,N,F]
and future non-target covariates [B,24,N,F-1].
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F


class CachedSpatialMix(nn.Module):
    """Two normalized node/cache passes, O(B N R D) for R cache slots."""
    def __init__(self, dim: int, rank: int, heads: int):
        super().__init__()
        if dim % heads: raise ValueError('dim must divide heads')
        self.heads, self.rank, self.width = heads, rank, dim // heads
        self.query = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.keys = nn.Parameter(torch.randn(rank, heads, self.width) * .02)
        self.out = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, state):
        b,n,d = state.shape
        q = self.query(state).reshape(b,n,self.heads,self.width)
        v = self.value(state).reshape(b,n,self.heads,self.width)
        score = torch.einsum('bnhd,rhd->bnhr',q,self.keys) / math.sqrt(self.width)
        cache = torch.einsum('bnhr,bnhd->brhd',score.softmax(dim=1),v)
        returned = torch.einsum('bnhr,brhd->bnhd',score.softmax(dim=-1),cache)
        return self.norm(state + self.out(returned.reshape(b,n,d)))


class SQRNetV50(nn.Module):
    def __init__(self, nodes: int, covariates: int, step_hours: int,
                 dim: int = 128, heads: int = 4, rank: int = 10):
        super().__init__()
        self.nodes, self.covariates, self.dim = nodes, covariates, dim
        self.station = nn.Parameter(torch.randn(nodes,dim)*.01)
        self.history_project = nn.Linear(covariates+3,dim)
        self.history_filter = nn.Conv1d(dim,dim,3,padding=1,groups=dim)
        self.history_norm = nn.LayerNorm(dim)
        self.history_summary = nn.Sequential(nn.Linear(3*dim+3,dim),nn.LayerNorm(dim),nn.GELU())
        self.spatial = CachedSpatialMix(dim,rank,heads)
        self.future_project = nn.Linear(2*covariates+2,dim)
        self.future_filter = nn.Conv1d(dim,dim,3,padding=1,groups=dim)
        self.future_norm = nn.LayerNorm(dim)
        self.initial_state = nn.Sequential(nn.Linear(2*dim+3,dim),nn.LayerNorm(dim),nn.Tanh())
        self.transition = nn.Linear(2*dim,2*dim)
        nn.init.constant_(self.transition.bias[:dim],1.)
        self.decoder = nn.Sequential(nn.LayerNorm(dim+3),nn.Linear(dim+3,dim),nn.GELU(),nn.Linear(dim,1))
        nn.init.normal_(self.decoder[-1].weight,std=.01)
        nn.init.zeros_(self.decoder[-1].bias)
        h=torch.arange(1,25,dtype=torch.float32)
        self.register_buffer('horizon',torch.stack((h/24,h*step_hours/72),-1))

    def forward_with_diagnostics(self,x,future_cov):
        b,t,n,f=x.shape
        if (t,n,f)!=(24,self.nodes,self.covariates+1): raise ValueError('history shape mismatch')
        if future_cov.shape!=(b,24,n,self.covariates): raise ValueError('future non-target shape mismatch')
        target=x[...,0].transpose(1,2)
        cov=x[...,1:].transpose(1,2)
        change=torch.cat((torch.zeros_like(target[:,:,:1]),target[:,:,1:]-target[:,:,:-1]),2)
        position=torch.arange(24,device=x.device,dtype=x.dtype).view(1,1,24,1).expand(b,n,-1,-1)/23
        hist=torch.cat((target.unsqueeze(-1),change.unsqueeze(-1),cov,position),-1)
        local=self.history_project(hist)+self.station.view(1,n,1,self.dim)
        local=self.history_norm(local+F.gelu(self.history_filter(local.reshape(b*n,24,self.dim).transpose(1,2)).transpose(1,2).reshape(b,n,24,self.dim)))
        raw=torch.stack((target[:,:,-1],target.mean(-1),target[:,:,-1]-target[:,:,-2]),-1)
        hist_state=self.history_summary(torch.cat((local.mean(2),local[:,:,-1],local[:,:,-8:].mean(2),raw),-1))
        spatial=self.spatial(hist_state)
        state=self.initial_state(torch.cat((hist_state,spatial,raw),-1))
        future=future_cov.transpose(1,2)
        previous=torch.cat((cov[:,:,-1:],future[:,:,:-1]),2)
        delta=future-previous
        horizon=self.horizon.to(x.dtype).view(1,1,24,2).expand(b,n,-1,-1)
        z=self.future_project(torch.cat((future,delta,horizon),-1))
        z=self.future_norm(z+F.gelu(self.future_filter(z.reshape(b*n,24,self.dim).transpose(1,2)).transpose(1,2).reshape(b,n,24,self.dim)))
        gate_logits,candidate=self.transition(torch.cat((z,spatial.unsqueeze(2).expand(-1,-1,24,-1)),-1)).chunk(2,-1)
        gate=torch.sigmoid(gate_logits)
        injection=(1-gate)*torch.tanh(candidate)
        # Exact affine scan: s_h = a_h*s_(h-1)+b_h. FP32 prefix products remain
        # well scaled over this fixed 24-step horizon for initialized gates.
        prefix=torch.cumprod(gate,dim=2)
        sequence=prefix*(state.unsqueeze(2)+torch.cumsum(injection/prefix.clamp_min(1e-12),dim=2))
        previous_states=torch.cat((state.unsqueeze(2),sequence[:,:,:-1]),2)
        raw_steps=raw.unsqueeze(2).expand(-1,-1,24,-1)
        result=self.decoder(torch.cat((sequence,raw_steps),-1)).permute(0,2,1,3).contiguous()
        return result,dict(gate_mean=gate.mean().detach(),update_mean=(sequence-previous_states).abs().mean().detach())

    def forward(self,x,future_cov):
        return self.forward_with_diagnostics(x,future_cov)[0]
