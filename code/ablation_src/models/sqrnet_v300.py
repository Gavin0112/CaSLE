"""V30.0-SER: V12.0 backbone with one parallel affine state-error recurrence.

P37 增补：variant 仅切换前向数学，参数集、初始化顺序、损失、EMA 与超参完全不变。
  full : 冻结的完整 V30（默认，行为与 P36 逐位一致）
  a1   : w/o SER，取消状态误差反馈项（kappa≡0），保留基础门控递推
  a2   : w/o LDA，取消 per-window 局部标准化（mu≡0、s≡1），epsilon 不再参与前向
  a3   : w/o Spatial Cache，取消跨站点缓存传播，保留逐站点残差路径
"""
import torch
from torch import nn
from torch.nn import functional as F

from src.models.sqrnet_v50 import SQRNetV50

VARIANTS=('full','a1','a2','a3')


class SQRNetV300(SQRNetV50):
    def __init__(self,nodes:int,covariates:int,step_hours:int,eps_normalized:float,
                 dim:int=128,heads:int=4,rank:int=10,variant:str='full'):
        super().__init__(nodes,covariates,step_hours,dim=dim,heads=heads,rank=rank)
        if variant not in VARIANTS:raise ValueError(f'unknown ablation variant: {variant}')
        self.variant=variant
        if eps_normalized<=0:raise ValueError('local epsilon must come from Train and be positive')
        self.register_buffer('local_eps',torch.tensor(eps_normalized,dtype=torch.float32))
        self.local_to_history=nn.Linear(3,dim)
        self.local_to_future=nn.Linear(3,dim)
        self.temporal_mlp=nn.Sequential(nn.Linear(24,48),nn.GELU(),nn.Linear(48,24))
        nn.init.zeros_(self.temporal_mlp[-1].weight)
        nn.init.zeros_(self.temporal_mlp[-1].bias)
        # Added after all shared layers, preserving the V12.0 initial RNG path.
        self.rate_layer=nn.Linear(2*dim,dim)
        self.target_layer=nn.Linear(2*dim,dim)
        nn.init.zeros_(self.rate_layer.weight)
        nn.init.constant_(self.rate_layer.bias,-6.0)
        nn.init.zeros_(self.target_layer.weight)
        nn.init.zeros_(self.target_layer.bias)

    @staticmethod
    def affine_scan(A,D,s0):
        """Hillis-Steele inclusive scan of 24 affine maps, five tensor stages."""
        ap,dp=A,D
        for offset in (1,2,4,8,16):
            old_a,old_d=ap,dp
            ap=torch.cat((old_a[:,:,:offset],old_a[:,:,offset:]*old_a[:,:,:-offset]),dim=2)
            dp=torch.cat((old_d[:,:,:offset],old_d[:,:,offset:]+old_a[:,:,offset:]*old_d[:,:,:-offset]),dim=2)
        return ap*s0.unsqueeze(2)+dp

    def forward_with_diagnostics(self,x,future_cov):
        b,t,n,f=x.shape
        if (t,n,f)!=(24,self.nodes,self.covariates+1):raise ValueError('history shape mismatch')
        if future_cov.shape!=(b,24,n,self.covariates):raise ValueError('future non-target shape mismatch')
        target_absolute=x[...,0].transpose(1,2)
        cov=x[...,1:].transpose(1,2)
        if self.variant=='a2':
            # w/o LDA: 全局标准化（Train-only scaler）后的历史浓度直通，不做 per-window 局部标准化。
            mu=torch.zeros(b,n,1,device=x.device,dtype=x.dtype)
            s=torch.ones(b,n,1,device=x.device,dtype=x.dtype)
            target=target_absolute
        else:
            mu=target_absolute.mean(-1,keepdim=True)
            s=torch.sqrt(target_absolute.var(-1,keepdim=True,unbiased=False)+self.local_eps.to(x.dtype).square())
            target=(target_absolute-mu)/s
        context=torch.cat((mu,s.log(),target_absolute[:,:,-1:]),-1)
        change=torch.cat((torch.zeros_like(target[:,:,:1]),target[:,:,1:]-target[:,:,:-1]),2)
        position=torch.arange(24,device=x.device,dtype=x.dtype).view(1,1,24,1).expand(b,n,-1,-1)/23
        hist=torch.cat((target.unsqueeze(-1),change.unsqueeze(-1),cov,position),-1)
        local=self.history_project(hist)+self.station.view(1,n,1,self.dim)
        local=self.history_norm(local+F.gelu(self.history_filter(local.reshape(b*n,24,self.dim).transpose(1,2)).transpose(1,2).reshape(b,n,24,self.dim)))
        # V5.0's three raw decoder features are now in local coordinates. The
        # absolute level and scale enter through context, then restoration once.
        raw=torch.stack((target[:,:,-1],target.mean(-1),target[:,:,-1]-target[:,:,-2]),-1)
        hist_state=self.history_summary(torch.cat((local.mean(2),local[:,:,-1],local[:,:,-8:].mean(2),raw),-1))
        hist_state=hist_state+self.local_to_history(context)
        if self.variant=='a3':
            # w/o Spatial Cache: 只保留逐站点残差归一化路径，不做任何跨站点信息传播。
            spatial=self.spatial.norm(hist_state)
        else:
            spatial=self.spatial(hist_state)
        state=self.initial_state(torch.cat((hist_state,spatial,raw),-1))
        future=future_cov.transpose(1,2)
        previous=torch.cat((cov[:,:,-1:],future[:,:,:-1]),2)
        delta=future-previous
        horizon=self.horizon.to(x.dtype).view(1,1,24,2).expand(b,n,-1,-1)
        z=self.future_project(torch.cat((future,delta,horizon),-1))
        z=self.future_norm(z+F.gelu(self.future_filter(z.reshape(b*n,24,self.dim).transpose(1,2)).transpose(1,2).reshape(b,n,24,self.dim)))
        z=z+self.local_to_future(context).unsqueeze(2)
        z=z+self.temporal_mlp(z.permute(0,1,3,2)).permute(0,1,3,2)
        condition=torch.cat((z,spatial.unsqueeze(2).expand(-1,-1,24,-1)),-1)
        gate_logits,candidate=self.transition(condition).chunk(2,-1)
        gate=torch.sigmoid(gate_logits)
        prefix=torch.cumprod(gate,dim=2)
        a=prefix/prefix.clamp_min(1e-12)
        base_injection=a*(1.0-gate)*torch.tanh(candidate)
        if self.variant=='a1':
            # w/o SER: 取消状态误差反馈项（kappa≡0），保留门控基础递推与初始状态注入。
            kappa=torch.zeros_like(gate)
            target_offset=torch.zeros_like(gate)
            feedback_factor=torch.zeros_like(gate)
            sequence=self.affine_scan(gate,base_injection,state)
            feedback=torch.zeros_like(sequence)
        else:
            kappa=torch.sigmoid(self.rate_layer(condition))
            target_offset=torch.tanh(self.target_layer(condition))
            target=state.unsqueeze(2)+target_offset
            feedback_factor=gate*kappa/2.0
            A=gate*(1.0-kappa/2.0)
            D=base_injection+feedback_factor*target
            sequence=self.affine_scan(A,D,state)
            previous_states=torch.cat((state.unsqueeze(2),sequence[:,:,:-1]),2)
            feedback=feedback_factor*(target-previous_states)
        raw_steps=raw.unsqueeze(2).expand(-1,-1,24,-1)
        local_result=self.decoder(torch.cat((sequence,raw_steps),-1))
        result=(mu.unsqueeze(2)+s.unsqueeze(2)*local_result).permute(0,2,1,3).contiguous()
        return result,dict(gate_mean=gate.mean().detach(),kappa_mean=kappa.mean().detach(),
            target_offset_rms=target_offset.square().mean().sqrt().detach(),
            state_rms=sequence.square().mean().sqrt().detach(),
            feedback_rms=feedback.square().mean().sqrt().detach(),
            base_injection_rms=base_injection.square().mean().sqrt().detach(),
            prefix_clamp_fraction=(prefix<1e-12).float().mean().detach(),
            kappa_by_horizon=kappa.mean((0,1,3)).detach(),
            feedback_rms_by_horizon=feedback.square().mean((0,1,3)).sqrt().detach(),
            target_offset_rms_by_horizon=target_offset.square().mean((0,1,3)).sqrt().detach(),
            base_injection_rms_by_horizon=base_injection.square().mean((0,1,3)).sqrt().detach(),
            state_rms_by_horizon=sequence.square().mean((0,1,3)).sqrt().detach())

