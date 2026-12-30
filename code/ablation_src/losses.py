"""Physical-unit concentration and first-difference loss for P7.7."""
import torch
from torch.nn import functional as F
from src.utils.metrics import masked_mae

def losses(pred,truth,last_history,beta=10.0,null_value=None):
    """Tensors [B,24,N,1]; last_history [B,N,1], all physical units."""
    assert pred.shape==truth.shape and pred.ndim==4 and pred.shape[1]==24
    assert last_history.shape==(pred.shape[0],pred.shape[2],1)
    null=null_value if null_value is not None else (truth.min() if truth.min()<1 else torch.tensor(0.,device=truth.device,dtype=truth.dtype))
    valid=torch.isfinite(truth)&(truth!=null)
    main=masked_mae(pred,truth,null)
    prev_y=torch.cat([last_history.unsqueeze(1),truth[:,:-1]],dim=1)
    prev_p=torch.cat([last_history.unsqueeze(1),pred[:,:-1]],dim=1)
    pair_valid=valid.clone()
    pair_valid[:,0]&=torch.isfinite(last_history)&(last_history>0)
    pair_valid[:,1:]&=valid[:,:-1]
    diff_p=pred-prev_p;diff_y=truth-prev_y
    raw=F.smooth_l1_loss(diff_p,diff_y,beta=beta,reduction='none')
    trend=torch.where(pair_valid,raw,torch.zeros_like(raw)).sum()/pair_valid.sum().clamp_min(1)
    return main,trend,pair_valid
