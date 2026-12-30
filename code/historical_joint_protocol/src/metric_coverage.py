"""Frozen official metric functions with both full and loader-truncated coverage.

The caller supplies fixed physical-concentration predictions and labels. This
module never loads data or selects a checkpoint.
"""
import sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.utils.metrics import compute_all_metrics

def _scores(p,y,null):
    mae,mape,rmse=compute_all_metrics(p,y,null)
    return dict(MAE=float(mae),RMSE=float(rmse),MAPE_percent=float(mape*100))

def evaluate(pred,truth,batch_size=64):
    p=np.asarray(pred,dtype=np.float32);y=np.asarray(truth,dtype=np.float32)
    if p.shape!=y.shape or p.ndim!=3 or p.shape[1]!=24:
        raise ValueError('expected matching [windows,24,stations] arrays')
    def one(pp,yy):
        pp=torch.from_numpy(np.ascontiguousarray(pp));yy=torch.from_numpy(np.ascontiguousarray(yy))
        null=yy.min() if yy.min()<1 else torch.tensor(0.,dtype=yy.dtype)
        horizons=[dict(h=h+1,**_scores(pp[:,h],yy[:,h],null)) for h in range(24)]
        result=dict(windows=len(pp),null_value=float(null),pooled=_scores(pp,yy,null),
            horizon_average={k:float(np.mean([row[k] for row in horizons])) for k in ('MAE','RMSE','MAPE_percent')},
            horizons=horizons)
        segments={}
        for label,start,end in [('H1-8',0,8),('H9-16',8,16),('H17-24',16,24)]:
            segments[label]=dict(pooled=_scores(pp[:,start:end],yy[:,start:end],null),
                horizon_average={k:float(np.mean([row[k] for row in horizons[start:end]]))
                        for k in ('MAE','RMSE','MAPE_percent')})
        result['segments']=segments
        return result
    covered=len(p)//batch_size*batch_size
    if covered==0:raise ValueError('no complete official loader batch')
    return dict(Full_Test_or_full_input=one(p,y),Official_Loader=one(p[:covered],y[:covered]),
                note='Coverage labels apply to any fixed prediction array; Test is not loaded by this evaluator.')

if __name__=='__main__':
    rng=np.random.default_rng(34)
    truth=rng.uniform(1,50,size=(65,24,3)).astype(np.float32);truth[0,0,0]=0
    pred=truth+rng.normal(0,2,size=truth.shape).astype(np.float32)
    result=evaluate(pred,truth)
    assert result['Full_Test_or_full_input']['windows']==65
    assert result['Official_Loader']['windows']==64
    assert np.isfinite(result['Official_Loader']['horizon_average']['RMSE'])
    print('metric coverage smoke PASS')
