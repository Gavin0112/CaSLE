"""The released CauAir metric implementation and frozen P48-C aggregation."""
import numpy as np
import torch
from src.utils.metrics import compute_all_metrics

def official_scores(pred,truth,batch_size=64):
    n=len(pred)//batch_size*batch_size
    p=torch.from_numpy(np.asarray(pred[:n]));y=torch.from_numpy(np.asarray(truth[:n]))
    null=y.min() if y.min()<1 else torch.tensor(0.,dtype=y.dtype)
    mae,mape,rmse=compute_all_metrics(p,y,null)
    horizons=[compute_all_metrics(p[:,h],y[:,h],null) for h in range(24)]
    return {'MAE':mae,'RMSE':rmse,'MAPE_percent':mape*100,'scored_windows':n,
            'horizons':[{'h':h+1,'MAE':v[0],'RMSE':v[2],'MAPE_percent':v[1]*100} for h,v in enumerate(horizons)]}
