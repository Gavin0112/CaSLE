"""P48-C Train/Val-only loader; prepared arrays exclude Test prediction targets."""
import json
from pathlib import Path
import numpy as np
import torch

SPECS={'knowair':(184,13,3,2,10),'ccaq':(209,10,1,4,108)}
X_OFF=np.arange(-23,1);Y_OFF=np.arange(1,25)

def load_dataset(root,dataset):
    root=Path(root)/dataset
    meta=json.loads((root/'metadata.json').read_text())
    data=np.load(root/'trainval.npy',mmap_mode='r')
    train=np.load(root/'idx_train.npy');val=np.load(root/'idx_val.npy')
    assert data.shape==(meta['prefix_length'],SPECS[dataset][0],SPECS[dataset][1])
    assert int(val.max())+24==len(data)-1
    assert int(train.max())+24<int(val.min())+1
    assert np.intersect1d((train[:,None]+Y_OFF).ravel(),(val[:,None]+Y_OFF).ravel()).size==0
    return data,train,val,meta['target_scaler']

def batch(data,anchors,device):
    x=np.asarray(data[anchors[:,None]+X_OFF],dtype=np.float32)
    y=np.asarray(data[anchors[:,None]+Y_OFF],dtype=np.float32)
    return (torch.from_numpy(np.ascontiguousarray(x)).to(device),
            torch.from_numpy(np.ascontiguousarray(y[...,1:])).to(device),
            torch.from_numpy(np.ascontiguousarray(y[...,0:1])).to(device))
