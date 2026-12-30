"""Prepare private Train/Val-only arrays from user-provided official archives."""
import argparse,hashlib,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.data import SPECS,Y_OFF

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def prepare(official_root,out_root,verify_source=True):
    expected=json.loads((ROOT/'manifests/source_data_sha256.json').read_text())
    result={}
    for ds,folder in [('knowair','data_knowair'),('ccaq','datagagnn')]:
        src=Path(official_root)/folder/'24_24/all/his.npz'
        adj=Path(official_root)/folder/'adj_mx.npy'
        if not src.is_file() or not adj.is_file():raise FileNotFoundError(f'{ds}: need {src} and {adj}')
        if verify_source and (sha(src)!=expected[ds]['his_sha256'] or sha(adj)!=expected[ds]['adj_sha256']):
            raise ValueError(f'{ds}: official source SHA-256 mismatch')
        ix=ROOT/'manifests/indices'/ds
        train=np.load(ix/'idx_train.npy');val=np.load(ix/'idx_val.npy')
        test_first=expected[ds]['test_first_anchor']
        prefix=int(val.max())+25
        # Last Val target may equal the first Test history anchor; the first
        # Test *target* is test_first+1 and must not enter the prepared file.
        if prefix>test_first+1:raise ValueError('Train/Val prepared prefix reaches Test targets')
        scaler=json.loads((ix/'target_scaler.json').read_text())
        with np.load(src) as archive:
            # NPZ decompression reads the source array once here. The resulting
            # training file is truncated and never contains Test target rows.
            data=archive['data'][:prefix].astype(np.float32)
            original=data[...,0]*float(archive['std'])+float(archive['mean'])
            data[...,0]=(original-scaler['mean'])/scaler['std']
        assert data.shape==(prefix,SPECS[ds][0],SPECS[ds][1])
        assert np.intersect1d((train[:,None]+Y_OFF).ravel(),(val[:,None]+Y_OFF).ravel()).size==0
        dest=Path(out_root)/ds;dest.mkdir(parents=True,exist_ok=True)
        np.save(dest/'trainval.npy',data)
        np.save(dest/'adjacency.npy',np.load(adj).astype(np.float32))
        shutil.copy2(ix/'idx_train.npy',dest/'idx_train.npy');shutil.copy2(ix/'idx_val.npy',dest/'idx_val.npy')
        meta={'dataset':ds,'source_his_sha256':expected[ds]['his_sha256'],'source_adj_sha256':expected[ds]['adj_sha256'],
              'trainval_sha256':sha(dest/'trainval.npy'),'prefix_length':prefix,
              'train_windows':len(train),'val_windows':len(val),'test_first_anchor':test_first,
              'target_scaler':scaler,'step_hours':SPECS[ds][2],'channels':SPECS[ds][1],
              'notice':'No Test prediction targets or Test index arrays are present in trainval.npy.'}
        (dest/'metadata.json').write_text(json.dumps(meta,indent=2))
        result[ds]=meta
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--official-root',required=True);ap.add_argument('--output',default=str(ROOT/'data'))
    a=ap.parse_args();print(json.dumps(prepare(a.official_root,a.output),indent=2))
