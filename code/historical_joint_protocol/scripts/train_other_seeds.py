"""Frozen P34.2 learning path for one formal Protocol-C-Aligned run; no Test."""
import argparse,csv,copy,hashlib,json,os,random,sys,time,traceback
from contextlib import contextmanager
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from src.data import load_dataset,batch,SPECS
from src.models.cauair import CauAir
from src.models.sqrnet_v300 import SQRNetV300
from src.losses import losses
from src.utils.metrics import masked_mae
from src.evaluation import official_scores
from scripts.preflight import verify_training_inputs

FIELDS=['epoch','updates','lr','train_main','train_trend','train_total','grad_norm_preclip',
        'val_MAE','val_RMSE','val_MAPE_percent','val_bias','train_seconds','val_seconds',
        'update_median_ms','updates_per_second','train_windows_per_second',
        'peak_allocated_MiB','best_epoch','selected']

def make_model(dataset,model,seed):
    nodes,features,step,heads,rank=SPECS[dataset]
    if model=='cauair':
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        return CauAir(node_num=nodes,input_dim=features,output_dim=1,seq_len=24,horizon=24,
                      dim=128,rank=rank,head=heads)
    if model=='sqrnet_v300':
        torch.manual_seed(seed+700);torch.cuda.manual_seed_all(seed+700)
        locked=json.loads((ROOT/'manifests/EPSILON_FINAL_LOCK.json').read_text())
        return SQRNetV300(nodes,features-1,step,eps_normalized=locked[dataset]['eps_normalized'],
                          heads=heads,rank=rank)
    raise ValueError(model)

@contextmanager
def single_instance_lock(output_root):
    import fcntl
    path=Path(output_root);path.mkdir(parents=True,exist_ok=True)
    with (path/'.single_instance.lock').open('a+') as stream:
        try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('another formal training process holds the run lock')
        try:yield
        finally:fcntl.flock(stream,fcntl.LOCK_UN)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def atomic_torch(obj,path):
    temp=path.with_suffix(path.suffix+'.tmp')
    torch.save(obj,temp);os.replace(temp,path)

def atomic_json(obj,path):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,indent=2));os.replace(temp,path)

def resolved(a):
    if a.seed not in (42,2026,3407):raise ValueError('P36 formal seed must be one of 42/2026/3407')
    lock=json.loads((ROOT/'manifests/PROTOCOL_FINAL_LOCK.json').read_text())
    row=next((r for r in lock['matrix'] if r['dataset']==a.dataset and r['model']==a.model),None)
    if row is None or sha(a.config)!=row['config_sha256']:
        raise ValueError('formal configuration hash mismatch')
    raw=json.loads(Path(a.config).read_text())
    if raw['model']!=a.model or raw['dataset']!=a.dataset:raise ValueError('model/dataset do not match config')
    cfg=dict(raw)
    cfg.update(seed=a.seed,device=a.device,data_root=str(Path(a.data_root).resolve()),
               official_root=str(Path(a.official_root).resolve()),output_root=str(Path(a.output_root).resolve()))
    if cfg['max_epochs']!=100 or cfg['patience']!=30 or cfg['early_stop_min_epoch']!=1:
        raise ValueError('formal stopping protocol mismatch')
    if cfg['batch_size']!=64 or 64%cfg['microbatch']!=0:raise ValueError('effective batch must remain 64')
    if cfg['amp'] not in ('off','fp16','bf16'):raise ValueError('invalid AMP mode')
    if cfg['num_workers']!=0:raise ValueError('only deterministic num_workers=0 is implemented')
    if cfg['max_epochs']<1 or cfg['max_epochs']>500:raise ValueError('invalid max_epochs')
    return cfg

def run(a):
    cfg=resolved(a)
    preflight_result=verify_training_inputs(cfg['data_root'],cfg['dataset'],cfg['model'],ROOT,cfg['official_root'])
    if not cfg['device'].startswith('cuda') or not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    torch.cuda.set_device(torch.device(cfg['device']))
    torch.set_num_threads(3);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
    data,train,val,scale=load_dataset(cfg['data_root'],cfg['dataset'])
    rng=np.random.RandomState(cfg['seed']);orders=np.stack([rng.permutation(train) for _ in range(cfg['max_epochs'])])
    order_hash=hashlib.sha256(orders.tobytes()).hexdigest()
    run_dir=Path(cfg['output_root'])/cfg['dataset']/cfg['model']/f"seed_{cfg['seed']}"
    run_dir.mkdir(parents=True,exist_ok=True);(run_dir/'checkpoints').mkdir(exist_ok=True)
    (run_dir/'predictions').mkdir(exist_ok=True)
    resolved_path=run_dir/'config_resolved.json';last_path=run_dir/'checkpoints/last.pt';best_path=run_dir/'checkpoints/best_val_mae.pt'
    metrics_path=run_dir/'metrics.csv';status_path=run_dir/'status.json'
    if a.resume:
        if not last_path.exists():raise FileNotFoundError(last_path)
        if json.loads(resolved_path.read_text())!=cfg:raise ValueError('resolved config changed on resume')
    elif last_path.exists() or metrics_path.exists():raise FileExistsError('run exists; use --resume or a new output root')
    else:atomic_json(cfg,resolved_path)
    atomic_json(preflight_result,run_dir/'preflight.json')
    model=make_model(cfg['dataset'],cfg['model'],cfg['seed']).to(cfg['device'])
    ema=copy.deepcopy(model).eval().requires_grad_(False) if cfg['model']=='sqrnet_v300' else None
    torch.manual_seed(cfg['seed']+1);torch.cuda.manual_seed_all(cfg['seed']+1)
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg['initial_lr'],weight_decay=cfg['weight_decay'])
    scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer,cfg['milestones'],gamma=cfg['gamma'])
    scaler=torch.amp.GradScaler('cuda',enabled=cfg['amp']=='fp16')
    start=1;updates=0;best=float('inf');best_epoch=0;no_gain=0
    if a.resume:
        state=torch.load(last_path,map_location=cfg['device'],weights_only=False)
        if state['order_sha256']!=order_hash or state['config_sha256']!=sha(resolved_path):raise ValueError('checkpoint identity mismatch')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['grad_scaler'])
        if ema is not None:ema.load_state_dict(state['ema'])
        torch.set_rng_state(state['torch_rng'].cpu());torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])
        np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng'])
        start=state['epoch']+1;updates=state['updates'];best=state['best'];best_epoch=state['best_epoch'];no_gain=state['no_gain']
        existing=list(csv.DictReader(metrics_path.open())) if metrics_path.exists() else []
        if existing and int(existing[-1]['epoch'])>state['epoch']:raise ValueError('metrics ahead of checkpoint; manual audit required')
        if not existing or int(existing[-1]['epoch'])<state['epoch']:
            with metrics_path.open('a',newline='') as f:
                w=csv.DictWriter(f,FIELDS)
                if not existing:w.writeheader()
                w.writerow(state['epoch_row'])
    if start>cfg['max_epochs'] or (start>=cfg['early_stop_min_epoch'] and no_gain>=cfg['patience']):
        print('Run already complete at an epoch boundary');return
    atomic_json({'state':'running','epoch':start-1,'best_epoch':best_epoch},status_path)
    batch_size=cfg['batch_size'];micro=cfg['microbatch'];ntrain=len(train)//batch_size*batch_size
    try:
      with metrics_path.open('a',newline='') as fh:
        writer=csv.DictWriter(fh,FIELDS)
        if start==1:writer.writeheader()
        for epoch in range(start,cfg['max_epochs']+1):
            model.train();lr=optimizer.param_groups[0]['lr'];main_log=[];trend_log=[];grad_log=[];step_ms=[]
            torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t0=time.perf_counter()
            for off in range(0,ntrain,batch_size):
                x,c,y=batch(data,orders[epoch-1,off:off+batch_size],cfg['device'])
                truth=y*scale['std']+scale['mean']
                last=(x[:,-1,:,0]*scale['std']+scale['mean']).unsqueeze(-1)
                null=truth.min() if truth.min()<1 else torch.tensor(0.,device=truth.device,dtype=truth.dtype)
                valid=torch.isfinite(truth)&(truth!=null);total=valid.sum()
                pairs=valid.clone();pairs[:,1:]&=valid[:,:-1];pairs[:,0]&=torch.isfinite(last)&(last>0)
                pair_total=pairs.sum().clamp_min(1)
                optimizer.zero_grad(set_to_none=True);main_sum=0.;trend_sum=0.
                torch.cuda.synchronize();ts=time.perf_counter()
                for j in range(0,batch_size,micro):
                    with torch.autocast('cuda',enabled=cfg['amp']!='off',dtype=torch.bfloat16 if cfg['amp']=='bf16' else torch.float16):
                        pred=model(x[j:j+micro],c[j:j+micro])*scale['std']+scale['mean']
                        if cfg['model']=='sqrnet_v300':
                            lm,lt,pm=losses(pred,truth[j:j+micro],last[j:j+micro],beta=10.0,null_value=null)
                            wt=lt*(pm.sum()/pair_total)
                        else:lm=masked_mae(pred,truth[j:j+micro],null);wt=pred.new_zeros(())
                        wm=lm*(valid[j:j+micro].sum()/total)
                        loss=wm+cfg['trend_weight']*wt
                    if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
                    scaler.scale(loss).backward();main_sum+=float(wm.detach());trend_sum+=float(wt.detach())
                scaler.unscale_(optimizer)
                gn=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip_norm'])
                if not torch.isfinite(gn):raise RuntimeError('nonfinite gradient')
                scaler.step(optimizer);scaler.update();updates+=1
                if ema is not None:
                    with torch.no_grad():torch._foreach_lerp_(tuple(ema.parameters()),tuple(model.parameters()),1-cfg['ema_beta'])
                torch.cuda.synchronize();step_ms.append((time.perf_counter()-ts)*1000)
                main_log.append(main_sum);trend_log.append(trend_sum);grad_log.append(float(gn))
            torch.cuda.synchronize();train_seconds=time.perf_counter()-t0;peak=torch.cuda.max_memory_allocated()/2**20
            scheduler.step()
            if ema is not None:
                with torch.no_grad():
                    for eb,ob in zip(ema.buffers(),model.buffers()):eb.copy_(ob)
            evaluator=(ema if ema is not None else model).eval();preds=[];truths=[]
            torch.cuda.synchronize();tv=time.perf_counter()
            with torch.inference_mode():
                for off in range(0,len(val),cfg['validation_batch']):
                    x,c,y=batch(data,val[off:off+cfg['validation_batch']],cfg['device'])
                    preds.append((evaluator(x,c)*scale['std']+scale['mean']).squeeze(-1).cpu().numpy())
                    truths.append((y*scale['std']+scale['mean']).squeeze(-1).cpu().numpy())
            torch.cuda.synchronize();val_seconds=time.perf_counter()-tv
            pred=np.concatenate(preds);truth=np.concatenate(truths)
            score=official_scores(pred,truth,batch_size)
            nval=len(truth)//batch_size*batch_size
            val_null=truth[:nval].min() if truth[:nval].min()<1 else 0.
            mask=np.isfinite(truth[:nval])&(truth[:nval]!=val_null)
            bias=float((pred[:nval]-truth[:nval])[mask].mean())
            selected=score['MAE']<best-cfg['min_delta']
            if selected:
                best=score['MAE'];best_epoch=epoch;no_gain=0
                atomic_torch(evaluator.state_dict(),best_path)
                temp=run_dir/'predictions/best_val.npz.tmp'
                with temp.open('wb') as f:np.savez_compressed(f,pred=pred,truth=truth,anchors=val)
                os.replace(temp,run_dir/'predictions/best_val.npz')
                atomic_json(score,run_dir/'best_val_metrics.json')
            else:no_gain+=1
            row=dict(epoch=epoch,updates=updates,lr=lr,train_main=float(np.mean(main_log)),
                     train_trend=float(np.mean(trend_log)),train_total=float(np.mean(main_log)+cfg['trend_weight']*np.mean(trend_log)),
                     grad_norm_preclip=float(np.mean(grad_log)),val_MAE=score['MAE'],val_RMSE=score['RMSE'],
                     val_MAPE_percent=score['MAPE_percent'],val_bias=bias,train_seconds=train_seconds,
                     val_seconds=val_seconds,update_median_ms=float(np.median(step_ms)),peak_allocated_MiB=peak,
                     updates_per_second=(ntrain/batch_size)/train_seconds,
                     train_windows_per_second=ntrain/train_seconds,
                     best_epoch=best_epoch,selected=selected)
            state=dict(model=model.state_dict(),ema=ema.state_dict() if ema is not None else None,
                       optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),grad_scaler=scaler.state_dict(),
                       epoch=epoch,updates=updates,best=best,best_epoch=best_epoch,no_gain=no_gain,
                       torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                       numpy_rng=np.random.get_state(),python_rng=random.getstate(),
                       order_sha256=order_hash,config_sha256=sha(resolved_path),next_batch_offset=0,epoch_row=row)
            atomic_torch(state,last_path)
            writer.writerow(row);fh.flush()
            atomic_json({'state':'running','epoch':epoch,'best_epoch':best_epoch,'best_mae':best,'updates':updates},status_path)
            print(json.dumps(row),flush=True)
            if epoch==cfg['research_early_stop_epoch'] and score['MAE']>cfg['research_early_stop_mae']:break
            if epoch>=cfg['early_stop_min_epoch'] and no_gain>=cfg['patience']:break
      research_early=epoch==cfg['research_early_stop_epoch'] and score['MAE']>cfg['research_early_stop_mae']
      atomic_json({'state':'early_stop' if research_early else 'completed','epoch':epoch,'best_epoch':best_epoch,'best_mae':best,'updates':updates},status_path)
      atomic_json({'actual_epochs':epoch,'best_epoch':best_epoch,'best_MAE':best,'updates':updates,
                   'stop_reason':'research_epoch5_threshold' if research_early else ('early_stopping' if epoch<cfg['max_epochs'] else 'max_epochs')},run_dir/'summary.json')
    except BaseException as error:
      atomic_json({'state':'interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',
                   'last_complete_epoch':epoch-1,'error':str(error)},status_path)
      raise

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--model',required=True,choices=['cauair','sqrnet_v300'])
    ap.add_argument('--dataset',required=True,choices=['knowair','ccaq']);ap.add_argument('--config',required=True)
    ap.add_argument('--seed',type=int,required=True);ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--data-root',required=True);ap.add_argument('--official-root',required=True)
    ap.add_argument('--output-root',required=True)
    ap.add_argument('--resume',action='store_true')
    parsed=ap.parse_args()
    with single_instance_lock(parsed.output_root):run(parsed)

