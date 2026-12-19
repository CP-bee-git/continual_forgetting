"""Paired 2 x 2 replay experiment. Each batch has equal old and new counts."""
from pathlib import Path
import os, sys, time, json, hashlib, statistics
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'五域回放'))
import experiment as e
from experiment import torch, np, nnf, csvwrite, save, read, power, load
METHODS=['random100','random025','herd100','herd025']
ORDERS=['ABCDF','FDCBA']
DEVICE='cuda'

def update(mem,domain,data,seed):
    # Keep the paired random buffer to generate identical quota and slot ordering.
    x,y=data
    before=mem.groups.copy()
    mem.add('ABCDEF'.index(domain),data,seed)
    groups=mem.groups
    old=getattr(mem,'slot_ids',{})
    bank=getattr(mem,'bank',{})
    ids={};newbank={};diagnostic=[]
    features=power(x)
    for g in np.unique(groups):
        quota=int((groups==g).sum())
        if g in old:
            ids[g]=old[g][:quota]
            newbank[g]=bank[g][:quota].clone()
        else:
            ix=np.flatnonzero(y.numpy()==g%5)
            z=features[ix];mu=z.mean(0);running=np.zeros_like(mu)
            used=np.zeros(len(ix),bool);chosen=[]
            for t in range(1,quota+1):
                cost=np.square(z-(t*mu-running)).sum(1)
                cost[used]=np.inf
                j=cost.argmin(); assert not used[j]
                used[j]=True; chosen.append(int(ix[j]));running+=z[j]
            ids[g]=chosen
            newbank[g]=x[chosen].clone()
            rand=power(mem.x[groups==g])
            diagnostic.append(dict(group=int(g),n=quota,rand_error=float(np.linalg.norm(mu-rand.mean(0))),herd_error=float(np.linalg.norm(mu-running/quota))))
    mem.bank=newbank;mem.slot_ids=ids
    pos={g:0 for g in ids};xh=torch.empty_like(mem.x);slots=[]
    for i,g in enumerate(groups):
        xh[i]=newbank[g][pos[g]]
        slots.append([int(g),int(ids[g][pos[g]])]);pos[g]+=1
    assert len(slots)==len(set(map(tuple,slots)))==256
    assert np.array_equal(groups%5,mem.y.numpy())
    return xh,dict(after=domain,groups=mem.counts(),slots=slots,diagnostic=diagnostic)

def fit025(model,x,y,mem,ids,old,nums):
    t=time.time();model.train();opt=torch.optim.Adam(model.parameters(),lr=.001,foreach=True)
    mx,my=e.send((mem.x,mem.y),DEVICE);stats=[]
    perm=torch.cat(ids).to(DEVICE);old=old.to(DEVICE);offset=0
    for b,n in enumerate(nums):
        idx=perm[offset:offset+n];offset+=n;ix=old[b,:n]
        xb=torch.cat([x[idx],mx[ix]]);yb=torch.cat([y[idx],my[ix]])
        opt.zero_grad(set_to_none=True);z=model(xb)
        per=nnf.cross_entropy(z,yb,reduction='none')
        loss=(per[:n].mean()+.25*per[n:].mean())/1.25
        loss.backward();opt.step()
        stats.append(torch.stack([loss.detach(),(z.detach().argmax(1)==yb).float().mean()]))
    out=torch.stack(stats).cpu().numpy();assert np.isfinite(out).all()
    return out,time.time()-t

def train(folder,o,j,seed):
    d=folder/f'{o}_{j}_{seed}';d.mkdir(exist_ok=True)
    if (d/'validation.json').exists():return
    valid={k:e.send(load(j,k,'validation'),DEVICE) for k in o}
    mem=e.Memory(256,True);herd=e.Memory(256,True);states={};log=[];steps=[];selection=[];val={m:{} for m in METHODS}
    for i,k in enumerate(o):
        data=load(j,k,'train');x,y=e.send(data,DEVICE)
        ids,old=e.indices(data,mem,seed,i);nums=[len(b) if i else 0 for b in ids]
        for m in METHODS:
            if i or m==METHODS[0]:
                model=e.model_for(seed,DEVICE)
                if i:model.load_state_dict(states[m])
                buf=mem if m.startswith('random') else herd
                if not i or m.endswith('100'):
                    z,secs=e.fit(model,x,y,buf,ids,old,nums,DEVICE)
                else:z,secs=fit025(model,x,y,buf,ids,old,nums)
                v=e.evaluate(model,valid)
                state={t:w.detach().cpu().clone() for t,w in model.state_dict().items()}
                torch.save(state,d/f'{m}_{k}.pt')
                steps.extend(dict(method=m,stage=k,step=b+1,new=len(ids[b]),old=n,loss=float(z[b,0]),acc=float(z[b,1])) for b,n in enumerate(nums))
            states[m]=state;val[m][k]=v
            log.append(dict(order=o,protocol=e.PROTOCOLS[j],seed=seed,method=m,stage=k,source=m if i else METHODS[0],new=len(y),old=sum(nums),updates=len(nums),loss=float(np.average(z[:,0],weights=list(map(len,ids)))),seconds=round(secs,3),validation_new=v[k]['macro_f1']))
        if i<4:
            herd.x,meta=update(mem,k,data,seed+200000+i);herd.y=mem.y.clone();selection.append(meta)
        print(e.datetime.now().isoformat(timespec='seconds'),o,j,seed,k,flush=True)
    csvwrite(d/'stages.csv',log);csvwrite(d/'steps.csv',steps);save(d/'selection.json',selection);save(d/'validation.json',val)

def test(folder,o,j,seed):
    d=folder/f'{o}_{j}_{seed}'
    if (d/'test.json').exists():return
    data={k:e.send(load(j,k,'test'),DEVICE) for k in o}
    model=e.model_for(seed,DEVICE);results={m:{} for m in METHODS}
    for i,k in enumerate(o):
        for m in METHODS:
            if i or m==METHODS[0]:
                model.load_state_dict(torch.load(d/f'{m}_{k}.pt',map_location='cpu',weights_only=True));r=e.evaluate(model,data)
            results[m][k]=r
    save(d/'test.json',results);print('test',o,j,seed,flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--out',default='run');args=parser.parse_args()
    folder=HERE/args.out;folder.mkdir(exist_ok=True)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    cfg=dict(methods=METHODS,orders=ORDERS,seeds=e.SEEDS,protocols=e.PROTOCOLS,selection='ABCDF validation, mean final and diagonal Macro-F1',capacity=256,batch=64,old=64,epochs=1,torch=torch.__version__,gpu=torch.cuda.get_device_name(),sha256=e.checksum(Path(__file__)),parent=e.checksum(Path(e.__file__)))
    if (folder/'config.json').exists():assert cfg==read(folder/'config.json')
    save(folder/'config.json',cfg)
    for o in ORDERS:
        for seed in e.SEEDS:
            for j in range(2):train(folder,o,j,seed)
        if o==ORDERS[0]:
            scores={m:statistics.mean(e.summary(read(folder/f'{o}_{j}_{s}'/'validation.json')[m],order=o)['score'] for s in e.SEEDS for j in range(2)) for m in METHODS}
            pick=dict(scores=scores,winner=max(scores,key=scores.get))
            save(folder/'frozen.json',pick);print(pick,flush=True)
        for seed in e.SEEDS:
            for j in range(2):test(folder,o,j,seed)
    print('DONE',flush=True)
