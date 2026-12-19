"""Exploratory, post-hoc coverage selection, evaluated without changing the original choice."""
from train import *
from scipy.spatial.distance import cdist

def extend(mem,k,data,seed):
    x,y=data
    mem.add('ABCDEF'.index(k),data,seed)
    z=power(x);old=getattr(mem,'slot_ids',{});bank=getattr(mem,'bank',{})
    saved={};ids={};diagnostic=[]
    for g in np.unique(mem.groups):
        quota=int((mem.groups==g).sum())
        if g in old:
            ids[g]=old[g][:quota];saved[g]=bank[g][:quota].clone()
        else:
            ix=np.flatnonzero(y.numpy()==g%5)
            cand=np.random.default_rng(seed+int(g)).choice(ix,size=min(256,len(ix)),replace=False)
            # Each column corresponds to one possible retained signal.
            dist=cdist(z[cand],z[ix]).astype(np.float32)
            best=np.full(len(ix),np.inf,dtype=np.float32)
            chosen=[];used=np.zeros(len(cand),bool)
            for _ in range(quota):
                cost=np.minimum(dist,best).sum(axis=1,dtype=np.float64)
                cost[used]=np.inf;j=cost.argmin();assert not used[j]
                best=np.minimum(dist[j],best);used[j]=True;chosen.append(int(cand[j]))
            ids[g]=chosen;saved[g]=x[chosen].clone()
            diagnostic.append(dict(group=int(g),n=quota,nearest=float(best.mean())))
    mem.slot_ids=ids;mem.bank=saved;pos={g:0 for g in ids};slots=[];xb=torch.empty_like(mem.x)
    for i,g in enumerate(mem.groups):
        xb[i]=saved[g][pos[g]];slots.append([int(g),ids[g][pos[g]]]);pos[g]+=1
    assert len(slots)==len(set(map(tuple,slots)))==256
    return xb,dict(after=k,groups=mem.counts(),slots=slots,diagnostic=diagnostic)

def run(folder,o,j,seed):
    d=folder/f'{o}_{j}_{seed}';d.mkdir(exist_ok=True)
    if (d/'test.json').exists():return
    model=e.model_for(seed,DEVICE);mem=e.Memory(256,True);buf=e.Memory(256,True)
    selection=[];vs={};ts={};steps=[];log=[]
    val={k:e.send(load(j,k,'validation'),DEVICE) for k in o}
    testdata={k:e.send(load(j,k,'test'),DEVICE) for k in o}
    for i,k in enumerate(o):
        data=load(j,k,'train');x,y=e.send(data,DEVICE);ids,old=e.indices(data,mem,seed,i)
        nums=[len(b) if i else 0 for b in ids]
        z,secs=e.fit(model,x,y,buf,ids,old,nums,DEVICE)
        vs[k]=e.evaluate(model,val);ts[k]=e.evaluate(model,testdata)
        torch.save(model.state_dict(),d/f'cover100_{k}.pt')
        log.append(dict(order=o,protocol=e.PROTOCOLS[j],seed=seed,method='cover100',stage=k,source='cover100',new=len(y),old=sum(nums),updates=len(nums),loss=float(np.average(z[:,0],weights=list(map(len,ids)))),seconds=round(secs,3),validation_new=vs[k][k]['macro_f1']))
        steps.extend(dict(method='cover100',stage=k,step=b+1,new=len(ids[b]),old=n,loss=float(z[b,0]),acc=float(z[b,1])) for b,n in enumerate(nums))
        if i<4:
            buf.x,meta=extend(mem,k,data,seed+200000+i);buf.y=mem.y.clone();selection.append(meta)
    csvwrite(d/'stages.csv',log);csvwrite(d/'steps.csv',steps)
    save(d/'selection.json',selection);save(d/'validation.json',{'cover100':vs});save(d/'test.json',{'cover100':ts})
    print(e.datetime.now().isoformat(timespec='seconds'),o,j,seed,flush=True)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--out',default='extra');folder=HERE/parser.parse_args().out;folder.mkdir(exist_ok=True)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    cfg=dict(posthoc=True,rule='greedy mean nearest spectral L2, up to 256 candidates per group, alpha=0.50',code=e.checksum(Path(__file__)))
    if (folder/'config.json').exists():assert read(folder/'config.json')==cfg
    save(folder/'config.json',cfg)
    for o in ORDERS:
        for seed in e.SEEDS:
            for j in range(2):run(folder,o,j,seed)
    print('DONE')
