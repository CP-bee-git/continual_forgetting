"""Controlled continual learning study, identical replay budget in every stage."""
import os,sys,time,statistics,argparse
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'五域回放'))
import experiment as e
from experiment import torch,np,nnf,save,read,csvwrite,load
DEV='cuda'
METHODS=['fixed','coin','feedback','features','distill']
ORDER='ABCDF'

@torch.no_grad()
def select(model,x,y,domain,buf,groups):
    model.eval()
    z=torch.cat([model.classifier[:4](model.features(t.unsqueeze(1))) for t in x.split(512)])
    z=nnf.normalize(z,dim=1).cpu().numpy()
    bank={};slots=[];xc=torch.empty((len(groups),x.shape[1]),dtype=x.dtype)
    for g in np.unique(groups):
        q=int((groups==g).sum())
        if g in buf.bank:
            indices,old=buf.bank[g]
            bank[g]=(indices[:q],old[:q].clone())
        else:
            assert g//5=='ABCDEF'.index(domain)
            ix=np.flatnonzero(y.numpy()==g%5);a=z[ix]
            nxt=np.square(a-a.mean(0)).sum(1).argmin()
            d=np.full(len(ix),np.inf);sel=[]
            for _ in range(q):
                sel.append(int(nxt));d=np.minimum(d,np.square(a-a[nxt]).sum(1));d[sel]=-1;nxt=int(d.argmax())
            ids=ix[sel].tolist();bank[g]=(ids,x[ids].cpu())
        positions=np.flatnonzero(groups==g)
        xc[positions]=bank[g][1]
        slots.extend([[int(pos),int(g),idx] for pos,idx in zip(positions,bank[g][0])])
    buf.x=xc;buf.bank=bank
    return sorted(slots)

def adaptive(model,x,y,mem,ids,old,nums,m,seed):
    opt=torch.optim.Adam(model.parameters(),lr=.001,foreach=True)
    mx,my=e.send((mem.x,mem.y),DEV);probes=[];stat=[]
    model.eval()
    with torch.no_grad():
        if m=='feedback':ref=nnf.cross_entropy(model(mx),my).item()
        if m=='distill':teacher=nnf.softmax(model(mx)/2,dim=1)
    model.train()
    rng=np.random.default_rng(seed)
    # Repartition exactly the same stream of old draws. Only their timing changes.
    stream=torch.cat([old[b,:n] for b,n in enumerate(nums)]).to(DEV)
    oldpos=0; idx=torch.cat(ids).to(DEV);pos=0
    for b,batch in enumerate(ids):
        if m in ['feedback','coin'] and b%8==0 and b+8<=len(ids) and len(ids[b+7])==64:
            change=None
            if m=='feedback':
                model.eval()
                with torch.no_grad():change=nnf.cross_entropy(model(mx),my).item()-ref
                model.train();high=change>.10
            else:high=bool(rng.integers(2))
            nums[b:b+8]=([24]*4+[8]*4) if high else ([8]*4+[24]*4)
            probes.append(dict(step=b+1,delta=change,early=int(high)))
        n=nums[b];new=idx[pos:pos+len(batch)];pos+=len(batch)
        ix=stream[oldpos:oldpos+n];oldpos+=n
        opt.zero_grad(set_to_none=True)
        z=model(torch.cat([x[new],mx[ix]]));labels=torch.cat([y[new],my[ix]])
        if m=='distill' and n:
            ce=nnf.cross_entropy(z[:-n],labels[:-n],reduction='sum')
            oldce=nnf.cross_entropy(z[-n:],my[ix],reduction='sum')
            kl=nnf.kl_div(nnf.log_softmax(z[-n:]/2,dim=1),teacher[ix],reduction='sum')
            loss=(ce+.5*oldce+.5*4*kl)/len(labels)
        else:loss=nnf.cross_entropy(z,labels)
        loss.backward();opt.step()
        stat.append(torch.stack([loss.detach(),(z.detach().argmax(1)==labels).float().mean()]))
    assert oldpos==len(stream)
    a=torch.stack(stat).cpu().numpy();assert np.isfinite(a).all()
    return a,probes

def train(f,j,s):
    dest=f/f'{j}_{s}';dest.mkdir(exist_ok=True)
    if (dest/'validation.json').exists():return
    buf=e.Memory(256,True);feat=e.Memory(256,True);feat.bank={}
    vdata={k:e.send(load(j,k,'validation'),DEV) for k in ORDER}
    vs={m:{} for m in METHODS};states={};log=[];steps=[];probes=[];selections=[]
    for i,k in enumerate(ORDER):
        data=load(j,k,'train');x,y=e.send(data,DEV)
        ids,old=e.indices(data,buf,s,i);budget=[round(len(t)/4) if i else 0 for t in ids]
        for m in METHODS:
            nums=budget.copy();source=m if i else 'fixed'
            if m==source:
                model=e.model_for(s,DEV)
                if i:model.load_state_dict(states[m])
                t=time.perf_counter()
                if m in ['fixed','features']:
                    z,_=e.fit(model,x,y,buf if m=='fixed' else feat,ids,old,nums,DEV)
                else:
                    z,pr=adaptive(model,x,y,buf,ids,old,nums,m,s+i+400000)
                    probes.extend(dict(method=m,stage=k,**r) for r in pr)
                secs=time.perf_counter()-t
                assert sum(nums)==sum(budget)
                v=e.evaluate(model,vdata)
                state={a:b.cpu().clone() for a,b in model.state_dict().items()}
                torch.save(state,dest/f'{source}_{k}.pt')
                steps.extend(dict(method=m,stage=k,step=b+1,new=len(ids[b]),old=n,loss=float(z[b,0]),acc=float(z[b,1])) for b,n in enumerate(nums))
            states[m]=state;vs[m][k]=v
            log.append(dict(protocol=e.PROTOCOLS[j],seed=s,method=m,stage=k,source=source,new=len(y),old=sum(nums),updates=len(nums),loss=float(np.average(z[:,0],weights=[len(a)+b for a,b in zip(ids,nums)])),fit_s=round(secs,3),val_new=v[k]['macro_f1']))
        if i<4:
            buf.add('ABCDEF'.index(k),data,s+200000+i)
            model.load_state_dict(states['features']);feat.y=buf.y.clone()
            t=time.perf_counter();slots=select(model,x,data[1],k,feat,buf.groups)
            selections.append(dict(stage=k,seconds=time.perf_counter()-t,slots=slots,groups=buf.counts()))
        print(e.datetime.now().isoformat(timespec='seconds'),j,s,k,flush=True)
    csvwrite(dest/'train.csv',log);csvwrite(dest/'steps.csv',steps);csvwrite(dest/'decisions.csv',probes)
    save(dest/'selection.json',selections);save(dest/'validation.json',vs)

def test(f,j,s):
    d=f/f'{j}_{s}';model=e.model_for(s,DEV);out={m:{} for m in METHODS}
    data={k:e.send(load(j,k,'test'),DEV) for k in ORDER}
    for i,k in enumerate(ORDER):
        for m in METHODS:
            if i or m=='fixed':
                model.load_state_dict(torch.load(d/f'{m}_{k}.pt',map_location='cpu',weights_only=True));a=e.evaluate(model,data)
            out[m][k]=a
    save(d/'test.json',out);print('test',j,s,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',default='run');args=parser.parse_args()
    f=P/args.out;f.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    cfg=dict(order=ORDER,methods=METHODS,protocols=e.PROTOCOLS,seeds=e.SEEDS,capacity=256,old=16,new=64,epoch=1,lr=.001,temp=2,threshold=.1,block=8,torch=torch.__version__,gpu=torch.cuda.get_device_name(),sha=e.checksum(Path(__file__)),parent=e.checksum(Path(e.__file__)),criterion='ABCDF validation score = (final + learned)/2')
    if (f/'config.json').exists():assert read(f/'config.json')['sha']==cfg['sha']
    save(f/'config.json',cfg)
    for s in e.SEEDS:
        for j in range(2):train(f,j,s)
    score={m:statistics.mean(e.summary(read(f/f'{j}_{s}'/'validation.json')[m])['score'] for j in range(2) for s in e.SEEDS) for m in METHODS}
    save(f/'frozen.json',dict(validation=score,best=max(score,key=score.get)))
    for s in e.SEEDS:
        for j in range(2):test(f,j,s)
    print('DONE')
