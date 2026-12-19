from distance import *
from metrics import metrics
from datetime import datetime
import copy,csv,platform,scipy
from torch.nn import functional as nnf
SEEDS=[2026,2027,2028]
FIX=['r0','r4','r8','r16','r32','r64']
DYN=['up16','down16','up32','down32']

def amount(m,d):
    if m.startswith('r'):return int(m[1:])
    sign=1 if m.startswith('up') else -1
    return int(np.clip(round(int(m[-2:])*2**(sign*(d-.70)/.08)/4)*4,4,64))

def stats(cm,loss):
    a=cm.sum(1);hits=cm.diagonal(); b=cm.sum(0);ok=a>0
    rec=hits/a.clip(min=1);f1=2*hits/(a+b).clip(min=1)
    return dict(n=int(a.sum()),loss=loss/float(a.sum()),accuracy=float(hits.sum()/a.sum()),macro_f1=float(f1[ok].mean()),macro_recall=float(rec[ok].mean()),recall=[float(r) if v else None for r,v in zip(rec,ok)],cm=cm.tolist())

@torch.no_grad()
def evaluate(model,data):
    model.eval();out={}
    for k,(x,y) in data.items():
        logits=torch.cat([model(v) for v in x.split(512)])
        losses=nnf.cross_entropy(logits,y,reduction='none')
        bins=(y*5+logits.argmax(1)).cpu().numpy()
        out[k]=stats(np.bincount(bins,minlength=25).reshape(5,5),float(losses.double().sum()))
    return out

def summary(rows,key='macro_f1',order=ORDER):
    matrix=[[100*rows[t][k][key] for k in order] for t in order]
    v=metrics(matrix);v['score']=(v['learned']+v['final'])/2
    return v

def indices(data,mem,seed,i):
    order=batches(len(data[1]),seed+i)
    old=torch.randint(max(1,len(mem.y)),(len(order),64),generator=torch.Generator().manual_seed(seed+100000+i))
    return order,old

def schedule(j,seed,order):
    mem=Memory(256,True); seq=[]
    for i,k in enumerate(order):
        tr=load(j,k,'train');ds,d=gap(tr,mem,order[:i],seed+300000+i) if i else ({},0.)
        ids,old=indices(tr,mem,seed,i)
        seq.append(dict(domain=k,dist=ds,d=d,groups=mem.counts(),batches=list(map(len,ids)),replay={m:amount(m,d) if i else 0 for m in FIX+DYN}))
        if i+1<len(order):mem.add('ABCDEF'.index(k),tr,seed+200000+i)
    return seq

def plan(seq,m,match=False):
    a=[[round(n*s['replay'][m]/64) for n in s['batches']] for s in seq]
    if not match:return a
    total=sum(map(sum,a));size=sum(sum(s['batches']) for s in seq[1:]);used=0
    for i,s in enumerate(seq[1:],1):
        for b,n in enumerate(s['batches']):
            a[i][b]=round((used+n)*total/size)-round(used*total/size);used+=n
    assert total==sum(map(sum,a))
    return a

def send(data,device):return tuple(t.to(device) for t in data)

def fit(model,x,y,mem,ids,old,nums,device):
    t=time.time();model.train();opt=torch.optim.Adam(model.parameters(),lr=.001,foreach=True)
    mx,my=send((mem.x,mem.y),device);stats=[]
    perm=torch.cat(ids).to(device);old=old.to(device);offset=0
    for b,n in enumerate(nums):
        idx=perm[offset:offset+len(ids[b])];offset+=len(idx);xb=x[idx];yb=y[idx]
        if n:
            ix=old[b,:n];xb=torch.cat([xb,mx[ix]]);yb=torch.cat([yb,my[ix]])
        opt.zero_grad(set_to_none=True);z=model(xb);loss=nnf.cross_entropy(z,yb);loss.backward();opt.step()
        stats.append(torch.stack([loss.detach(),(z.detach().argmax(1)==yb).float().mean()]))
    out=torch.stack(stats).cpu().numpy(); assert np.isfinite(out).all()
    return out,time.time()-t

def csvwrite(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def model_for(seed,device):
    torch.manual_seed(seed);return base.WDCNN(5).to(device)

def trainseq(folder,j,seed,device,order,methods,match=None):
    dest=folder/f'{j}_{seed}';dest.mkdir(exist_ok=True)
    seq=schedule(j,seed,order);save(dest/'plan.json',seq)
    val={k:send(load(j,k,'validation'),device) for k in order}
    mem=Memory(256,True);stage_logs=[];results={m:{} for m in methods};states={};prefixes={m:() for m in methods}
    plans={m:plan(seq,match if m=='equal' else m,m=='equal') for m in methods}
    for i,k in enumerate(order):
        tr=load(j,k,'train');x,y=send(tr,device);ids,old=indices(tr,mem,seed,i);cache={}
        for m in methods:
            ns=plans[m][i];prefixes[m]+=(tuple(ns),);pr=prefixes[m]
            if pr not in cache:
                model=model_for(seed,device)
                if i:model.load_state_dict(states[m])
                z,secs=fit(model,x,y,mem,ids,old,ns,device)
                scores=evaluate(model,val)
                st={name:t.cpu().clone() for name,t in model.state_dict().items()}
                cache[pr]=(st,scores,z,secs,m)
                torch.save(st,dest/f'{m}_{k}.pt')
                csvwrite(dest/f'{m}_{k}_steps.csv',[dict(step=b+1,new=len(ids[b]),old=n,loss=float(z[b,0]),accuracy=float(z[b,1])) for b,n in enumerate(ns)])
            st,scores,z,secs,source=cache[pr];states[m]=st;results[m][k]=scores
            seen=len(y)+sum(ns);w=np.array(list(map(len,ids)))+ns
            stage_logs.append(dict(protocol=PROTOCOLS[j],seed=seed,method=m,stage=k,distance=seq[i]['d'],per64=round(64*sum(ns)/len(y),4),new=len(y),old=sum(ns),fraction=sum(ns)/seen,updates=len(ids),train_loss=np.average(z[:,0],weights=w),train_acc=np.average(z[:,1],weights=w),val_f1=scores[k]['macro_f1'],val_acc=scores[k]['accuracy'],seconds=round(secs,3),source=source))
        if i+1<len(order):mem.add('ABCDEF'.index(k),tr,seed+200000+i)
        del x,y,tr
        save(dest/'validation.json',results);csvwrite(dest/'training.csv',stage_logs)
        print(datetime.now().isoformat(timespec='seconds'),j,seed,k,'unique',len(cache),'d',round(seq[i]['d'],4),'seconds',round(sum(c[3] for c in cache.values()),1),flush=True)
    save(dest/'done.json',dict(order=order,methods=methods))

def freeze(folder,methods,order):
    rows=[]
    for j in range(2):
        for seed in SEEDS:
            for m,res in read(folder/f'{j}_{seed}'/'validation.json').items():
                rows.append(dict(protocol=PROTOCOLS[j],seed=seed,method=m,**summary(res,order=order)))
    csvwrite(folder/'validation.csv',rows)
    scores={m:float(np.mean([r['score'] for r in rows if r['method']==m])) for m in methods}
    choice={'score':scores,'fixed':max(FIX[1:],key=scores.get),'dynamic':max(DYN,key=scores.get),'time':datetime.now().isoformat()}
    save(folder/'frozen.json',choice);print(choice,flush=True);return choice

def test(folder,j,seed,device,order):
    assert (folder/'frozen.json').exists()
    dest=folder/f'{j}_{seed}';model=model_for(seed,device)
    data={k:send(load(j,k,'test'),device) for k in order};out={};known={}
    for r in csv.DictReader((dest/'training.csv').open(encoding='utf-8-sig')):
        m,k,src=r['method'],r['stage'],r['source'];name=f'{src}_{k}.pt'
        if name not in known:
            model.load_state_dict(torch.load(dest/name,map_location='cpu',weights_only=True));known[name]=evaluate(model,data)
        out.setdefault(m,{})[k]=known[name]
    save(dest/'test.json',out);print('scored',j,seed,flush=True)

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda');p.add_argument('--out',default='run');p.add_argument('--order',default=ORDER);args=p.parse_args()
    device=args.device;order=args.order;folder=P/args.out;folder.mkdir(exist_ok=True)
    assert sorted(order)==sorted(ORDER) and read(P/'verified.json')['manifest']==checksum(MANIFEST)
    torch.set_num_threads(2 if device=='cuda' else 5);torch.use_deterministic_algorithms(True)
    cfg=dict(order=order,device=device,model='WDCNN',batch_size=64,lr=.001,epochs=1,optimizer='Adam',capacity=256,groups=PROTOCOLS,seeds=SEEDS,python=sys.version,torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,gpu=torch.cuda.get_device_name() if device=='cuda' else None,cuda=torch.version.cuda,methods=FIX+DYN,criterion='mean of final and diagonal macro F1, equal protocols and seeds',code=checksum(Path(__file__)),distance=checksum(P/'distance.py'),date=datetime.now().isoformat())
    if not (folder/'config.json').exists():save(folder/'config.json',cfg)
    else:
        prior=read(folder/'config.json');assert all(prior[k]==json.loads(json.dumps(v)) for k,v in cfg.items() if k!='date')
    print(cfg,flush=True)
    for seed in SEEDS:
        for j in range(2):
            if not (folder/f'{j}_{seed}'/'done.json').exists():trainseq(folder,j,seed,device,order,FIX+DYN)
    choice=read(folder/'frozen.json') if (folder/'frozen.json').exists() else freeze(folder,FIX+DYN,order)
    equal=folder/'equal';equal.mkdir(exist_ok=True)
    for j in range(2):
        for seed in SEEDS:
            dest=folder/f'{j}_{seed}';second=equal/dest.name
            if not (second/'done.json').exists():trainseq(equal,j,seed,device,order,['equal'],choice['dynamic'])
            lines=(dest/'training.csv').read_text(encoding='utf-8-sig').splitlines();lines=[l for l in lines if ',equal,' not in l]
            lines.extend((second/'training.csv').read_text(encoding='utf-8-sig').splitlines()[1:]);(dest/'training.csv').write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')
            import shutil
            for f in second.glob('equal_*'):shutil.copy2(f,dest/f.name)
            test(folder,j,seed,device,order)
    print('DONE',datetime.now().isoformat(),flush=True)
if __name__=='__main__':main()
