"""Post-selection ablation: remove the KL term, retaining identical hard-label coefficients."""
from train import *
def trial(f,j,s):
    d=f/f'{j}_{s}';d.mkdir(exist_ok=True)
    if (d/'test.json').exists():return
    ms=['half'] if s in e.SEEDS else ['fixed','half','distill']
    buf=e.Memory(256,True);states={};log=[];steps=[]
    val={m:{} for m in ms};testset={m:{} for m in ms}
    va={k:e.send(load(j,k,'validation'),DEV) for k in ORDER}
    te={k:e.send(load(j,k,'test'),DEV) for k in ORDER}
    for i,k in enumerate(ORDER):
        data=load(j,k,'train');x,y=e.send(data,DEV);ids,old=e.indices(data,buf,s,i)
        nums=[round(len(a)/4) if i else 0 for a in ids]
        for m in ms:
            source=m if i else ms[0]
            if m==source:
                model=e.model_for(s,DEV)
                if i:model.load_state_dict(states[m])
                start=time.perf_counter()
                if not i or m=='fixed':
                    z,_=e.fit(model,x,y,buf,ids,old,nums,DEV)
                elif m=='distill':
                    z,_=adaptive(model,x,y,buf,ids,old,nums,m,s+i+400000)
                else:
                    mx,my=e.send((buf.x,buf.y),DEV)
                    model.train();opt=torch.optim.Adam(model.parameters(),lr=.001,foreach=True)
                    items=[];oldgpu=old.to(DEV);order=torch.cat(ids).to(DEV);pos=0
                    for b,n in enumerate(nums):
                        idx=order[pos:pos+len(ids[b])];pos+=len(idx);ix=oldgpu[b,:n]
                        opt.zero_grad(set_to_none=True)
                        pred=model(torch.cat([x[idx],mx[ix]]));labels=torch.cat([y[idx],my[ix]])
                        ce=nnf.cross_entropy(pred[:len(idx)],y[idx],reduction='sum')
                        hard=nnf.cross_entropy(pred[len(idx):],my[ix],reduction='sum')
                        loss=(ce+.5*hard)/len(labels)
                        loss.backward();opt.step()
                        items.append(torch.stack([loss.detach(),(pred.detach().argmax(1)==labels).float().mean()]))
                    z=torch.stack(items).cpu().numpy();assert np.isfinite(z).all()
                secs=time.perf_counter()-start;v=e.evaluate(model,va);t=e.evaluate(model,te)
                state={a:b.cpu().clone() for a,b in model.state_dict().items()};torch.save(state,d/f'{source}_{k}.pt')
                steps.extend(dict(method=m,stage=k,step=b+1,new=len(ids[b]),old=n,loss=float(z[b,0]),acc=float(z[b,1])) for b,n in enumerate(nums))
            states[m]=state;val[m][k]=v;testset[m][k]=t
            log.append(dict(protocol=e.PROTOCOLS[j],seed=s,method=m,stage=k,source=source,new=len(y),old=sum(nums),updates=len(nums),loss=float(np.average(z[:,0],weights=[len(a)+b for a,b in zip(ids,nums)])),fit_s=round(secs,3),val_new=v[k]['macro_f1']))
        if i<4:buf.add('ABCDEF'.index(k),data,s+200000+i)
    csvwrite(d/'train.csv',log);csvwrite(d/'steps.csv',steps);save(d/'validation.json',val);save(d/'test.json',testset)
    print(e.datetime.now().isoformat(timespec='seconds'),j,s,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',default='extra');args=parser.parse_args()
    f=P/args.out;f.mkdir(exist_ok=True,parents=True);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    cfg=dict(posthoc=True,sha=e.checksum(Path(__file__)),train=e.checksum(P/'train.py'),fresh=[2029,2030,2031],ablate='delete KL only')
    if (f/'config.json').exists():assert read(f/'config.json')==cfg
    save(f/'config.json',cfg)
    for s in e.SEEDS+cfg['fresh']:
        for j in range(2):trial(f,j,s)
    print('DONE')
