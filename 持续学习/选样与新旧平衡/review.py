from pathlib import Path
import csv,sys,json,statistics as st,math,hashlib,collections
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'五域回放'))
import audit as prev
read=prev.read
rows=prev.rows
def write(p,items):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
def audit(folder,local=False):
    cfg=read(folder/'config.json');pick=read(folder/'frozen.json')
    assert cfg['sha256']==hashlib.sha256((P/'train.py').read_bytes()).hexdigest()
    assert cfg['parent']==hashlib.sha256((prev.P/'experiment.py').read_bytes()).hexdigest()
    extra=folder.parent/'extra'
    assert read(extra/'config.json')['code']==hashlib.sha256((P/'extra.py').read_bytes()).hexdigest()
    methods=cfg['methods']+['cover100'];summ=[];train=[];diag=[];scores=[];total=0;matched=0;models=0
    splits=read(prev.P/'split_audit.json')
    for o,ref in zip(cfg['orders'],['run','reverse']):
        for j,g in enumerate(cfg['protocols']):
            for seed in cfg['seeds']:
                d=folder/f'{o}_{j}_{seed}';base=prev.P/ref/f'{j}_{seed}'
                steps=rows(d/'steps.csv');records=rows(d/'stages.csv')
                ex=extra/d.name
                steps.extend(rows(ex/'steps.csv'));records.extend(rows(ex/'stages.csv'))
                assert len(records)==25
                total+=len(steps)
                bykey=collections.defaultdict(list)
                for b in steps:
                    assert math.isfinite(float(b['loss'])) and 0<=float(b['acc'])<=1
                    assert int(b['old'])==(int(b['new']) if b['stage']!=o[0] else 0)
                    bykey[b['method'],b['stage']].append(b)
                models+=len(bykey);assert len(bykey)==22
                for r in records:
                    k=r['stage'];src=r['source'];sub=bykey[src,k]
                    assert (r['order'],r['protocol'],r['seed'])==(o,g,str(seed))
                    assert len(sub)==int(r['updates'])
                    assert sum(int(b['new']) for b in sub)==int(r['new'])==sum(splits[g][k]['counts']['train'].values())
                    assert sum(int(b['old']) for b in sub)==int(r['old'])
                    if local:assert ((ex if src=='cover100' else d)/f'{src}_{k}.pt').stat().st_size>200000
                    train.append(r)
                memory=read(d/'selection.json');assert len(memory)==4
                plan=read(base/'plan.json')
                prior=set()
                for i,stage in enumerate(memory):
                    assert stage['after']==o[i]
                    slots={tuple(x) for x in stage['slots']}
                    assert len(slots)==len(stage['slots'])==256
                    assert stage['groups']==plan[i+1]['groups']
                    for group,idx in slots:
                        k='ABCDEF'[group//5]
                        assert k in o[:i+1] and 0<=idx<sum(splits[g][k]['counts']['train'].values())
                        if k!=o[i]:assert (group,idx) in prior
                    if local:
                        import numpy as np
                        for k in o[:i+1]:
                            y=np.load(prev.P/'cache'/f'{0 if k=="F" else j}{k}_train_y.npy')
                            assert all(int(y[t])==u%5 for u,t in slots if 'ABCDEF'[u//5]==k)
                    prior=slots
                    for item in stage['diagnostic']:
                        diag.append(dict(order=o,protocol=g,seed=seed,domain=o[i],**item))
                prior=set()
                for i,stage in enumerate(read(ex/'selection.json')):
                    slots={tuple(x) for x in stage['slots']}
                    assert stage['groups']==memory[i]['groups'] and len(slots)==len(stage['slots'])==256
                    assert [t[0] for t in stage['slots']]==[t[0] for t in memory[i]['slots']]
                    for group,idx in slots:
                        k='ABCDEF'[group//5]
                        assert k in o[:i+1] and 0<=idx<sum(splits[g][k]['counts']['train'].values())
                        if k!=o[i]:assert (group,idx) in prior
                    prior=slots
                for split in ['validation','test']:
                    mat=read(d/f'{split}.json');mat.update(read(ex/f'{split}.json'));assert set(mat)==set(methods)
                    baseline=read(base/f'{split}.json')['r64']
                    if mat['random100']==baseline:matched+=1
                    for m in methods:
                        a=mat[m];assert a[o[0]]==mat['random100'][o[0]]
                        for t in o:
                            for k in o:
                                z=a[t][k];cm=z['cm']
                                assert z['n']==sum(map(sum,cm))==sum(splits[g][k]['counts'][split].values())
                                assert abs(z['accuracy']-sum(cm[b][b] for b in range(5))/z['n'])<1e-10
                                assert abs(z['macro_f1']-st.mean(2*cm[b][b]/(sum(cm[b])+sum(q[b] for q in cm)) for b in range(5) if sum(cm[b])))<1e-10
                                scores.append(dict(order=o,protocol=g,seed=seed,method=m,split=split,trained=t,evaluated=k,**z))
                        v=prev.value(a,o)
                        summ.append(dict(order=o,protocol=g,seed=seed,method=m,split=split,**v,B_new=100*a['B']['B']['macro_f1'],B_end=100*a[o[-1]]['B']['macro_f1']))
    for m in cfg['methods']:
        score=st.mean(v['score'] for v in summ if v['method']==m and v['order']=='ABCDF' and v['split']=='validation')
        assert abs(score-pick['scores'][m])<1e-9
    assert pick['winner']==max(pick['scores'],key=pick['scores'].get)
    info=dict(steps=total,checkpoints=models,stage_rows=len(train),evaluations=len(scores),first_entry_groups=len(diag),matched_matrices=matched,baseline_matrices=24)
    print(info)
    for o in cfg['orders']:
        for g in [None,*cfg['protocols']]:
            for m in methods:
                a=[v for v in summ if v['order']==o and (not g or v['protocol']==g) and v['method']==m and v['split']=='test']
                print(o,g,m,*[round(st.mean(x[k] for x in a),2) for k in ['final','learned','old','af','score','B_new','B_end']])
    for name,data in [('训练日志',train),('逐种子结果',summ),('各阶段评估',scores),('入库误差',diag)]:
        write(folder.parent/(name+'.csv'),data)
    (folder.parent/'复核.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--local',action='store_true',help='Also check training label arrays and checkpoints')
    parser.add_argument('--folder',default='run')
    args=parser.parse_args();audit(P/args.folder,args.local)
