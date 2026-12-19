from pathlib import Path
import csv,json,statistics as st,hashlib,math
P=Path(__file__).resolve().parent
G=['condition_holdout','shared_topic'];seeds=[2026,2027,2028];orders=['ABCDF','FDCBA']
fixed=['r0','r4','r8','r16','r32','r64'];dyn=['up16','down16','up32','down32']

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def rows(p):return list(csv.DictReader(Path(p).read_text(encoding='utf-8-sig').splitlines()))
def write(p,items):
    with (P/p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)

def value(x,order,key='macro_f1'):
    last=order[-1];diag=[x[k][k][key]*100 for k in order];end=[x[last][k][key]*100 for k in order]
    f=st.mean(end);l=st.mean(diag);d=dict(final=f,learned=l,score=(f+l)/2,old=st.mean(end[:-1]),last=end[-1],af=st.mean(max(x[t][k][key]*100 for t in order[i:-1])-end[i] for i,k in enumerate(order[:-1])),bwt=st.mean(end[h]-diag[h] for h in range(len(order)-1)))
    return d

def check(logs_only=False):
    import os
    if not __debug__:
        raise RuntimeError("Run audit without python -O")
    choice=read(P/'run/frozen.json');cfg=read(P/'run/config.json');verified=read(P/'verified.json');audit=read(P/'split_audit.json');train=[];score=[];summ=[];step_total=0;files=set();checks=[]
    assert cfg['code']==hashlib.sha256((P/'experiment.py').read_bytes()).hexdigest()
    assert cfg['distance']==hashlib.sha256((P/'distance.py').read_bytes()).hexdigest()
    assert read(P/'sensitivity/config.json')['code']==hashlib.sha256((P/'sensitivity.py').read_bytes()).hexdigest()
    assert len(set(r['sha256'] for r in verified['records']))==len(verified['records'])
    for r in verified['records']:
        if logs_only:
            continue
        src=P.parents[1]/r['path']
        if not src.is_file() and r['dataset']=='SEU' and os.getenv('CL_DATA'):
            base=Path(os.environ['CL_DATA'])/'seu/bearing'
            src=next((f for f in (base/'bearing'/r['filename'],base/r['filename']) if f.is_file()),src)
        assert hashlib.sha256(src.read_bytes()).hexdigest()==r['sha256']
    for g in G:
        for k,v in audit[g].items():
            groups={s:set(r['split_group'] for r in v['records'] if s in r['splits']) for s in ['train','validation','test']}
            assert not groups['test'] & (groups['train'] | groups['validation'])
            splits={s:set(r['path'] for r in v['records'] if s in r['splits']) for s in ['train','validation','test']}
            assert not splits['test'] & (splits['train'] | splits['validation'])
            if k!='F':assert not splits['train']&splits['validation']
            else:
                for r in v['records']:
                    if 'train' in r['splits']:
                        a,b=r['time_ranges'];assert a['stop_sample']==b['start_sample'] and a['split']=='train' and b['split']=='validation'
    for order,name in zip(orders,['run','reverse']):
        f=P/name;assert read(f/'frozen.json')==choice
        for j,g in enumerate(G):
            for seed in seeds:
                d=f/f'{j}_{seed}';logs=rows(d/'training.csv');plan=read(d/'plan.json');ts=read(d/'test.json');vs=read(d/'validation.json')
                if name=='run':vs.update(read(f/'equal'/d.name/'validation.json'))
                assert len(logs)==len(ts)*5 and set(vs)==set(ts)
                assert len(ts)==(11 if name=='run' else 4)
                extra=P/'sensitivity'/order/d.name
                assert plan==read(extra/'plan.json')
                logs.extend(rows(extra/'training.csv'));ts.update(read(extra/'test.json'));vs.update(read(extra/'validation.json'))
                assert 'up_equal' in ts and len(logs)==5*len(ts) and set(vs)==set(ts)
                for r in logs:
                    k=r['stage'];m=r['method'];source=r['source'];i=order.index(k);n=int(r['new']);used=int(r['old']);loc=extra if m=='up_equal' else d;sid=loc/f'{source}_{k}'
                    if not logs_only:assert sid.with_suffix('.pt').stat().st_size>200000
                    batch=rows(loc/f'{source}_{k}_steps.csv');assert len(batch)==int(r['updates'])
                    assert sum(int(b['new']) for b in batch)==n==sum(audit[g][k]['counts']['train'].values())
                    assert sum(int(b['old']) for b in batch)==used
                    assert all(math.isfinite(float(b['loss'])) for b in batch)
                    if not i:assert not used
                    if m=='up_equal' and i:
                        assert abs(64*used/n-float(r['per64']))<.0001
                    if i and m in fixed+dyn:
                        nominal=plan[i]['replay'][m]
                        assert all(int(b['old'])==round(int(b['new'])*nominal/64) for b in batch)
                    if m=='r0':assert used==0
                    if i:assert sum(plan[i]['groups'].values())==256
                    if sid not in files:files.add(sid);step_total+=len(batch)
                    train.append(dict(order=order,**r,old_domains=json.dumps(plan[i]['dist']),checkpoint=f'{sid.relative_to(P).as_posix()}.pt',step_log=f'{sid.relative_to(P).as_posix()}_steps.csv'))
                def budget(m):return sum(int(r['old']) for r in logs if r['method']==m)
                assert budget(choice['dynamic'])==budget('equal')==budget('up_equal')
                for split,data in [('validation',vs),('test',ts)]:
                    for m,mat in data.items():
                        assert mat[order[0]]==data['r0'][order[0]]
                        for t in order:
                            for k in order:
                                a=mat[t][k];cm=a['cm'];assert a['n']==sum(map(sum,cm))==sum(audit[g][k]['counts'][split].values())
                                assert abs(sum(cm[i][i] for i in range(5))/a['n']-a['accuracy'])<1e-10
                                f1=st.mean(2*cm[i][i]/(sum(cm[i])+sum(r[i] for r in cm)) for i in range(5) if sum(cm[i]))
                                assert abs(f1-a['macro_f1'])<1e-10
                                score.append(dict(order=order,protocol=g,seed=seed,method=m,split=split,trained=t,evaluated=k,**a))
                        summ.append(dict(order=order,protocol=g,seed=seed,method=m,split=split,old_windows=budget(m),**value(mat,order),**{'acc_'+k:v for k,v in value(mat,order,'accuracy').items()}))
                checks.append([order,g,seed,len(ts),len(logs),budget('equal')])
    for m,s in choice['score'].items():
        assert abs(s-st.mean(r['score'] for r in summ if r['order']=='ABCDF' and r['method']==m and r['split']=='validation'))<1e-9
    for filename,items in [('训练日志.csv',train),('各阶段评估.csv',score),('逐种子结果.csv',summ)]:
        if logs_only:
            original=rows(P/filename)
            assert len(original)==len(items),filename
            for i,(a,b) in enumerate(zip(original,items)):
                for key,val in b.items():
                    if isinstance(val,float):
                        assert math.isclose(float(a[key]),val,abs_tol=1e-9,rel_tol=1e-12),(filename,i,key)
                    else:
                        assert a[key]==str(val),(filename,i,key)
        else:
            write(filename,items)
    qa=dict(sources=len(verified['records']),models=len(files),unique_steps=step_total,stage_rows=len(train),evaluation_rows=len(score),checks=checks)
    if logs_only:
        assert read(P/'audit.json')==qa
        print('Log verification passed. Signals and weights were not checked.')
    else:
        (P/'audit.json').write_text(json.dumps(qa,indent=2),encoding='utf8')
    print(qa)
    for order in orders:
        for g in G:
            for m in ['r0',choice['fixed'],choice['dynamic'],'equal','up_equal']:
                a=[v for v in summ if v['order']==order and v['protocol']==g and v['method']==m and v['split']=='test'];print(order,g,m,*[round(st.mean(r[k] for r in a),2) for k in ['final','learned','score','af','bwt','old_windows']])
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--logs-only',action='store_true',help='Verify published results without raw signals or checkpoints')
    check(parser.parse_args().logs_only)
