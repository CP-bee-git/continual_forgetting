from pathlib import Path
import sys,hashlib,csv,statistics as st,math,json
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'五域回放'))
import audit as a
def export(name,rows):
    with (P/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def check(local=False):
    cfg=a.read(P/'run/config.json');extra=a.read(P/'extra/config.json')
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert cfg['sha']==sha(P/'train.py')==extra['train']
    assert cfg['parent']==sha(a.P/'experiment.py') and extra['sha']==sha(P/'ablate.py')
    stats=[];train=[];tests=[];signals=[];steps=ck=matched=0
    splits=a.read(a.P/'split_audit.json');oldplan={}
    for name,ss in [('run',a.seeds),('extra',a.seeds+extra['fresh'])]:
        for j,group in enumerate(a.G):
            for s in ss:
                d=P/name/f'{j}_{s}';ms=cfg['methods'] if name=='run' else (['half'] if s in a.seeds else ['fixed','half','distill'])
                log=a.rows(d/'train.csv');batches=a.rows(d/'steps.csv')
                assert len(log)==5*len(ms) and all(math.isfinite(float(b['loss'])) for b in batches)
                steps+=len(batches);ck+=1+4*len(ms)
                by={}
                for b in batches:by.setdefault((b['method'],b['stage']),[]).append(b)
                assert len(by)==1+4*len(ms)
                for r in log:
                    m=r['method'];k=r['stage'];src=r['source'];bs=by[src,k]
                    assert (r['protocol'],int(r['seed']))==(group,s)
                    if local:assert (d/f'{src}_{k}.pt').stat().st_size>200000
                    assert sum(int(t['new']) for t in bs)==int(r['new'])==sum(splits[group][k]['counts']['train'].values())
                    assert len(bs)==int(r['updates'])
                    assert sum(int(t['old']) for t in bs)==int(r['old'])==sum(round(int(t['new'])/4) for t in bs)*(k!='A')
                    train.append(dict(phase=name,**r))
                if name=='run':
                    prev=set();sel=a.read(d/'selection.json')
                    for i,r in enumerate(sel):
                        slots={(g,ix) for _,g,ix in r['slots']}
                        assert len(slots)==len(r['slots'])==sum(r['groups'].values())==256
                        for g,ix in slots:
                            k='ABCDEF'[g//5]
                            if k!=r['stage']:assert (g,ix) in prev
                        if local:
                            import numpy as np
                            y=np.load(a.P/f"cache/{j}{r['stage']}_train_y.npy")
                            assert all(y[ix]==g%5 for g,ix in slots if 'ABCDEF'[g//5]==r['stage'])
                        prev=slots
                    for r in a.rows(d/'decisions.csv'):
                        pos=int(r['step'])-1;pattern=[24]*4+[8]*4 if int(r['early']) else [8]*4+[24]*4
                        assert [int(t['old']) for t in by[r['method'],r['stage']][pos:pos+8]]==pattern
                        if r['method']=='feedback':assert (float(r['delta'])>.10)==bool(int(r['early']))
                        signals.append(dict(protocol=group,seed=s,**r))
                for split in ['validation','test']:
                    data=a.read(d/(split+'.json'));assert set(data)==set(ms)
                    if name=='run':
                        assert data['fixed']==a.read(a.P/'run'/d.name/(split+'.json'))['r16']
                        matched+=1
                    for m,mat in data.items():
                        first=oldplan.setdefault((j,s,split),mat['A']);assert mat['A']==first
                        for k in 'ABCDF':
                            for g in 'ABCDF':
                                r=mat[k][g];cm=r['cm'];n=r['n']
                                assert sum(map(sum,cm))==n==sum(splits[group][g]['counts'][split].values())
                                assert abs(sum(cm[i][i] for i in range(5))/n-r['accuracy'])<1e-9
                                f=st.mean(2*cm[i][i]/(sum(cm[i])+sum(z[i] for z in cm)) for i in range(5) if sum(cm[i]))
                                assert abs(f-r['macro_f1'])<1e-9
                                tests.append(dict(protocol=group,seed=s,method=m,split=split,trained=k,evaluated=g,**r))
                        stats.append(dict(protocol=group,seed=s,method=m,split=split,**a.value(mat,'ABCDF'),new4=st.mean(mat[k][k]['macro_f1']*100 for k in 'BCDF'),**{k+'_end':mat['F'][k]['macro_f1']*100 for k in 'ABCDF'}))
    frozen=a.read(P/'run/frozen.json')
    for m,score in frozen['validation'].items():
        assert abs(score-st.mean(r['score'] for r in stats if r['split']=='validation' and r['seed'] in a.seeds and r['method']==m))<1e-8
    assert frozen['best']==max(frozen['validation'],key=frozen['validation'].get)
    export('训练日志.csv',train);export('阶段评估.csv',tests);export('分种子结果.csv',stats);export('回放决策.csv',signals)
    out=dict(updates=steps,models=ck,rows=len(train),evals=len(tests),matched=matched)
    (P/'核验.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
    print(out)
    for tag,ss in [('main',a.seeds),('fresh',extra['fresh']),('all',a.seeds+extra['fresh'])]:
        for m in cfg['methods']+['half']:
            z=[r for r in stats if r['split']=='test' and r['seed'] in ss and r['method']==m]
            if len(z)!=len(ss)*2:continue
            print(tag,m,*[round(st.mean(r[k] for r in z),3) for k in ['final','old','learned','new4','af','bwt']])
if __name__=='__main__':check('--local' in sys.argv)
