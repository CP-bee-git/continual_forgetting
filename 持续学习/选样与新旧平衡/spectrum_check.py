"""Reconstruct random priorities and compare coverage at insertion and after eviction."""
from review import P,read,prev,write
import numpy as np
from functools import lru_cache
from scipy.spatial.distance import cdist
splits=read(prev.P/'split_audit.json')
@lru_cache(None)
def arrays(j,k):
    p=prev.P/'cache'/f'{0 if k=="F" else j}{k}_train'
    y=np.load(str(p)+'_y.npy')
    rec=splits[prev.G[j]][k]['records']
    ids=np.repeat(np.arange(len(rec)),[r['windows'].get('train',0) for r in rec])
    assert np.array_equal(y,np.array([r['class_id'] for r in rec])[ids])
    x=np.load(str(p)+'.npy',mmap_mode='r')
    spec=[]
    for i in range(0,len(x),512):
        a=np.abs(np.fft.rfft(x[i:i+512],axis=-1)[:,1:])**2
        a=a.reshape(len(a),32,32).sum(2)
        spec.append(a/np.maximum(a.sum(1,keepdims=True),1e-16))
    return y,ids,np.concatenate(spec)

def compute(folder):
    out=[]
    for o in prev.orders:
        for j,protocol in enumerate(prev.G):
            for s in prev.seeds:
                data=read(folder/f'{o}_{j}_{s}'/'selection.json')
                additional=read(folder.parent/'extra'/f'{o}_{j}_{s}'/'selection.json')
                pools={}
                for i,stage in enumerate(data):
                    k=o[i];y,_,_=arrays(j,k)
                    keys=np.random.default_rng(s+200000+i).random(len(y))
                    for c in np.unique(y):
                        candidates=np.flatnonzero(y==c)
                        pools[5*'ABCDEF'.index(k)+c]=candidates[np.argsort(keys[candidates])]
                    for g,ix in sorted(pools.items()):
                        old='ABCDEF'[g//5];y,ids,z=arrays(j,old);sel=np.array([b for a,b in stage['slots'] if a==g])
                        cover=np.array([b for a,b in additional[i]['slots'] if a==g])
                        assert len(cover)==len(sel) and (y[cover]==g%5).all()
                        ix=ix[:len(sel)];src=z[y==g%5];mu=src.mean(0)
                        row=dict(order=o,protocol=protocol,seed=s,after=k,domain=old,group=g,n=len(sel),sources=len(set(ids[y==g%5])))
                        for tag,q in [('rand',ix),('herd',sel),('cover',cover)]:
                            row[tag+'_records']=len(set(ids[q]))
                            row[tag+'_error']=float(np.linalg.norm(mu-z[q].mean(0)))
                            row[tag+'_nearest']=float(cdist(src,z[q]).min(1).mean())
                            if old==k and tag=='cover':
                                logged=next(r['nearest'] for r in additional[i]['diagnostic'] if r['group']==g)
                                assert abs(logged-row[tag+'_nearest'])<1e-6
                            elif old==k:
                                logged=next(r[tag+'_error'] for r in stage['diagnostic'] if r['group']==g)
                                assert abs(logged-row[tag+'_error'])<1e-9
                        out.append(row)
    write(folder.parent/'覆盖诊断.csv',out)
if __name__=='__main__':
    import sys
    compute(P/(sys.argv[1] if len(sys.argv)>1 else 'run'))
