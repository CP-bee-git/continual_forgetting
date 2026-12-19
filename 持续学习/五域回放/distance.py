from prepare import *
import torch
from scipy.spatial.distance import jensenshannon

def load(j,k,s):
    p=TMP/f'{0 if k=="F" else j}{k}_{s}'
    return tuple(torch.from_numpy(np.load(str(p)+tail,mmap_mode='c')) for tail in ('.npy','_y.npy'))

def power(x):
    z=np.abs(np.fft.rfft(x.numpy(),axis=-1)[:,1:])**2
    z=z.reshape(len(x),32,32).sum(2)
    return z/np.maximum(z.sum(1,keepdims=True),1e-16)

def gap(train,mem,order,seed):
    x,y=train; rng=np.random.default_rng(seed)
    prev=power(mem.x); d={}
    cur={}
    for c in np.unique(y.numpy()):
        ids=np.flatnonzero(y.numpy()==c)
        cur[c]=power(x[rng.choice(ids,min(len(ids),128),replace=False)]).mean(0)
    for k in order:
        values=[]
        for c,v in cur.items():
            mask=mem.groups==5*('ABCDEF'.index(k))+c
            if mask.any(): values.append(float(jensenshannon(prev[mask].mean(0),v,base=2)))
        d[k]=float(np.mean(values))
    return d,float(np.mean(list(d.values())))

if __name__=='__main__':
 torch.set_num_threads(2)
 for j in range(2):
    mem=Memory(256,True)
    for i,k in enumerate('ABCDF'):
        if not (TMP/f'{j}{k}_train.npy').exists() and k!='F':continue
        data=load(j,k,'train')
        if i:print(j,k,gap(data,mem,['ABCDEF'[n//5] for n in np.unique(mem.groups) if n%5==0],2026+i))
        mem.add('ABCDEF'.index(k),data,2026+200000+i)
