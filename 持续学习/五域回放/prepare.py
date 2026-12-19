from pathlib import Path
import sys,os,json,hashlib,collections,time
import numpy as np
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
from replay import base,MANIFEST,read,checksum,ROOT,CACHE,PROTOCOLS,Memory,batches
from metrics import save
TASKS={k[0]:k for k in base.TASKS}
ORDER='ABCDF'
RAW=Path(os.getenv('CL_DATA',CACHE))
TMP=P/'cache'

def locate(r):
    name=r['dataset']; fn=r['filename']
    return next((p for p in [CACHE/name/fn, RAW/'seu/bearing/bearing'/fn, RAW/'seu/bearing'/fn,ROOT/r['path']] if p.is_file() and p.stat().st_size==r['file_size']),None)

def prepare():
    TMP.mkdir(exist_ok=True)
    m=read(MANIFEST); history=read(ROOT/'程序/模型与日志/ABCDEF_full_20261205_cuda_run2/split_manifests.json')
    audit={p:{} for p in PROTOCOLS}
    for k in 'ABCFD':
        task=TASKS[k]; ds=task.split('_')[1];records=m['datasets'][ds]['records']
        for r in records:
            path=locate(r)
            if not path or checksum(path)!=r['sha256']: raise ValueError((r['filename'],path))
            r['path']=str(path)
        print('SHA-256',ds,len(records),flush=True)
        for j,g in enumerate(PROTOCOLS):
            specs=base.prepare_specs(m,ROOT,g,[task])[task]
            if k=='F' and j:
                assert all(r['protocols'][g]==r['protocols'][PROTOCOLS[0]] for r in records)
                info=audit[PROTOCOLS[0]][k]
            else:
                data,info=base.load_domain(specs)
                for s,(x,y) in data.items():
                    np.save(TMP/f'{j}{k}_{s}.npy',x.numpy());np.save(TMP/f'{j}{k}_{s}_y.npy',y.numpy())
                del data,x,y
            assert info['counts']==history[g][task]['counts'],(g,k,info['counts'])
            assert all('test' not in r['splits'] or len(r['splits'])==1 for r in info['records'])
            audit[g][k]=info
            print(g,k,[sum(v.values()) for v in info['counts'].values()],flush=True)
            save(P/'split_audit.json',audit)
    save(P/'verified.json',dict(manifest=checksum(MANIFEST),records=[{a:r[a] for a in ('path','filename','sha256','dataset','label','rate')} for k in ORDER for r in m['datasets'][TASKS[k].split('_')[1]]['records']]))

if __name__=='__main__':prepare()
