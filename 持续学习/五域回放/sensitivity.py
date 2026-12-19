"""Post-selection sensitivity analysis. Match down16 draw totals using up16 weights."""
import experiment as exp
from experiment import P,read,save,checksum,SEEDS,torch,datetime
original=exp.plan

def matched(seq,m,match=False):
    if m!='up_equal':return original(seq,m,match)
    target=sum(map(sum,original(seq,'down16')))
    weights=[[n*stage['replay']['up16'] for n in stage['batches']] for stage in seq]
    denom=sum(map(sum,weights));used=0
    def take(w):
        nonlocal used
        used+=w
        return round(used*target/denom)-round((used-w)*target/denom)
    nums=[[take(w) for w in stage] for stage in weights]
    assert sum(map(sum,nums))==target and max(map(max,nums))<=64
    return nums

if __name__=='__main__':
    exp.plan=matched
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    choice=read(P/'run/frozen.json');assert choice['dynamic']=='down16'
    folder=P/'sensitivity';folder.mkdir(exist_ok=True)
    info=dict(posthoc=True,time=datetime.now().isoformat(),code=checksum(P/'sensitivity.py'),rule='up16 weights scaled to the exact down16 total, cumulative rounding',orders=['ABCDF','FDCBA'])
    if not (folder/'config.json').exists():save(folder/'config.json',info)
    assert info['code']==read(folder/'config.json')['code']
    for order in info['orders']:
        f=folder/order;f.mkdir(exist_ok=True);save(f/'frozen.json',choice)
        for j in range(2):
            for seed in SEEDS:
                if not (f/f'{j}_{seed}'/'done.json').exists():exp.trainseq(f,j,seed,'cuda',order,['up_equal'])
                exp.test(f,j,seed,'cuda',order)
    print('DONE',datetime.now().isoformat())
