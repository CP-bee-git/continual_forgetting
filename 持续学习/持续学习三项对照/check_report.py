"""从已发布的 CSV 核对周报数据。仅使用标准库，无需模型权重。"""
import csv
from pathlib import Path
from statistics import mean

base = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("请使用普通模式运行，以启用数据检查。")

def rows(name):
    with (base/name).open(encoding='utf-8-sig') as f:
        return [r for r in csv.DictReader(f) if r['split']=='test']
rs=rows('分种子结果.csv')
def values(method, key='final', group='all'):
    data = {(r['protocol'],r['seed']):float(r[key]) for r in rs if r['method']==method
            and (group=='all' or (group=='main')==(int(r['seed'])<=2028))}
    assert len(data)==(12 if group=='all' else 6)
    return data
def avg(m,k='final',g='all'):
    return mean(values(m,k,g).values())
def delta(m,m0,k='final',g='all'):
    return avg(m,k,g)-avg(m0,k,g)
def check():
    prior=rows('../五域回放/逐种子结果.csv')
    assert [round(mean(float(r['af']) for r in prior if r['method']==m and r['order']=='ABCDF'),2)
            for m in ('r0','r16')]==[67.26,22.52]
    assert [round(delta('distill','fixed',k),2) for k in ('old','new4')]==[2.41,0.92]
    assert [round(mean(float(r['final']) for r in prior if r['method']==m and r['order']=='ABCDF'),2)
            for m in ('r16','r32','r64')]==[56.80,56.78,58.38]
    assert [round(avg(m,k),2) for k in ('final','af','A_end') for m in ('fixed','distill')]==[57.06,59.41,22.42,20.26,67.72,64.69]
    assert [round(delta('distill',m,g=g),2) for g in ('main','extra') for m in ('fixed','half')]==[2.38,3.59,2.31,3.51]
    assert round(delta('feedback','coin',g='main'),2)==-.48
    assert round(delta('features','fixed','old','main'),2)==-6.29
    assert round(delta('feedback','coin','af','main'),2)==-.15
    assert round(delta('features','fixed','new4','main'),2)==1.57
    assert round(delta('distill','fixed','A_end'),2)==-3.03
    def better(k):
        a,b=values('distill',k),values('fixed',k)
        return {i for i in a if a[i]>b[i]}
    assert len(better('final'))==10 and len(better('new4') & better('old'))==6
    a=[r for r in rows('阶段评估.csv') if r['evaluated']=='A']
    def am(m,t):
        v=[100*float(r['macro_f1']) for r in a if r['method']==m and r['trained']==t]
        assert len(v)==12
        return mean(v)
    assert [round(am(m,'F')-am(m,'D'),2) for m in ('fixed','distill')]==[4.03,-.32]
    assert [round(avg(m,g='extra'),2) for m in ('fixed','half','distill')]==[57.32,56.12,59.63]

if __name__ == '__main__':
    check()
    print("前期基线、主实验、复验及 A 域阶段结果与周报一致。")
