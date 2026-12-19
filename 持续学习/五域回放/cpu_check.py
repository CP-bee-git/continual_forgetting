from experiment import *
torch.set_num_threads(5)
result={}
for j in range(2):
 d=P/f'run/{j}_2026';m=read(P/'run/frozen.json')['dynamic'];k='F'
 src=next(r['source'] for r in csv.DictReader((d/'training.csv').open(encoding='utf-8-sig')) if r['stage']==k and r['method']==m)
 model=base.WDCNN(5);model.load_state_dict(torch.load(d/f'{src}_{k}.pt',weights_only=True,map_location='cpu'))
 print(model, sum(p.numel() for p in model.parameters()))
 out=evaluate(model,{a:load(j,a,'test') for a in ORDER});gpu=read(d/'test.json')[m][k]
 result[PROTOCOLS[j]]=dict(seed=2026,method=m,stage=k,same_cm={a:out[a]['cm']==gpu[a]['cm'] for a in ORDER},max_f1_diff=max(abs(out[a]['macro_f1']-gpu[a]['macro_f1']) for a in ORDER),max_loss_diff=max(abs(out[a]['loss']-gpu[a]['loss']) for a in ORDER))
 print(result)
save(P/'CPU_check.json',result)
