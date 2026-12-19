from experiment import *
if __name__=='__main__':
    folder=P/'reverse';folder.mkdir(exist_ok=True);choice=read(P/'run/frozen.json');order='FDCBA'
    methods=['r0',choice['fixed'],choice['dynamic'],'equal']
    save(folder/'frozen.json',choice);save(folder/'config.json',dict(read(P/'run/config.json'),order=order,methods=methods,code_reverse=checksum(Path(__file__)),date=datetime.now().isoformat()))
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    for seed in SEEDS:
        for j in range(2):
            if not (folder/f'{j}_{seed}'/'done.json').exists():trainseq(folder,j,seed,'cuda',order,methods,choice['dynamic'])
            test(folder,j,seed,'cuda',order)
    print('DONE',datetime.now().isoformat())
