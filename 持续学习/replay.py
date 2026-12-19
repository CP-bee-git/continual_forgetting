"""Paired WDCNN baselines. No task identity at inference."""
import argparse
import copy
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np
import scipy
import torch

from fetch import CACHE, ROOT, read, checksum
from metrics import HERE, save, summarize
sys.path.insert(0, str(ROOT / '程序'))
import run_full_dataset_sequence as base

MANIFEST = ROOT / '数据集/abcdef_full_release_manifest.json'
METHODS = ('seq', 'extra', 'random', 'balanced')
PROTOCOLS = ('condition_holdout', 'shared_topic')


class Memory:
    """Random priorities implement uniform sampling without replacement.
    For balanced memory, take one per (domain,class) per round, skipping empty groups.
    """
    def __init__(self, capacity, balanced):
        self.capacity = capacity
        self.balanced = balanced
        self.keys = np.empty(0)
        self.groups = np.empty(0, dtype=int)
        self.x = torch.empty(0, base.WINDOW)
        self.y = torch.empty(0, dtype=torch.long)

    def add(self, domain, train, seed):
        x, y = train
        keys = np.r_[self.keys, np.random.default_rng(seed).random(len(y))]
        groups = np.r_[self.groups, domain * len(base.CLASS_NAMES) + y.numpy()]
        if self.balanced:
            # Priority order within each group. Fixed domain order breaks quota ties.
            order = np.lexsort((keys, groups))
            _, starts, counts = np.unique(groups[order], return_index=True, return_counts=True)
            ranks = np.arange(len(order)) - np.repeat(starts, counts)
            selected = order[np.argsort(ranks, kind='stable')[:self.capacity]]
        else:
            selected = np.argsort(keys)[:self.capacity]
        # Gather only selected windows. No references to the domain tensor survive.
        old = selected[selected < len(self.y)]
        new = selected[selected >= len(self.y)] - len(self.y)
        self.x = torch.cat([self.x[old], x[new]])
        self.y = torch.cat([self.y[old], y[new]])
        keep = np.r_[old, new + len(self.keys)]
        self.keys, self.groups = keys[keep], groups[keep]

    def counts(self):
        return {f'{base.TASKS[g // 5]}:{base.CLASS_NAMES[g % 5]}': count
                for g, count in sorted(Counter(self.groups.tolist()).items())}


def batches(n, seed, size=64):
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    if n < 2:
        raise ValueError('BatchNorm requires two train windows')
    items = list(order.split(size))
    if len(items[-1]) == 1:
        items[-1] = torch.cat([items[-2][-1:], items[-1]])
        items[-2] = items[-2][:-1]
    return items


def train(model, memory, method, data, stage, seed, args):
    device = args.device
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    model.train()
    x, y = data['train']
    rng = torch.Generator().manual_seed(seed + 100000 + stage)
    total, seen, loss_sum = 0, 0, 0.
    start = time.monotonic()
    for indices in batches(len(y), seed + stage):
        inputs, labels = x[indices], y[indices]
        if stage and method != 'seq':
            sx, sy = (x, y) if method == 'extra' else (memory.x, memory.y)
            num = max(1, round(len(indices) * args.replay / 64))
            ix = torch.randint(len(sy), (num,), generator=rng)
            inputs = torch.cat([inputs, sx[ix]])
            labels = torch.cat([labels, sy[ix]])
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(inputs.to(device)), labels.to(device))
        loss.backward()
        optimizer.step()
        total += 1
        seen += len(labels)
        loss_sum += loss.item() * len(labels)
    return dict(steps=total, current=len(y), additional=seen-len(y), loss=loss_sum/seen,
                seconds=time.monotonic()-start, memory_before=memory.counts(),
                validation=base._metrics(model, data, 'validation', 64, device))


def specs_for(tasks, cache, group):
    manifest = read(MANIFEST)
    if not manifest['training_admissible'] or tuple(manifest['class_ontology']) != base.CLASS_NAMES:
        raise ValueError('Unexpected manifest or ontology')
    for t in tasks:
        name = t.split('_', 1)[1]
        for r in manifest['datasets'][name]['records']:
            file = cache / name / r['filename']
            if not file.is_file():
                file = ROOT / r['path']
            if not file.is_file() or checksum(file) != r['sha256']:
                raise ValueError(f"Missing or mismatched {name}/{r['filename']} under {cache}")
            r['path'] = str(file.resolve())
    return base.prepare_specs(manifest, ROOT, group, tasks)


def run(args, tasks):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    for group in args.protocols:
        specs = specs_for(tasks, args.cache, group)
        dest = args.output / group
        dest.mkdir(parents=True, exist_ok=False)
        config = dict(vars(args), tasks=tasks, classes=base.CLASS_NAMES,
                      python=sys.version, torch=torch.__version__, numpy=np.__version__,
                      scipy=scipy.__version__, manifest_sha256=checksum(MANIFEST),
                      batch=64, lr=.001, epochs=1, status='running')
        save(dest / 'config.json', {k: str(v) if isinstance(v, Path) else v for k, v in config.items()})
        tests, splits = {}, {}
        for t in tasks:
            tests[t], test_info = base.load_domain(specs[t], {'test'})
            splits[t] = {'test': test_info}
        scores = {m: {s: {} for s in args.seeds} for m in args.methods}
        states, logs = {}, []
        for i, task in enumerate(tasks):
            data, audit = base.load_domain(specs[task], {'train','validation'})
            splits[task]['fit'] = audit
            save(dest / 'splits.json', splits)
            for s in args.seeds:
                first = None
                for m in args.methods:
                    if i == 0:
                        torch.manual_seed(s)
                        model = base.WDCNN(num_classes=len(base.CLASS_NAMES)).to(args.device)
                        states[m,s] = model, Memory(args.capacity, m == 'balanced')
                    model, memory = states[m,s]
                    if first is None:
                        log = train(model, memory, m, data, i, s, args)
                        row = {t: base._metrics(model, tests[t], 'test', 64, args.device) for t in tasks}
                        if i == 0:
                            first = (copy.deepcopy(model.state_dict()), log, row)
                    else:
                        weights, log, row = first
                        model.load_state_dict(weights)
                        log = dict(log, shared_first_stage=True)
                    if m in ('random','balanced') and i + 1 < len(tasks):
                        memory.add(base.TASKS.index(task), data['train'], s+200000+i)
                    logs.append(dict(log, task=task, method=m, seed=s))
                    scores[m][s][task] = row
                    print(group, task, s, m, [round(v['macro_f1']*100, 2) for v in row.values()], flush=True)
                    if args.save_models:
                        torch.save(model.state_dict(), dest / f'{m}_{s}_{task}.pt')
            del data
            save(dest / 'training.json', logs)
            save(dest / 'scores.json', scores)
        summarize(scores, tasks, dest)
        cfg = read(dest / 'config.json')
        save(dest / 'config.json', dict(cfg, status='completed'))
        del tests, states


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--order', default='BC')
    p.add_argument('--cache', type=Path, default=CACHE)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--protocols', nargs='+', choices=PROTOCOLS, default=list(PROTOCOLS))
    p.add_argument('--seeds', nargs='+', type=int, default=[2026,2027,2028])
    p.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    p.add_argument('--capacity', type=int, default=256)
    p.add_argument('--replay', type=int, default=16)
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--save-models', action='store_true')
    args = p.parse_args()
    if len(args.order) < 2 or set(args.order) - set('ABCDEF'):
        p.error('use 2-6 distinct letters from ABCDEF')
    if any(len(set(v)) != len(v) for v in (args.order,args.seeds,args.methods,args.protocols)):
        p.error('duplicate arguments')
    if 'seq' not in args.methods or min(args.capacity,args.replay,args.threads) < 1:
        p.error('require seq and positive capacity, replay count and threads')
    run(args, [base.TASKS[ord(k)-65] for k in args.order])
