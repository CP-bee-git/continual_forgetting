"""Recompute scores from per-seed matrices, including the December ABCDEF archive."""
import json
import statistics as stats
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / '程序/模型与日志/ABCDEF_full_20261205_cuda_run2'


def metrics(matrix):
    n = len(matrix)
    if n < 2 or any(len(row) != n for row in matrix):
        raise ValueError('Expected a square matrix with at least two stages')
    diagonal = [row[i] for i, row in enumerate(matrix)]
    changes = [matrix[-1][i] - diagonal[i] for i in range(n - 1)]
    losses = [max(row[i] for row in matrix[i:-1]) - matrix[-1][i] for i in range(n - 1)]
    return dict(final=stats.mean(matrix[-1]), learned=stats.mean(diagonal),
                old=stats.mean(matrix[-1][:-1]), last=matrix[-1][-1],
                AF=stats.mean(losses), BWT=stats.mean(changes))


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')


def summarize(runs, tasks, destination):
    rows = {}
    matrices = {}
    for method, seeds in runs.items():
        rows[method], matrices[method] = {}, {}
        for seed, scores in seeds.items():
            row = {}
            for key in ('macro_f1', 'accuracy'):
                matrix = [[stage[t][key] * 100 for t in tasks] for stage in scores.values()]
                row[key] = metrics(matrix)
                matrices[method].setdefault(seed, {})[key] = matrix
            rows[method][seed] = row
    save(destination / 'matrices.json', {'tasks': tasks, 'scores_percent': matrices})
    save(destination / 'per_seed.json', rows)
    lines = ['|指标|方法|末端均值|学完时均值|旧域末端|末域|AF ↓|BWT ↑|',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for key in ('macro_f1', 'accuracy'):
        for method, seeds in rows.items():
            for delta in ([False, True] if method != 'seq' else [False]):
                cells = [key, ('Δ ' if delta else '') + method]
                for col in next(iter(seeds.values()))[key]:
                    vals = [s[key][col] - (rows['seq'][i][key][col] if delta else 0)
                            for i, s in seeds.items()]
                    sd = f' ± {stats.stdev(vals):.2f}' if len(vals) > 1 else ''
                    cells.append(f'{stats.mean(vals):.2f}' + sd)
                lines.append('|' + '|'.join(cells) + '|')
    lines += ['', '各域等权，单位为百分制分数或百分点。± 为种子间样本标准差。Δ 为同种子减 seq。']
    for method, seeds in matrices.items():
        lines.extend(['', f'### {method} · Macro-F1 均值', '',
                      '|学完↓ / 测试→|' + '|'.join(tasks) + '|', '|---|' + '---:|' * len(tasks)])
        for i, t in enumerate(tasks):
            vals = [stats.mean(s['macro_f1'][i][j] for s in seeds.values()) for j in range(len(tasks))]
            lines.append('|' + t + '|' + '|'.join(f'{v:.2f}' for v in vals) + '|')
    (destination / 'results.md').write_text('\n'.join(lines) + '\n', encoding='utf8')


if __name__ == '__main__':
    cfg = json.loads((ARCHIVE / 'run_config.json').read_text(encoding='utf8'))
    history = json.loads((ARCHIVE / 'stage_metrics.json').read_text(encoding='utf8'))
    for group, data in history.items():
        dest = HERE / 'history' / group
        dest.mkdir(exist_ok=True, parents=True)
        scores = {s: {k: v['scores'][k] for k in cfg['stages']} for s, v in data.items()}
        summarize({'seq': scores}, cfg['tasks'], dest)
