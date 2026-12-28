"""Counterfactual event windows. Equal timing and budgets across policies."""

import csv
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from collections import defaultdict
from lending.inputs import save

ROOT = Path(__file__).resolve().parents[1]


def replay(out):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for f in [
            ROOT / 'inference/engine/data.go',
            *(ROOT / 'shrink/engine').glob('replay*.go'),
            *(ROOT / 'flow/engine').glob('*.go'),
        ]:
            shutil.copyfile(f, folder / f.name)
        env = dict(os.environ, GO111MODULE='off')
        for cmd in [
            ['go', 'test', '-count=1', '.'],
            ['go', 'vet', '.'],
            ['go', 'build', '-o', 'replay', '.'],
        ]:
            subprocess.run(cmd, env=env, cwd=folder, check=True)
        with (out / 'windows.csv').open('wb') as file:
            subprocess.run(
                [str(folder / 'replay'), str(ROOT / 'inference')],
                env=env,
                cwd=folder,
                stdout=file,
                check=True,
            )
    summarize(out)


def summarize(out):
    with (out / 'windows.csv').open() as file:
        data = list(csv.DictReader(file))
    base = {}
    metrics = 'arrivals completed tokens affected good gap_ok qualified capped slow fast stalled over100ms lag_s kv_gib rebuilt duplicates first_s wait_s'.split()

    def key(r):
        return tuple(r[k] for k in ('grid', 'workload', 'rate', 'phase', 'recall', 'begin'))

    for r in data:
        if r['policy'] == 'rebuild':
            base[key(r)] = r
    assert len(base) == 2 * 2 * 5 * 16 * 2 * 2
    by = defaultdict(list)
    for r in data:
        ref = base[key(r)]
        assert r['arrivals'] == ref['arrivals']
        assert (
            int(r['capped'])
            <= int(r['qualified'])
            <= int(r['good'])
            <= int(r['completed'])
            <= int(r['arrivals'])
        )
        i, j = int(r['grid']), int(float(r['begin']))
        for name, rate in [('all', 0), (r['workload'], float(r['rate']))]:
            by[i, j, int(r['recall']), r['policy'], name, rate].append(r)
    results = []
    for (i, j, recall, policy, name, rate), part in sorted(by.items()):
        assert len(part) == (160 if name == 'all' else 16)
        changes = [int(r['qualified']) - int(base[key(r)]['qualified']) for r in part]
        totals = {k: sum(float(r[k]) for r in part) for k in metrics}
        results.append(
            dict(
                grid=i,
                begin=j,
                recall=recall,
                policy=policy,
                workload=name,
                rate=rate,
                trials=len(part),
                **totals,
                attainment=totals['qualified'] / totals['arrivals'],
                delta=sum(changes),
                wins=sum(x > 0 for x in changes),
                losses=sum(x < 0 for x in changes),
                max_lag=max(float(r['lag_s']) for r in part)
            )
        )
    save(out, 'recovery', results)
