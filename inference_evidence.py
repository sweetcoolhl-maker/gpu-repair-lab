"""Verify public mechanisms and request/switch measurements independently of the replay."""

import ast
import csv
import json
import math
from hashlib import sha256
from pathlib import Path
import re
from statistics import median
import subprocess
import tarfile

from inference_data import ROOT, table

SNAP = '5d16d911bffbafc4767dac7f8f766340508fbf25'
PAOD = 'ff9175e2ed0f6ce925d036012fde6afe438eb758'


def fetch(path, url, digest):
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        subprocess.run(
            [
                'curl',
                '--proto',
                '=https',
                '--proto-redir',
                '=https',
                '--retry',
                '2',
                '-fsSL',
                url,
                '-o',
                str(path),
            ],
            check=True,
        )
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('source digest failed: ' + str(path))


def history_check(cache, dest):
    # Extract only the pure pause estimator, without running a GPU daemon.
    path = cache / 'paodd.py'
    fetch(
        path,
        f'https://raw.githubusercontent.com/myonie-git/PAOD/{PAOD}/core/paodd.py',
        '318e8dae930b8c549d51184bf501e5841cc1fb35c9a2c8239d4ee6b1147ba3fe',
    )
    (fn,) = [
        n
        for n in ast.walk(ast.parse(path.read_bytes()))
        if isinstance(n, ast.FunctionDef) and n.name == 'train_expected_pause'
    ]
    fn.decorator_list = []
    env = {}
    exec(compile(ast.Module([fn], type_ignores=[]), 'pause', 'exec'), env)
    count = 0
    for filename in ('flare', 'daos', 'quarter', 'aistore', 'heldout'):
        with (dest / (filename + '.csv')).open() as f:
            rows = list(csv.DictReader(f))
        for seed in sorted({r['seed'] for r in rows}):
            offers = [r for r in rows if r['seed'] == seed and int(r['ahead'])]
            end = sorted(offers, key=lambda x: float(x['grant']))
            for x in offers:
                hist = [
                    float(r['grant']) - float(r['arrival'])
                    for r in end
                    if float(r['grant']) <= float(x['arrival']) + 1e-7
                ]
                gold = env['train_expected_pause'](dict(pauses=hist))
                s = sorted(hist[-10:])
                assert gold == (s[len(s) // 2] if s else None)
                count += 1
    print('PAOD estimator reference checks', count)


def measured(cache, dest):
    archive = cache / 'swapsnap.tgz'
    fetch(
        archive,
        'https://codeload.github.com/abhishekdhakaab/swapserve/tar.gz/' + SNAP,
        '6fc0d717b463c81f7e3f6875ffbea473d3f4099d7df2f179a3431b3e83124a4e',
    )

    def data(name):
        return a.extractfile(
            next(m for m in a.getmembers() if m.isfile() and m.name.endswith('/' + name))
        ).read()

    def lines(name):
        return [json.loads(line) for line in data(name).splitlines()]

    def stats(vals):
        return len(vals), median(vals), sorted(vals)[math.ceil(0.95 * len(vals)) - 1], max(vals)

    measurements = []

    def record(group, metric, values):
        measurements.append([group, metric, *stats(values)])

    with tarfile.open(archive, 'r:gz') as a:
        for group in json.loads(data('results/g/g1_stock_2m.json'))['results']:
            k, raw = group['strategy'], group['raw']
            record(k, 'switch', [e['seconds'] for e in raw])
            if k == 'sleep-l1':
                for op in ('sleep', 'wake_weights', 'wake_kv'):
                    record(k, op, [e['parts'][op] for e in raw])
                # The replay only uses rounded derived pairs, including
                # positive first-request penalty in the wake estimate.
                pairs = [
                    (
                        round(
                            r['parts']['wake_weights']
                            + r['parts']['wake_kv']
                            + max(0, r['first_request_penalty_s']),
                            3,
                        ),
                        round(r['parts']['sleep'], 3),
                    )
                    for r in raw
                ]
                code = (ROOT / 'engine/replay.go').read_text().split('series :=')[1].splitlines()[0]
                assert pairs == [
                    (float(x), float(y)) for x, y in re.findall(r'\{([.0-9]+), ([.0-9]+)\}', code)
                ]
        raw = next(
            x
            for x in json.loads(data('results/gb/g1_kv6.json'))['results']
            if x['strategy'] == 'resident'
        )['raw']
        for tier in ('RESIDENT', 'PARKED'):
            rows = [r for r in raw if r['from_tier'] == tier]
            record(tier, 'switch', [r['seconds'] for r in rows])
            record(tier, 'pause', [r['parts']['pause'] for r in rows])
        pairs = []
        for rate in ('0.1', '0.2'):
            name = 'azure_r' + rate + '_s0.jsonl'
            expected = {v['request_id']: v for v in lines('traces/eval/' + name)}
            ttf = {}
            for mode in ('resident-keep', 'prefetch'):
                tag = mode + '_' + rate
                meta, *stream = lines('results/gb/requests/' + mode + '_quota_' + name)
                assert meta['mock'] is False and meta['trace'] == name
                assert len(stream) == len(expected) and {x['request_id'] for x in stream} == set(
                    expected
                )
                first, last = {}, []
                for x in stream:
                    key = x['request_id']
                    v = expected[key]
                    clock = x['token_times_s']
                    assert len(clock) == x['output_tokens'] == v['output_tokens'] and clock == sorted(
                        clock
                    )
                    assert v['arrival_s'] == x['arrival_s'] <= clock[0] and x['model'] == v['model']
                    if v['arrival_s'] >= 30:
                        first[key] = clock[0] - v['arrival_s']
                        last.append(clock[-1] - v['arrival_s'])
                record(tag, 'ttft', list(first.values()))
                record(tag, 'e2e', last)
                ttf[mode] = first
            before, after = ttf.values()
            assert before.keys() == after.keys()
            delta = [after[k] - t for k, t in before.items()]
            pairs.append(
                [rate, len(delta), median(delta), sum(x < 0 for x in delta), sum(x > 0 for x in delta)]
            )
        table(dest / 'switches.csv', 'group metric n p50_s p95_s maximum_s', measurements)
        table(
            dest / 'clients.csv', 'rate n paired_ttft_change_s prefetch_faster prefetch_slower', pairs
        )
    history_check(cache, dest)
