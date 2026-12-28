"""Rebuild the new study without modifying reference files. See LEASE_METHODS.md."""

import argparse
import csv
import shutil
import statistics as st
import subprocess
import sys
import tempfile
from pathlib import Path
from collections import defaultdict

import lease_capacity
import lease_choice
import lease_notice
import lease_value
import retry_windows
from state_study import source_environment, ROOT

REF = ROOT / 'retention'
MODELS = 'capacity choices costs coverage holdout margins notices tickets pressure'.split()


def rows(out, name):
    with (out / f'{name}.csv').open() as f:
        return list(csv.DictReader(f))


def timing(path):
    groups = defaultdict(list)
    with path.open() as f:
        for r in csv.DictReader(f):
            groups[int(r['bytes_per_file']), r['policy'], int(r['block'])].append(r)
    print(path.name, 'bytes policy grant_us read_us close_us total_us paired_delta_us faster_blocks')
    for n in (12288, 3145728):
        for p in ('reader', 'key', 'cover', 'all', 'copy-key', 'copy-cover'):
            blocks = []
            for i in range(16):
                pair = groups[n, p, i]
                assert len(pair) == 2 and sum(int(r['position']) for r in pair) == 11
                a = [
                    st.mean(int(r[k + '_ns']) for r in pair) / 1000
                    for k in ('acquire', 'read', 'release')
                ]
                blocks.append([*a, sum(a)])
            if p == 'reader':
                ref = blocks
            diff = [a[3] - b[3] for a, b in zip(blocks, ref)]
            print(
                n,
                p,
                *(round(st.median(z), 2) for z in zip(*blocks)),
                round(st.median(diff), 2),
                sum(v < 0 for v in diff),
            )


def report(out):
    mats = rows(out, 'margins')
    cells = defaultdict(dict)
    for r in mats:
        cells[tuple(r[k] for k in ('absent', 'assumed', 'realized', 'budget', 'price'))][
            r['selector']
        ] = float(r['cost'])
    for title, sel in [
        ('calibrated', lambda k: k[1] == k[2]),
        ('misspecified', lambda k: k[1] != k[2]),
    ]:
        delta = [x['global'] - x['joint'] for k, x in cells.items() if sel(k)]
        print(
            'joint vs global',
            title,
            len(delta),
            'wins ties losses min max',
            sum(d > 1e-8 for d in delta),
            sum(abs(d) <= 1e-8 for d in delta),
            sum(d < -1e-8 for d in delta),
            round(min(delta), 9),
            round(max(delta), 9),
        )
    print('No late losses. Initial missing probability, steps saved by global vs save')
    for d in (0, 0.01, 0.05, 0.2, 0.5):
        x = cells[str(d), 'quiet', 'quiet', '4', '0.1']
        print(d, round(x['save'] - x['global'], 9))
    print('cooperative unlink, layout policy pin replay shards switch fraction loss fraction')
    for r in rows(out, 'choices'):
        if (
            r['event'] == 'unlink'
            and r['pin'] in ('key', 'none')
            and r['selector'] in ('global', 'save', 'fresh', 'lease-guard')
        ):
            print(
                *(r[k] for k in 'layout selector pin mean_replay mean_shards switches losses'.split())
            )
    print('Cohort, TTL, N, different jobs, eligible windows, GPU-weighted count')
    for r in rows(out, 'coverage'):
        if r['group'] == 'all' or r['ttl'] == '300':
            print(*(r[k] for k in 'group ttl n jobs positive_under_ttl gpu_under_ttl'.split()))
    print(
        '64 GiB, 300 s, seed 0, one singleton. policy admitted denied expired gib_s hit_gpu purge_gpu failure_gpu copy_gpu_s held_gpu_s'
    )
    for r in rows(out, 'capacity'):
        if [r[k] for k in ('seed', 'cap_gib', 'ttl', 'singletons')] == ['0', '64', '300', '1']:
            print(
                *(
                    r[k]
                    for k in 'policy admitted denied expired gib_s hit_gpu purge_gpu failure_gpu copy_gpu_s held_gpu_s'.split()
                )
            )
    a = rows(out, 'holdout')
    delta = [float(r['test_net']) - float(r['fixed_300_net']) for r in a]
    print(
        'TTL selection vs 300s on later unseen jobs. wins ties losses',
        sum(d > 0 for d in delta),
        delta.count(0),
        sum(d < 0 for d in delta),
    )
    print('two callbacks. event_p delivery cap policy mean_rescues mean_gib_s mean_net (min, max)')
    a = rows(out, 'notices')
    for prob, delivery, cap in [
        ('0.01', '1', '64'),
        ('0.01', '0.9', '64'),
        ('0.1', '1', '16'),
        ('1', '0', '16'),
    ]:
        for p in lease_notice.RULES:
            g = [
                r
                for r in a
                if [r[k] for k in ('event_probability', 'delivery', 'second', 'cap', 'policy')]
                == [prob, delivery, '1', cap, p]
            ]
            assert len(g) == 8
            net = [float(r['net']) for r in g]
            print(
                prob,
                delivery,
                cap,
                p,
                *(round(st.mean(float(r[k]) for r in g), 3) for k in ('rescued', 'gib_s', 'net')),
                min(net),
                max(net),
            )
    native = rows(out, 'native')
    assert len(native) == 135
    modes = list(dict.fromkeys(x['policy'] for x in native))
    print('NVRx loaded steps', *modes)
    for case in dict.fromkeys(x['case'] for x in native):
        g = [x for x in native if x['case'] == case]
        assert [x['policy'] for x in g] == modes
        print(case, *(x['loaded'] for x in g))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--full', action='store_true', help='also rebuild trace windows and run native tests'
    )
    p.add_argument('--trace-cache', type=Path, help='cache for the public Philly archive (full only)')
    p.add_argument('--archive', type=Path, help='reuse a pinned NVRx source archive')
    p.add_argument('--output', type=Path, help='persist new results in a new directory')
    args = p.parse_args()
    if not __debug__:
        raise ValueError('assertions required')
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        out = (args.output or tmp / 'outputs').resolve()
        out.mkdir(parents=True, exist_ok=False)
        if args.full:
            cache = args.trace_cache or tmp / 'trace'
            cache.mkdir(exist_ok=True, parents=True)
            retry_windows.extract(cache, out / 'windows.csv')
            env = source_environment(tmp, args.archive)
            subprocess.run(
                [sys.executable, str(ROOT / 'lease_probe.py'), str(out)],
                env=env,
                cwd=ROOT,
                timeout=240,
                check=True,
            )
        else:
            print('Offline. Recorded native outcomes, clocks and trace windows.')
            for f in ('windows.csv', 'terminal.csv', 'native.csv'):
                shutil.copyfile(REF / f, out / f)
        lease_choice.run(out, ROOT / 'evidence')
        lease_value.run(out)
        lease_capacity.run(out)
        lease_notice.run(out)
        for name in MODELS + (['native', 'windows', 'terminal'] if args.full else []):
            f = name + '.csv'
            if (REF / f).read_bytes() != (out / f).read_bytes():
                raise ValueError('mismatch in ' + f)
            print('reproduced', f)
        report(out)
        if args.full:
            timing(out / 'clocks.csv')
        else:
            for path in sorted(REF.glob('clocks*.csv')):
                timing(path)


if __name__ == '__main__':
    main()
