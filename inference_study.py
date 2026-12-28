"""Offline reproduction by default. With --cache, rebuild and audit public inputs too."""

import argparse
import csv
import os
from pathlib import Path
from statistics import median
import shutil
import subprocess
from tempfile import TemporaryDirectory
from collections import defaultdict

from inference_data import ROOT, azure, timing, gaps, table, SEEDS, STORES
from inference_evidence import measured


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def slack(dest):
    out = []
    for case in STORES:
        tickets = rows(dest / (case.name + '.csv'))
        for seed in SEEDS:
            group = [r for r in tickets if int(r['seed']) == seed]
            waited = [float(r['grant']) - float(r['arrival']) for r in group if int(r['ahead']) > 0]
            for name, load, exit_cost in [
                ('host', 1.3, 1),
                ('cold', 20, 1),
                ('slow_exit', 1.3, 5),
                ('hot', 0.35, 0.25),
            ]:
                avail = [max(0.0, d - load - exit_cost) for d in waited]
                out.append(
                    [
                        case.name,
                        seed,
                        name,
                        len(group),
                        len(waited),
                        median(waited),
                        sum(waited),
                        avail.count(0.0),
                        median(avail),
                        sum(avail),
                    ]
                )
    table(
        dest / 'windows.csv',
        'store seed cost tickets gaps median_window_s gross_s no_time median_left_s left_s',
        out,
    )


def report(dest):
    groups = defaultdict(dict)
    for r in rows(dest / 'runs.csv'):
        key = (r['mode'], r['load'], r['policy'])
        vals = {k: float(v) for k, v in list(r.items())[5:]}
        seed = int(r['seed'])
        assert seed not in groups[key]
        v = vals
        assert v['inside_s'] <= v['gross_s'] + 1e-5 and v['gaps'] >= v['empty_gaps']
        assert v['inside_s'] <= v['busy_s'] + 1e-5 and v['requests'] >= v['done'] + v['interrupted']
        assert v['occupied_s'] + 0.0001 >= v['busy_s'] + v['activation_s'] + v['cleanup_s']
        assert v['peak_kv_gib'] <= v['seats'] and v['peak_host_gib'] <= 16
        assert v['gained'] - v['lost'] == v['delta_slo']
        assert abs(v['net_gpu_s'] - v['saved_s'] + v['delay_gpu_s']) < 1e-5
        assert v['inside_s'] <= v['occupied_inside_s'] + 0.0001 <= v['gross_s'] + 0.0002
        assert abs(v['full_cost_net_s'] - v['net_gpu_s'] + v['occupied_inside_s']) < 1e-5
        for pct in (1, 5, 10):
            v[f'net_price_{pct}pct_s'] = v['net_gpu_s'] - pct / 100 * v['occupied_inside_s']
        v['slo_pct'] = 100 * v['within_slo'] / v['requests']
        v['inside_pct'] = 100 * v['inside_s'] / v['gross_s']
        v['credit_per_gap_s'] = v['net_gpu_s'] / v['gaps']
        v['rel_credit_pct'] = 100 * v['net_gpu_s'] / v['training_gpu_s']
        v['slo_pp'] = 100 * v['delta_slo'] / v['requests']
        groups[key][seed] = v
    summary = []
    for key, by_seed in groups.items():
        assert sorted(by_seed) == list(SEEDS)
        for seed, v in by_seed.items():
            base = groups[key[:2] + ('off',)][seed]
            assert v['requests'] == base['requests']
            assert v['within_slo'] - base['within_slo'] == v['delta_slo']
            assert abs(base['base_busy_s'] - v['base_busy_s'] - v['saved_s']) < 1e-5
            if key[0] == 'no_fit':
                assert v['occupied_s'] == v['saved_s'] == v['delay_gpu_s'] == v['delta_slo'] == 0
            if key[0] == 'no_host' and key[2].endswith('_kv'):
                assert v == groups[key[:2] + (key[2][:-3],)][seed]
        values = list(by_seed.values())
        net = [s['net_gpu_s'] for s in values]
        summary.append(
            [
                *key,
                *[median(s[k] for s in values) for k in v],
                min(net),
                max(net),
                sum(x > 0 for x in net),
                sum(s['delay_gpu_s'] > 1e-5 for s in values),
                sum(s['full_cost_net_s'] > 0 for s in values),
            ]
        )
    table(
        dest / 'summary.csv',
        'mode load policy ' + ' '.join(v) + ' net_min net_max positive delayed full_positive',
        summary,
    )
    contrasts = [
        ('guard', 'age'),
        ('guard', 'floor'),
        ('guard', 'react'),
        ('guard', 'guard_history'),
        ('guard', 'lend'),
        ('guard_kv', 'guard'),
        ('guard_oracle', 'guard'),
        ('demand', 'guard'),
        ('budget', 'guard'),
        ('budget', 'budget_age'),
        ('budget8', 'budget'),
        ('budget_kv', 'budget'),
    ]
    pairs = []
    for mode, load in sorted({k[:2] for k in groups}):
        for a, b in contrasts:

            def diff(k):
                return [groups[mode, load, a][i][k] - groups[mode, load, b][i][k] for i in SEEDS]

            net = diff('net_gpu_s')
            pairs.append(
                [
                    mode,
                    load,
                    a,
                    b,
                    min(net),
                    median(net),
                    max(net),
                    sum(x > 0 for x in net),
                    sum(x < 0 for x in net),
                    *[
                        median(diff(k))
                        for k in (
                            'delay_gpu_s',
                            'saved_s',
                            'occupied_s',
                            'slo_pp',
                            'delta_slo',
                            'p99_ttft',
                            'p99_e2e',
                            'worse_100ms',
                        )
                    ],
                ]
            )
    table(
        dest / 'paired.csv',
        'mode load a b min_net_s median_net_s max_net_s wins losses delay_s saved_s occupied_s slo_pp delta_slo p99_ttft p99_e2e worse_100ms',
        pairs,
    )
    print(
        'checked',
        len(summary),
        'scenario/arm groups,',
        len(pairs),
        'paired contrasts,',
        len(SEEDS),
        'seeds each',
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--cache', type=Path, help='verify/download original public inputs in this directory'
    )
    p.add_argument(
        '--output',
        type=Path,
        help='keep results in a new directory instead of comparing to the snapshot',
    )
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError('enable Python assertions')
    with TemporaryDirectory() as tmp:
        dest = Path(tmp)
        gaps(dest)
        slack(dest)
        inputs = ['conv.csv', 'code.csv', 'timing.csv']
        refs = ['clients.csv', 'switches.csv']
        files = ['runs.csv', 'summary.csv', 'paired.csv', 'windows.csv']
        if a.cache:
            azure(a.cache, dest)
            timing(a.cache, dest)
            measured(a.cache, dest)
            files += inputs + refs
        else:
            for name in inputs:
                shutil.copyfile(ROOT / name, dest / name)
        env = dict(os.environ, GO111MODULE='off', GOMAXPROCS='4')
        exe = dest / 'replay'
        for cmd in (
            ['go', 'test', '-count=1', '.'],
            ['go', 'vet', '.'],
            ['go', 'build', '-o', str(exe), '.'],
        ):
            subprocess.run(cmd, cwd=ROOT / 'engine', env=env, check=True)
        subprocess.run([str(exe), str(dest), str(dest / 'runs.csv')], env=env, check=True)
        report(dest)
        if a.output:
            a.output.mkdir(parents=True)
            for name in files:
                shutil.copyfile(dest / name, a.output / name)
        else:
            for name in files:
                if (dest / name).read_bytes() != (ROOT / name).read_bytes():
                    raise ValueError('differs: ' + name)
            print('byte-identical', ', '.join(files))


if __name__ == '__main__':
    main()
