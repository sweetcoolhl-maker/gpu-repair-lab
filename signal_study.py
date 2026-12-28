"""Rebuild scheduler information tests. Offline by default. See SIGNALS.md."""

import argparse
import csv
from pathlib import Path
import tempfile
import numpy as np
import signal_trace as trace
import signal_model as model
import signal_replay as sim

ROOT = Path(__file__).resolve().parent / 'signals'
PRICES = (0, 0.001, 0.003, 0.01, 0.1, 1)
CAPS = (16, 64, 256, 0)


def render(v):
    if isinstance(v, (float, np.floating)):
        return f'{float(v)+0.:.8f}'
    return v


def write(dest, header, data):
    with dest.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(header.split())
        w.writerows([render(v) for v in row] for row in data)


def evaluate(rows, ids, delay, tag, probs, seconds):
    out = []
    timeline = sim.events(rows, ids, delay)
    present = sum(rows[i].gap < trace.TTL for i in ids)
    gpu = sum(rows[i].gpus for i in ids if rows[i].gap < trace.TTL)
    keys = 'grants full reviews queries drop peak covered gpu_hits host_hits gib_s net net_paid'.split()
    for q in PRICES:
        keep = {k: sim.choices(rows, ids, delay, k, probs, seconds, q) for k in sim.POLICIES}
        query = sim.queries(probs, seconds, delay, q)
        for cap in CAPS:
            hits = {k: set() for k in keep}
            runs = {
                k: sim.replay(rows, timeline, delay, k, grant, cap, q, hits[k], query)
                for k, grant in keep.items()
            }

            def size(g):
                return sum(rows[i].gpus for i in g)

            for k, v in runs.items():
                gains = size(hits[k] - hits['local'])
                lost = size(hits['local'] - hits[k])
                assert gains - lost == v['gpu_hits'] - runs['local']['gpu_hits']
                out.append(
                    [
                        tag,
                        delay,
                        cap,
                        q,
                        k,
                        len(ids),
                        present,
                        gpu,
                        *(v[key] for key in keys),
                        v['net'] - runs['local']['net'],
                        v['net_paid'] - runs['local']['net'],
                        v['net'] - runs['node']['net'],
                        v['net'] - runs['hold']['net'],
                        gains,
                        lost,
                        v['gib_s'] - runs['local']['gib_s'],
                        v['net_paid'] - runs['select_node']['net_paid'],
                    ]
                )
    return out


def paired(rows, ids, delay, tag, probs, seconds):
    # With unlimited capacity the pre-review cost cancels. At finite capacity
    # one admission can affect a later job, so these intervals do not apply.
    groups = [rows[i].group for i in ids]
    for q in PRICES:
        query = sim.queries(probs, seconds, delay, q)
        fees = {}
        vals = {}
        for k in (*model.MODELS, *sim.SELECTIVE):
            choose = sim.choices(rows, ids, delay, k, probs, seconds, q)
            vals[k] = np.array(
                [
                    (
                        rows[i].gpus
                        * (sim.GAIN * q * (rows[i].gap < trace.TTL) - (rows[i].gap - delay) / 3600)
                        if i in choose
                        else 0
                    )
                    for i in ids
                ]
            )
            fees[k] = np.array(
                [
                    (
                        sim.TAX
                        if (k in sim.SELECTIVE and i in query)
                        or (k in model.MODELS and k != 'local' and rows[i].gap > delay)
                        else 0
                    )
                    for i in ids
                ]
            )
        for k, b in [
            ('node', 'local'),
            ('both', 'local'),
            ('both', 'node'),
            ('select', 'local'),
            ('select', 'select_node'),
            ('select_cluster', 'local'),
            ('select', 'select_lag'),
        ]:
            diff = vals[k] - vals[b]
            paid = diff - fees[k] + fees[b]
            yield [
                tag,
                delay,
                q,
                k,
                b,
                len(ids),
                len(set(groups)),
                *model.clustered(diff, groups),
                *model.clustered(paid, groups),
            ]


def build(source, dest):
    rows, obs, stats = trace.read_rows(source)
    scores = []
    policies = []
    predictions = []
    summary = []
    deltas = []
    for d in trace.DELAYS:
        for b in (0, 1):
            ids = [i for i, x in enumerate(rows) if x.gap > d and obs[d][i][0].reuse == b]
            summary.append(
                [
                    d,
                    b,
                    len(ids),
                    sum(rows[i].gap < trace.TTL for i in ids),
                    sum(rows[i].all_hosts for i in ids),
                ]
            )
    for tag in (60, 80):
        cut = stats['trace_seconds'] * tag // 100
        tr, te = model.split(rows, cut)
        for d in trace.DELAYS:
            sc, p, mean = model.forecast(rows, obs[d], tr, te, d, tag)
            scores.extend(sc)
            if tag == 60 and d in (30, 180):
                for i in p['local']:
                    predictions.append([i, d, mean, *(p[k][i] for k in model.MODELS)])
            deltas.extend(paired(rows, te, d, tag, p, mean))
            policies.extend(evaluate(rows, te, d, tag, p, mean))
    write(
        dest / 'paired.csv',
        'cut delay q policy base n jobs free_mean lo hi paid_mean paid_lo paid_hi',
        deltas,
    )
    write(dest / 'activity.csv', 'delay reuse eligible starts all_hosts', summary)
    write(
        dest / 'scores.csv',
        'cut delay target model train test jobs events reuse mean_p brier delta lo hi',
        scores,
    )
    write(dest / 'predictions.csv', 'index delay mean_time ' + ' '.join(model.MODELS), predictions)
    write(
        dest / 'policy.csv',
        'cut delay cap q rule n opportunities gpu_opportunities grants full reviews queries drop peak covered '
        'gpu_hits host_hits gib_s net net_paid vs_local paid_vs_local vs_node vs_hold gained_gpu lost_gpu delta_gib_s paid_vs_select_node',
        policies,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--trace-cache', type=Path, help='Check pinned Philly log or download archive (~1 GiB)'
    )
    p.add_argument(
        '--output', type=Path, help='Write result files here instead of verifying published files'
    )
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as t:
        dest = args.output or Path(t)
        dest.mkdir(exist_ok=True, parents=True)
        source = ROOT
        if args.trace_cache:
            trace.extract(trace.read_log(args.trace_cache), dest)
            source = dest
        build(source, dest)
        if not args.output:
            paths = sorted(dest.iterdir())
            for f in paths:
                if f.read_bytes() != (ROOT / f.name).read_bytes():
                    raise ValueError(f.name)
            print('reproduced', len(paths), 'scheduler information files')


if __name__ == '__main__':
    main()
