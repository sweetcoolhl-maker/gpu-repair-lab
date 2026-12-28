"""Audit recorded decisions offline and optionally verify original sources."""

import argparse
from collections import defaultdict
import csv
from itertools import permutations, product
from math import ceil
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from .ray_trial import ARMS, FAULTS, FIELDS, write
from .logs import measurements
from .upstream import bind, sources
from .protocol import Slot

HERE = Path(__file__).resolve().parent / 'results'


def read(loc, name):
    with (loc / name).open() as f:
        return list(csv.DictReader(f))


def schedules(dest):
    # All interleavings of two rank checks, a commit and independent wake(s).
    # The first read-to-commit window is protected only in the serialized arm.
    rows = []
    key = (7, 1)
    for n in (0, 1, 2):
        actions = ('r0', 'r1', 'commit') + tuple('w' + str(i) for i in range(n))
        for order in permutations(actions):
            if order.index('commit') < max(order.index('r0'), order.index('r1')):
                continue
            for mode in ('snapshot', 'serialized', 'claim', 'bypass'):
                slots = [Slot(7, True, True, 0, True) for _ in range(2)]
                ready = []
                blocked = 0
                for act in order:
                    if act == 'commit':
                        break
                    s = slots[int(act[1])]
                    if act.startswith('r'):
                        ready.append(s.prepare(key) if mode in ('claim', 'bypass') else s.eligible(key))
                    elif (mode == 'serialized' and ready) or (mode != 'bypass' and not s.can_wake(7)):
                        blocked += 1
                    else:
                        s.free = False
                permit = all(ready)
                safe = permit and all(s.free for s in slots)
                rows.append(
                    [
                        n,
                        '-'.join(order),
                        mode,
                        int(permit),
                        int(permit and not safe),
                        int(safe),
                        blocked,
                    ]
                )
    write(dest / 'orders.csv', 'writers order policy permit unsafe safe blocked'.split(), rows)


def percent(values, pct):
    return sorted(values)[ceil(len(values) * pct / 100) - 1]


def analyze(src, dest, events=None):
    schedules(dest)
    records = read(events or src, 'ray.csv')
    groups = defaultdict(list)
    assert len(records) == 630
    assert {(x['layout'], int(x['trial']), x['fault'], x['policy']) for x in records} == set(
        product(('split', 'nested'), range(5), FAULTS, ARMS)
    )
    for x in records:
        a, f = x['policy'], x['fault']
        y = {k: int(x[k]) for k in FIELDS[4:]}
        assert y['permit'] == y['trained'] + y['unsafe']
        assert y['permit'] + y['unknown'] + y['route_before'] == 1
        assert y['late_sleep'] <= y['route_before']
        if a in ('inspect', 'claim', 'on_ok'):
            assert not y['unsafe'] and not y['late_sleep']
        if f == 'clean':
            assert y['trained']
        groups[a, f].append(y)
    rows = []
    for mode in ARMS:
        for f in FAULTS:
            group = groups[mode, f]
            if mode == 'claim':
                assert group == [dict(x, calls=g['calls']) for x, g in zip(groups['inspect', f], group)]
            rows.append([mode, f, len(group), *[sum(r[k] for r in group) for k in FIELDS[4:]]])
    write(dest / 'faults.csv', ['policy', 'fault', 'n'] + FIELDS[4:], rows)
    clock = read(src, 'latency.csv')
    assert len(clock) == 1500
    index = {(x['fault'], x['policy'], int(x['trial'])): x for x in clock}
    assert len(index) == len(clock)
    latency = []
    deltas = []
    for fault in ('clean', 'disabled'):

        def get(policy, metric):
            return [int(index[fault, policy, i][metric]) for i in range(250)]

        for policy in ('snapshot', 'inspect', 'claim'):
            assert set(get(policy, 'permit')) == {int(fault == 'clean')}
            raw = get(policy, 'elapsed_us')
            settled = get(policy, 'settled_us')
            assert all(0 <= x <= y for x, y in zip(raw, settled))
            latency.append(
                [
                    fault,
                    policy,
                    len(raw),
                    median(raw),
                    percent(raw, 95),
                    percent(raw, 99),
                    max(raw),
                    median(settled),
                    percent(settled, 95),
                    median(get(policy, 'calls')),
                    sum(x > 1000 for x in raw),
                    sum(x > 2000 for x in raw),
                ]
            )
        for other in ('inspect', 'snapshot'):
            for metric in ('elapsed_us', 'settled_us'):
                diffs = [x - y for x, y in zip(get('claim', metric), get(other, metric))]
                deltas.append(
                    [
                        fault,
                        other,
                        metric,
                        median(diffs),
                        sum(x < 0 for x in diffs),
                        sum(x > 0 for x in diffs),
                    ]
                )
    write(
        dest / 'cost.csv',
        'fault policy n p50_us p95_us p99_us max_us settled_p50_us settled_p95_us calls over_1ms over_2ms'.split(),
        latency,
    )
    write(
        dest / 'pairs.csv',
        'fault comparison metric claim_minus_other_median_us claim_faster claim_slower'.split(),
        deltas,
    )
    trials = read(src, 'timers.csv')
    assert len(trials) == 160 and {
        (int(x['trial']), x['fault'], int(x['margin_us']), int(x['stall'])) for x in trials
    } == set(product(range(20), ('before_prepare', 'after_prepare'), (0, 2000), (0, 1)))
    timer = []
    for stall, margin in product((0, 1), (0, 2000)):
        group = [x for x in trials if int(x['margin_us']) == margin and int(x['stall']) == stall]
        assert all(
            [int(x[k]) for k in ('budget_us', 'permit', 'revived', 'fresh_ok')] == [20000, 0, 0, 1]
            for x in group
        )
        raw = [int(x['elapsed_us']) for x in group]
        timer.append(
            [
                stall,
                margin,
                len(group),
                median(raw),
                percent(raw, 95),
                max(raw),
                sum(x > 20000 for x in raw),
            ]
        )
    write(dest / 'deadline.csv', 'stall margin_us n median_us p95_us max_us late'.split(), timer)
    print('checked', len(records), 'fault rows,', len(clock), 'decisions and', len(trials), 'timeouts')


def stability(dest):
    summaries = {k: [] for k in ['cost', 'pairs', 'deadline']}
    for number in (1, 2, 3):
        with TemporaryDirectory() as tmp:
            loc = Path(tmp)
            if number == 1:
                loc = dest
            else:
                analyze(HERE / ('repeat' + str(number)), loc, events=HERE)
            for key in summaries:
                for row in read(loc, key + '.csv'):
                    summaries[key].append(dict(run=number, **row))
    for k, rows in summaries.items():
        write(dest / ('all_' + k + '.csv'), list(rows[0]), [list(x.values()) for x in rows])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache', type=Path)
    p.add_argument(
        '--live', type=Path, help='check new defaults from ray_trial against stored event outcomes'
    )
    p.add_argument('--output', type=Path, help='write summaries to a new directory')
    args = p.parse_args()
    if not __debug__:
        raise ValueError('requires assertions')
    with TemporaryDirectory() as tmp:
        dest = args.output or Path(tmp)
        if args.output:
            dest.mkdir(parents=True)
        if args.cache:
            for version in ('base', 'patch'):
                bind(sources(args.cache, version), version)
            measurements(args.cache, dest)
        if args.live and (args.live / 'ray.csv').read_bytes() != (HERE / 'ray.csv').read_bytes():
            raise ValueError('new event outcomes differ')
        analyze(args.live or HERE, dest)
        if not args.live:
            stability(dest)
        if not args.output:
            for path in dest.glob('*.csv'):
                if args.live and path.stem in ('cost', 'pairs', 'deadline'):
                    continue
                if path.read_bytes() != (HERE / path.name).read_bytes():
                    raise ValueError(path.name)
            print('matched deterministic tables')
        for path in ('cost.csv', 'deadline.csv'):
            print((dest / path).read_text().strip())


if __name__ == '__main__':
    main()
