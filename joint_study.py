"""Whole-study reproduction. No downloads by default. See JOINT_METHODS.md."""

import argparse
from dataclasses import astuple
from pathlib import Path
import tempfile
from statistics import median
from joint_fill import assign, evaluate, QUANTA
from joint_data import Candidate, read, ROOT, inputs, table, extract, benchmark, second_source
from joint_clock import frequency, probe_summary
from joint_sim import Case, requests, run, metric, deferred, opportunities, EPS

CASES = [
    Case('main'),
    Case('daos', 'daos'),
    Case('aistore', '8b'),
    Case('all', cohort='all'),
    Case('eight', cohort='eight'),
    Case('same_vc', domain='vc'),
    Case('isolated', domain='private'),
    Case('two', slots=2),
    Case('four', slots=4),
    Case('quarter', participation=0.25),
    Case('tenth', participation=0.1),
    Case('desync', jitter=30),
    Case('smaller', factor=0.5),
    Case('proportional', scaled=True),
    Case('collapse', penalty=0.15),
    Case('mixed', slots=2, domain='vc', participation=0.25, jitter=30),
    Case('long', '1t'),
    Case('v3_405', '405b'),
    Case('v3_70', '70b'),
]
RULES = ('fair', 'weighted', 'fifo', 'limit2', 'limit4', 'short', 'ticket')
SEEDS = (31, 59, 83, 127, 151, 193, 227, 263, 293, 337)


def holdback(stream, base, pending, tag, seed):
    original = sum((base[r.i][1] - r.time) * r.gpus for r in stream)
    for delay in (0, 0.25, 1, 5, 15):
        trial = deferred(stream, delay)
        if not delay:
            assert all(abs(trial[i][k] - base[i][k]) < EPS for i in base for k in (0, 1))
        metrics = metric(stream, trial, base)
        extra = metrics[-2] - original
        windows = sum(trial[r.i][0] > r.time + EPS for r in stream)
        same = opportunities(stream, trial, pending, same=True)
        general = opportunities(stream, trial, pending)
        # Extra dispatch cost propagates to later requests via the server.
        yield [
            tag,
            seed,
            delay,
            len(stream),
            windows,
            original,
            metrics[-1],
            extra,
            metrics[8],
            metrics[9],
            metrics[3],
            metrics[4],
            *same,
            *general,
            -extra,
            0.25 * metrics[-1] - extra,
            metrics[-1] - extra,
        ]


def robust(stream, plan, pool, choices, seed):
    # Find the most favorable day by perfect partial progress, remove it,
    # and replay the gate and pending snapshot again. A day is relative to
    # the start of the trace. Keep an out-of-period check as a separate slice.
    days = {}
    for r in stream:
        if r.i not in choices:
            continue
        day = int(r.time // 86400)
        days[day] = days.get(day, 0) + sum(
            min(pool[j].duration, plan[r.i][0] - r.time, pool[j].start - r.time) for j in choices[r.i]
        )
    top = max(days, key=days.get)
    for name, subset in [
        ('without_peak', [r for r in stream if r.time // 86400 != top]),
        ('last_third', [r for r in stream if r.time >= stream[-1].time * 2 / 3]),
    ]:
        control = deferred(subset, 0)
        selected = assign(subset, control, pool, False, seed)
        for delay in (1, 5):
            v = evaluate(subset, control, pool, selected, delay)
            yield [
                seed,
                top,
                days[top] / sum(days.values()),
                name,
                len(subset),
                delay,
                v[0],
                v[8],
                v[11],
                v[9],
            ]


def simulate(source, dest):
    clock, pending, durations = inputs(source)
    frequency(clock, dest)
    probe_summary(ROOT / 'probe.csv', dest)
    pool = [Candidate(*map(int, r)) for r in read(source / 'supply.csv')]
    checks = []
    fill = []
    grid = []
    handoff = []
    for case in CASES:
        for seed in SEEDS:
            stream = requests(clock, durations, case, seed)
            ref = run(stream, case, 'fair')
            base = metric(stream, ref, ref)[-2]
            for rule in RULES:
                plan = run(stream, case, rule) if rule != 'fair' else ref
                m = metric(stream, plan, ref)
                grid.append([case.name, seed, rule, *m, 100 * (1 - m[-2] / base)])
                if case.name == 'main' and seed == SEEDS[0] and rule == 'ticket':
                    log = [
                        [
                            x.i,
                            x.gpus,
                            x.demand,
                            ref[x.i][1] - x.time,
                            plan[x.i][0] - x.time,
                            plan[x.i][1] - x.time,
                        ]
                        for x in stream
                    ]
                    table(
                        dest / 'audit.csv',
                        'clock_index gpus solo_s fair_s ticket_queue_s ticket_s',
                        log,
                    )
                if (
                    case.name in ('main', 'aistore', 'daos', 'quarter', 'eight', 'proportional')
                    and rule == 'ticket'
                ):
                    handoff.extend(holdback(stream, plan, pending, case.name, seed))
                    for match in (False, True):
                        choices = assign(stream, plan, pool, match, seed)
                        if case.name == 'main' and not match:
                            checks.extend(robust(stream, plan, pool, choices, seed))
                        for delay in (0, 0.25, 1, 5, 15):
                            fill.append(
                                [
                                    case.name,
                                    seed,
                                    int(match),
                                    delay,
                                    *evaluate(stream, plan, pool, choices, delay),
                                ]
                            )
    table(dest / 'cases.csv', ' '.join(Case.__annotations__), [astuple(x) for x in CASES])
    table(
        dest / 'policies.csv',
        'case seed rule n slowed mean p95 p99 worst p99_slowdown worst_slowdown later_vs_fair '
        'longer_than_attempt total_stall_s gpu_s queue_gpu_s pct_less_vs_fair',
        grid,
    )
    table(
        dest / 'handoff.csv',
        'case seed dispatch_s n waits base_gpu_s slack_gpu_s extra_gpu_s later '
        'longer_than_attempt p95 p99 vc_windows vc_jobs vc_work vc_possible any_windows any_jobs any_work '
        'any_possible net_idle net_quarter net_perfect',
        handoff,
    )
    table(
        dest / 'fill.csv',
        'case seed same_vc delay windows attempted finished useful_s progress_s interrupted_s '
        'affected charge_s net_complete net_divisible ' + ' '.join('net_q' + str(q) for q in QUANTA),
        fill,
    )
    table(
        dest / 'robust.csv',
        'seed peak_day share slice n delay windows net_complete net_q5 net_divisible',
        checks,
    )
    summary = []
    for c in CASES:
        for rule in RULES:
            part = [x[3:] for x in grid if x[0] == c.name and x[2] == rule]
            cols = list(zip(*part))
            summary.append([c.name, rule, *[median(a) for a in cols], min(cols[-1]), max(cols[-1])])
    table(
        dest / 'summary.csv',
        'case rule n slowed mean p95 p99 worst p99_slowdown worst_slowdown later_vs_fair '
        'longer_than_attempt total_stall_s gpu_s queue_gpu_s pct_less_vs_fair min_pct max_pct',
        summary,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path)
    p.add_argument(
        '--trace-cache', type=Path, help='Path with pinned cluster_job_log, otherwise download ~1 GiB'
    )
    p.add_argument('--storage-cache', type=Path, help='Rebuild independent published benchmark samples')
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as t:
        dest = args.output or Path(t)
        dest.mkdir(exist_ok=True, parents=True)
        if bool(args.storage_cache) != bool(args.trace_cache):
            p.error('Supply both cache directories to rebuild inputs, or neither to use included CSVs.')
        if args.trace_cache:
            extract(args.trace_cache, dest)
            benchmark(args.storage_cache, dest)
            second_source(args.storage_cache, dest)
        simulate(dest if args.trace_cache else ROOT, dest)
        if not args.output:
            names = sorted(dest.iterdir())
            for f in names:
                if f.read_bytes() != (ROOT / f.name).read_bytes():
                    raise ValueError(f.name)
            print('reproduced', len(names), 'joint restore files')


if __name__ == '__main__':
    main()
