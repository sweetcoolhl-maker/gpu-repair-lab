"""Paired analysis. Rebuild to a temporary directory unless --out is explicit."""

import asyncio
import argparse
import math
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import mean
from .fresh import evaluate
from .upstream import load, CACHE
from .replay import run, save, segments, condition, one, LOCAL, RETRIES, CASES

RESULTS = Path(__file__).resolve().parent / 'results'
FIELDS = [
    'offered',
    'completed',
    'failed',
    'ttft_ok',
    'late_admits',
    'rejected',
    'retries',
    'recovered',
    'acks',
    'after_drain',
    'unreachable',
]


def reduce(rows):
    times = sorted(r['drained_ms'] for r in rows)
    m = {k: sum(r[k] for r in rows) for k in FIELDS}
    assert m['completed'] + m['failed'] == m['offered']
    return dict(
        trials=len(rows),
        **m,
        mean_ttft_ms=(
            round(sum(r['ttft_sum_ms'] for r in rows) / m['completed'], 2) if m['completed'] else ''
        ),
        mean_closed_ms=round(mean(r['closed_ms'] for r in rows), 2),
        mean_drained_ms=round(mean(times), 2),
        p95_drained_ms=times[math.ceil(0.95 * len(times)) - 1],
        by_1s=sum(t <= 1000 for t in times),
        by_5s=sum(t <= 5000 for t in times),
    )


def analyze(rows, folder):
    groups = defaultdict(list)
    for r in rows:
        groups[r['split'], r['regime'], r['retry'], r['policy']].append(r)
    agg = {k: reduce(v) for k, v in groups.items()}
    save(
        folder,
        'metrics',
        [dict(split=s, regime=n, retry=a, policy=p, **m) for (s, n, a, p), m in sorted(agg.items())],
    )
    comparisons = []
    for n in CASES:
        for a in RETRIES:

            def pick(s):
                ref = agg[s, n, a, 'receipt']

                def key(p):
                    m = agg[s, n, a, p]
                    return (m['mean_drained_ms'], m['failed'], m['retries'], p)

                return min(
                    (
                        p
                        for p in LOCAL + ['calibrated']
                        if agg[s, n, a, p]['failed'] <= ref['failed']
                        and agg[s, n, a, p]['ttft_ok'] >= ref['ttft_ok']
                    ),
                    key=key,
                    default=None,
                )

            for arm, p in [
                ('default', 'fixed5000'),
                ('immediate', 'fixed0'),
                ('fit', pick('fit')),
                ('hindsight', pick('test')),
            ]:
                if p is None:
                    continue
                local = groups['test', n, a, p]
                extra = groups['test', n, a, 'receipt']
                diff = []
                for x, y in zip(local, extra, strict=True):
                    assert all(x[k] == y[k] for k in ('trace', 'segment', 'watch_ms', 'offered'))
                    diff.append(x['drained_ms'] - y['drained_ms'])
                b, c = reduce(local), reduce(extra)
                comparisons.append(
                    dict(
                        regime=n,
                        retry=a,
                        baseline=arm,
                        policy=p,
                        local_ms=b['mean_drained_ms'],
                        receipt_ms=c['mean_drained_ms'],
                        saved_ms=round(mean(diff), 2),
                        wins=sum(d > 0 for d in diff),
                        ties=diff.count(0),
                        losses=sum(d < 0 for d in diff),
                        local_failed=b['failed'],
                        receipt_failed=c['failed'],
                        local_ttft_ok=b['ttft_ok'],
                        receipt_ttft_ok=c['ttft_ok'],
                        local_retries=b['retries'],
                        receipt_retries=c['retries'],
                    )
                )
    save(folder, 'pairs', comparisons)


def boundaries(workload, offset):
    """Hindsight grid for mixed. Admission is a prefix until the first rejection."""
    fixed = {0}
    quiet = {1}
    for i, w in workload:
        lag = condition('mixed', i + offset).cutoff
        hits = []
        for j, (t, _, _) in enumerate(w):
            fe = (j + i) % 2
            if (j // 2 + i) % 2 == 0 and t < (lag if fe else 12):
                at = t + (8 if fe else 3)
                if at >= 0:
                    hits.append(at)
        prev = longest = 0
        for t in sorted(hits):
            longest = max(longest, t - prev)
            fixed.add(t + 1)
            quiet.add(longest + 1)
            prev = t
    return [f'fixed{x}' for x in sorted(fixed)] + [f'quiet{x}' for x in sorted(quiet)]


async def sensitivity(native, folder):
    jobs = [(i, w) for t in ('conv', 'code') for i, w in enumerate(segments(t)) if i >= 24]
    out = []
    for offset in range(6):
        for retry in RETRIES:
            for policy in sorted(
                set(LOCAL + ['receipt', 'watch', 'receipt_quiet1500'] + boundaries(jobs, offset))
            ):
                sample = [
                    await one(native, condition('mixed', i + offset), w, i, policy, retry)
                    for i, w in jobs
                ]
                out.append(dict(lag_rotation=offset, retry=retry, policy=policy, **reduce(sample)))
    save(folder, 'rotation', out)
    outcomes = []
    for regime in ('mixed', 'partition', 'flight', 'lost_ack'):
        for retry in ('once', 'avoid'):
            for p in (LOCAL if regime == 'mixed' else ['fixed0', 'fixed3360', 'fixed5000']) + [
                'receipt',
                'receipt500',
            ]:
                for event, extra in [
                    ('alive', None),
                    ('refused', 0),
                    ('plus250', 250),
                    ('plus1000', 1000),
                    ('plus1500', 1500),
                    ('plus1900', 1900),
                    ('timeout', 2000),
                    ('fatal', -1),
                ]:
                    sample = [
                        await one(native, condition(regime, i), w, i, p, retry, extra) for i, w in jobs
                    ]
                    outcomes.append(
                        dict(regime=regime, retry=retry, policy=p, exit_case=event, **reduce(sample))
                    )
    save(folder, 'exit', outcomes)
    return len(out) * len(jobs), len(outcomes) * len(jobs)


async def study(cache, folder):
    folder.mkdir(parents=True, exist_ok=True)
    with load(cache) as native:
        rows = await run(native, folder)
        analyze(rows, folder)
        original = native.monotonic
        try:
            n = await sensitivity(native, folder)
            print(await evaluate(native, folder, reduce), 'validation runs')
        finally:
            native.monotonic = original
    print(len(rows), 'policy runs plus', n[0], 'lag-rotation and', n[1], 'retirement checks')
    return [
        'runs',
        'metrics',
        'pairs',
        'rotation',
        'exit',
        'fresh',
        'validation',
        'hindsight',
        'deadlines',
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = args.out or Path(tmp)
        files = asyncio.run(study(args.cache, folder))
        if not args.out:
            for name in files:
                p = name + '.csv'
                if (folder / p).read_bytes() != (RESULTS / p).read_bytes():
                    raise ValueError(p)
            print('deterministic replay verified')


if __name__ == '__main__':
    main()
