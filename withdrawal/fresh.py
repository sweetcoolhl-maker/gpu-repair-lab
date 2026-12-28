"""Disjoint later validation of a fixed policy set. See WITHDRAWAL_PROTOCOL.md."""

import random
from dataclasses import replace
from statistics import mean
from .replay import arrivals, condition, one, RETRIES, save

ARMS = [
    'fixed0',
    'quiet1500',
    'fixed3360',
    'fixed5000',
    'watch',
    'receipt',
    'receipt3360',
    'receipt_quiet1500',
]
MODES = ['mixed', 'lost_mixed', 'partition', 'shift', 'slow_ack']


def jobs():
    rng = random.Random(19705)
    for trace in ('conv', 'code'):
        data = arrivals(trace)
        lags = list(range(6)) * 16
        rng.shuffle(lags)
        centers = [int((i + 0.5) * data[-1][0] / 48) for i in range(48)]
        starts = [t + d for t in centers for d in (-20000, 20000)]
        all_origins = sorted(centers + starts)
        assert min(b - a for a, b in zip(all_origins, all_origins[1:])) >= 7000
        for i, origin in enumerate(starts):
            work = [(t - origin, p, d) for t, p, d in data if -1000 <= t - origin < 6000]
            yield trace, i, origin, work, lags[i], rng.randrange(4)


async def evaluate(native, folder, summarize):
    oracle = []
    rates = []
    runs = []
    aggregates = []
    group = list(jobs())
    for name in MODES:
        for retry in RETRIES:
            paired = {p: [] for p in ARMS}
            for trace, i, origin, work, lag, phase in group:
                case = condition(name, lag)
                if name == 'shift' and case.cutoff == 3350:
                    case = replace(case, cutoff=4800)
                for p in ARMS:
                    r = await one(native, case, work, phase, p, retry)
                    paired[p].append(r)
                    runs.append(
                        dict(
                            regime=name,
                            retry=retry,
                            trace=trace,
                            segment=i,
                            origin_ms=origin,
                            watch_ms=case.cutoff,
                            phase=phase,
                            policy=p,
                            **r
                        )
                    )
            if retry == 'none' and name in ('mixed', 'shift'):
                # Post hoc lower envelope for one fixed or quiet timer. No loss or saturation
                # before a cutoff in these arms. A single earlier rejection would be a failure.
                ref = paired['fixed5000']
                assert all(r['failed'] == 0 for r in ref)
                for label, column in [('fixed', 'last_arrival_ms'), ('quiet', 'max_gap_ms')]:
                    policy = label + str(max(r[column] for r in ref) + 1)
                    sample = []
                    for _, _, _, work, lag, phase in group:
                        case = condition(name, lag)
                        if name == 'shift' and case.cutoff == 3350:
                            case = replace(case, cutoff=4800)
                        sample.append(await one(native, case, work, phase, policy, 'none'))
                    assert all(r['failed'] == 0 for r in sample)
                    oracle.append(dict(regime=name, policy=policy, **summarize(sample)))
                for p, records in paired.items():
                    for overhead in (0, 250, 1000, 2000):
                        for deadline in (1000, 2000, 3000, 5000, 8000):
                            rates.append(
                                dict(
                                    regime=name,
                                    policy=p,
                                    extra_ms=overhead,
                                    deadline_ms=deadline,
                                    windows=len(records),
                                    by_deadline=sum(
                                        r['drained_ms'] + overhead <= deadline for r in records
                                    ),
                                    failures=sum(r['failed'] for r in records),
                                )
                            )
            for p, rows in paired.items():
                delta = [
                    a['drained_ms'] - b['drained_ms']
                    for a, b in zip(rows, paired['receipt'], strict=True)
                ]
                aggregates.append(
                    dict(
                        regime=name,
                        retry=retry,
                        policy=p,
                        **summarize(rows),
                        receipt_saves_ms=round(mean(delta), 2),
                        receipt_wins=sum(t > 0 for t in delta),
                        tied=delta.count(0),
                        receipt_losses=sum(t < 0 for t in delta)
                    )
                )
    save(folder, 'hindsight', oracle)
    save(folder, 'deadlines', rates)
    save(folder, 'fresh', runs)
    save(folder, 'validation', aggregates)
    return len(runs)
