"""Enumerate candidate failures before deciding. Compare against independently loaded Gloo outcomes."""

import csv
from collections import Counter
from itertools import product, combinations
from placement import options, choose, domains

OLD = ((0, 1), (2, 3))
NEW = ((0, 2), (1, 3))
JOBS = range(3)


def predict(mask, policy):
    lost = {i for i in range(4) if mask >> i & 1}
    inv = [set() if i in lost else g for i, g in enumerate(domains(OLD))]
    read = OLD if policy == 'writer' else NEW
    mode = 'minimum' if policy == 'match' else 'fixed'
    return 0 if choose(options(read, inv, lost), mode) else 3


def variants(masks, n):
    alive = [(i, bit) for i, m in enumerate(masks) for bit in (1, 2, 4, 8) if not m & bit]
    for losses in combinations(alive, n):
        v = list(masks)
        for i, bit in losses:
            v[i] |= bit
        yield v


def envelope(table, mask):
    """Replay penalty range for no loss or one additional local holder loss."""
    possible = [table[mask]] + [table[mask | b] for b in (1, 2, 4, 8) if not mask & b]
    return min(possible), max(possible)


def can_switch(now, ranges, candidate, ref):
    """One fault changes at most one job. Equality after the fault is allowed."""
    return (
        now[candidate] < now[ref]
        and ranges[candidate][1] <= now[ref]
        and now[candidate] <= ranges[ref][0]
    )


def run(out):
    with (out / 'gloo.csv').open() as f:
        measured = {(r['policy'], int(r['mask'])): int(r['replay_steps']) for r in csv.DictReader(f)}
    with (out / 'guard.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow('policy reference horizon method comparisons wins ties losses saved_steps'.split())
        for policy in ('fixed', 'match', 'writer'):
            age = (1, 2, 3)
            penalty = [predict(m, policy) for m in range(16)]
            assert all(v == measured[policy, m] for m, v in enumerate(penalty))

            def estimate(s):
                return [age[i] + penalty[m] for i, m in enumerate(s)]

            predict_writer = [predict(m, 'writer') for m in range(16)]
            limits = [envelope(penalty, m) for m in range(16)]
            counts = Counter()
            for masks in product(range(16), repeat=3):
                now = estimate(masks)
                exact = min(JOBS, key=now.__getitem__)
                by_global = min(JOBS, key=lambda i: age[i] + predict_writer[masks[i]])
                risks = [estimate(m) for m in variants(masks, 1)]
                ranges = [tuple(age[i] + v for v in limits[m]) for i, m in enumerate(masks)]
                choices = []
                for name, ref in [('save', 0), ('global', by_global)]:
                    candidates = [i for i in JOBS if can_switch(now, ranges, i, ref)]
                    # Independently check the compact test against every whole-system event.
                    assert candidates == [
                        i for i in JOBS if now[i] < now[ref] and all(d[i] <= d[ref] for d in risks)
                    ]
                    safe = min(candidates, key=now.__getitem__, default=ref)
                    choices.extend([(name, ref, 'fresh', exact), (name, ref, 'guard', safe)])
                for n in range(3):
                    for after in variants(masks, n):
                        truth = [age[i] + measured[policy, m] for i, m in enumerate(after)]
                        for name, ref, method, pick in choices:
                            diff = truth[ref] - truth[pick]
                            key = (name, n, method)
                            counts[key, 'n'] += 1
                            counts[key, 'win' if diff > 0 else 'loss' if diff < 0 else 'tie'] += 1
                            counts[key, 'net'] += diff
                            if method == 'guard' and n <= 1:
                                assert diff >= 0
            for key in product(('save', 'global'), range(3), ('fresh', 'guard')):
                w.writerow(
                    [policy, *key, *[counts[key, s] for s in ('n', 'win', 'tie', 'loss', 'net')]]
                )
