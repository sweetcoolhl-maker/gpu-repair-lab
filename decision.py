"""Counterfactual victim choice using measured masks, not a Kueue implementation."""

import csv
from itertools import product
from collections import Counter

JOBS = range(3)


def pick(values):
    return min(JOBS, key=lambda i: (values[i], i))


def bounded(lower, upper, query):
    """Query only candidates that can change the winner. One immutable epoch per decision."""
    lo = list(lower)
    hi = list(upper)
    probes = 0
    while True:
        best = pick(lo)
        if all((hi[best], best) <= (lo[i], i) for i in JOBS if i != best):
            return best, probes
        assert lo[best] < hi[best]
        v = query(best)
        assert lo[best] <= v <= hi[best]
        lo[best] = hi[best] = v
        probes += 1


def run(out):
    with (out / 'gloo.csv').open() as f:
        results = {
            (r['policy'], int(r['mask'])): (int(r['found']), int(r['loaded']))
            for r in csv.DictReader(f)
        }

    def cost(masks, policy, a):
        return tuple(a[i] + 10 - results[policy, m][1] for i, m in enumerate(masks))

    def global_bound(masks, a):
        return tuple(a[i] + 3 * int(results['fixed', m][0] != 10) for i, m in enumerate(masks))

    with (out / 'decisions.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(
            'policy ages universe cases progress_excess save_excess global_excess queries q0 q1 q2 q3 late_events late_win late_tie late_loss late_saved late_regret'.split()
        )
        for policy in ('fixed', 'match', 'writer'):
            for ages in ((1, 2, 3), (1, 4, 7)):
                upper = tuple(a + 3 for a in ages)
                for name, choices in [('clean', [0]), ('one', [1, 2, 4, 8]), ('stress', range(16))]:
                    totals = Counter()
                    for masks in product(choices, repeat=3):
                        lower = global_bound(masks, ages)
                        actual = cost(masks, policy, ages)
                        # Lazy policy only gets a lookup on demand. The oracle sees all outcomes.
                        idx, q = bounded(
                            lower, lower if policy == 'writer' else upper, actual.__getitem__
                        )
                        assert idx == pick(actual)
                        if policy == 'writer':
                            assert lower == actual
                        totals['n'] += 1
                        totals['probes'] += q
                        totals[q] += 1
                        # All 6 permutations of asynchronous heartbeat order. Each job wins twice.
                        totals['progress'] += sum(x - actual[idx] for x in actual)
                        totals['save'] += actual[pick(ages)] - actual[idx]
                        totals['global'] += actual[pick(lower)] - actual[idx]
                        # Every one-more-live-holder loss, conditioned on this exact snapshot.
                        for i, m in enumerate(masks):
                            for bit in (1, 2, 4, 8):
                                if m & bit:
                                    continue
                                after = list(masks)
                                after[i] |= bit
                                true = cost(after, policy, ages)
                                saved = true[pick(lower)] - true[idx]
                                totals['events'] += 1
                                totals['late_saved'] += saved
                                totals['late_regret'] += true[idx] - min(true)
                                totals['win' if saved > 0 else 'loss' if saved < 0 else 'tie'] += 1
                    w.writerow(
                        [
                            policy,
                            '-'.join(map(str, ages)),
                            name,
                            totals['n'],
                            totals['progress'] / 3,
                            totals['save'],
                            totals['global'],
                            totals['probes'],
                            *[totals[i] for i in range(4)],
                            *[
                                totals[k]
                                for k in ('events', 'win', 'tie', 'loss', 'late_saved', 'late_regret')
                            ],
                        ]
                    )
