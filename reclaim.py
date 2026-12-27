"""Conditional gang reclaim. One equally sized full host per eligible victim."""

from itertools import combinations, product
import csv
import random
from statistics import mean
from collections import defaultdict


def needed(gang, ready_free, eligible):
    deficit = max(0, gang - ready_free)
    return deficit if deficit <= eligible else None


def value(subset, gang, delay, loss):
    return gang * max((delay[i] for i in subset), default=0) + sum(loss[i] for i in subset)


def candidates(k, delay, loss):
    # For a fixed cap on parallel release time choose the k cheapest eligible jobs.
    # The optimal set's last release is among these caps.
    for cap in sorted(set(delay)):
        allowed = sorted((loss[i], i) for i, t in enumerate(delay) if t <= cap)
        if len(allowed) >= k:
            yield tuple(sorted(i for _, i in allowed[:k]))


def upper_delta(chosen, ref, gang, low, high, loss):
    # Exact worst-case difference on a box. Shared victims have ONE release time.
    floor = max(low[j] for j in ref)
    worst = max(high[i] - max(floor, high[i] if i in ref else floor) for i in chosen)
    return gang * worst + sum(loss[i] for i in chosen) - sum(loss[j] for j in ref)


def policies(k, gang, ages, est, low, high, loss):
    if k is None or not k:
        return {}
    ids = range(len(ages))

    def rank(fn):
        return tuple(sorted(sorted(ids, key=fn)[:k]))

    options = list(candidates(k, est, loss))
    fast = options[0]
    joint = min(options, key=lambda s: value(s, gang, est, loss))
    # Only switch away from the fastest-cap baseline on a strict certificate.
    bound = upper_delta(joint, fast, gang, low, high, loss)
    additive = rank(lambda i: gang * est[i] + loss[i])
    versus_add = upper_delta(joint, additive, gang, low, high, loss)
    return {
        'youngest': rank(lambda i: ages[i]),
        'fast': fast,
        'additive': additive,
        'guard-add': joint if versus_add < 0 else additive,
        'joint': joint,
        'guard': joint if bound < 0 else fast,
    }


def tests():
    assert [needed(60, 60 - n, 3) for n in range(5)] == [0, 1, 2, 3, None]
    assert needed(60, 58, 1) is None  # another tenant or quarantined GPU cannot be taken
    assert not policies(None, 60, [], [], [], [], [])
    # A multi-victim comparison crosses a boundary that individual ranking misses.
    # Scoring victims independently double-charges simultaneous release.
    assert value((0, 1), 60, [5, 5, 0], [1, 1, 200]) < value((0, 2), 60, [5, 5, 0], [1, 1, 200])
    r = random.Random(911)
    for _ in range(1000):
        n = r.randrange(2, 7)
        k = r.randint(1, n)
        g = r.randint(1, 60)
        lo = [r.randrange(12) for i in range(n)]
        hi = [t + r.randrange(6) for t in lo]
        costs = [r.randint(0, 700) for i in range(n)]
        subsets = list(combinations(range(n), k))
        a, b = r.choice(subsets), r.choice(subsets)
        f = lambda s: value(s, g, hi, costs)
        assert min(map(f, candidates(k, hi, costs))) == min(map(f, subsets))
        corner = max(value(a, g, t, costs) - value(b, g, t, costs) for t in product(*zip(lo, hi)))
        assert upper_delta(a, b, g, lo, hi, costs) == corner
    print('1000 subset and interval checks passed')


def run(samples, out):
    tests()
    # All numbers below, except ages, are controlled interventions.
    settings = [
        ('exact', 60, 600),
        ('bounded', 60, 600),
        ('common', 60, 600),
        ('blind', 60, 600),
        ('broken', 60, 600),
        ('short', 60, 120),
        ('long', 60, 1800),
        ('small', 8, 600),
        ('equal', 60, 600),
        ('stale', 60, 600),
        ('mixed', 60, 600),
    ]
    with (out / 'reclaim.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(
            'setting hour deficit policy selected release lost restart total_host_seconds regret'.split()
        )
        for label, gang, period in settings:
            stats = {}
            by_day = defaultdict(list)
            for sample in samples:
                clock, *ages = sample
                rng = random.Random(clock + 785)
                est = [rng.randint(3, 27) for _ in ages]
                actual = [e + rng.randint(-3, 3) for e in est]
                radius = 3
                if label == 'exact':
                    est = actual
                    radius = 0
                elif label == 'common':
                    offset = rng.randint(-3, 3)
                    actual = [e + offset for e in est]
                elif label == 'blind':
                    est = [15] * 3
                    radius = 15
                elif label == 'broken':
                    actual = [rng.randint(0, 30) for _ in ages]
                elif label == 'equal':
                    actual = est = [15] * 3
                    radius = 0
                lo = [t - radius for t in est]
                hi = [t + radius for t in est]
                loss = [age % period + 60 for age in ages]
                # Age is observed. Periodic checkpoint phase, validity and costs are synthetic.
                predicted = loss[:]
                if label == 'stale':
                    i = rng.randrange(3)
                    if ages[i] >= period:
                        loss[i] += period
                elif label == 'mixed':
                    loss = [v - 60 + rng.choice((20, 60, 180)) for v in loss]
                    predicted = loss[:]
                for k in (1, 2):
                    choices = policies(k, gang, ages, est, lo, hi, predicted)
                    choices['recent'] = tuple(
                        sorted(sorted(range(3), key=lambda i: ages[i] % period)[:k])
                    )
                    choices['cheapest'] = tuple(
                        sorted(sorted(range(3), key=lambda i: predicted[i])[:k])
                    )
                    if label == 'stale':
                        # Protect against any one missed checkpoint among selected jobs.
                        j, b = choices['joint'], choices['additive']
                        pad = period if any(ages[i] >= period for i in set(j) - set(b)) else 0
                        choices['safe-add'] = (
                            j if upper_delta(j, b, gang, lo, hi, predicted) + pad < 0 else b
                        )
                    score = lambda s: value(s, gang, actual, loss)
                    opt = min(map(score, combinations(range(3), k)))
                    if label not in ('broken', 'stale'):
                        assert score(choices['guard-add']) <= score(choices['additive'])
                        assert score(choices['guard']) <= score(choices['fast'])
                    if label == 'stale':
                        assert score(choices['safe-add']) <= score(choices['additive'])
                    if label == 'exact':
                        assert score(choices['joint']) == opt
                    by_day[clock // 86400].append(
                        [score(choices[x]) for x in ('fast', 'guard', 'joint', 'additive')]
                    )
                    for key, s in choices.items():
                        total = score(s)
                        v = sum(loss[i] for i in s)
                        wait = max(actual[i] for i in s)
                        redo = sum(ages[i] % period for i in s)
                        if label == 'stale':
                            redo = v - 60 * k
                        writer.writerow(
                            [
                                label,
                                clock // 3600,
                                k,
                                key,
                                sum(1 << i for i in s),
                                wait,
                                redo,
                                v - redo,
                                total,
                                total - opt,
                            ]
                        )
                        stats.setdefault(key, []).append((total, wait, v, total - opt))
            print(
                label,
                'mean host-seconds, delta vs fast, wins/ties/losses vs fast, mean release, victim seconds incl reload, regret, p95 release',
            )
            for key, rows in stats.items():
                diff = [a[0] - b[0] for a, b in zip(rows, stats['fast'])]
                print(
                    key,
                    round(mean(a[0] for a in rows), 2),
                    round(mean(diff), 2),
                    sum(v < 0 for v in diff),
                    diff.count(0),
                    sum(v > 0 for v in diff),
                    *(round(mean(a[i] for a in rows), 2) for i in range(1, 4)),
                    sorted(a[1] for a in rows)[(95 * len(rows) - 1) // 100]
                )
            if label == 'stale':
                print(
                    'safe-add changes',
                    sum(a[0] != b[0] for a, b in zip(stats['safe-add'], stats['additive'])),
                )
            for method, base in [('guard-add', 'additive'), ('joint', 'additive')]:
                d = [a[0] - b[0] for a, b in zip(stats[method], stats[base])]
                print(
                    method,
                    'vs',
                    base,
                    round(mean(d), 3),
                    sum(x < 0 for x in d),
                    d.count(0),
                    sum(x > 0 for x in d),
                )
            for k in (0, 1):
                for b in ('additive', 'fast'):
                    d = [a[0] - z[0] for a, z in zip(stats['joint'][k::2], stats[b][k::2])]
                    print(
                        'k',
                        k + 1,
                        'joint vs',
                        b,
                        'mean W/T/L worst',
                        round(mean(d), 3),
                        sum(x < 0 for x in d),
                        d.count(0),
                        sum(x > 0 for x in d),
                        max(d),
                    )
            print(
                'guard savings vs fast as % with common target restart 0/20/60/1860 s',
                *(
                    round(
                        100
                        * mean(a[0] - b[0] for a, b in zip(stats['fast'], stats['guard']))
                        / (mean(a[0] for a in stats['fast']) + gang * c),
                        4,
                    )
                    for c in (0, 20, 60, 1860)
                )
            )
            daily = [mean(a[1] - a[0] for a in v) for v in by_day.values()]
            print(
                'days with guard wins / ties / losses',
                sum(x < 0 for x in daily),
                daily.count(0),
                sum(x > 0 for x in daily),
            )


def locality(samples, out):
    """Optional conditional fast path. All ranks need the same verified generation."""
    print('Choice-sensitive checkpoint experiment. Mean cost, wins/ties/losses against finish-first.')
    with (out / 'locality.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow('scenario hour deficit method cost start_seconds victim_cost'.split())
        for name, remote, peer in [
            ('shared16', 16, 18),
            ('shared56', 56, 18),
            ('bad-hint', 56, 18),
            ('no-local', 56, 56),
        ]:
            totals = defaultdict(list)
            for clock, *ages in samples:
                rng = random.Random(clock + 785)
                est = [rng.randint(3, 27) for _ in ages]
                actual = [e + rng.randint(-3, 3) for e in est]
                low = [t - 3 for t in est]
                high = [t + 3 for t in est]
                cost = [x % 600 + 60 for x in ages]
                valid = set(rng.sample(range(3), 2))
                real = set() if name == 'bad-hint' else valid
                for k in (1, 2):
                    options = list(combinations(range(3), k))

                    def load(s, available):
                        return min(peer, remote) if available.issuperset(s) else remote

                    def wait(s):
                        return max(est[i] for i in s) + load(s, valid)

                    def victim(s):
                        return sum(cost[i] for i in s)

                    fast = min(options, key=lambda s: (wait(s), victim(s)))
                    joint = min(options, key=lambda s: 60 * wait(s) + victim(s))
                    naive = min(options, key=lambda s: value(s, 60, est, cost))
                    bound = upper_delta(joint, fast, 60, low, high, cost) + 60 * (
                        load(joint, valid) - load(fast, valid)
                    )
                    choices = dict(
                        finish=fast, joint=joint, guard=joint if bound < 0 else fast, ignore=naive
                    )
                    for key, s in choices.items():
                        # A stale hint uses remote immediately, without charging failed I/O.
                        seconds = max(actual[i] for i in s) + 4 + load(s, real)
                        total = 60 * seconds + victim(s)
                        totals[key].append(total)
                        writer.writerow([name, clock // 3600, k, key, total, seconds, victim(s)])
            for key, values in totals.items():
                d = [a - b for a, b in zip(values, totals['finish'])]
                print(
                    name,
                    key,
                    round(mean(values), 2),
                    sum(x < 0 for x in d),
                    d.count(0),
                    sum(x > 0 for x in d),
                )
                if key == 'guard' and name != 'bad-hint':
                    assert max(d) <= 0


def perturb(samples, out):
    """Independent synthetic release draws. Describe variation, not population confidence."""
    print('16 ETA redraws; W/L runs and min/mean/max savings (%) against each baseline')
    with (out / 'sweep.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow('period seed policy baseline reduction_pct losses'.split())
        for period in (120, 600, 1800):
            paired = defaultdict(list)
            for seed in range(16):
                rng = random.Random(8550 + seed)
                costs = defaultdict(list)
                for _, *ages in samples:
                    est = [rng.randint(3, 27) for _ in ages]
                    actual = [e + rng.randint(-3, 3) for e in est]
                    lo, hi = [t - 3 for t in est], [t + 3 for t in est]
                    loss = [x % period + 60 for x in ages]
                    for k in (1, 2):
                        arms = policies(k, 60, ages, est, lo, hi, loss)
                        for p, s in arms.items():
                            costs[p].append(value(s, 60, actual, loss))
                for p, b in [('joint', 'additive'), ('guard-add', 'additive'), ('guard', 'fast')]:
                    v = 100 * (1 - sum(costs[p]) / sum(costs[b]))
                    losses = sum(x > y for x, y in zip(costs[p], costs[b]))
                    assert p == 'joint' or not losses
                    paired[p, b].append(v)
                    writer.writerow([period, seed, p, b, round(v, 7), losses])
            for key, a in paired.items():
                print(
                    period,
                    *key,
                    sum(x > 0 for x in a),
                    sum(x < 0 for x in a),
                    *(round(x, 4) for x in (min(a), mean(a), max(a)))
                )


def control(samples):
    """Change only the age distribution. No hardware transfer is assumed."""
    print('Single-slot inventory-consistent age sensitivity, triples', len(samples))
    for period in (120, 600, 1800):
        d = []
        for clock, *ages in samples:
            rng = random.Random(clock + 785)
            est = [rng.randint(3, 27) for _ in ages]
            actual = [e + rng.randint(-3, 3) for e in est]
            loss = [x % period + 60 for x in ages]
            for k in (1, 2):
                arms = policies(k, 60, ages, est, [t - 3 for t in est], [t + 3 for t in est], loss)
                d.append(
                    [
                        value(arms[name], 60, actual, loss)
                        for name in ('joint', 'additive', 'guard-add')
                    ]
                )
        print(
            period,
            'joint, guard-add savings % vs additive',
            *(round(100 * (1 - sum(z[i] for z in d) / sum(z[1] for z in d)), 4) for i in (0, 2))
        )
