"""Separate the value of the victim decision from the choice of protection at identical prices."""

from itertools import product
from functools import lru_cache
from collections import Counter
import csv

# Each pair has two shards, replicated as a bundle. k counts currently unique pairs.
# -1 means an incomplete generation. 0, 1, 2 count unique pairs when complete.
STATES = (-1, 0, 1, 2)
SCENARIOS = {
    'quiet': (0, 0, 0),
    'rare': (0.01, 0, 0),
    'frequent': (0.3, 0, 0),
    'purge': (0, 0.3, 0),
    'hardware': (0, 0, 0.3),
}


def masses(d):
    pair = (1 - d) ** 2
    single = 2 * d * (1 - d)
    p = {0: pair**2, 1: 2 * single * pair, 2: single**2, -1: 1 - (1 - d * d) ** 2}
    assert abs(sum(p.values()) - 1) < 1e-10
    return p


@lru_cache(None)
def rollback(k, pinned, scenario):
    if k == -1:
        return 3.0
    q, purge, hardware = SCENARIOS[scenario]
    # An option protects 'pinned' pairs, singleton pairs first.
    ok = 1.0
    for i in range(2):
        donors = 1 if i < k else 2
        if i < pinned:
            ok *= 1 - hardware**donors
        else:
            ok *= 1 - (hardware + (1 - hardware) * q) ** donors
    if pinned < 2:
        ok *= 1 - purge
    return 3 * (1 - ok)


def evaluate(d, estimated, actual, cap, fee):
    p = masses(d)

    def charge(n):
        return n * 2 * fee

    def expected(k, n):
        return rollback(k, n, estimated) + charge(n)

    optimum = {k: min(range(cap // 2 + 1), key=lambda n: expected(k, n)) for k in STATES}
    stats = {name: Counter() for name in ('save', 'global', 'joint', 'save-off', 'global-off')}
    for state in product(STATES, repeat=3):
        prob = p[state[0]] * p[state[1]] * p[state[2]]
        global_pick = min(range(3), key=lambda i: i + 3 * (state[i] == -1))
        joint = min(range(3), key=lambda i: i + expected(state[i], optimum[state[i]]))
        for name, x in stats.items():
            pick = {'save': 0, 'global': global_pick, 'joint': joint}.get(
                name, 0 if name == 'save-off' else global_pick
            )
            k = state[pick]
            n = 0 if name.endswith('-off') else optimum[k]
            x['shards'] += prob * n * 2
            x['replay'] += prob * (1 + pick + rollback(k, n, actual))
            x['vs_global'] += prob * (pick != global_pick)
            x['vs_save'] += prob * (pick != 0)
    for x in stats.values():
        x['total'] = x['replay'] + x['shards'] * fee
    if estimated == actual:
        assert stats['joint']['total'] <= min(x['total'] for x in stats.values()) + 1e-9
    return stats


def run(out):
    with (out / 'margins.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(
            'absent assumed realized budget price selector replay shards cost vs_global vs_save'.split()
        )
        for d in (0, 0.01, 0.05, 0.2, 0.5):
            for assumed, real in [(s, s) for s in SCENARIOS] + [
                ('frequent', 'quiet'),
                ('frequent', 'hardware'),
                ('rare', 'purge'),
                ('purge', 'rare'),
            ]:
                for cap in (0, 2, 4):
                    for fee in (0, 0.01, 0.1, 0.5):
                        for method, x in evaluate(d, assumed, real, cap, fee).items():
                            w.writerow(
                                [
                                    d,
                                    assumed,
                                    real,
                                    cap,
                                    fee,
                                    method,
                                    *[
                                        round(x[k], 10)
                                        for k in ('replay', 'shards', 'total', 'vs_global', 'vs_save')
                                    ],
                                ]
                            )
