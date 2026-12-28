"""Counterfactuals on the exact age triples and release draws used by reclaim.locality."""

import csv
import random
from itertools import combinations
from pathlib import Path
from statistics import mean
from functools import lru_cache

ROOT = Path(__file__).resolve().parent


@lru_cache(None)
def cases():
    data = []
    with (ROOT / 'ages.csv').open() as f:
        for clock, *ages in (map(int, r) for r in list(csv.reader(f))[1:]):
            rng = random.Random(clock + 785)
            eta = [rng.randint(3, 27) for _ in ages]
            real = [e + rng.randint(-3, 3) for e in eta]
            order = rng.sample(range(3), 2)
            order += list(set(range(3)) - set(order))
            cost = [a % 600 + 60 for a in ages]
            for k in (1, 2):
                rows = []
                for s in combinations(range(3), k):
                    rows.append(
                        (
                            max(eta[i] for i in s),
                            max(real[i] for i in s),
                            sum(cost[i] for i in s),
                            max(order.index(i) + 1 for i in s),
                        )
                    )
                data.append((clock, k, rows, tuple(order.index(i) + 1 for i in range(3))))
    assert len(data) == 5034
    return data


def original(out):
    stats = []
    columns = ['blind-finish', 'finish', 'ignore', 'joint']
    with (out / 'ablation.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(
            ['second', 'k'] + columns + ['blind_hit', 'load_saved', 'extra_wait', 'extra_victim']
        )
        for clock, k, rows, _ in cases():

            def load(z):
                return 18 if z[3] <= 2 else 56

            def bill(z):
                return 60 * (4 + z[1] + load(z)) + z[2]

            blind = min(rows, key=lambda z: (z[0], z[2]))
            finish = min(rows, key=lambda z: (z[0] + load(z), z[2]))
            ignore = min(rows, key=lambda z: 60 * z[0] + z[2])
            joint = min(rows, key=lambda z: 60 * (z[0] + load(z)) + z[2])
            assert finish == min(rows, key=lambda z: (z[3] > 2, z[0], z[2]))
            assert joint == min(rows, key=lambda z: (z[3] > 2, 60 * z[0] + z[2]))
            x = [bill(z) for z in (blind, finish, ignore, joint)] + [
                int(ignore[3] <= 2),
                60 * (load(ignore) - load(finish)),
                60 * (finish[1] - ignore[1]),
                finish[2] - ignore[2],
            ]
            assert x[2] - x[1] == x[5] - x[6] - x[7]
            stats.append(x)
            w.writerow([clock, k] + x)
    avg = [mean(v) for v in zip(*stats)]
    print('2x2', *columns, *(round(v, 3) for v in avg[:4]))
    print('blind hits', sum(r[4] for r in stats), 'of', len(stats))
    print('saved route - wait - victims', *(round(v, 3) for v in avg[5:]))
    for i, j in [(2, 1), (0, 1), (2, 3), (1, 3)]:
        print(columns[i], 'to', columns[j], round(100 * (1 - avg[j] / avg[i]), 4), '%')
    assert round(100 * (1 - avg[1] / avg[2]), 3) == 24.921
    assert all(r[1] == r[3] for r in stats[1::2])
    # Only the extra hot choices differ in expected load time. Never probe unadvertised slots.
    q = 60 * (1 - avg[4])
    premium = (avg[6] + avg[7]) / q
    with (out / 'validity.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(
            'failed_probe_s break_even_p dependence per_shard p_all saved_host_seconds'.split()
        )
        for failed in (0, 20, 60):
            threshold = (premium + failed) / (38 + failed)
            print('timeout', failed, 'break even', round(threshold, 5))
            for name, exp in [('common', 1), ('independent', 60)]:
                for p in (0, 0.95, 0.99, 0.999, 1):
                    all_ok = p**exp
                    gain = q * (38 * all_ok - failed * (1 - all_ok) - premium)
                    w.writerow(
                        [failed, round(threshold, 6), name, p, round(all_ok, 6), round(gain, 3)]
                    )


def partial(out):
    # In this alternative the rest of the job has identical coverage for every placement.
    # A cold reclaimed slot adds one missing shard, not a whole-job read.
    with (out / 'paths.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(
            'model remote_s peer_s setup_s base_missing advertised k blind all_hot fewest_missing priced all_hot_savings fewest_savings priced_savings'.split()
        )
        for model, remote, peer, setup in [
            ('binary', 56, 18, 0),
            ('binary', 16, 18, 0),
            ('binary', 56, 56, 0),
            ('partial', 56, 18, 0),
            ('partial', 56, 18, 16),
            ('partial', 56, 45, 16),
            ('partial', 56, 18, 40),
        ]:
            for missing in [0, 1, 6, 30, 58] if model == 'partial' else [0]:
                for advertised in range(4):
                    costs = [[], []]
                    for _, k, rows, levels in cases():
                        scored = []
                        for z, ids in zip(rows, combinations(range(3), k)):
                            cold = sum(levels[i] > advertised for i in ids)
                            d = missing + cold
                            if model == 'binary':
                                load = remote if d else min(peer, remote)
                            else:
                                shared = setup + (remote - setup) * d / 60 if d else 0
                                load = min(remote, max(peer if d < 60 else 0, shared))
                            scored.append(
                                (
                                    60 * z[0] + z[2],
                                    60 * (z[0] + load) + z[2],
                                    cold,
                                    60 * (4 + z[1] + load) + z[2],
                                )
                            )
                        blind = min(scored, key=lambda z: z[0])
                        hot = min(scored, key=lambda z: (z[2] > 0, z[0]))
                        fewest = min(scored, key=lambda z: (z[2], z[0]))
                        priced = min(scored, key=lambda z: z[1])
                        costs[k - 1].append([x[3] for x in (blind, hot, fewest, priced)])
                    for k, c in enumerate(costs, 1):
                        a, b, c_min, d = [mean(col) for col in zip(*c)]
                        if advertised in (0, 3) or remote <= peer:
                            assert a == d
                        w.writerow(
                            [
                                model,
                                remote,
                                peer,
                                setup,
                                missing,
                                advertised,
                                k,
                                *[round(x, 3) for x in (a, b, c_min, d, a - b, a - c_min, a - d)],
                            ]
                        )


def run(out):
    original(out)
    partial(out)
