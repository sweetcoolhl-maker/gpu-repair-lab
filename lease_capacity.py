"""Event-clock replay over public retry windows. Policy sees release, size, inventory and free bytes."""

from collections import Counter
from typing import NamedTuple
import heapq
import random
import csv


class Window(NamedTuple):
    release: int
    gap: int
    group: int
    gpus: int
    old: int
    common: int
    passed: int


TTL = (30, 120, 180, 210, 300, 600, 1800, 3600)
RULES = ('reader', 'key', 'cover', 'all', 'pack', 'copy-key', 'copy-cover')


def inputs(path):
    with path.open() as f:
        return [Window(*map(int, r)) for r in list(csv.reader(f))[1:]]


def timeline(rows, seed):
    r = list(rows)
    random.Random(seed).shuffle(r)
    r.sort(key=lambda a: a.release)
    return r


def request(rule, singles, available):
    # A generation consists of two bundles. Each has one or two independent holders.
    if rule == 'reader':
        return 0
    if rule == 'pack':
        return 2 if available >= 2 else singles
    if rule.endswith('key'):
        return singles
    return 2 if rule.endswith('cover') else 4 - singles


def replay(rows, cap, ttl, rule, singles=1, bw=2, traces=None, read_tail=0):
    busy = peak = 0
    free = []
    v = Counter()
    copied = rule.startswith('copy')
    for j, a in enumerate(rows):
        t = a.release
        while free and free[0][0] <= t:
            busy -= heapq.heappop(free)[1]
        # 1 GiB per GPU total, in two equal bundles. All observed sizes are even.
        unit = a.gpus // 2 if a.gpus % 2 == 0 else a.gpus / 2
        n = request(rule, singles, (cap - busy) // unit)
        if not a.gap:
            n = 0
        size = unit * n
        grant = bool(n and size + busy <= cap and (not copied or size / bw < ttl))
        v['denied'] += int(n > 0 and not grant)
        v['admitted'] += grant
        x = size if grant else 0
        copy = x / bw if copied else 0
        # The source stays live for any synchronous copy. A late copy receives no credit.
        # Read-side references at open are separate from this pre-read reservation budget.
        held = min(ttl, max(a.gap, copy)) if grant else 0
        assert not grant or copy < ttl
        if grant and copy < a.gap < ttl:
            held += read_tail
        if held:
            heapq.heappush(free, (t + held, x))
            busy += x
            peak = max(peak, busy)
        assert 0 <= busy <= cap
        v['gib_s'] += held * x
        v['copies_gib'] += x if copied else 0
        v['copy_gpu_s'] += copy * a.gpus
        # One GPU per retained holder for a deliberately expensive alternative.
        v['held_gpu_s'] += n * held if not copied else 0
        ontime = grant and 0 < a.gap < ttl and copy < a.gap
        if grant and a.gap >= ttl:
            v['expired'] += 1
            v['expired_gib_s'] += x * held
        if grant and copied and copy >= a.gap:
            v['late_copy'] += 1
        # Benefits are relative to reader-only under identical hypothetical events.
        # Marginally valuable outcomes only. No credit if the original replicas suffice.
        key = ontime and singles > 0 and n >= singles
        purge = ontime and n >= 2
        # When only one singleton is needed, 'key' protects just it.
        v['hits'] += key
        v['hit_gpu'] += a.gpus * key
        v['purge_gpu'] += a.gpus * purge
        v['failure_gpu'] += a.gpus * key * copied
        v['rack_gpu'] += a.gpus * purge * copied
        v['all_old_gpu'] += a.gpus * key * (a.old == a.common)
        v['passed_gpu'] += a.gpus * key * a.passed
        if traces is not None:
            traces.writerow(
                [rule, j, a.group, t, a.gap, a.gpus, size, x, held, busy, int(key), int(purge)]
            )
    return [len(rows), peak, *[v[k] for k in FIELDS]]


FIELDS = (
    'admitted',
    'denied',
    'expired',
    'late_copy',
    'gib_s',
    'expired_gib_s',
    'copies_gib',
    'copy_gpu_s',
    'held_gpu_s',
    'hits',
    'hit_gpu',
    'purge_gpu',
    'failure_gpu',
    'rack_gpu',
    'all_old_gpu',
    'passed_gpu',
)
KEYS = ('count', 'peak_gib', *FIELDS)


def cdf(rows, out):
    with (out / 'coverage.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(
            'group ttl n jobs gap_zero positive_under_ttl gpu_total gpu_under_ttl mean_per_job'.split()
        )
        for label, r in [
            ('all', rows),
            ('passed', [x for x in rows if x.passed]),
            ('all_old', [x for x in rows if x.old == x.common]),
            ('disjoint', [x for x in rows if not x.common]),
        ]:
            groups = Counter(x.group for x in r)
            for ttl in TTL:
                hit = [x for x in r if 0 < x.gap < ttl]
                w.writerow(
                    [
                        label,
                        ttl,
                        len(r),
                        len(groups),
                        sum(x.gap == 0 for x in r),
                        len(hit),
                        sum(x.gpus for x in r),
                        sum(x.gpus for x in hit),
                        round(sum(1 / groups[x.group] for x in hit) / len(groups), 6),
                    ]
                )


def price(v, gain, prob, charge, tax=0, mode='hit_gpu'):
    """Incremental GPU-seconds saved vs reader-only. Disk price in GPU-s/GiB-hour."""
    return (
        v[mode] * gain * prob
        - v['gib_s'] * charge / 3600
        - v['copy_gpu_s']
        - (v['admitted'] + v['denied']) * tax
    )


def run(out):
    data = inputs(out / 'windows.csv')
    cdf(data, out)
    with (out / 'capacity.csv').open('w', newline='') as f, (out / 'tickets.csv').open(
        'w', newline=''
    ) as g:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['seed', 'singletons', 'cap_gib', 'ttl', 'policy', *KEYS])
        log = csv.writer(g, lineterminator='\n')
        log.writerow(
            'policy row group release gap gpus requested_gib reserved_gib hold_s used_gib key_hit purge_hit'.split()
        )
        for seed in range(5):
            ordered = timeline(data, seed)
            for singles in (0, 1, 2) if seed == 0 else (1,):
                for cap in (16, 64, 256, 65536) if seed == 0 else (64,):
                    for ttl in TTL if seed == 0 else (300,):
                        for p in RULES:
                            sample = (seed, singles, cap, ttl) == (0, 1, 64, 300)
                            v = replay(ordered, cap, ttl, p, singles, traces=log if sample else None)
                            w.writerow([seed, singles, cap, ttl, p, *v])
    # Compare decision value over a cost grid. No trace-derived deletion hazard or bandwidth.
    with (out / 'costs.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(
            'policy gib_per_s gain_s probability gpu_s_per_gib_h tax_gpu_s event net_gpu_s break_even_p'.split()
        )
        for p in RULES:
            for bw in (1, 2, 8) if p.startswith('copy') else (2,):
                x = dict(zip(KEYS, replay(timeline(data, 0), 64, 300, p, bw=bw)))
                for gain in (-2, 5, 30, 120):
                    for prob in (0, 0.001, 0.01, 0.1, 1):
                        for charge in (0, 1, 30):
                            for tax in (0, 0.01):
                                for mode in (
                                    'hit_gpu',
                                    'purge_gpu',
                                    'failure_gpu',
                                    'rack_gpu',
                                    'all_old_gpu',
                                ):
                                    denom = x[mode] * gain
                                    b = (
                                        -price(x, gain, 0, charge, tax, mode) / denom
                                        if denom > 0
                                        else None
                                    )
                                    w.writerow(
                                        [
                                            p,
                                            bw,
                                            gain,
                                            prob,
                                            charge,
                                            tax,
                                            mode,
                                            round(price(x, gain, prob, charge, tax, mode), 5),
                                            round(b, 8) if b is not None else '',
                                        ]
                                    )
    held_out(data, out)
    pressure(data, out)


def held_out(data, out):
    # Tune lifetime using earlier releases only. Charge even misses. Keep the same model in test.
    cut = data[len(data) * 2 // 3].release
    seen = {a.group for a in data if a.release < cut}
    early = timeline([a for a in data if a.release + a.gap < cut], 0)
    late = timeline([a for a in data if a.release >= cut and a.group not in seen], 0)
    assert max(a.release + a.gap for a in early) < min(a.release for a in late)
    assert not set(a.group for a in early) & set(a.group for a in late)
    with (out / 'holdout.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(
            'cap policy train_n test_n saved_s_if_hit probability charge event selected_ttl test_net fixed_300_net best_in_hindsight_net'.split()
        )
        for cap in (16, 64, 256):
            for p in ('key', 'cover', 'all', 'pack'):
                stats = {t: [dict(zip(KEYS, replay(r, cap, t, p))) for r in (early, late)] for t in TTL}
                for gain in (5, 30):
                    for q in (0.001, 0.01, 0.1):
                        for rate in (1, 30):
                            for mode in ('hit_gpu', 'purge_gpu'):
                                values = {
                                    t: [price(x, gain, q, rate, 0.01, mode) for x in xs]
                                    for t, xs in stats.items()
                                }
                                values[0] = [0, 0]
                                best = min(values, key=lambda t: (-values[t][0], t))
                                w.writerow(
                                    [
                                        cap,
                                        p,
                                        len(early),
                                        len(late),
                                        gain,
                                        q,
                                        rate,
                                        mode,
                                        best,
                                        round(values[best][1], 4),
                                        round(values[300][1], 4),
                                        round(max(z[1] for z in values.values()), 4),
                                    ]
                                )


def pressure(data, out):
    with (out / 'terminal.csv').open() as f:
        ends = [tuple(map(int, r)) for r in list(csv.reader(f))[1:]]
    with (out / 'pressure.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['orphan_fraction', 'reader_tail_s', 'cap', 'policy', *KEYS])
        for frac in (0, 0.1, 1):
            rng = random.Random(885)
            orphans = [Window(t, 3601, -1, g, 2, 0, 0) for t, g in ends if rng.random() < frac]
            stream = timeline(data + orphans, 0)
            for tail in (0, 30, 120):
                for cap in (16, 64):
                    for policy in ('key', 'cover', 'all', 'pack'):
                        w.writerow(
                            [frac, tail, cap, policy, *replay(stream, cap, 300, policy, read_tail=tail)]
                        )
