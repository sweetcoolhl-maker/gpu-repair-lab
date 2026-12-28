"""Observed retry clocks. Proximity never labels a restore or a bandwidth stall."""

from collections import defaultdict
import random
from statistics import median
from joint_data import table, read

WIDTHS = (1, 5, 10, 20, 30, 60, 120, 193, 300, 612)


def proximity(rows, widths=WIDTHS, move=None, same=False):
    stream = sorted((r.at + (move[r.job] if move else 0), i) for i, r in enumerate(rows))
    maximum = max(widths)
    nearby = [maximum] * len(rows)
    active = []
    for t, i in stream:
        a = rows[i]
        active = [(end, start, j) for end, start, j in active if end > t]
        for _, start, j in active:
            b = rows[j]
            if b.job == a.job or (same and a.vc != b.vc):
                continue
            nearby[i] = min(nearby[i], t - start)
            nearby[j] = min(nearby[j], t - start)
        active.append((t + min(maximum, a.lifetime), t, i))
    return [[i for i, gap in enumerate(nearby) if gap < w] for w in widths]


def frequency(clock, out):
    rows = []
    retry = [a for a in clock if a.retry]
    for label, sample in [
        ('initial', [a for a in clock if not a.retry]),
        ('retry', retry),
        ('source_multi', [a for a in retry if a.source_multi]),
        ('eight', [a for a in retry if a.gpus == 8]),
        ('minute', [a for a in retry if a.lifetime >= 60]),
    ]:
        for same in (False, True):
            for w, hits in zip(WIDTHS, proximity(sample, same=same)):
                rows.append(
                    [
                        label,
                        int(same),
                        w,
                        len(sample),
                        len(hits),
                        len({a.job for a in sample}),
                        len({sample[i].job for i in hits}),
                        sum(a.gpus for a in sample),
                        sum(sample[i].gpus for i in hits),
                    ]
                )
    table(
        out / 'frequency.csv', 'group same_vc width starts near jobs exposed_jobs gpus near_gpus', rows
    )
    rng = random.Random(1081)
    jobs = sorted({r.job for r in retry})
    shifted = []
    for iteration in range(199):
        move = {k: rng.randint(-300, 300) for k in jobs}
        shifted.append([iteration, *map(len, proximity(retry, move=move))])
    table(out / 'jitter.csv', 'iteration ' + ' '.join('s' + str(w) for w in WIDTHS), shifted)


def probe_summary(file, out):
    groups = defaultdict(list)
    for block, cap, rule, rank, first, n, start, end, ready, valid in read(file):
        assert valid == '1' and int(n) > 0 and 0 <= float(start) <= float(end) <= float(ready)
        groups[int(cap), rule, int(block)].append((int(rank), float(start), float(end), float(ready)))
    results = []
    for cap in (0, 128):
        for k in ('parallel', 'stage_gate', 'strict'):
            cases = [rows for (r, rule, b), rows in groups.items() if r == cap and rule == k]
            assert all(len(v) == 2 and {r[0] for r in v} == {0, 1} for v in cases)

            def span(rows):
                return max(x[3] for x in rows)

            def total(rows):
                return sum(x[3] for x in rows)

            def difference(fn):
                return [
                    fn(groups[r, k, b]) - fn(groups[r, 'parallel', b])
                    for r, rule, b in groups
                    if r == cap and rule == k
                ]

            overlap = sum(min(x[2] for x in v) > max(x[1] for x in v) for v in cases)
            if k != 'parallel':
                assert overlap == 0
            results.append(
                [
                    cap,
                    k,
                    len(cases),
                    overlap,
                    1000 * median(map(span, cases)),
                    1000 * median(map(total, cases)),
                    1000 * median(difference(span)),
                    sum(v < 0 for v in difference(span)),
                    1000 * median(difference(total)),
                    sum(v < 0 for v in difference(total)),
                ]
            )
    table(
        out / 'probe_summary.csv',
        'cap rule pairs overlapping pair_ms summed_ms paired_pair_delta_ms pair_faster paired_sum_delta_ms sum_lower',
        results,
    )
