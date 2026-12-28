"""Paired CPU timing with the run order reversed inside every block."""

import csv
import random
import statistics as st
import sys
from pathlib import Path


def report(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 384
    print("bytes fault ms-full ms-reuse paired-median-% mean-% 95%-mean-interval wins ties losses")
    for size in (12288, 3145728):
        for kind in ('clean', 'gone'):
            blocks = []
            for i in range(24):
                g = [
                    r
                    for r in rows
                    if int(r['bytes']) == size and r['fault'] == kind and int(r['block']) == i
                ]
                assert len(g) == 4
                assert [r['reuse'] for r in g[:2]] == [r['reuse'] for r in g[2:]][::-1]
                assert [int(r['local_reads']) for r in g] == [
                    (4 if kind == 'clean' else (5 if int(r['reuse']) else 8)) for r in g
                ]
                blocks.append(
                    [
                        st.mean(int(r['nanoseconds']) for r in g if int(r['reuse']) == a) / 1e6
                        for a in (0, 1)
                    ]
                )
            delta = [100 * (y / x - 1) for x, y in blocks]
            rng = random.Random(877)
            boot = sorted(st.mean(rng.choices(delta, k=len(delta))) for _ in range(4000))
            print(
                size,
                kind,
                *(round(st.median(z), 3) for z in zip(*blocks)),
                *(round(x, 3) for x in (st.median(delta), st.mean(delta), boot[99], boot[3899])),
                sum(d < 0 for d in delta),
                delta.count(0),
                sum(d > 0 for d in delta)
            )


if __name__ == '__main__':
    report(Path(sys.argv[1]))


def tax(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 144
    print('bytes plain gate verified (block medians in ms) paired median gate-% verified-%')
    for size in (12288, 3145728):
        groups = []
        for b in range(12):
            group = [r for r in rows if int(r['bytes']) == size and int(r['block']) == b]
            assert len(group) == 6
            assert [r['method'] for r in group] == [r['method'] for r in reversed(group)]
            groups.append(
                [
                    st.mean(int(r['nanoseconds']) for r in group if r['method'] == k) / 1e6
                    for k in ('plain', 'gate', 'verified')
                ]
            )
        print(
            size,
            *(round(st.median(z), 3) for z in zip(*groups)),
            *(round(st.median(100 * (g[i] / g[0] - 1) for g in groups), 2) for i in (1, 2))
        )
