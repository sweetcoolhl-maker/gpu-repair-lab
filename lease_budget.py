"""Reprice explicit scenarios on the same trace. No event probability is estimated here."""

import argparse
from pathlib import Path
from lease_capacity import KEYS, RULES, inputs, timeline, replay, price


def estimate(rows, event, p, gain, ttl=300, cap=64, rate=1, tax=0.01, bw=2, hold=False, tail=0):
    if not 0 <= p <= 1 or min(cap, rate, tax, tail) < 0 or min(bw, ttl) <= 0:
        raise ValueError('invalid probability, time, capacity or price')
    output = []
    for rule in RULES:
        x = dict(zip(KEYS, replay(rows, cap, ttl, rule, bw=bw, read_tail=tail)))
        cost = -price(x, 0, 0, rate, tax, event) + (x['held_gpu_s'] if hold else 0)
        potential = gain * x[event]
        threshold = cost / potential if potential > 0 else None
        output.append(
            (
                rule,
                round(p * potential - cost, 3),
                x['denied'],
                round(x['gib_s'] / 3600, 2),
                round(threshold, 7) if threshold is not None else 'n/a',
            )
        )
    return sorted(output, key=lambda entry: -entry[1])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        '--event',
        required=True,
        choices=('hit_gpu', 'purge_gpu', 'failure_gpu', 'rack_gpu', 'all_old_gpu'),
    )
    ap.add_argument(
        '--probability', type=float, required=True, help='conditional chance of the specified event'
    )
    ap.add_argument('--gain', type=float, required=True, help='net recovery seconds avoided per GPU')
    ap.add_argument('--ttl', type=float, default=300)
    ap.add_argument('--cap', type=float, default=64, help='GiB')
    ap.add_argument('--rate', type=float, default=1, help='GPU seconds per reserved GiB hour')
    ap.add_argument('--tax', type=float, default=0.01, help='GPU seconds per request')
    ap.add_argument('--hold', action='store_true', help='also withhold one GPU per locally held bundle')
    ap.add_argument('--bw', type=float, default=2, help='dedicated GiB/s per copy')
    ap.add_argument('--tail', type=float, default=0, help='seconds to retain after reader opens')
    a = ap.parse_args()
    windows = timeline(inputs(Path(__file__).resolve().parent / 'retention/windows.csv'), 0)
    print('policy net_GPU_s denied GiB_hours break_even_probability')
    for row in estimate(
        windows, a.event, a.probability, a.gain, a.ttl, a.cap, a.rate, a.tax, a.bw, a.hold, a.tail
    ):
        print(*row)
