"""Map all original opportunities to warm, live and next-lease histories without thinning."""

from pathlib import Path
import csv
from itertools import product

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from calibration.capacity import margins, loan
from lending.capacity import family
from lending.inputs import save, sublet

ROOT = Path(__file__).resolve().parents[1]
PATHS = list(product(range(2), range(7), range(2)))
LOW, HIGH = 'rel300_995', 'rel300_975'


def old_weight(metric="short"):
    with (ROOT / 'calibration/results/context.csv').open() as f:
        r = next(
            r
            for r in csv.DictReader(f)
            if (r['family'], r['pool'], r['policy'], r['metric']) == ('spot', 'all', 'local', metric)
        )
    assert (r['low'], r['high']) == ((LOW, HIGH) if metric == 'short' else ('w300_q1000', 'frozen'))
    return float(r['weight_low'])


def ranges(active, ceiling):
    """One count for every index in [0,ceiling). Prefix sets shrink monotonically."""
    n = len(active)
    prev = np.r_[0, active[:-1, -1]]
    nxt = np.r_[active[1:, 0], 0]
    assert np.all(active[:, :-1] >= active[:, 1:]) and active.max() <= ceiling
    zero = np.zeros(n)
    # Length L contains indices at least active[L] and below active[L-1].
    upper = np.column_stack((np.full(n, ceiling), active))
    lower = np.column_stack((active, zero))
    for a, l, b in PATHS:
        hi = np.minimum(np.minimum(upper[:, l], prev if a else ceiling), nxt if b else ceiling)
        lo = np.maximum(np.maximum(lower[:, l], 0 if a else prev), 0 if b else nxt)
        yield lo, hi


def histories(active, ceiling):
    bins = [np.maximum(hi - lo, 0) for lo, hi in ranges(active, ceiling)]
    hist = np.array(bins, dtype=np.int64).T
    assert np.all(hist.sum(axis=1) == ceiling)
    assert np.array_equal(hist @ np.array([l for a, l, b in PATHS]), active.sum(axis=1))
    return hist


def same_path(left, right, ceiling):
    """Exclude only identical histories of the very same lane at the very same decision."""
    return [
        int(np.maximum(0, np.minimum(b, d) - np.maximum(a, c)).sum())
        for (a, b), (c, d) in zip(ranges(left, ceiling), ranges(right, ceiling))
    ]


def build(cache, out):
    arrays, env, _ = sublet(cache)
    with (ROOT / 'calibration/results/capacity.csv').open() as f:
        old = {(r['pool'], r['policy']): r for r in csv.DictReader(f)}
    rows, paths, common = [], [], []
    for name, s in arrays.items():
        if family(name) != 'spot':
            continue
        d = env['drops'](s, 30)
        mid = len(s) // 2
        t = np.arange(mid, len(d), 6)
        available = sliding_window_view(s, 7)[t]
        ceiling = int(s.max() // 8) * 8
        fixed = env['buffer_curve'](s[:mid], 30)['env'][30]['p99'] * s[:mid].mean()
        m = margins(s, d, t)
        m.update(frozen=fixed, none=s[t])
        by_policy = {}
        for k, guard in m.items():
            if k not in (
                'none',
                'frozen',
                'local',
                'two_windows',
                'fraction',
                'local995',
                'bin_1000',
                'maximum',
                'local_guard',
                'w1000',
                'w100',
                'w300',
            ) and not k.startswith(('rel', 'bin_', 'w')):
                continue
            target = loan(s[t], guard, 8)
            physical = np.floor(available / 8) * 8
            active = np.minimum(target[:, None], np.minimum.accumulate(physical[:, :6], axis=1))
            deficit = np.maximum(0, target - physical.min(axis=1))
            if k != 'none':
                ref = old[name, k]
                assert target.sum() == float(ref['lent']) and deficit.sum() == float(ref['short'])
            if k in (LOW, HIGH, "local"):
                by_policy[k] = active
            hist = histories(active, ceiling)
            start = active[:, 0]
            end = active[:, -1]
            delta = start - np.r_[0, end[:-1]]
            assert (
                np.maximum(delta, 0).sum()
                == np.maximum(-delta, 0).sum() + (start - end).sum() + end[-1]
            )
            rows.append(
                dict(
                    pool=name,
                    policy=k,
                    offers=len(t),
                    lanes=ceiling,
                    promised=target.sum(),
                    short=deficit.sum(),
                    misses=(deficit > 0).sum(),
                    midwithdrawals=(start - end).sum(),
                    starts=np.maximum(0, delta).sum(),
                    renewal_exits=np.maximum(-delta, 0).sum(),
                    last=end[-1],
                    seconds=300 * active.sum(),
                )
            )
            for block, indices in enumerate(np.array_split(np.arange(len(t)), 6)):
                paths.append(
                    dict(
                        pool=name,
                        policy=k,
                        block=block,
                        **{
                            f'p{a}{l}{b}': count
                            for (a, l, b), count in zip(PATHS, hist[indices].sum(axis=0))
                        },
                    )
                )
        for k in (LOW, HIGH):
            counts = same_path(by_policy[k], by_policy['local'], ceiling)
            common.append(
                dict(pool=name, policy=k, **{f'p{a}{l}{b}': v for (a, l, b), v in zip(PATHS, counts)})
            )
    save(out, 'common', common)
    save(out, 'supply', rows)
    save(out, 'weights', paths)
    w = old_weight()
    total = lambda k, f: sum(r[f] for r in rows if r['policy'] == k)
    assert (
        abs(w * total(LOW, 'promised') + (1 - w) * total(HIGH, 'promised') - total('local', 'promised'))
        < 0.01
    )
    assert total('local', 'short') == 20368
    return paths, common
