"""Validate the upstream buffer and replay disjoint offers strictly after calibration."""

import numpy as np
from .inputs import save, sublet


def family(pool):
    if pool.startswith('a2:'):
        return 'maas'
    return 'extra' if pool in ('a1:A10', 'a1:GPU-series-1') else 'spot'


def check(arrays, env, official):
    for pool, s in arrays.items():
        for h in (5, 15, 30, 60, 120, 240):
            d = env['drops'](s, h)
            own = np.maximum.reduce(
                [s[: -h // 5] - s[j : len(s) - h // 5 + j] for j in range(1 + h // 5)]
            )
            np.testing.assert_array_equal(own, d)
            for q, val in env['buffer_fracs'](s, h).items():
                ref = official[pool][str(h)][q]
                np.testing.assert_allclose(val, ref, rtol=1e-12, atol=1e-12)
                yield dict(
                    family=family(pool),
                    pool=pool,
                    minutes=h,
                    q=q,
                    n=len(d),
                    replicated=val,
                    published=ref,
                    absolute_error=abs(val - ref),
                )


def fit(past, h, env):
    # All labels end strictly before the first decision. Full upstream envelope over shorter horizons.
    loss = env['drops'](past, 5 * h)
    x = past[:-h]
    pivot = np.median(x)
    if not np.any(past):
        # A flat zero history has zero absolute drops. The upstream ratio divides by zero.
        return (0,) * 7
    q = env['buffer_curve'](past, 5 * h)['env'][5 * h]
    fixed = q['p99'] * past.mean()
    high = q['p99.9'] * past.mean()
    frac = np.percentile(loss / np.maximum(x, 1), 99)

    def estimate(mask):
        return np.percentile(loss[mask], 99) if mask.sum() >= 300 else fixed

    return (fixed, high, frac, pivot, estimate(x <= pivot), estimate(x > pivot), loss.max())


def traces(s, h, env):
    mid = len(s) // 2
    t = np.arange(mid, len(s) - h, h)
    x = s[t]
    low = np.minimum.reduce([s[t + j] for j in range(h + 1)])
    fixed, high, ratio, pivot, left, right, worst = fit(s[:mid], h, env)
    roll = np.empty_like(x)
    two = np.empty_like(x)
    # Trailing half-series refreshed daily. History never includes the current interval.
    for day in np.unique((t - mid) // 288):
        mask = (t - mid) // 288 == day
        start = mid + day * 288
        a, _, _, m, l, r, _ = fit(s[start - mid : start], h, env)
        roll[mask] = a
        two[mask] = np.where(x[mask] <= m, l, r)
    return (
        x,
        low,
        dict(
            all_in=0,
            p99=fixed,
            p999=high,
            maximum=worst,
            fraction=ratio * x,
            two_bins=np.where(x <= pivot, left, right),
            rolling=roll,
            rolling_bins=two,
            none=x,
        ),
    )


def replay(x, low, buffer, width):
    # Round inventory down and reserves up, no fractional gangs.
    free = np.floor(x).astype(int)
    kept = np.minimum(free, np.ceil(np.round(buffer, 8)).astype(int))
    assert np.all((kept >= 0) & (kept <= free))
    lent = (free - kept) // width * width
    safe = np.floor(low / width).astype(int) * width
    called = np.maximum(lent - safe, 0)
    idle = free - lent
    return dict(
        offers=len(x),
        eligible=int((free >= width).sum()),
        admit=int((lent > 0).sum()),
        breaches=int((called > 0).sum()),
        free=int(free.sum()),
        held=int(kept.sum()),
        fragment=int((idle - kept).sum()),
        lent=int(lent.sum()),
        recalled=int(called.sum()),
    )


def ratios(row):
    def share(a, b):
        return a / b if b else ''

    return dict(
        conditional=share(row['breaches'], row['admit']),
        unconditional=share(row['breaches'], row['offers']),
        held_share=share(row['held'], row['free']),
        lent_share=share(row['lent'], row['free']),
        exposed_share=share(row['recalled'], row['lent']),
        covered_share=share(row['lent'] - row['recalled'], row['free']),
    )


def calibrated(x, low, width, start, min_n=300):
    """Exploratory. Raise a reserve until <=1% of admitted fit slots breach.

    Admission and breach counts each decrease, their ratio need not. Count both
    for every integer reserve via reverse cumulative sums, without binary search.
    """
    free = np.floor(x).astype(int)
    safe = np.floor(low / width).astype(int) * width

    def hist(last):
        counts = np.bincount(last[last >= 0], minlength=int(free.max()) + 1)
        return np.cumsum(counts[::-1])[::-1]

    admitted = hist(free - width)
    misses = hist(free - safe - width)
    ok = (
        (admitted >= min_n)
        & (100 * misses <= admitted)
        & (np.arange(len(admitted)) >= np.round(start, 8))
    )
    return int(ok.argmax()) if ok.any() else None


def run(cache, out):
    arrays, env, official = sublet(cache)
    save(out, 'sublet', check(arrays, env, official))
    totals = {}
    rows = []
    diagnostics = []
    for pool, s in arrays.items():
        for h in (1, 3, 6, 12):
            x, low, buffers = traces(s, h, env)
            past = s[: len(s) // 2]
            fx = past[:-h]
            fl = fx - env['drops'](past, 5 * h)
            for width in (1, 8, 64):
                bonus = calibrated(fx, fl, width, buffers['p99'])
                for name, b in dict(buffers, admitted=bonus if bonus is not None else x).items():
                    if name in ('admitted', 'p99'):
                        z = replay(fx, fl, fx if name == 'admitted' and bonus is None else b, width)
                        diagnostics.append(
                            dict(
                                family=family(pool),
                                pool=pool,
                                minutes=5 * h,
                                width=width,
                                policy=name,
                                reserve=(
                                    ('reject' if bonus is None else bonus)
                                    if name == 'admitted'
                                    else int(np.ceil(np.round(b, 8)))
                                ),
                                fit_n=z['offers'],
                                fit_admit=z['admit'],
                                fit_breaches=z['breaches'],
                                fit_conditional=ratios(z)['conditional'],
                            )
                        )
                    counts = replay(x, low, b, width)
                    key = dict(family=family(pool), minutes=5 * h, width=width, policy=name)
                    rows.append(dict(pool=pool, **key, **counts, **ratios(counts)))
                    agg = totals.setdefault(
                        tuple(key.values()),
                        dict(**key, pools=0, miss_target=0, no_offers=0, **dict.fromkeys(counts, 0)),
                    )
                    agg['pools'] += 1
                    agg['no_offers'] += int(counts['admit'] == 0)
                    agg['miss_target'] += int(counts['breaches'] * 100 > counts['admit'])
                    for k, v in counts.items():
                        agg[k] += v
    save(out, 'calibration', diagnostics)
    save(out, 'capacity', rows)
    save(out, 'pools', (dict(**x, **ratios(x)) for x in totals.values()))

    return arrays, env
