"""Common loss and warning definitions across separate domains. Never pool different units."""

import numpy as np


def counts(required, protected, baseline, free=None):
    # A larger value is more conservative. For capacity these are negative loan counts.
    y, p, b = map(np.asarray, (required, protected, baseline))
    assert y.shape == p.shape == b.shape
    over = y - p
    missed = over > 0
    false_base = y > b
    alarm = p > b

    def n(mask):
        return int(np.count_nonzero(mask))

    return dict(
        n=len(y),
        admit=n(p < 0) if free is not None else len(y),
        breaches=n(missed),
        reference_misses=n(false_base),
        tp=n(alarm & false_base),
        fp=n(alarm & ~false_base),
        fn=n(~alarm & false_base),
        prevented=n(false_base & ~missed),
        introduced=n(~false_base & missed),
        idle=float(np.maximum(-over, 0).sum()),
        short=float(np.maximum(over, 0).sum()),
        extra_idle=float(np.maximum(0, np.maximum(-over, 0) - np.maximum(b - y, 0)).sum()),
        free=float(free.sum()) if free is not None else 0.0,
        lent=float(-p.sum()) if free is not None else 0.0,
    )


def ratios(z):
    def rate(a, b):
        return a / b if b else ''

    return dict(
        miss_rate=rate(z['breaches'], z['admit']),
        lend_share=rate(z['lent'], z['free']),
        false_positive_rate=rate(z['fp'], z['n'] - z['reference_misses']),
        precision=rate(z['tp'], z['tp'] + z['fp']),
        recall=rate(z['tp'], z['reference_misses']),
        **{f'cost{p}': (z['idle'] + p * z['short']) / z['n'] for p in (9, 49, 99, 199)},
    )


def aggregate(rows, keys):
    groups = {}
    for r in rows:
        key = tuple(r[k] for k in keys)
        if key not in groups:
            groups[key] = {k: 0 for k in r if k in FIELDS}
        for k in groups[key]:
            groups[key][k] += r[k]
    return [dict(**dict(zip(keys, k)), **v, **ratios(v)) for k, v in groups.items()]


FIELDS = 'n admit breaches reference_misses tp fp fn prevented introduced idle short extra_idle free lent'.split()


def frontier(pool):
    # Retrospective advantage to the simple controls. Randomize between two fixed policies
    # to match the evaluated idle budget in expectation, minimizing total shortfall.
    fixed = [r for r in pool if r['policy'].startswith('w') or r['policy'] == 'frozen']

    def best(budget):
        opts = [(r['short'], r['policy'], r['policy'], 1.0) for r in fixed if r['idle'] <= budget]
        for a in fixed:
            for b in fixed:
                if a['idle'] < budget < b['idle']:
                    w = (b['idle'] - budget) / (b['idle'] - a['idle'])
                    opts.append((w * a['short'] + (1 - w) * b['short'], a['policy'], b['policy'], w))
        return min(opts) if opts else None

    for r in pool:
        if r in fixed:
            continue
        ans = best(r['idle'])
        yield dict(
            policy=r['policy'],
            idle=r['idle'],
            short=r['short'],
            best_simple=ans[0] if ans else '',
            saved=ans[0] - r['short'] if ans else '',
            left=ans[1] if ans else '',
            right=ans[2] if ans else '',
            weight_left=ans[3] if ans else '',
        )


def window_name(n, q):
    return f'w{n}' if q == 0.99 else f'w{n}_q{round(q*1000)}'


WINDOWS = (100, 300, 1000)
QUANTILES = (0.9, 0.95, 0.975, 0.98, 0.99, 0.995, 0.999, 1.0)
