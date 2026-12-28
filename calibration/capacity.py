"""Loans in whole groups. A drop from start j is known after six five-minute slots."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from lending.inputs import save, sublet
from lending.capacity import family
from .account import counts, aggregate, frontier, window_name, WINDOWS, QUANTILES
from .sources import upstream

H = 6


def loan(x, reserve, width):
    return np.maximum(0, (np.floor(x) - np.ceil(np.round(reserve, 8))) // width) * width


def sliding(hist, qs):
    n = hist.shape[1]
    cut = np.ceil(np.array(qs) * (n - 1)).astype(int)
    return np.partition(hist, np.unique(cut), axis=1)[:, cut].T


def margins(s, d, t, lag=0, full=True, h=H):
    # The latest available capacity sample is at t. lag applies to labels and monitoring only.
    end = t - h - lag
    assert np.min(end) >= 999
    hist = sliding_window_view(d, 1000)[end - 999]
    q = QUANTILES if full else (0.99,)
    out = {}
    for w in WINDOWS:
        for a, values in zip(q, sliding(hist[:, -w:], q)):
            out[window_name(w, a)] = values
    if full:
        # Retrospective stress test against more single windows, especially their maxima.
        for w in (50, 150, 200, 400, 500, 600, 700, 800, 900):
            for a, values in zip((0.99, 0.995, 1.0), sliding(hist[:, -w:], (0.99, 0.995, 1.0))):
                out[window_name(w, a)] = values
    base = out['w1000']
    out['mature'] = np.maximum(base, hist[:, -h:].max(axis=1))
    # Incomplete windows are not training labels. Their drops so far are observable lower bounds.
    z = sliding_window_view(s, h)[t - lag - h + 1]
    partial = (z - np.minimum.accumulate(z[:, ::-1], axis=1)[:, ::-1]).max(axis=1)
    out['partial'] = np.maximum(base, partial)
    out['both'] = np.maximum(out['mature'], partial)
    # Alternative conditional margin: 300 closest historical starting capacities.
    # Resolve distance ties by recency, with no information from their outcomes.
    xhist = sliding_window_view(s, 1000)[end - 999]
    dist = np.abs(xhist - s[t, None])
    cut = np.partition(dist, 299, axis=1)[:, 299, None]
    near = dist < cut
    equal = dist == cut
    near |= equal & (
        np.cumsum(equal[:, ::-1], axis=1)[:, ::-1] <= (300 - near.sum(axis=1, keepdims=True))
    )
    out['local'], out['local995'] = sliding(hist[near].reshape(-1, 300), (0.99, 0.995))
    # Additional challenges, designed after the first 30-minute readout.
    out['local_guard'] = np.maximum(out['local'], hist[:, -h:].max(axis=1))
    out['fraction'] = s[t] * sliding(hist / np.maximum(xhist, 1), (0.99,))[0]
    out['last'] = np.maximum(base, hist[:, -1])
    out['two_windows'] = np.maximum(out['w100'], base)
    out['linear'] = np.quantile(hist, 0.99, axis=1)
    middle = np.median(xhist, axis=1)
    region = (xhist <= middle[:, None]) == (s[t] <= middle)[:, None]
    out['bin_1000'] = np.where(
        region.sum(axis=1) >= 100, np.where(region, hist, -1).max(axis=1), hist.max(axis=1)
    )
    out['maximum'] = hist.max(axis=1)
    if full:
        # Strong controls use the same current headroom. Include an ordinary median split.
        ratio = hist / np.maximum(xhist, 1)
        for w in WINDOWS:
            for q, vals in zip(QUANTILES, sliding(ratio[:, -w:], QUANTILES)):
                out[f'rel{w}_{round(q*1000)}'] = s[t] * vals
        pivot = np.median(xhist, axis=1)
        same = (xhist <= pivot[:, None]) == (s[t] <= pivot)[:, None]
        n = same.sum(axis=1)
        ordered = np.sort(np.where(same, hist, np.inf), axis=1)
        for q in QUANTILES:
            choice = ordered[np.arange(len(t)), np.ceil(q * (n - 1)).astype(int)]
            out[f'bin_{round(q*1000)}'] = np.where(n >= 100, choice, out[window_name(1000, q)])
    return out


def select(s, d, mid, width, lag):
    # Rolling-origin validation on the last part of the prefix after a full 1000-label warmup.
    # Short series fall back to the reference rather than comparing different warmups.
    t = np.arange(max(mid // 2, 999 + H + lag), mid - H - lag, H)
    if len(t) < 100:
        return 'w1000'
    m = margins(s, d, t, lag, False)
    safe = loan(s[t] - d[t], 0, width)

    def cost(name):
        e = loan(s[t], m[name], width) - safe
        return (np.maximum(-e, 0) + 99 * np.maximum(e, 0)).sum()

    return min(('w1000', 'w300', 'w100'), key=cost)


def replay(s, d, t, m, width):
    x = s[t]
    safe = loan(x - d[t], 0, width)
    b = loan(x, m['w1000'], width)
    for policy, buffer in m.items():
        p = loan(x, buffer, width)
        yield dict(policy=policy, **counts(-safe, -p, -b, np.floor(x)))


def run(cache, out):
    arrays, env, _ = sublet(cache)
    ref = upstream(cache)
    rows, blocks, checks, extra = [], [], [], []
    horizons = []
    for pool, s in arrays.items():
        mid = len(s) // 2
        d = env['drops'](s, H * 5)
        kind = family(pool)
        t = np.arange(mid, len(d), H)
        for h in (3, 12):
            future = env['drops'](s, h * 5)
            starts = np.arange(mid, len(future), h)
            starts = starts[starts >= 999 + h]
            options = margins(s, future, starts, 0, False, h)
            for r in replay(s, future, starts, options, 8):
                horizons.append(dict(family=kind, pool=pool, minutes=h * 5, **r))
        fixed = (
            env['buffer_curve'](s[:mid], H * 5)['env'][H * 5]['p99'] * s[:mid].mean()
            if s[:mid].mean()
            else 0.0
        )
        # Exact reference on all starts, including starts between decisions.
        author = ref['trailing_window'](d, 0.01, 0, 1000, H)['q']
        aci = ref['aci_clipped'](d, 0.01, 0.001, 1000, 100, H)['q']
        m = margins(s, d, t)
        assert np.array_equal(author[t], m['w1000'])
        m['frozen'] = np.full(len(t), fixed)
        m['aci'] = aci[t]
        m['selected'] = m[select(s, d, mid, 8, 0)]
        checks.append(
            dict(
                pool=pool,
                n=len(t),
                different=np.count_nonzero(author[t] != m['w1000']),
                selection=select(s, d, mid, 8, 0),
                equal_to_max=np.mean(m['w100'] == sliding_window_view(d, 100)[t - H - 99].max(axis=1)),
            )
        )
        for r in replay(s, d, t, m, 8):
            rows.append(dict(family=kind, pool=pool, **r))
        for block, idx in enumerate(np.array_split(np.arange(len(t)), 6)):
            sub = {
                k: v[idx] for k, v in m.items() if not k.startswith(('bin_', 'rel')) or k == 'bin_1000'
            }
            for r in replay(s, d, t[idx], sub, 8):
                blocks.append(dict(family=kind, pool=pool, block=block, **r))
        for shift, lag in [(i, 0) for i in range(H)] + [(0, 1), (0, 6)]:
            times = np.arange(mid + shift, len(d), H)
            times = times[times >= 999 + H + lag]
            table = margins(s, d, times, lag, False)
            if lag:
                table['fresh1000'] = margins(s, d, times, 0, False)['w1000']
            for width in (1, 8, 64) if shift == lag == 0 else (8,):
                for r in replay(s, d, times, table, width):
                    extra.append(dict(family=kind, pool=pool, width=width, shift=shift, lag=lag, **r))
    totals = aggregate(rows, ['family', 'policy'])
    save(out, 'matched', matched(rows, totals))
    save(out, 'context', matched(rows, totals, True))
    save(out, 'reference', checks)
    save(out, 'capacity', rows)
    save(out, 'horizons', aggregate(horizons, ['family', 'minutes', 'policy']))
    save(out, 'capacity_blocks', blocks)
    save(out, 'sensitivity', aggregate(extra, ['family', 'width', 'shift', 'lag', 'policy']))
    save(out, 'pools', totals)
    totals = [r for r in totals if not r['policy'].startswith(('bin_', 'rel'))]
    save(
        out,
        'pool_frontier',
        (
            dict(family=k, **r)
            for k in ('spot', 'maas', 'extra')
            for r in frontier([x for x in totals if x['family'] == k])
        ),
    )


def matched(rows, totals, context=False):
    """At equal loan volume, grant the single-window challenger hindsight over all mixtures."""
    for family in ('spot', 'maas', 'extra'):
        for pool in ['all'] + sorted({r['pool'] for r in rows if r['family'] == family}):
            table = (
                [r for r in totals if r['family'] == family]
                if pool == 'all'
                else [r for r in rows if r['pool'] == pool]
            )
            candidates = [
                r
                for r in table
                if r['policy'].startswith('w')
                or r['policy'] == 'frozen'
                or (context and r['policy'].startswith(('rel', 'bin_')))
            ]
            for r in table:
                if r['policy'] not in (
                    'local',
                    'two_windows',
                    'mature',
                    'fraction',
                    'aci',
                    'selected',
                    'local_guard',
                    'local995',
                ):
                    continue
                target = r['lent']
                for k in ('short', 'breaches'):
                    choices = [
                        (s[k], s['policy'], s['policy'], 1.0) for s in candidates if s['lent'] == target
                    ]
                    for a in candidates:
                        for b in candidates:
                            if a['lent'] < target < b['lent']:
                                p = (b['lent'] - target) / (b['lent'] - a['lent'])
                                choices.append((p * a[k] + (1 - p) * b[k], a['policy'], b['policy'], p))
                    best = min(choices) if choices else None
                    yield dict(
                        family=family,
                        pool=pool,
                        policy=r['policy'],
                        target_lent=target,
                        metric=k,
                        actual=r[k],
                        best_single=best[0] if best else '',
                        delta=best[0] - r[k] if best else '',
                        low=best[1] if best else '',
                        high=best[2] if best else '',
                        weight_low=best[3] if best else '',
                    )
