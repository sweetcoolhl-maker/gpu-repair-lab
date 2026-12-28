"""Exploratory checks after seeing the primary outcomes."""

from collections import defaultdict
from math import comb
import numpy as np

from .capacity import family, fit, replay, ratios, calibrated
from .model import Group


def by_phase(arrays, env):
    # Shift the first 30-minute offer by 0..25 minutes. Never pool as extra observations.
    for pool, s in arrays.items():
        h = 6
        start = len(s) // 2
        past = s[:start]
        fixed, high, *_ = fit(past, h, env)
        x = past[:-h]
        b = calibrated(x, x - env['drops'](past, 30), 8, fixed)
        for shift in range(h):
            t = np.arange(start + shift, len(s) - h, h)
            low = np.minimum.reduce([s[t + j] for j in range(h + 1)])
            for k, value in [('p99', fixed), ('p999', high), ('admitted', s[t] if b is None else b)]:
                z = replay(s[t], low, value, 8)
                yield dict(
                    family=family(pool), pool=pool, offset_min=5 * shift, policy=k, **z, **ratios(z)
                )


def influence(blocks):
    # Remove one entire calibration file at a time. Always evaluate the same suffix mix.
    logs = [
        (phase, method, i, v)
        for (phase, method), vs in sorted(blocks.items())
        for i, v in enumerate(vs)
    ]
    suffix = np.array([x for *_, v in logs for x in v[len(v) // 2 :]])
    for j, (phase, method, index, _) in enumerate(logs):
        a = [x for i, (*_, v) in enumerate(logs) if i != j for x in v[: len(v) // 2]]
        for d in (1, 2, 8):
            g = Group.build(a, 8, d)
            q = g.maximum.quantile(0.99)
            p = (suffix > q).mean()
            yield dict(
                phase=phase,
                method=method,
                file_index=index,
                domains=d,
                n=len(a),
                margin_us=q,
                single=p,
                gang=1 - (1 - p) ** d,
            )


def counts(n, p):
    # Evaluate until the remaining binomial mass is negligible. Renormalize for round-off.
    weights = []
    for j in range(n + 1):
        weights.append(comb(n, j) * p**j * (1 - p) ** (n - j))
        if sum(weights) > 1 - 1e-12:
            break
    assert abs(1 - sum(weights)) < 1e-11
    return np.array(weights) / sum(weights)


def limited(data, case, distributions, decisions):
    from dataclasses import replace

    p = case.actual
    for n in (50, 200, 1000):
        weights = counts(n, p)
        records = defaultdict(list)
        for j, prob in enumerate(weights):
            c = replace(case, seen=j / n)
            a, b = distributions(c, data)
            groups = defaultdict(list)
            for r in decisions(c, a, b):
                if r['policy'] in ('p99', 'pair', 'priced', 'fixed', 'union'):
                    groups[r['policy']].append(r)
            for policy, rows in groups.items():
                vals = [np.mean([r[k] for r in rows]) for k in ('admit', 'late', 'restart', 'net')]
                records[policy].append(vals)
        for k, series in records.items():
            admission, late, restart, net = weights @ np.array(series)
            base = np.array(records['p99'])[:, -1]
            delta = np.array(series)[:, -1] - base
            yield dict(
                fit_n=n,
                true_p=p,
                policy=k,
                zero_observed=weights[0],
                admission=admission,
                conditional=late / admission,
                restart=restart,
                net=net,
                delta=weights @ delta,
                better=weights[delta > 1e-8].sum(),
                worse=weights[delta < -1e-8].sum(),
            )
