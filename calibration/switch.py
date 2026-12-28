"""Batch-causal switch margin calibration. One prediction per container at a time tick."""

from bisect import bisect_left
from collections import defaultdict
import numpy as np

from lending.inputs import save
from .account import WINDOWS, QUANTILES, counts, ratios, window_name, frontier
from .sources import production


def bucket(util, t, c, lag):
    v = util.get((t - lag, c))
    return -1 if v is None else int(v > 0)


def quantile(sample, q=0.99):
    return float(np.quantile(sample, q, method='higher'))


class History:
    def __init__(self):
        self.t = []
        self.v = []

    def add(self, t, v):
        self.t.append(t)
        self.v.append(v)

    def tail(self, n):
        # Extend backwards to include the entire oldest tied batch.
        i = max(0, len(self.t) - n)
        while i and self.t[i - 1] == self.t[i]:
            i -= 1
        return self.v[i:]


def replay(rows, util, lag):
    batches = defaultdict(list)
    for t, c, v in rows:
        batches[t].append((c, v, bucket(util, t, c, lag)))
    past = History()
    state = defaultdict(History)
    alpha = 0.01
    feedback = {}
    frozen = None
    times = []
    seen = []
    truth = []
    forecasts = defaultdict(list)
    sizes = []
    for t in range(1441):
        j = t - lag
        # Only entire batches become visible. No update from the current tick.
        for c, v, key in batches.get(j, ()):
            past.add(j, v)
            state[key].add(j, v)
        if j in feedback:
            alpha = min(0.1, max(0, alpha + 0.005 * (0.01 - feedback.pop(j))))
        if t == 720:
            frozen = quantile(past.v)
        if not batches.get(t) or len(past.v) < 1000:
            continue
        choices = {}
        for n in WINDOWS:
            sample = past.tail(n)
            for q, b in zip(QUANTILES, np.quantile(sample, QUANTILES, method='higher')):
                choices[window_name(n, q)] = b
        large = past.tail(1000)
        choices['adaptive'] = quantile(large, 1 - alpha)
        start = bisect_left(past.t, j - 59)
        choices['clock'] = quantile(past.v[start:]) if len(past.v) - start >= 100 else choices['w1000']
        if frozen is not None:
            choices['frozen'] = frozen
        span = t - past.t[-1000]
        thresholds = {k: quantile(h.tail(1000)) for k, h in state.items() if len(h.v) >= 100}
        feedback[t] = np.mean([v > choices['adaptive'] for c, v, k in batches[t]])
        if t < 360:
            continue
        for c, v, k in batches[t]:
            times.append(t)
            sizes.append(span)
            seen.append(k)
            truth.append(v)
            for name, b in choices.items():
                if name != 'frozen':
                    forecasts[name].append(b)
            forecasts['duty'].append(thresholds.get(k, choices['w1000']))
            forecasts['frozen'].append(frozen if frozen is not None else np.nan)
    t, y = np.array(times), np.array(truth)
    f = {k: np.array(v) for k, v in forecasts.items()}
    fit = t <= 720 - lag
    assert fit.sum() >= 100

    def cost(name):
        e = y[fit] - f[name][fit]
        return np.maximum(99 * e, -e).sum()

    sel = min(('w1000', 'w300', 'w100'), key=cost)
    f['selected'] = f[sel]
    return t, y, f, np.asarray(sizes), np.asarray(seen), sel


def run(cache, out):
    summary, segments, matching, details = [], [], [], []
    for name, raw, util in production(cache):
        for lag, zeros in [(2, False), (1, False), (6, False)] + (
            [(2, True)] if name == 'pipeline' else []
        ):
            rows = [r for r in raw if zeros or r[2] > 0]
            t, y, f, spans, keys, sel = replay(rows, util, lag)
            key = dict(trace=name, delay=lag, zeros=int(zeros))
            hold = t >= 720
            options = []
            ref = f['w1000']
            for policy, p in f.items():
                z = counts(y[hold], p[hold], ref[hold])
                options.append(dict(**key, policy=policy, **z, **ratios(z)))
                if '_q' in policy:
                    continue
                for i in range(6):
                    if i < 2 and policy in ('frozen', 'selected'):
                        continue
                    idx = (t >= 360 + 180 * i) & (t < 360 + 180 * (i + 1))
                    if idx.any():
                        stats = counts(y[idx], p[idx], ref[idx])
                        segments.append(
                            dict(**key, policy=policy, start=360 + 180 * i, **stats, **ratios(stats))
                        )
            summary.extend(options)
            matching.extend(dict(**key, **r) for r in frontier(options))
            for i in range(6):
                mask = (t >= 360 + 180 * i) & (t < 360 + 180 * (i + 1))
                if mask.any():
                    details.append(
                        dict(
                            **key,
                            start=360 + 180 * i,
                            records=int(mask.sum()),
                            active_ticks=len(set(t[mask])),
                            missing_duty=int((keys[mask] < 0).sum()),
                            span_median=np.median(spans[mask]),
                            span_max=spans[mask].max(),
                            observed_p99_s=quantile(y[mask]),
                            selection=sel
                        )
                    )
    save(out, 'latency', summary)
    save(out, 'latency_blocks', segments)
    save(out, 'load', details)
    save(out, 'latency_frontier', matching)
