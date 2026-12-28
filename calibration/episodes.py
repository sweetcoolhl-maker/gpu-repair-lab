"""False-alarm matched monitoring. Only this experiment has known change times."""

import numpy as np
from lending.inputs import save

HISTORY = 500
LENGTH = 300
N = 4096


def monitors(events):
    c = np.cumsum(events, axis=1, dtype=int)
    for w in (50, 100, 300):
        yield 'count' + str(w), c - np.pad(c[:, :-w], ((0, 0), (w, 0)))
    # Bernoulli likelihood ratio 1% vs 5%. CUSUM reset to zero.
    y = c * np.log(5) + (np.arange(1, c.shape[1] + 1) - c) * np.log(0.95 / 0.99)
    yield 'cusum', np.round(y - np.minimum(0, np.minimum.accumulate(y, axis=1)), 10)


def threshold(max_scores, rate):
    # Aim for the same probability of any alarm over 300 decisions under the null.
    cut = np.quantile(max_scores, 1 - rate, method='higher')
    share = (rate - np.mean(max_scores > cut)) / np.mean(max_scores == cut)
    return cut, float(np.clip(share, 0, 1))


def alarms(scores, cut, share, tie):
    # A single independent coin per path, not per decision.
    return (scores > cut) | ((scores == cut) & (tie[:, None] < share))


def simulate():
    rng = np.random.default_rng(2701)
    size = (N, HISTORY + LENGTH)
    null = rng.random(size) < 0.01
    draws = rng.random(size)
    tie = rng.random(N)
    for lag in (1, 6, 30):
        section = slice(HISTORY - lag, HISTORY + LENGTH - lag)
        cuts = {k: threshold(z[:, section].max(axis=1), 0.05) for k, z in monitors(null)}
        for kind, p in [('null', 0.01), ('pulse', 0.01), ('mild', 0.02), ('sustained', 0.05)]:
            events = draws < 0.01
            events[:, HISTORY:] = draws[:, HISTORY:] < p
            if kind == 'pulse':
                events[:, HISTORY] = True
            for k, z in monitors(events):
                cut, share = cuts[k]
                a = alarms(z[:, section], cut, share, tie)
                first = np.where(a.any(axis=1), a.argmax(axis=1), LENGTH)
                later = events[:, HISTORY:]
                yield dict(
                    case=kind,
                    lag=lag,
                    method=k,
                    n=N,
                    cut=cut,
                    tie_probability=share,
                    alarm_at_onset=int(a[:, 0].sum()),
                    within20=int((first < 20).sum()),
                    within50=int((first < 50).sum()),
                    within100=int((first < 100).sum()),
                    any_alarm=int((first < LENGTH).sum()),
                    no_alarm=int((first == LENGTH).sum()),
                    restricted_delay=first.mean(),
                    alarm_ticks=int(a.sum()),
                    tp=int((a & later).sum()),
                    fp=int((a & ~later).sum()),
                    fn=int((~a & later).sum()),
                )


def run(out):
    save(out, 'episodes', simulate())
