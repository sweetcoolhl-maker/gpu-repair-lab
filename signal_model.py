"""Paired transparent forecasts. NumPy only. No label or ID in the features."""

from collections import defaultdict
import math
import numpy as np
from signal_trace import TTL

MODELS = ('local', 'node', 'cluster', 'both', 'lag')


def local_features(gpus, hosts, duration, previous, last_gap, age, time):
    log = math.log1p
    phase = 2 * math.pi * time / 86400
    return [
        log(gpus),
        log(hosts),
        log(duration),
        log(previous),
        float(previous > 0),
        log(max(last_gap, 0)),
        float(last_gap < 0),
        float(30 < last_gap < TTL),
        log(age),
        math.cos(phase),
        math.sin(phase),
        *(float(duration > sec) for sec in (30, 120, 300, 1800, 7200)),
    ]


def features(row, signal, kind):
    x = local_features(
        row.gpus,
        row.hosts,
        row.duration,
        row.previous,
        row.last_gap,
        row.release - row.submitted,
        row.release,
    )
    now, lag = signal
    obs = lag if kind == 'lag' else now
    if kind in ('node', 'both', 'lag'):
        x.append(obs.reuse)
    if kind in ('cluster', 'both', 'lag'):
        x.extend(math.log1p(v) for v in obs[1:])
    return x


def predict(train, y, test):
    # Standardize on training data only. Clip extreme standardized inputs
    # (including binary flags that are nearly absent). Ridge excludes intercept.
    scale = train.std(0).clip(min=0.1)
    mean = train.mean(0)

    def design(x):
        return np.column_stack((np.ones(len(x)), ((x - mean) / scale).clip(-5, 5)))

    x = design(train)
    z = design(test)
    beta = np.zeros(x.shape[1])
    ridge = 10 * np.eye(x.shape[1])
    ridge[0, 0] = 0

    def sigmoid(a):
        return 1 / (1 + np.exp(-a.clip(-35, 35)))

    for _ in range(30):
        p = sigmoid(x @ beta)
        h = x.T @ (x * (p * (1 - p))[:, None]) + ridge
        step = np.linalg.solve(h, x.T @ (p - y) + ridge @ beta)
        beta -= step
        if max(abs(step)) < 1e-9:
            break
    else:
        raise ArithmeticError('nonconvergence')
    return sigmoid(z @ beta).round(8)


def clustered(differences, groups):
    # Cluster sandwich (intercept only), fixing forecasts and realized split.
    n = len(groups)
    avg = sum(differences) / n
    residual = defaultdict(float)
    for d, k in zip(differences, groups):
        residual[k] += d - avg
    g = len(residual)
    se = math.sqrt(g / (g - 1) * sum(v * v for v in residual.values())) / n
    return avg, avg - 1.96 * se, avg + 1.96 * se


def split(rows, cut):
    train = [i for i, a in enumerate(rows) if a.release + TTL < cut]
    test = [i for i, a in enumerate(rows) if a.submitted >= cut]
    assert not {rows[i].group for i in train} & {rows[i].group for i in test}
    return train, test


def forecast(rows, observations, train, test, delay, tag):
    active = lambda ids: [i for i in ids if rows[i].gap > delay]
    tr, te = active(train), active(test)
    groups = [rows[i].group for i in te]
    times = [rows[i].gap - delay for i in tr if rows[i].gap < TTL]
    seconds = round(sum(times) / len(times), 8)
    ys = {'start': [int(x.gap < TTL) for x in rows], 'hosts': [x.all_hosts for x in rows]}
    scores = []
    out = {}
    matrices = {k: np.array([features(rows[i], observations[i], k) for i in tr + te]) for k in MODELS}
    for target, labels in ys.items():
        y = np.array([labels[i] for i in tr])
        actual = np.array([labels[i] for i in te])
        loss = {}
        for kind, x in matrices.items():
            pred = predict(x[: len(tr)], y, x[len(tr) :])
            if target == 'start':
                out[kind] = dict(zip(te, map(float, pred)))
            loss[kind] = (pred - actual) ** 2
            delta = clustered(loss[kind] - loss['local'], groups)
            scores.append(
                [
                    tag,
                    delay,
                    target,
                    kind,
                    len(tr),
                    len(te),
                    len(set(groups)),
                    sum(actual),
                    sum(observations[i][0].reuse for i in te),
                    np.mean(pred),
                    np.mean(loss[kind]),
                    *delta,
                ]
            )
    return scores, out, seconds
