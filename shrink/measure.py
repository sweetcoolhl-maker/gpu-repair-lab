"""Pair occupancy and service. Fleet mixtures preserve whole schedules, including renewal costs."""

from collections import defaultdict
import csv
import numpy as np

from lending.inputs import save
from .supply import LOW, HIGH, PATHS, old_weight


def read_paths(file, out):
    with file.open() as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames[7:]
        rows = sorted(reader, key=lambda r: tuple(r.values())[:7])
    save(out, 'paths', rows)
    cases = defaultdict(dict)
    for r in rows:
        key = r['trace'], float(r['rate']), int(r['phase']), r['mode']
        path = tuple(int(r[k]) for k in ('prev', 'length', 'next'))
        assert path not in cases[key]
        width = 2 if r['mode'] == 'pooled' else 1
        cases[key][path] = [float(r[k]) / width for k in names]
    tables = {k: np.array([v[p] for p in PATHS]) for k, v in cases.items()}
    assert all(len(set(t[:, 0])) == 1 for t in tables.values())
    return tables, names


def summarize(z, names):
    exposure = z[-1] + z[names.index('return_lag')]
    denom = z[-2] * 1800
    d = dict(zip(names, z[:-2]))
    n = d['offered']
    c = d['complete']
    assert abs(c + d['drop'] + d['queue_fail'] - n) < 0.01
    return dict(
        rps=c / denom,
        tokens_s=d['tokens'] / denom,
        goodput=d['good'] / denom,
        good_rate=d['good'] / n,
        strict=d['strict'] / n,
        smooth=d['smooth'] / n,
        dynamo_fail=(d['good'] - d['good_single']) / n,
        ttft_miss=d['ttft_bad'] / n,
        tpot_miss=d['tpot_bad'] / n,
        gap_miss=d['gap_bad'] / n,
        failed=1 - c / n,
        interrupted_ppm=1e6 * d['interrupted'] / n,
        retries_ppm=1e6 * d['retried'] / n,
        recovered_good_ppm=1e6 * d['good_retry'] / n,
        replay_tokens_per_job=d['replay_tokens'] / n,
        duplicates_per_job=d['duplicate_tokens'] / n,
        kv_gib_per_k=1000 * d['kv_gib'] / n,
        late_per_lane_s=d['return_lag'] / z[-2],
        gpu_s_per_lane=exposure / z[-2],
        goodput_per_gpu=d['good'] / (denom + exposure),
    )


def matrix(weights):
    return np.array([[r[f'p{a}{l}{b}'] for a, l, b in PATHS] for r in weights], dtype=float)


def summarize_paths(weights, table):
    h = matrix(weights)
    w = defaultdict(lambda: np.zeros(len(PATHS)))
    for r, v in zip(weights, h):
        w[r['policy']] += v
    n = np.array([l * 300 for a, l, b in PATHS])
    return {k: np.r_[v @ table, v.sum(), v @ n] for k, v in w.items()}


def blend(r, names, weight):
    """Match charged GPU seconds including copy and in-flight overrun."""
    i = names.index('return_lag')

    def area(z):
        return z[-1] + z[i]

    def mix(w):
        return r[LOW] * w + r[HIGH] * (1 - w)

    a, b, t = map(area, [r[LOW], r[HIGH], r['local']])
    r['promised'] = mix(weight)
    r['exposure'] = mix((b - t) / (b - a)) if a < t < b else None
    if r['exposure'] is not None:
        assert abs(area(r['exposure']) - t) < 0.001
    return r


def best(r, names):
    # Upper envelope of static mixtures in hindsight. One independent control per metric.
    i = names.index('return_lag')
    target = r['local']

    def area(v):
        return v[-1] + v[i]

    t = area(target)
    options = [
        (k, area(v), v)
        for k, v in r.items()
        if k.startswith(('w', 'rel', 'bin_')) or k in ('none', 'frozen')
    ]
    pairs = []
    for k, x, v in options:
        if x == t:
            pairs.append((k, k, 1.0, v))
        if x >= t:
            continue
        for j, y, u in options:
            if y > t:
                weight = (y - t) / (y - x)
                pairs.append((k, j, weight, weight * v + (1 - weight) * u))
    if not pairs:
        return
    for metric in ('good', 'complete', 'tokens'):
        pos = names.index(metric)
        a, b, p, v = max(pairs, key=lambda q: q[3][pos])
        yield dict(
            metric=metric,
            local=target[pos] / target[0],
            control=v[pos] / target[0],
            delta=(target[pos] - v[pos]) / target[0],
            left=a,
            right=b,
            weight=p,
        )


def run(weights, common, file, out):
    tables, names = read_paths(file, out)
    w = old_weight()
    miss_weight = old_weight("breaches")
    outputs, comparisons, envelope, checks = [], [], [], []
    # Preaggregate independent phases before reporting the headline.
    avg = defaultdict(list)
    for (trace, rate, phase, mode), m in sorted(tables.items()):
        avg[trace, rate, mode].append(m)
    subsets = {'all': weights}
    for k in sorted(set(r['pool'] for r in weights)):
        subsets[k] = [r for r in weights if r['pool'] == k]
    for b in range(6):
        subsets[f'block{b}'] = [r for r in weights if r['block'] == b]
    # Cache multiplicities once per subset.
    sums = {}
    for k, part in subsets.items():
        sums[k] = summarize_paths(part, np.eye(len(PATHS)))

    def score(k, table):
        raw = {arm: np.r_[v[:-2] @ table, v[-2:]] for arm, v in sums[k].items()}
        return blend(raw, names, w)

    shared = summarize_paths(common, np.eye(len(PATHS)))
    changes = []
    for (trace, rate, mode), arr in sorted(avg.items()):
        key = dict(trace=trace, rate=rate, mode=mode)
        assert len(arr) == 4
        m = np.mean(arr, axis=0)
        population = score('all', m)
        idx = names.index('return_lag')

        def area(k):
            return population[k][-1] + population[k][idx]

        ratio = (area(HIGH) - area("local")) / (area(HIGH) - area(LOW))
        for arm, p in [('promised', w), ('exposure', ratio)]:
            equal = p * shared[LOW] + (1 - p) * shared[HIGH]
            same = np.r_[equal[:-2] @ m, equal[-2:]]
            a, b = [summarize(population[k] - same, names) for k in ('local', arm)]
            frac = 1 - same[-2] / population['local'][-2]
            assert 0 < frac <= 1
            changes.append(
                dict(
                    **key,
                    control=arm,
                    weight_low=p,
                    changed_fraction=frac,
                    local_good=a['good_rate'],
                    control_good=b['good_rate'],
                    **{j: a[j] - b[j] for j in a},
                )
            )
        population['breaches'] = (
            miss_weight * population['w300_q1000'] + (1 - miss_weight) * population['frozen']
        )
        for arm in (
            'none',
            'breaches',
            'w1000',
            'w300',
            'bin_1000',
            'local',
            'local995',
            'rel300_990',
            LOW,
            HIGH,
            'promised',
            'exposure',
        ):
            outputs.append(dict(**key, policy=arm, **summarize(population[arm], names)))
        for row in best(population, names):
            envelope.append(dict(**key, **row))
        for arm in ('promised', 'exposure', 'breaches', 'w1000'):
            a, b = [summarize(population[k], names) for k in ('local', arm)]
            comparisons.append(dict(**key, control=arm, **{j: a[j] - b[j] for j in a}))
        if mode == 'rebuild':
            for k, phase, table in [(x, -1, m) for x in subsets] + [
                ('all', i, p) for i, p in enumerate(arr)
            ]:
                data = score(k, table)
                for arm in ('promised', 'exposure'):
                    if data[arm] is None:
                        continue
                    a, b = [summarize(data[j], names) for j in ('local', arm)]
                    checks.append(
                        dict(**key, subset=k, phase=phase, control=arm, **{j: a[j] - b[j] for j in a})
                    )
    trials = []
    index = {(r['trace'], r['rate'], r['policy']): r for r in outputs if r['mode'] == 'rebuild'}
    for r in outputs:
        if r['mode'] not in ('drain2', 'drain10') or r['policy'] not in ('local', 'promised', 'w1000'):
            continue
        base = index[r['trace'], r['rate'], r['policy']]
        trials.append(
            {k: v if k in ('trace', 'rate', 'mode', 'policy') else v - base[k] for k, v in r.items()}
        )
    for name, rows in [
        ('changed', changes),
        ('drain', trials),
        ('service', outputs),
        ('delta', comparisons),
        ('frontier', envelope),
        ('sensitivity', checks),
    ]:
        save(out, name, rows)
