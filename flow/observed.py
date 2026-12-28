"""Event-level analysis of the matched public client runs. No raw events are exported."""

import numpy as np
from .audit import bounds, classify, wait, gym_export, report
from .reference import sources, measured, native, PAIRS, Sample
from lending.inputs import save

SPEEDS = (5, 10, 20)
CUTS = (50, 100, 150, 200, 250, 300, 500, 750, 1000, 2000)
BUDGETS = (0, 100, 250, 500, 1000)


def pct(x):
    return float(np.percentile(x, 95))


def events(records, speed, cap):
    w = np.array([wait(x.gaps, speed, cap) for x in records])
    return dict(
        ttft=np.array([x.first for x in records]),
        wait=w,
        visible=np.array([x.first for x in records]) + w,
        mean_ok=np.array([int(x.passed) for x in records]),
        within=np.array([int(x.passed and v <= 0.100000001) for x, v in zip(records, w)]),
        longest=np.array([x.longest for x in records]),
    )


def counts(truth, alert):
    return dict(
        hit=int(sum(truth & alert)),
        false_alert=int(sum(~truth & alert)),
        missed=int(sum(truth & ~alert)),
        clear=int(sum(~truth & ~alert)),
    )


def transport(x, k):
    # A separate, synthetic chunking intervention. Compare interval knowledge
    # against the very same coalesced deliveries with multiplicities preserved.
    times = np.cumsum([0.0] + x.gaps)
    ends = list(range(k - 1, x.n, k))
    if not ends or ends[-1] != x.n - 1:
        ends.append(x.n - 1)
    sizes = np.diff([-1] + ends)
    arrivals = times[ends]
    return np.diff(arrivals), np.diff(np.repeat(arrivals, sizes))


def mask(records):
    for k in (2, 4, 8):
        compressed = [transport(x, k) for x in records]
        for speed in SPEEDS:
            stats = dict(
                known=0,
                ambiguous=0,
                over=0,
                within=0,
                naive_overcall=0,
                endpoint_known=0,
                mean_pass=0,
                mean_known=0,
                mean_endpoint_known=0,
            )
            for x, (observed, exact) in zip(records, compressed):
                lo, hi = bounds(observed, x.n, speed)
                actual = wait(exact, speed)
                assert lo - 1e-9 <= actual <= hi + 1e-9
                if len(observed) == x.n - 1:
                    continue
                # Same evidence except event positions. The endpoint-only baseline
                # may also use the output count, with arbitrary delivery between.
                elapsed = sum(observed)
                endpoint = classify(
                    max(0.0, elapsed - (x.n - 1) / speed), max(0.0, elapsed - 1 / speed), 0.1
                )
                decision = classify(lo, hi, 0.1)
                assert endpoint == 'unknown' or decision == endpoint
                stats['endpoint_known'] += int(endpoint != 'unknown')
                if x.first + sum(x.gaps[: k - 1]) <= 2 and elapsed <= 0.05 * (x.n - 1):
                    stats['mean_pass'] += 1
                    stats['mean_endpoint_known'] += int(endpoint != 'unknown')
                    stats['mean_known'] += int(decision != 'unknown')
                if decision == 'unknown':
                    stats['ambiguous'] += 1
                else:
                    assert decision == classify(actual, actual, 0.1)
                    stats['known'] += 1
                    stats[decision] += 1
                stats['naive_overcall'] += int(hi > 0.100000001 and actual <= 0.100000001)
            yield dict(chunk=k, speed=speed, **stats)


def compare(pair, a, b, records):
    blocks = np.array_split(np.arange(len(records)), 6)
    for metric in a:
        x, y = a[metric], b[metric]
        d = y - x
        omit = [float(np.delete(d, g).mean()) for g in blocks]
        yield dict(
            **pair,
            metric=metric,
            base=x.mean(),
            other=y.mean(),
            change=d.mean(),
            p95_base=pct(x),
            p95_other=pct(y),
            lower=int(sum(d < -1e-9)),
            higher=int(sum(d > 1e-9)),
            blocks_lower=sum(np.mean(d[g]) < -1e-9 for g in blocks),
            omit_min=min(omit),
            omit_max=max(omit)
        )


def export_check(data):
    # The two export shapes below encode the SAME completions, without rerunning servers.
    base = [
        dict(
            terminal_status="completed",
            output_length=x.n,
            ttft_ms=x.first * 1000,
            e2e_latency_ms=(x.first + sum(x.gaps)) * 1000,
        )
        for x in data
    ]
    detailed = dict(
        output_lens=[x.n for x in data],
        ttfts=[x.first for x in data],
        itls=[x.gaps for x in data],
        latencies=[x.first + sum(x.gaps) for x in data],
        errors=[''] * len(data),
    )
    augmented = gym_export(
        [dict(r, content_gaps_ms=[1000 * g for g in x.gaps]) for r, x in zip(base, data)], True
    )
    for speed in SPEEDS:
        s, t, u = [report(obj, speed, 0.1) for obj in (gym_export(base), detailed, augmented)]
        assert s['mean_pass'] == t['mean_pass'] == u['mean_pass']
        assert s['within'] <= t['within'] <= s['within'] + s['unknown']
        assert (
            t['within']
            == u['within']
            == sum(x.passed and wait(x.gaps, speed) <= 0.100000001 for x in data)
        )
        assert not t['unknown'] and not u['unknown']
        yield dict(
            speed=speed,
            mean_ok=t['mean_pass'],
            gym_certain=s['within'],
            gym_unknown=s['unknown'],
            vllm_within=t['within'],
            vllm_over=t['over'],
            augmented_within=u['within'],
        )


def get_runs(cache, out):
    exports = []
    src = sources(cache)
    legacy = []
    paired = []
    ablation = []
    curves = []
    chunks = []
    by_arm = {}
    for rate, name, data, s in measured(cache):
        key = dict(load=rate, arm=name)
        z = native(src, data)
        exports.extend(dict(**key, **r) for r in export_check(data))
        etalon = src['etalon']
        author = [etalon([x.first, *x.gaps], 10, 0.1) for x in data]
        fluid = 1 - sum(v[1] for v in author) / sum(v[2] for v in author)
        assert abs(fluid - s['fluidity']) < 1e-9
        legacy.append(
            dict(
                **key,
                requests=len(data),
                tokens=s['tokens'],
                **z,
                fluidity=fluid,
                author_pass=sum(int(v[1] == 0) for v in author),
                swap_s=s['swap_time_total_s'],
                swaps=s['swaps'],
                resumed_full_run=s['requests_resumed_after_preemption'],
                simultaneous=sum(sum(g == 0 for g in x.gaps) for x in data)
            )
        )
        chunks.extend(dict(**key, **r) for r in mask(data))
        for speed in SPEEDS:
            e = [etalon([x.first, *x.gaps], 2, 1 / speed, True) for x in data]
            # Reference playback control only. Treat each text token as one unit,
            # without implying that audio thresholds are human reading targets.
            play = np.array(
                [
                    src['play'](
                        np.cumsum([0.0, *x.gaps]).tolist(), [1] * x.n, speed, 1, 1, 0.1
                    ).max_underrun_seconds
                    for x in data
                ]
            )
            for cap in (None, 2.0):
                v = events(data, speed, cap)
                k = dict(**key, speed=speed, cap=cap or 'unlimited')
                by_arm[rate, name, speed, cap] = v
                if cap is None:
                    assert np.all(play <= v['wait'] + 1e-8)
                    assert all((y[1] > 0) == (w > 1e-9) for y, w in zip(e, v['wait']))
                for budget in BUDGETS:
                    threshold = budget / 1000
                    alert = v['wait'] > threshold + 1e-9
                    ok = v['mean_ok'].astype(bool)
                    ablation.append(
                        dict(
                            **k,
                            budget_ms=budget,
                            over=int(sum(alert)),
                            mean_ok_over=int(sum(alert & ok)),
                            qualified=int(sum(ok & ~alert)),
                            playback_peak_over=int(sum(play > threshold + 1e-9)),
                            mean_wait=v['wait'].mean(),
                            p95_wait=pct(v['wait']),
                            first_mean=v['ttft'].mean(),
                            total_mean=v['visible'].mean(),
                            total_p95=pct(v['visible']),
                            total_gt_2=int(sum(v['visible'] > 2)),
                            etalon_ignore_first_any_miss=sum(int(y[1] > 0) for y in e)
                        )
                    )
                    for cohort, select in [('all', np.ones(len(data), bool)), ('mean_ok', ok)]:
                        for cut in CUTS:
                            prediction = v['longest'] > cut / 1000
                            curves.append(
                                dict(
                                    **k,
                                    budget_ms=budget,
                                    cohort=cohort,
                                    cut_ms=cut,
                                    **counts(alert[select], prediction[select])
                                )
                            )
        for left, right in PAIRS:
            if name != right:
                continue
            for speed in SPEEDS:
                for cap in (None, 2.0):
                    p = dict(load=rate, left=left, right=right, speed=speed, cap=cap or 'unlimited')
                    paired.extend(
                        compare(
                            p, by_arm[rate, left, speed, cap], by_arm[rate, right, speed, cap], data
                        )
                    )
    for n, rows in [
        ('official', legacy),
        ('comparisons', paired),
        ('playback', ablation),
        ('thresholds', curves),
        ('coalescing', chunks),
    ]:
        save(out, n, rows)
    # Same multiset of gaps and same first token. Only their order changes.
    case = []
    for label, g in [('early', [0.32] + [0.01] * 8), ('late', [0.01] * 8 + [0.32])]:
        x = Sample(0, 0.2, g)
        a = native(src, [x])
        for ignore in [False, True]:
            result = etalon([0.2, *g], 2, 0.1, ignore)
            case.append(
                dict(
                    case=label, ignore_first=int(ignore), **a, etalon_misses=result[1], wait=wait(g, 10)
                )
            )
    save(out, 'permutation', case)
    save(out, 'exports', exports)
