"""Common-event replay against the actual native Python WorkerDrain wrapper."""

import csv
import math
import heapq
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from itertools import count
from .upstream import ROOT
from .adapter import Endpoint, Round, make, tokens

FIXED = (0, 20, 50, 100, 200, 370, 500, 1000, 1710, 2000, 3360, 3500, 5000)
LOCAL = [f'fixed{g}' for g in FIXED] + [
    f'quiet{g}' for g in (20, 100, 500, 600, 1000, 1250, 1500, 1750, 2000, 2500, 3500)
]
ACK = ['watch', 'watermark', 'receipt', 'receipt500', 'receipt_quiet1500']
POLICIES = LOCAL + ACK
RETRIES = ['none', 'once', 'avoid', 'partial']
CASES = [
    'fast',
    'mixed',
    'lag',
    'flight',
    'reorder',
    'lost_ack',
    'lost_mixed',
    'partition',
    'busy',
    'no_spare',
    'long',
    'cleanup',
    'slow_ack',
]


def save(folder, name, rows):
    with (folder / (name + '.csv')).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


@dataclass(frozen=True)
class Case:
    name: str
    cutoff: int
    wire: int
    ack_delay: int
    ack_lost: bool
    slots: int
    held: int
    cleanup: int


def condition(name, i):
    lag = dict(fast=12, lag=1700, reorder=300, flight=140, partition=10000, lost_ack=70).get(
        name, (12, 60, 180, 780, 1600, 3350)[i % 6]
    )
    return Case(
        name,
        lag,
        230 if name in ('reorder', 'flight') else 8,
        800 if name == 'slow_ack' else 6,
        name in ('lost_ack', 'lost_mixed', 'partition'),
        1 if name == 'busy' else 16,
        5800 if name == 'long' else 0,
        1300 if name == 'cleanup' else 10,
    )


@lru_cache(None)
def table():
    curves = {}
    with (ROOT / 'inference/timing.csv').open() as f:
        for r in csv.DictReader(f):
            if r['kind'] == 'decode' and int(r['batch']) != 1:
                continue
            xs, ys = curves.setdefault(r['kind'], ([], []))
            xs.append(int(r['tokens']))
            ys.append(float(r['layer_sum_ms']))
    return curves


def duration(k, n):
    xs, ys = table()[k]
    i = bisect_right(xs, n)
    if i == 0:
        return ys[0]
    if i == len(xs):
        return ys[-1]
    return ys[i - 1] + (ys[i] - ys[i - 1]) * (n - xs[i - 1]) / (xs[i] - xs[i - 1])


def arrivals(trace):
    data = []
    with (ROOT / 'inference' / (trace + '.csv')).open() as f:
        for r in csv.DictReader(f):
            t = round(1000 * float(r['arrival_s']))
            p, n = int(r['prompt']), int(r['output'])
            pre = math.ceil(duration('dense', p) + duration('prompt', p) + 0.5)
            decode = math.ceil((n - 1) * (duration('dense', 8) + duration('decode', p + n // 2) + 0.5))
            data.append((t, pre, decode))
    return data


def segments(trace):
    # 48 disjoint wall-clock slices. Pair streams even when no business arrives.
    data = arrivals(trace)
    for i in range(48):
        origin = int((i + 0.5) * data[-1][0] / 48)
        yield [(t - origin, p, d) for t, p, d in data if -1000 <= t - origin < 6000]


def limit(policy):
    if policy.startswith('fixed'):
        return int(policy[5:])
    if policy == 'receipt3360':
        return 3360
    return 500 if policy == 'receipt500' else 5000


async def one(native, case, work, phase, policy, retry, exit_ms=None):
    """Integer ms, tie order: finish, apply route, receipt, close, issue, deliver."""
    now = -2000
    native.monotonic = lambda: now / 1000
    endpoint = Endpoint()
    controller = make(native, limit(policy) / 1000, endpoint)
    admit = controller.wrap(tokens)
    gate = Round(native, controller)
    watches = [min(12, case.cutoff), case.cutoff]
    arrivals_seen = [-2000] * 2
    receipts_seen = [-2000] * 2
    avoid = set()
    quiet = (
        int(policy[5:])
        if policy.startswith('quiet')
        else (1500 if policy == 'receipt_quiet1500' else 0)
    )
    last_business = 0
    events = []
    serial = count()

    def post(t, priority, kind, *args):
        heapq.heappush(events, (t, priority, next(serial), kind, args))

    post(0, 1, 'start')
    for fe, t in enumerate(watches):
        if (policy in ACK or policy == 'receipt3360') and not (case.ack_lost and fe == 1):
            post(t, 2, 'apply', fe)
    for i in range(len(work)):
        post(work[i][0], 5, 'route', i)
    if case.held:
        post(-500, 5, 'admit', -1, 0, 3)
    schedule = {'A': [-2000] * 16, 'B': [-2000] * case.slots}
    selected = reject = retry_count = recovered = failed = good = served = late_admits = 0
    ack_count = after_drain = unreachable = 0
    waits = []
    observed = set()
    drained = cut = None
    latest = gap = 0

    # Both routes see identical prompt/output service costs. FIFO across independent slots.
    def assign(where, i):
        nonlocal served, good, failed
        q = schedule[where]
        if i == -1:
            return case.held
        if where == 'B' and case.name == 'no_spare' and 0 <= now < 1957:
            failed += 1
            return None
        t, pre, decode = work[i]
        j = q.index(min(q))
        start = max(now, q[j])
        if start - t > 10000:
            failed += 1
            return None
        assert i not in observed
        observed.add(i)
        served += 1
        first = start + pre - t
        waits.append(first)
        good += int(first <= 2000)
        q[j] = start + pre + decode
        return q[j]

    while events:
        now, _, _, event, args = heapq.heappop(events)
        if event == 'start':
            await gate.start(1, {0, 1})
            post(limit(policy), 4, 'deadline')
            if quiet:
                post(quiet, 4, 'quiet')
        elif event == 'apply':
            (fe,) = args
            # Every pre-update dispatch must be covered, including out-of-order arrivals.
            at = now
            if policy == 'watermark':
                at = max(now, arrivals_seen[fe])
            if policy.startswith('receipt'):
                at = max(now, receipts_seen[fe])
            post(at + case.ack_delay, 3, 'ack', fe)
        elif event == 'ack':
            ack_count += 1
            await gate.ack(1, args[0])
        elif event == 'quiet':
            if now - last_business >= quiet:
                await gate.quiet(1)
        elif event == 'route':
            (i,) = args
            fe = (i + phase) % 2
            a = (i // 2 + phase) % 2 == 0 and now < watches[fe] and fe not in avoid
            delay = case.wire if fe == 1 else 3
            if a:
                selected += 1
                if case.name == 'reorder' and fe == 1 and (i // 4) % 2:
                    delay = 8
                arrivals_seen[fe] = max(arrivals_seen[fe], now + delay)
                receipts_seen[fe] = max(receipts_seen[fe], now + 2 * delay)
                post(now + delay, 6, 'admit', i, fe, delay)
            else:
                post(now + delay, 6, 'other', i)
        elif event == 'admit':
            i, fe, wire = args
            latest = max(latest, now)
            gone = drained is not None and exit_ms is not None
            if drained is not None:
                after_drain += 1
            if gone:
                unreachable += 1
            else:
                stream = admit({'id': i})
                try:
                    await anext(stream)
                except native.WorkerDraining:
                    reject += 1
                    stream = None
            if gone or stream is None:
                feedback = wire + (max(0, exit_ms) if gone else 0)
                if retry in ('avoid', 'partial'):
                    post(now + feedback, 2, 'avoid', fe)
                if (
                    retry == 'none'
                    or (retry == 'partial' and (i // 4 + phase) % 2)
                    or (gone and exit_ms < 0)
                ):
                    failed += 1
                else:
                    retry_count += 1
                    post(now + feedback + wire + 10, 6, 'retry', i)
            else:
                assert cut is None and drained is None
                if now >= 0:
                    late_admits += 1
                    gap = max(gap, now - last_business)
                    last_business = now
                    if quiet:
                        post(now + quiet, 4, 'quiet')
                end = assign('A', i)
                if end is None:
                    await stream.aclose()
                else:
                    endpoint.streams += 1
                    endpoint.pending += 1
                    post(end, 0, 'finish', stream)
        elif event == 'avoid':
            avoid.add(args[0])
        elif event in ('other', 'retry'):
            if assign('B', args[0]) is not None and event == 'retry':
                recovered += 1
        elif event == 'finish':
            await args[0].aclose()
            endpoint.streams -= 1
            post(now + case.cleanup, 0, 'clean')
        elif event == 'clean':
            endpoint.pending -= 1
        elif event != 'deadline':
            raise AssertionError(event)
        if gate.epoch is not None and drained is None:
            status = await controller.status({})
            if not status['accepting_requests'] and cut is None:
                cut = now
            if status['state'] == 'drained':
                assert endpoint.streams == endpoint.pending == 0 and cut is not None
                drained = now
    assert drained is not None and cut <= limit(policy) and served + failed == len(work)
    assert not endpoint.listed and endpoint.streams == endpoint.pending == 0
    assert (await gate.resume())['state'] == 'serving'
    return dict(
        offered=len(work),
        last_arrival_ms=latest,
        max_gap_ms=gap,
        selected=selected,
        late_admits=late_admits,
        rejected=reject,
        after_drain=after_drain,
        unreachable=unreachable,
        retries=retry_count,
        recovered=recovered,
        failed=failed,
        completed=served,
        ttft_ok=good,
        ttft_sum_ms=sum(waits),
        acks=ack_count,
        closed_ms=cut,
        drained_ms=drained,
        engine_tail_ms=drained - cut,
    )


async def run(native, folder):
    original = native.monotonic
    rows = []
    latest = {}
    jobs = {}
    try:
        for trace in ('conv', 'code'):
            for i, work in enumerate(segments(trace)):
                jobs[trace, i] = work
                for name in CASES:
                    case = condition(name, i)
                    for retry in RETRIES:
                        for p in POLICIES:
                            result = await one(native, case, work, i, p, retry)
                            rows.append(
                                dict(
                                    trace=trace,
                                    segment=i,
                                    split='fit' if i < 24 else 'test',
                                    regime=name,
                                    watch_ms=case.cutoff,
                                    retry=retry,
                                    policy=p,
                                    **result,
                                )
                            )
                            if i < 24 and p == 'fixed5000':
                                latest[name, retry] = max(
                                    result['last_arrival_ms'], latest.get((name, retry), 0)
                                )
        for (trace, i), work in jobs.items():
            for name in CASES:
                for retry in RETRIES:
                    case = condition(name, i)
                    budget = min(5000, 1 + latest[name, retry])
                    result = await one(native, case, work, i, 'fixed' + str(budget), retry)
                    rows.append(
                        dict(
                            trace=trace,
                            segment=i,
                            split='fit' if i < 24 else 'test',
                            regime=name,
                            watch_ms=case.cutoff,
                            retry=retry,
                            policy='calibrated',
                            **result,
                        )
                    )
    finally:
        native.monotonic = original
    save(folder, 'runs', rows)
    return rows
