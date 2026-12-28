"""Fluid server and identical ticket ordering with and without GPU deferral."""

from collections import defaultdict
from dataclasses import dataclass
import heapq
from math import ceil, fsum
import random
from typing import NamedTuple

EPS = 1e-7


class Request(NamedTuple):
    i: int
    time: float
    demand: float  # hidden, seconds at unit rate
    estimate: float  # size relative to the common fixture
    gpus: int
    domain: int
    vc: int
    job: int
    lifetime: int
    tie: float


@dataclass(frozen=True)
class Case:
    name: str
    profile: str = 'flare'
    slots: int = 1
    domain: str = 'shared'
    participation: float = 1.0
    cohort: str = 'minute'
    jitter: int = 0
    scaled: bool = False
    factor: float = 1.0
    penalty: float = 0.0


def requests(clock, durations, case, seed):
    rng = random.Random(seed)
    times = durations[case.profile]
    result = []
    for i, a in enumerate(clock):
        if not a.retry:
            continue
        take, tie, draw, lag = [rng.random() for _ in range(4)]
        if take >= case.participation:
            continue
        if case.cohort == 'minute' and a.lifetime < 60 or case.cohort == 'eight' and a.gpus != 8:
            continue
        scale = a.gpus / 8 if case.scaled else 1.0
        duration = times[int(draw * len(times))] * scale * case.factor
        domain = {'shared': 0, 'vc': a.vc, 'private': a.job}[case.domain]
        result.append(
            Request(
                i,
                a.at + lag * case.jitter,
                duration,
                scale,
                a.gpus,
                domain,
                a.vc,
                a.job,
                a.lifetime,
                tie,
            )
        )
    return sorted(result, key=lambda a: (a.time, a.tie))


def rates(width, weights):
    # Weighted max-min sharing. A single reader cannot use more than one lane.
    out = {}
    remaining = sum(weights.values())
    for k in sorted(weights, key=weights.get, reverse=True):
        value = min(1.0, width * weights[k] / remaining)
        out[k] = value
        width -= value
        remaining -= weights[k]
    return out


def queue_key(x, rule):
    # Only submitted size and held GPU count. No sampled service times.
    rank = {
        'fifo': 0.0,
        'short': x.estimate,
        'ticket': x.estimate / x.gpus,
        'limit2': 0.0,
        'limit4': 0.0,
    }[rule]
    return rank, x.time, x.tie, x.i


def domain_sim(group, rule, width, penalty):
    active = {}
    remaining = {}
    wait = []
    result = {}
    starts = {}
    limit = {'fifo': 1, 'short': 1, 'ticket': width, 'limit2': 2, 'limit4': 4}.get(rule, len(group))
    t = group[0].time
    ptr = 0
    while ptr < len(group) or active or wait:
        if not active and not wait:
            t = group[ptr].time
        while ptr < len(group) and group[ptr].time <= t + EPS:
            r = group[ptr]
            key = (
                queue_key(r, rule)
                if rule in ('fifo', 'short', 'ticket', 'limit2', 'limit4')
                else (r.time, r.tie, r.i)
            )
            heapq.heappush(wait, (key, r))
            ptr += 1
        while wait and len(active) < limit:
            _, r = heapq.heappop(wait)
            active[r.i] = r
            remaining[r.i] = r.demand
            starts[r.i] = t
        w = {i: r.gpus if rule == 'weighted' else 1 for i, r in active.items()}
        available = width / (1 + penalty * max(0, len(w) - width))
        allocation = rates(available, w)
        dt = min(remaining[i] / speed for i, speed in allocation.items())
        if ptr < len(group):
            dt = min(dt, group[ptr].time - t)
        if dt <= 0:
            raise ArithmeticError('nonpositive event interval')
        t += dt
        for i, speed in allocation.items():
            remaining[i] -= dt * speed
            if remaining[i] <= EPS:
                result[i] = (starts[i], t)
                del active[i], remaining[i]
    return result


def run(stream, case, rule):
    groups = defaultdict(list)
    for x in stream:
        groups[x.domain].append(x)
    results = {}
    for group in groups.values():
        if len(group) == 1:
            r = group[0]
            results[r.i] = (r.time, r.time + r.demand)
        else:
            results.update(domain_sim(group, rule, case.slots, case.penalty))
    return results


def deferred(stream, delay):
    # Independent implementation of the same one-lane ticket issuer. A
    # positive reacquisition delay blocks this ticket AND subsequent reads.
    result = {}
    pos = 0
    t = 0.0
    waiting = []
    while pos < len(stream) or waiting:
        if not waiting:
            t = max(t, stream[pos].time)
        while pos < len(stream) and stream[pos].time <= t + EPS:
            x = stream[pos]
            heapq.heappush(waiting, (queue_key(x, 'ticket'), x))
            pos += 1
        _, x = heapq.heappop(waiting)
        grant = t
        if grant > x.time + EPS:
            t += delay
        t += x.demand
        result[x.i] = (grant, t)
    return result


def quantile(values, p):
    return sorted(values)[ceil(p * len(values)) - 1]


def metric(stream, plan, ref):
    flow = []
    ratios = []
    stalls = []
    gpu = 0.0
    unbound = 0.0
    later = 0
    overrun = 0
    for r in stream:
        start, end = plan[r.i]
        elapsed = end - r.time
        assert start >= r.time - EPS and elapsed >= r.demand - EPS
        flow.append(elapsed)
        ratios.append(elapsed / r.demand)
        stalls.append(max(0.0, elapsed - r.demand))
        gpu += r.gpus * elapsed
        unbound += r.gpus * (start - r.time)
        later += end > ref[r.i][1] + EPS
        overrun += elapsed > r.lifetime + EPS
    return [
        len(stream),
        sum(v > EPS for v in stalls),
        fsum(flow) / len(flow),
        quantile(flow, 0.95),
        quantile(flow, 0.99),
        max(flow),
        quantile(ratios, 0.99),
        max(ratios),
        later,
        overrun,
        fsum(stalls),
        gpu,
        unbound,
    ]


def opportunities(stream, plan, queued, margin=0, same=False):
    # Offline packing diagnostic. Assumes runtime known and original GPU
    # starts are preserved or made unnecessary. Never count a job twice.
    used = set()
    k = 0
    candidates = []
    possible = set()
    work = 0
    windows = 0
    for r in stream:
        while k < len(queued) and queued[k].submission <= r.time:
            candidates.append((k, queued[k]))
            k += 1
        slack = plan[r.i][0] - r.time - margin
        if slack < 1:
            continue
        candidates = [(i, x) for i, x in candidates if x.start > r.time]
        eligible = [
            (x.duration, i)
            for i, x in candidates
            if (not same or r.vc == x.vc)
            and x.duration <= slack + EPS
            and r.time + x.duration <= x.start
        ]
        possible.update(j for d, j in eligible)
        eligible = [(d, j) for d, j in eligible if j not in used]
        if eligible:
            windows += 1
        for d, j in sorted(eligible, reverse=True)[: r.gpus]:
            used.add(j)
            work += d
    return [windows, len(used), work, sum(queued[j].duration for j in sorted(possible))]
