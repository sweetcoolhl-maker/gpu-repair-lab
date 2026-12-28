"""Complete-set reservations. The event engine owns the outcome fields."""

from collections import Counter
import random
from signal_trace import TTL
from signal_model import MODELS

GAIN = 30
TAX = 0.01
FIRST = 30
SELECTIVE = {'select': 'both', 'select_node': 'node', 'select_cluster': 'cluster', 'select_lag': 'lag'}
POLICIES = ('off', 'hold', 'stop', *MODELS, *SELECTIVE, 'future')


def events(rows, ids, delay, seed=681):
    # Stable random tie order independent of next start, identical for all arms.
    order = list(ids)
    random.Random(seed).shuffle(order)
    timeline = []
    for rank, i in enumerate(order):
        a = rows[i]
        assert a.gap > FIRST
        timeline.append((a.release + FIRST, 2, rank, i))
        timeline.append((a.release + a.gap, 0, rank, i))
        if delay > FIRST and a.gap > delay:
            timeline.append((a.release + delay, 1, rank, i))
    return sorted(timeline)


def decision(prob, mean_when_hit, delay, q):
    hold = prob * mean_when_hit + (1 - prob) * (TTL - delay)
    return prob * q * GAIN > hold / 3600


def queries(probs, seconds, delay, q):
    # One optional lookup, only for uncertain local estimates.
    remainder = TTL - delay
    denominator = q * GAIN * 3600 + remainder - seconds
    if denominator <= remainder:
        return set()
    threshold = remainder / denominator
    return {i for i, p in probs['local'].items() if abs(p - threshold) <= 0.05}


def choices(rows, ids, delay, rule, probs, seconds, q):
    if rule == 'future':
        # Upper reference for this one review per request, unbounded capacity.
        # At finite capacity this is a greedy reference, not an optimum.
        return {i for i in ids if delay < rows[i].gap < TTL and (rows[i].gap - delay) / 3600 < q * GAIN}
    if rule in ('hold', 'off', 'stop'):
        return set(ids) if rule == 'hold' else set()
    if rule in SELECTIVE:
        use = queries(probs, seconds, delay, q)
        return {
            i
            for i, p in probs['local'].items()
            if decision(probs[SELECTIVE[rule]][i] if i in use else p, seconds, delay, q)
        }
    return {i for i, p in probs[rule].items() if decision(p, seconds, delay, q)}


def replay(rows, timeline, delay, rule, keep, cap, q, hits=None, query=None):
    held = {}
    busy = 0
    v = Counter()

    def review(i):
        v['reviews'] += 1
        if rule in ('node', 'cluster', 'both', 'lag') or (rule in SELECTIVE and i in query):
            v['queries'] += 1

    for now, kind, _, i in timeline:
        a = rows[i]
        n = a.gpus
        if kind == 2:
            if rule == 'off':
                continue
            if cap and busy + n > cap:
                v['full'] += 1
                continue
            if delay == FIRST:
                review(i)
                if i not in keep:
                    continue
            held[i] = now
            busy += n
            v['peak'] = max(v['peak'], busy)
            v['grants'] += 1
            continue
        if i not in held:
            continue
        if kind == 1:
            review(i)
            if i in keep:
                continue
            v['drop'] += 1
        busy -= n
        cost = (now - held.pop(i)) * n
        hit = kind == 0 and a.gap < TTL
        v['gib_s'] += cost
        v['covered'] += int(hit)
        v['gpu_hits'] += n * hit
        v['host_hits'] += n * (hit and a.all_hosts)
        if hit and hits is not None:
            hits.add(i)
    assert not busy and not held
    total = v['gpu_hits'] * q * GAIN - v['gib_s'] / 3600
    v['net'] = total
    v['net_paid'] = total - TAX * v['queries']
    return v
