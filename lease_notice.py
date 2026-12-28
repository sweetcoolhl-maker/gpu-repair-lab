"""Retain-on-delete vs eager reservations. A distinct, cooperative GC stress model."""

import csv, random
from collections import Counter
from lease_capacity import inputs, timeline

RULES = ('reader', 'eager-key', 'eager-cover', 'notice-cover', 'rolling', 'hybrid')


def trace(rows, seed, q, delivery, second):
    # Every arm sees the same actual deletion times. Reader open wins ties with deletion.
    rng = random.Random(seed + 7301)
    events = []
    exposed = set()
    for i, a in enumerate(rows):
        t = a.release
        active, notice1, notice2 = [rng.random() for _ in range(3)]
        if not a.gap:
            continue
        events.extend([(t, 3, i, True), (t + a.gap, 1, i, True), (t + 300, 0, i, True)])
        if active < q and a.gap > 30:
            events.append((t + 30, 2, i, notice1 < delivery))
            exposed.add(i)
            if second and a.gap > 120:
                events.append((t + 120, 4, i, notice2 < delivery))
    # At a given time expire/read first, then process GC callbacks before new arrivals.
    events.sort(key=lambda x: (x[0], (0, 1, 2, 3, 2)[x[1]], x[2]))
    return events, exposed


def one(rows, tape, policy, cap):
    # A and B are each half a checkpoint. Unlink A's only copy at +30s.
    # The optional second request removes BOTH copies of B at +120s.
    # Bit 0 = A, bit 1 = B. Only executed notifications are visible to the policy.
    events, exposed = tape
    pinned = [0] * len(rows)
    deleted = [0] * len(rows)
    seen = [0] * len(rows)
    stat = Counter()
    used = last = peak = 0
    for now, kind, i, notice in events:
        stat['gib_s'] += used * (now - last)
        last = now
        unit = rows[i].gpus // 2
        have = pinned[i]
        request = 0
        if kind in (0, 1):
            if kind == 1 and deleted[i] and deleted[i] & have == deleted[i]:
                stat['rescued'] += 1
                stat['gpu'] += rows[i].gpus
            used -= (0, 1, 1, 2)[have] * unit
            pinned[i] = 0
        elif kind == 3:
            if policy in ('eager-key', 'hybrid'):
                request = 1
            if policy == 'eager-cover':
                request = 3
        else:
            bit = 1 if kind == 2 else 2
            if notice and policy in ('notice-cover', 'rolling', 'hybrid'):
                stat['callbacks'] += 1
                if policy == 'notice-cover' and bit == 1:
                    request = 3
                elif policy in ('rolling', 'hybrid') and not have & bit:
                    request = bit
                if seen[i] & ~have:
                    request = 0
                seen[i] |= bit
            deleted[i] |= bit
        if request:
            assert not (request & have)
            charge = unit * (0, 1, 1, 2)[request]
            if used + charge <= cap:
                used += charge
                stat['granted'] += 1
                pinned[i] |= request
            else:
                stat['denied'] += 1
        peak = max(peak, used)
        assert 0 <= used <= cap
    assert used == 0 and not any(pinned)
    # Separately reported charges can be repriced. One small subscription per arrival.
    calls = stat['granted'] + stat['denied'] + stat['callbacks']
    if policy in ('notice-cover', 'rolling', 'hybrid'):
        calls += sum(a.gap > 0 for a in rows)
    net = 30 * stat['gpu'] - stat['gib_s'] / 3600 - 0.01 * calls
    return [
        len(exposed),
        stat['rescued'],
        stat['gpu'],
        stat['granted'],
        stat['denied'],
        stat['callbacks'],
        peak,
        stat['gib_s'],
        calls,
        round(net, 5),
    ]


def run(out):
    windows = inputs(out / 'windows.csv')
    with (out / 'notices.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(
            'seed event_probability delivery second cap policy exposed rescued gpu granted denied callbacks peak gib_s charges net'.split()
        )
        for seed in range(8):
            rows = timeline(windows, seed)
            for q in (0.01, 0.1, 1):
                for delivery in (0, 0.9, 1):
                    for second in (0, 1):
                        tape = trace(rows, seed, q, delivery, second)
                        for cap in (16, 64):
                            for policy in RULES:
                                data = one(rows, tape, policy, cap)
                                w.writerow([seed, q, delivery, second, cap, policy, *data])
