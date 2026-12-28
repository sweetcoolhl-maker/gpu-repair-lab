"""Factorial victim-selection controls over the previous Gloo inventories."""

import csv
import itertools
from collections import Counter
from functools import lru_cache
from guard import can_switch

IDS = range(3)
MODES = ('none', 'key', 'cover', 'all', 'copy-key', 'copy-cover')
FAMILIES = ('quiet', 'unlink', 'expired', 'failure', 'purge', 'rack', 'before')
W = 27720  # divisible by 1..12, equal weight for each of 16^3 initial snapshots


def live(mask):
    return tuple(i for i in range(4) if not mask & (1 << i))


@lru_cache(None)
def plan(layout, mask, policy):
    """holder -> protected shard count. One key per logical shard with only one donor."""
    pins = Counter()
    eligible = []
    for shard in range(4):
        src = [i for i in live(mask) if i == shard or (layout == 'writer' and i == shard ^ 1)]
        if not src:
            return False, ()
        eligible.append(src)
    for src in eligible:
        if policy == 'all':
            # Keep both stored files per surviving holder, even if its peer is out of scope.
            continue
        if policy.endswith('cover') or (policy.endswith('key') and len(src) == 1):
            pins[src[0]] += 1
    if policy == 'all':
        pins.update({i: 2 for i in live(mask)})
    return True, tuple(pins.elements())


@lru_cache(None)
def lost(layout, mask, policy, event, hit):
    """Extra lost steps. revalidate available IDs and try segmented reads before falling back."""
    ok, pins = plan(layout, mask, policy)
    if not ok:
        return 3
    if event == 'quiet' or hit == 0:
        return 0
    # In the two canonical layouts each designated donor covers the same pair
    # (writer) or its own shard (fixed). Copies survive only outside the hit domain.
    kept = policy.startswith('copy') or event in ('unlink', 'purge')
    if event == 'expired':
        kept = False
    for s in range(4):
        src = [i for i in live(mask) if i == s or (layout == 'writer' and i == s ^ 1)]
        if not any(not hit & (1 << i) or (kept and i in pins) for i in src):
            return 3
    return 0


def variants(masks, event):
    if event in ('quiet', 'purge'):
        return [(0, 0, 0) if event == 'quiet' else (15, 15, 15)]
    if event == 'rack':
        return [(3, 3, 3), (12, 12, 12)]
    return [
        tuple(1 << bit if i == j else 0 for j in IDS) for i, m in enumerate(masks) for bit in live(m)
    ] or [(0, 0, 0)]


def run(out, reference):
    with (reference / 'gloo.csv').open() as f:
        measured = {(r['policy'], int(r['mask'])): int(r['replay_steps']) for r in csv.DictReader(f)}
    with (out / 'choices.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(
            'layout event pin selector mean_replay mean_shards mean_copied switches wins ties losses net_vs_save'.split()
        )
        for layout in ('writer', 'fixed'):
            for m in range(16):
                assert lost(layout, m, 'none', 'quiet', 0) == measured[layout, m]
                for i in live(m):
                    for event in ('failure', 'unlink', 'expired'):
                        assert lost(layout, m, 'none', event, 1 << i) == measured[layout, m | (1 << i)]
            counts = {}
            for masks in itertools.product(range(16), repeat=3):
                now = [i + 1 + measured[layout, m] for i, m in enumerate(masks)]
                best = min(IDS, key=now.__getitem__)
                global_choice = min(IDS, key=lambda i: i + 1 + measured['writer', masks[i]])
                for pin in MODES:
                    sizes = [len(plan(layout, m, pin)[1]) for m in masks]
                    choices = {'save': 0, 'global': global_choice, 'fresh': best}
                    for signal, risk in [
                        ('guard', 'failure'),
                        ('lease-guard', 'unlink'),
                        ('dual-guard', 'failure'),
                    ]:
                        arm = 'none' if signal == 'guard' else pin
                        bounds = [
                            (
                                now[i],
                                i
                                + 1
                                + max(
                                    [lost(layout, m, arm, risk, 1 << h) for h in live(m)]
                                    + [now[i] - i - 1]
                                ),
                            )
                            for i, m in enumerate(masks)
                        ]
                        safe = [i for i in IDS if can_switch(now, bounds, i, 0)]
                        choices[signal] = min(safe, key=now.__getitem__, default=0)
                    for event in FAMILIES:
                        events = variants(masks, event)
                        scale = W // len(events)
                        outcomes = []
                        for hits in events:
                            if event == 'before':
                                # Only recheck revises the choice. All arms refresh locations at read time.
                                newer = [m | h for m, h in zip(masks, hits)]
                                actual = [i + 1 + measured[layout, m] for i, m in enumerate(newer)]
                            else:
                                actual = [
                                    i + 1 + lost(layout, m, pin, event, hits[i])
                                    for i, m in enumerate(masks)
                                ]
                            outcomes.append(actual)
                        sel = (
                            choices if event != 'before' else {'save': 0, 'fresh': best, 'recheck': -1}
                        )
                        for name, candidate in sel.items():
                            key = (event, pin, name)
                            if key not in counts:
                                counts[key] = [0] * 7
                            target = counts[key]
                            for hits, actual in zip(events, outcomes):
                                pick = candidate if candidate >= 0 else min(IDS, key=actual.__getitem__)
                                size = (
                                    sizes[pick]
                                    if event != 'before'
                                    else len(plan(layout, masks[pick] | hits[pick], pin)[1])
                                )
                                diff = actual[0] - actual[pick]
                                if (
                                    name == 'lease-guard'
                                    and event == 'unlink'
                                    or name == 'dual-guard'
                                    and event in ('failure', 'unlink')
                                ):
                                    assert diff >= 0
                                target[0] += scale * actual[pick]
                                target[1] += scale * size
                                target[2] += scale * (pick != 0)
                                target[3 if diff > 0 else 4 if diff == 0 else 5] += scale
                                target[6] += scale * diff
            den = 4096 * W
            for (event, pin, name), v in counts.items():
                assert sum(v[3:6]) == den
                w.writerow(
                    [
                        layout,
                        event,
                        pin,
                        name,
                        *[
                            round(x / den, 9)
                            for x in (v[0], v[1], v[1] if pin.startswith('copy') else 0, *v[2:])
                        ],
                    ]
                )
