"""Aggregate verified restore, shared-path read and pressure intervals locally.

The caller must supply the full restore census including cached restores and
jobs concurrent across the window boundaries. See JOINT_METHODS.md.
"""

import argparse
from collections import defaultdict
import json
import math


def interval(row):
    a, b = row['start'], row['end']
    if not math.isfinite(a) or not math.isfinite(b) or a >= b:
        raise ValueError('invalid half-open interval')
    return a, b


def key(row, name):
    x = row[name]
    if not isinstance(x, str) or not x:
        raise ValueError('missing anonymous key')
    return x


def audit(records):
    events = defaultdict(list)
    jobs = {}
    cohort = set()
    readers = set()
    incomplete = 0
    for r in records:
        a, b = interval(r)
        if r['kind'] == 'pressure':
            events[key(r, 'domain')].extend([(a, 1, None), (b, -1, None)])
            continue
        if r['kind'] != 'restore':
            raise ValueError('unknown record')
        rid = key(r, 'id')
        if rid in jobs:
            raise ValueError('duplicate restore')
        jobs[rid] = key(r, 'job')
        if r.get('include', True):
            cohort.add(rid)
        incomplete += r.get('complete') is not True
        for span in r['reads']:
            u, v = interval(span)
            if u < a or v > b:
                raise ValueError('read outside restore')
            readers.add(rid)
            events[key(span, 'domain')].extend([(u, 1, rid), (v, -1, rid)])
    shared = set()
    pressure = set()
    for timeline in events.values():
        active = defaultdict(int)
        busy = 0
        prev = None
        for now, delta, rid in sorted(timeline, key=lambda x: x[0]):
            if prev is not None and now > prev and len({jobs[k] for k in active}) > 1:
                shared.update(active)
                if busy:
                    pressure.update(active)
            if rid is None:
                busy += delta
            else:
                active[rid] += delta
                if not active[rid]:
                    del active[rid]
            prev = now
    n = len(cohort)
    return dict(
        restores=n,
        readers=len(cohort & readers),
        incomplete_including_context=incomplete,
        overlapping=len(cohort & shared),
        overlapping_under_pressure=len(cohort & pressure),
        overlap_fraction=len(cohort & shared) / n if n and not incomplete else None,
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('jsonl')
    with open(p.parse_args().jsonl) as f:
        print(json.dumps(audit(map(json.loads, f)), sort_keys=True))
