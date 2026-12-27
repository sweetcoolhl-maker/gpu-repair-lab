"""Philly observations. No checkpoint, priority, permanent ID or incident labels."""

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

HASH = dict(
    cluster_job_log='aedddbb94523e7ddf454284ce3f3211ce7175f16dd189e5f00195603c65472c6',
    cluster_machine_list='5a3f3ad190fcf75bb44b8f7e4b1a8d76897255e35657d3038c8e43d021cba22f',
)


def read(cache, name):
    body = (cache / name).read_bytes()
    if hashlib.sha256(body).hexdigest() != HASH[name]:
        raise ValueError(name)
    return body.decode()


def timestamp(value):
    if value and value != "None":
        return int((datetime.fromisoformat(value) - datetime(2017, 1, 1)).total_seconds())


def row(a):
    slots = [(i['ip'], g) for i in a['detail'] for g in i['gpus']]
    return timestamp(a['start_time']), timestamp(a['end_time']), frozenset(slots), len(slots)


def invalid(a):
    t, u, slots, n = a
    if t is None or u is None:
        return 'missing_time'
    if t >= u:
        return 'nonpositive'
    if not n or len(slots) != n:
        return 'empty_or_duplicate'
    return ''


def machines(slots):
    return {s[0] for s in slots}


def audit(cache, out):
    records = json.loads(read(cache, 'cluster_job_log'))
    capacity = {
        r[0]: int(r[1])
        for r in list(csv.reader(read(cache, 'cluster_machine_list').splitlines()))[1:]
    }
    events, probes = [], defaultdict(list)
    inv = defaultdict(set)
    stats = Counter(jobs=len(records))
    for i, j in enumerate(records):
        attempts = list(map(row, j['attempts']))
        stats['attempts'] += len(attempts)
        for k, a in enumerate(attempts):
            t, u, slots, n = a
            counts = Counter()
            for m, g in slots:
                inv[m].add(g)
                counts[m] += 1
            stats['over_inventory'] += any(v > capacity.get(m, 0) for m, v in counts.items())
            if not invalid(a):
                events.extend([(t, 1, i, k, a), (u, -1, i, k, a)])
        for a, b in zip(attempts, attempts[1:]):
            why = invalid(a) or invalid(b)
            if not why and a[1] > b[0]:
                why = 'overlap'
            if not why and a[3] != b[3]:
                why = 'resize'
            stats[why or 'eligible'] += 1
            if not why:
                probes[b[0]].append((i, a, b, j['status']))
    stats['observed_hosts'] = len(inv)
    stats['over_hosts'] = sum(len(v) > capacity.get(m, 0) for m, v in inv.items())
    print('Philly audit', sorted(stats.items()))
    active, used = {}, defaultdict(set)
    ordered = sorted(events)
    points = range((ordered[0][0] // 3600 + 1) * 3600, ordered[-1][0], 3600)
    pos = 0
    observed, samples = [], []
    inventory_conflicts = Counter()
    sampled_ids = set()
    alternate = []
    sustained = Counter()
    for clock in sorted(set(probes) | set(points)):
        while pos < len(ordered) and ordered[pos][0] <= clock:
            _, sign, i, k, a = ordered[pos]
            pos += 1
            if sign < 0:
                del active[i, k]
                for slot in a[2]:
                    used[slot].remove((i, k))
            else:
                active[i, k] = a
                for slot in a[2]:
                    used[slot].add((i, k))
        for i, a, b, status in probes.get(clock, ()):

            def blocked(slots):
                return sum(any(j != i for j, _ in used[s]) for s in slots)

            old, new = a[2], b[2]
            old_hosts, new_hosts = machines(old), machines(new)
            if len(old_hosts) > 1 and not blocked(new):
                for margin in (0, 30, 300):
                    if any(
                        other != i
                        and active[other, key][0] <= clock - margin
                        and active[other, key][1] > clock + margin
                        for slot in old
                        for other, key in used[slot]
                    ):
                        sustained[margin] += 1
            observed.append(
                (
                    a[3],
                    len(old_hosts),
                    len(new_hosts),
                    int(old == new),
                    int(old_hosts == new_hosts),
                    blocked(old),
                    blocked(new),
                    clock - a[1],
                    status,
                )
            )
        if clock % 3600 == 0:
            # Do not use end time or residual duration as policy inputs.
            candidates = []
            consistent = []
            for key, a in sorted(active.items()):
                if a[3] == 1:
                    m, slot = next(iter(a[2]))
                    if (
                        len(inv[m]) <= capacity.get(m, 0)
                        and len(used[m, slot]) == 1
                        and inv[m].issubset({f"gpu{i}" for i in range(capacity[m])})
                    ):
                        consistent.append((m, clock - a[0], key[0]))
                if a[3] == 8 and len(machines(a[2])) == 1 and all(len(used[s]) == 1 for s in a[2]):
                    candidates.append((next(iter(machines(a[2]))), clock - a[0], key[0]))
            rng = random.Random(clock + 6001)
            rng.shuffle(candidates)
            rng.shuffle(consistent)
            chosen, seen, selected = [], set(), set()
            for m, age, owner in consistent:
                if owner in seen or m in selected:
                    continue
                seen.add(owner)
                selected.add(m)
                chosen.append(age)
                if len(chosen) == 3:
                    alternate.append((clock, *chosen))
                    break
            jobs, hosts, ages = set(), set(), []
            for m, age, owner in candidates:
                if owner in jobs or m in hosts:
                    continue
                jobs.add(owner)
                hosts.add(m)
                ages.append(age)
                if len(ages) == 3:
                    inventory_conflicts[sum(capacity[m] < 8 for m in hosts)] += 1
                    sampled_ids.update(jobs)
                    samples.append((clock, *ages))
                    break
    with (out / 'adjacent.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(
            'gpus old_hosts new_hosts same_slots same_hosts busy_old busy_new gap status'.split()
        )
        writer.writerows(observed)
    with (out / 'ages.csv').open('w') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['seconds_from_2017', 'age_a_s', 'age_b_s', 'age_c_s'])
        writer.writerows(samples)
    print('hourly triples', len(samples), 'of', len(points))
    for title, filt in [
        ('single', lambda a: a[1] == 1),
        ('multi', lambda a: a[1] > 1),
        ('multi-pass', lambda a: a[1] > 1 and a[-1] == 'Pass'),
    ]:
        raw = [a for a in observed if filt(a)]
        clean = [a for a in raw if not a[6]]
        print(
            title,
            'raw, new-conflicts, clean, same slots, same hosts, old-conflicts, same hosts despite conflict, one-slot conflict, gpu-weight at risk',
        )
        print(
            len(raw),
            len(raw) - len(clean),
            len(clean),
            sum(a[3] for a in clean),
            sum(a[4] for a in clean),
            sum(a[5] > 0 for a in clean),
            sum(a[4] and a[5] > 0 for a in clean),
            sum(a[5] == 1 for a in clean),
            round(sum(a[0] for a in clean if a[5]) / sum(a[0] for a in clean), 5),
        )
        print('same hosts and changed slots', sum(a[4] and not a[3] for a in clean))
    print('multi clean, old-slot blockers spanning +/- seconds', sorted(sustained.items()))
    print(
        'distinct sampled jobs, triples by count of incompatible inventory entries',
        len(sampled_ids),
        sorted(inventory_conflicts.items()),
    )
    return samples, alternate
