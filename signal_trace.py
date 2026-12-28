"""Prefix-observable activity, plus separate outcomes, from the public Philly log."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import tarfile
from typing import NamedTuple

import followup
import retry_audit as audit

DELAYS = (30, 120, 180, 240)
TTL = 300


class Release(NamedTuple):
    release: int
    group: int
    submitted: int
    gpus: int
    hosts: int
    duration: int
    previous: int
    last_gap: int
    # Outcomes censored at TTL. Never given to a predictor.
    gap: int
    all_hosts: int


class Observation(NamedTuple):
    reuse: int
    starts: int
    vc_starts: int
    submissions: int


class Traffic:
    def __init__(self, jobs):
        self.times, self.submissions = [], []
        self.vc, self.slot = defaultdict(list), defaultdict(list)
        for job, (submit, vc, attempts) in enumerate(jobs):
            if submit is not None:
                self.submissions.append(submit)
            for start, _, slots, _ in attempts:
                if start is None:
                    continue
                self.times.append(start)
                self.vc[vc].append(start)
                for s in slots:
                    self.slot[s].append((start, job))
        for seq in [self.times, self.submissions, *self.vc.values(), *self.slot.values()]:
            seq.sort()

    def observe(self, job, vc, slots, end, delay):
        # Only starts strictly before the callback are visible. Unknown ends
        # never imply infinite occupancy. A new start is not a busy/free bit.
        now = end + delay

        def recent(seq):
            return bisect_left(seq, now) - bisect_left(seq, now - TTL)

        def reused(seq):
            i = bisect_right(seq, (end, float('inf')))
            while i < len(seq) and seq[i][0] < now:
                if seq[i][1] != job:
                    return True
                i += 1
            return False

        return Observation(
            int(any(reused(self.slot[s]) for s in slots)),
            recent(self.times),
            recent(self.vc[vc]),
            recent(self.submissions),
        )


def read_log(cache):
    cache.mkdir(exist_ok=True, parents=True)
    name = 'cluster_job_log'
    if not (cache / name).exists():
        with tarfile.open(followup.fetch(cache, 'philly.tgz'), 'r|gz') as archive:
            for member in archive:
                if member.isfile() and member.name.split('/')[-1] == name:
                    body = archive.extractfile(member).read()
                    if hashlib.sha256(body).hexdigest() != audit.HASH[name]:
                        raise ValueError(name)
                    (cache / name).write_bytes(body)
                    break
    return [
        (audit.timestamp(j['submitted_time']), j['vc'], list(map(audit.row, j['attempts'])))
        for j in json.loads(audit.read(cache, name))
    ]


def extract(jobs, dest):
    traffic = Traffic(jobs)
    start, last = min(traffic.submissions), max(traffic.submissions)
    stats = Counter(jobs=len(jobs), trace_seconds=last - start)
    rows = []
    groups = {}
    for j, (submitted, vc, attempts) in enumerate(jobs):
        for k, a in enumerate(attempts):
            t, end, slots, n = a
            stats['attempts'] += 1
            stats['start_no_end'] += t is not None and end is None
            if audit.invalid(a) or len(audit.machines(slots)) < 2:
                continue
            stats['multi_end'] += 1
            if submitted is None or submitted > t or end + TTL > last:
                stats['boundary'] += 1
                continue
            nxt = attempts[k + 1] if k + 1 < len(attempts) else None
            if nxt and nxt[0] is None:
                stats['unknown_next'] += 1
                continue
            if nxt and nxt[0] <= end + DELAYS[0]:
                stats['already_started'] += 1
                continue
            gap = min(TTL, nxt[0] - end) if nxt else TTL
            full = int(gap < TTL and audit.machines(slots) <= audit.machines(nxt[2]))
            prev = attempts[k - 1][1] if k else None
            prevgap = min(3600, t - prev) if prev is not None and prev <= t else -1
            group = groups.setdefault(j, len(groups))
            row = Release(
                end - start,
                group,
                submitted - start,
                n,
                len(audit.machines(slots)),
                end - t,
                k,
                prevgap,
                gap,
                full,
            )
            signals = []
            for delay in DELAYS:
                # Lagged comparison has no look-ahead even within a day.
                for lag in (0, 86400):
                    v = traffic.observe(j, vc, slots, end - lag, delay) if delay < gap else (-1,) * 4
                    signals.extend(v)
            rows.append((*row, *signals))
    stats.update(groups=len(groups), releases=len(rows))
    with (dest / 'observations.csv').open('w', newline='') as out:
        w = csv.writer(out, lineterminator='\n')
        w.writerow(
            [
                *Release._fields,
                *(
                    f'{f}_{delay}{s}'
                    for delay in DELAYS
                    for s in ('', '_dayago')
                    for f in Observation._fields
                ),
            ]
        )
        w.writerows(sorted(rows))
    (dest / 'trace.json').write_text(json.dumps(dict(stats), sort_keys=True, indent=2) + '\n')


def read_rows(directory):
    with (directory / 'observations.csv').open() as f:
        rows = list(csv.reader(f))[1:]
    releases = []
    signals = {d: [] for d in DELAYS}
    for r in rows:
        values = list(map(int, r))
        releases.append(Release(*values[:10]))
        for k, d in enumerate(DELAYS):
            p = 10 + 8 * k
            signals[d].append((Observation(*values[p : p + 4]), Observation(*values[p + 4 : p + 8])))
    return releases, signals, json.loads((directory / 'trace.json').read_text())


if __name__ == '__main__':
    import sys

    extract(read_log(Path(sys.argv[1])), Path(sys.argv[2]))
