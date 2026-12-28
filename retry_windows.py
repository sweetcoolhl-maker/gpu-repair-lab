"""Retain public timing and allocation shapes. No names or physical identifiers."""

from collections import defaultdict, Counter
from pathlib import Path
import csv, json, tarfile, sys, hashlib
import retry_audit as audit
import followup


def extract(cache, dest):
    name = 'cluster_job_log'
    if not (cache / name).exists():
        with tarfile.open(followup.fetch(cache, 'philly.tgz'), 'r|gz') as archive:
            for member in archive:
                if member.isfile() and member.name.split('/')[-1] == name:
                    body = archive.extractfile(member).read()
                    if hashlib.sha256(body).hexdigest() != audit.HASH[name]:
                        raise ValueError('incorrect trace')
                    (cache / name).write_bytes(body)
                    break
    jobs = json.loads(audit.read(cache, name))
    timeline = []
    final = []
    for j, record in enumerate(jobs):
        attempts = list(map(audit.row, record['attempts']))
        if attempts and not audit.invalid(attempts[-1]) and len(audit.machines(attempts[-1][2])) > 1:
            final.append((attempts[-1][1], attempts[-1][3]))
        for a in attempts:
            t, u, slots, n = a
            if not audit.invalid(a):
                timeline.extend([(t, 1, j, slots), (u, -1, j, slots)])
        for a, b in zip(attempts, attempts[1:]):
            if audit.invalid(a) or audit.invalid(b) or a[1] > b[0] or a[3] != b[3]:
                continue
            if len(audit.machines(a[2])) > 1:
                timeline.append((b[0], 2, j, (a, b)))
    busy = defaultdict(Counter)
    output = []
    groups = {}
    for t, kind, j, x in sorted(timeline, key=lambda z: z[:3]):
        if kind != 2:
            for s in x:
                busy[s][j] += kind
                if not busy[s][j]:
                    del busy[s][j]
            continue
        a, b = x
        if any(set(busy[s]) - {j} for s in b[2]):
            continue
        old, new = audit.machines(a[2]), audit.machines(b[2])
        groups.setdefault(j, len(groups))
        output.append(
            [
                a[1],
                t - a[1],
                groups[j],
                a[3],
                len(old),
                len(old & new),
                int(jobs[j]['status'] == 'Pass'),
            ]
        )
    assert len(output) == 4060
    start = min(r[0] for r in output)
    end = max(r[0] for r in output)
    with (dest.parent / 'terminal.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['release', 'gpus'])
        w.writerows((t - start, n) for t, n in sorted(final) if start <= t <= end)
    with dest.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow('release gap group gpus old_hosts common_hosts passed'.split())
        for r in sorted(output):
            w.writerow([r[0] - start, *r[1:]])


if __name__ == '__main__':
    extract(Path(sys.argv[1]), Path(sys.argv[2]))
