"""Build anonymized arrival clocks and independent MLCommons duration inputs."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
from typing import NamedTuple

import retry_audit as audit
from signal_trace import read_log

PIN = '5e1b8b6c1bc0cc3753f5fd6d6069720d1f24e525'
ROOT = Path(__file__).resolve().parent / 'joint'


class Arrival(NamedTuple):
    at: int
    job: int
    vc: int
    gpus: int
    lifetime: int
    retry: int
    source_multi: int


class Candidate(NamedTuple):
    submission: int
    start: int
    duration: int
    vc: int


def table(path, header, rows):
    with path.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(header.split())
        for row in rows:
            writer.writerow([f'{v:.8f}' if isinstance(v, float) else v for v in row])


def read(path):
    with path.open() as f:
        return list(csv.reader(f))[1:]


def extract(cache, out):
    jobs = read_log(cache)
    base = min(s for s, _, _ in jobs if s is not None)
    launches = []
    queued = []
    first = []
    checks = []
    groups = {}
    vcs = {}
    stats = Counter(jobs=len(jobs))
    for j, (submit, vc, attempts) in enumerate(jobs):
        v = vcs.setdefault(vc, len(vcs))
        for k, a in enumerate(attempts):
            if audit.invalid(a):
                continue
            t, end, slots, n = a
            if k == 0 and n == 1 and submit is not None and submit < t:
                first.append(Candidate(submit - base, t - base, end - t, v))
            if len(attempts) == 1 and n == 1 and submit is not None and submit < t:
                # Feasibility check only. No candidate is available before submit.
                queued.append(Candidate(submit - base, t - base, end - t, v))
            if len(audit.machines(slots)) < 2:
                continue
            if k:
                prev = attempts[k - 1]
                if audit.invalid(prev) or prev[1] > t:
                    stats['invalid_pair'] += 1
                    continue
                multi = int(len(audit.machines(prev[2])) > 1)
                checks.append((t, j, end, slots))
            else:
                multi = 0
            group = groups.setdefault(j, len(groups))
            launches.append(Arrival(t - base, group, v, n, end - t, int(k > 0), multi))
            stats['retry' if k else 'initial'] += 1
    launches.sort()
    checks.sort(key=lambda x: x[0])
    pairs = []
    for w in (1, 5, 10, 20, 30, 60, 120, 193, 300, 612):
        n = hosts = conflicts = 0
        for i, (t, j, end, slots) in enumerate(checks):
            for q in range(i + 1, len(checks)):
                other, k, _, new = checks[q]
                if other >= min(end, t + w):
                    break
                if j == k:
                    continue
                n += 1
                hosts += int(bool(audit.machines(slots) & audit.machines(new)))
                conflicts += int(bool(slots & new))
        pairs.append((w, n, hosts, conflicts))
    table(out / 'pairs.csv', 'width pairs common_machine conflicting_slot', pairs)
    # Only short pending jobs could fit in the sensitivity windows considered.
    # Do not distribute singleton records that never intersect a retry start.
    from bisect import bisect_left

    times = [a.at for a in launches if a.retry]

    def pending(x):
        k = bisect_left(times, x.submission)
        return k < len(times) and times[k] < x.start

    all_pending = sorted(x for x in first if pending(x))
    table(out / 'supply.csv', ' '.join(Candidate._fields), all_pending)
    short = sorted(x for x in queued if x.duration <= 300 and pending(x))
    stats.update(
        supply=len(all_pending),
        single_waiting=len(queued),
        candidates=len(short),
        retry_groups=len({a.job for a in launches if a.retry}),
    )
    table(out / 'clock.csv', ' '.join(Arrival._fields), launches)
    table(out / 'pending.csv', ' '.join(Candidate._fields), short)
    (out / 'counts.json').write_text(json.dumps(dict(stats), indent=2, sort_keys=True) + '\n')


def source(cache, p, digest, version="2.0", pin=PIN):
    f = cache / p
    if not f.exists():
        url = f'https://raw.githubusercontent.com/mlcommons/storage_results_v{version}/{pin}/{p}'
        payload = subprocess.check_output(
            ['curl', '--proto', '=https', '--proto-redir', '=https', '-fsSL', '--retry', '2', url]
        )
    else:
        payload = f.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError('unrecognized benchmark file ' + p)
    if not f.exists():
        f.parent.mkdir(exist_ok=True, parents=True)
        f.write_bytes(payload)
    return payload.decode()


def benchmark(cache, out):
    manifest = json.loads((ROOT / 'inputs.json').read_text())
    profiles = []
    ranks = {}
    for p, digest in manifest.items():
        text = source(cache, p, digest)
        system = p.split('/')[3]
        if p.endswith('.csv'):
            (load,) = [
                x
                for x in csv.DictReader(text.splitlines())
                if x['metrics.load_checkpoint_duration_mean_seconds']
            ]
            assert int(load['parameters.checkpoint.num_checkpoints_read']) == 10
            profiles.append(
                [
                    system,
                    load['model'],
                    int(load['num_processes']),
                    float(load['metrics.checkpoint_size_GB']),
                    float(load['metrics.load_checkpoint_duration_mean_seconds']),
                    float(load['metrics.load_checkpoint_duration_stdev_seconds']),
                ]
            )
        else:
            rank = int(p.split('/')[-1].split('_')[0])
            data = json.loads(text)['1']
            ranks.setdefault(system, {})[rank] = [
                float(data[f'load_ckpt{i}']['duration']) for i in range(1, 11)
            ]
    samples = []
    for system, values in sorted(ranks.items()):
        assert set(values) == set(range(8))
        reported = next(x[4] for x in profiles if x[0] == system)
        assert abs(statistics.mean(values[0]) - reported) < 1e-6
        for i, group in enumerate(zip(*(values[r] for r in range(8)))):
            samples.append([system, i + 1, *group, max(group)])
    assert len(samples) == 20 and len(profiles) == 7
    table(out / 'profiles.csv', 'system model ranks size_reported_GB read_s sd_s', profiles)
    table(out / 'samples.csv', 'system read r0 r1 r2 r3 r4 r5 r6 r7 slowest_s', samples)


def inputs(root):
    clock = [Arrival(*map(int, v)) for v in read(root / 'clock.csv')]
    pending = [Candidate(*map(int, v)) for v in read(root / 'pending.csv')]
    durations = {}
    for system, _, *times in read(root / 'samples.csv'):
        durations.setdefault(system.split('_')[0], []).append(float(times[-1]))
    for model, _, _, seconds in read(root / 'v3loads.csv'):
        durations.setdefault(model, []).append(float(seconds))
    return clock, pending, durations


def second_source(cache, out):
    import re

    files = json.loads((ROOT / 'v3.json').read_text())
    records = []
    windows = []
    for p, digest in files.items():
        text = source(cache, p, digest, '3.0', '802035fe65807570121b78b2ced45582326bb63d')
        size = float(re.search(r'Total checkpoint size: ([0-9.]+) GiB', text)[1])
        model = p.split('/')[-3].split('-')[-1]
        durations = re.findall(r'Finished loading checkpoint (\d+) for epoch 1 in ([0-9.]+) s', text)
        assert len(durations) == 10
        for i, d in durations:
            records.append([model, i, size, float(d)])
        t = re.findall(r'([0-9T:.\-]+) (?:Starting|Finished) loading checkpoint', text)
        assert len(t) == 20
        windows.append((min(t), max(t)))
    windows.sort()
    assert all(x[1] < y[0] for x, y in zip(windows, windows[1:]))
    table(out / 'v3loads.csv', 'model read size_GiB seconds', records)
