"""Numeric public log extraction. Never emit issue text or identifiers from logs."""

import json
import re
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from statistics import median
import subprocess
from .fixture import HERE, save
from .training.verify_training import POLICIES, read, summarize

SLIME = 'THUDM/slime'
PINS = {
    1136: (SLIME, '2f0b1d320aab79d2952462b37f7a9f3dd1c77808a4bc6f41dde2dc6d66037f0c'),
    1497: (SLIME, 'c656c873d672304580fefb0fab7c006a5d558d15b9fb8e62613c2bef9a159515'),
    59055: ('vllm-project/vllm', '357d5042816466d59be814ff05ee21c2bb8082b902269dbe05fee151c7562397'),
}


def source(cache, num):
    repo, expected = PINS[num]
    f = cache / (str(num) + '.json')
    if f.exists():
        b = f.read_bytes()
    else:
        b = subprocess.check_output(
            [
                'curl',
                '-fsSL',
                '--retry',
                '2',
                '--proto',
                '=https',
                '--proto-redir',
                '=https',
                f'https://api.github.com/repos/{repo}/issues/{num}',
            ]
        )
    body = json.loads(b)['body']
    if sha256(body.encode()).hexdigest() != expected:
        raise ValueError(f'Public issue {num} changed')
    if not f.exists():
        cache.mkdir(exist_ok=True, parents=True)
        f.write_bytes(b)
    return body.splitlines()


def public(cache, folder):
    log = []
    for num in [1136, 1497]:
        lines = source(cache, num)

        def timestamp(line):
            found = re.search(r'\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)', line)
            return datetime.fromisoformat(found.group(1))

        def hits(s):
            return [(i + 1, l) for i, l in enumerate(lines) if s in l]

        ((i, release),) = hits('/release_memory_occupation HTTP/1.1" 200')
        base = timestamp(release)

        def elapsed(line):
            return int((timestamp(line) - base).total_seconds())

        flush = {
            int(re.search(r'TP(\d+)', l).group(1))
            for _, l in hits('Cache flushed successfully!')
            if timestamp(l) <= base
        }
        wake = hits('after wake_up model')
        reported = [elapsed(l) for _, l in wake]
        timer = hits('Timer wake_up end')[0][1]

        def offset(s):
            z = hits(s)
            return elapsed(z[0][1]) if z else ''

        log.append(
            dict(
                issue=num,
                release_line=i,
                flush_tp_count=len(flush),
                visible_after_wake_reports=len(reported),
                earliest_wake_log_s=min(reported),
                latest_wake_log_s=max(reported),
                wake_elapsed_s=float(re.search(r'elapsed: ([\d.]+)s', timer).group(1)),
                train_start_s=offset('Timer train start'),
                actor_start_s=offset('Timer actor_train start'),
                step_metric_s=offset('train/loss'),
                actor_end_s=offset('Timer actor_train end'),
                oom_text=int(bool(hits('CUDA_ERROR_OUT_OF_MEMORY'))),
                distributed_error_s=offset('after torch distributed error'),
            )
        )
    save(folder, 'public.csv', log)
    rows = []
    lines = source(cache, 59055)
    for line, kind, config, unit in (
        (185, 'plain', 'dp4ep4', 'GiB'),
        (186, 'checkpoint', 'dp4ep4', 'MiB'),
        (187, 'checkpoint', 'dp8ep8', 'MiB'),
    ):
        row = lines[line - 1].split('|')
        assert config.upper() in row[1]
        a, b = re.search(r'([\d.]+)–([\d.]+) ' + unit, row[2]).groups()
        rows.append(dict(issue=59055, line=line, method=kind, group=config, unit=unit, low=a, high=b))
    save(folder, 'residual.csv', rows)


def training(folder):
    costs = []
    for run, staged, filename, output in (
        ('first', False, 'trials', folder / 'training'),
        ('repeat', True, 'replication', folder / 'training/repeat'),
    ):
        policies = POLICIES + (('prefetch_vote',) if staged else ())
        groups = read(HERE / 'training' / (filename + '.jsonl'), policies)
        summarize(groups, output, policies)
        for n in (2, 4):
            for case in ('restore_equal', 'restore_late'):
                for advance in (0, 2, 4, 8, 16):
                    x = groups[n, case, 'prefetch']
                    b = groups[n, case, 'wait_all']
                    costs_ms = [
                        r['first_step_ms']
                        + max(0, r['prefetch_max_ms'] - advance)
                        - b[i]['first_step_ms']
                        for i, r in x.items()
                    ]
                    costs.append(
                        dict(
                            run=run,
                            world=n,
                            case=case,
                            advance_ms=advance,
                            n=len(costs_ms),
                            faster=sum(c < 0 for c in costs_ms),
                            median_delta_ms=round(median(costs_ms), 4),
                        )
                    )
    save(folder, 'lead.csv', costs)
