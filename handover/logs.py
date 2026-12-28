"""Read measured swap events from a pinned public archive. Output only aggregates."""

from collections import defaultdict
from decimal import Decimal
from itertools import product
import json
from math import ceil
from pathlib import Path
import re
from statistics import median
import tarfile

from inference_evidence import SNAP, fetch
from .ray_trial import write

DIGEST = '6fc0d717b463c81f7e3f6875ffbea473d3f4099d7df2f179a3431b3e83124a4e'
MEM = re.compile(rb'Sleep mode freed ([.0-9]+) GiB memory, ([.0-9]+) GiB memory is still in use')
TIME = re.compile(rb'It took ([.0-9]+) seconds to fall asleep')
HTTP = re.compile(rb'POST /sleep\?level=([12]).*? 200 OK')


def parse(buf):
    pending = []
    events = []
    for line in buf.splitlines():
        if b'Sleep mode freed' in line:
            assert not pending
            pending = [int(100 * Decimal(x.decode())) for x in MEM.search(line).groups()]
        if b'seconds to fall asleep' in line:
            assert len(pending) == 2
            pending.append(int(1000000 * Decimal(TIME.search(line)[1].decode())))
        if b'POST /sleep' in line:
            assert len(pending) == 3
            events.append((int(HTTP.search(line)[1]), *pending))
            pending = []
    assert not pending
    return events


def stats(xs):
    return [median(xs), sorted(xs)[ceil(len(xs) * 0.95) - 1], max(xs)]


def measurements(cache, out):
    file = cache / 'swapsnap.tgz'
    fetch(file, 'https://codeload.github.com/abhishekdhakaab/swapserve/tar.gz/' + SNAP, DIGEST)
    sets = defaultdict(list)
    source = defaultdict(list)
    with tarfile.open(file, 'r:gz') as a:
        for m in a.getmembers():
            if not m.isfile():
                continue
            path = m.name.split('/', 1)[1]
            if path == 'results/g/g1_stock_2m.json':
                caller = json.load(a.extractfile(m))['results']
            if not path.endswith('.log') or not path.startswith(('results/g/', 'results/gb/')):
                continue
            body = a.extractfile(m).read()
            events = parse(body)
            if not events:
                continue
            assert b'Initializing a V1 LLM engine (v0.34.0)' in body
            tag, model = path.split('/')[-2:]
            phase = 'g' if path.startswith('results/g/') else path.split('/')[2].replace('_logs', '')
            for level, freed, used, us in events:
                sets[phase, tag, level].append((us, freed, used))
                if phase == 'g' and tag == 'stock':
                    source[model[:-4], level].append(us)
    summary = []
    sweep = []
    for (phase, tag, level), group in sorted(sets.items()):
        times, freed, used = zip(*group)
        summary.append(
            [
                phase,
                tag,
                level,
                len(group),
                *stats(times),
                min(used),
                median(used),
                max(used),
                median(freed),
            ]
        )
        for ms, budget in product((250, 500, 1000, 2000, 5000), (2, 4, 8, 16, 20, 24, 28, 32)):
            # Snapshot compatibility at the worker, not successful allocation.
            masks = [(int(t <= 1000 * ms), int(u <= 100 * budget)) for t, f, u in group]
            early = [t for t, f, u in group if t <= 1000 * ms and u <= 100 * budget]
            sweep.append(
                [
                    phase,
                    tag,
                    level,
                    ms,
                    budget,
                    len(group),
                    sum(x for x, y in masks),
                    len(early),
                    sum(x and not y for x, y in masks),
                    sum(not x and y for x, y in masks),
                    sum(not x and not y for x, y in masks),
                ]
            )
    write(
        out / 'gpu.csv',
        'phase strategy level n median_us p95_us max_us min_used_cgib median_used_cgib max_used_cgib median_freed_cgib'.split(),
        summary,
    )
    write(
        out / 'thresholds.csv',
        'phase strategy level deadline_ms max_used_gib n early both only_time only_capacity neither'.split(),
        sweep,
    )
    # Compare at most one run's client clock with the executor timer.
    # Verify the unmatched setup event rather than silently drop failures.
    by_model = defaultdict(list)
    for strategy in caller:
        level = int(strategy['strategy'][-1])
        for e in strategy['raw']:
            model = e['ops'][0].split(':')[1]
            by_model[model, level].append(round(e['parts']['sleep'] * 1e6))
    assert set(by_model) == set(source)
    paired = []
    for key in by_model:
        obs = by_model[key]
        candidates = source[key]
        # All contiguous alignments of the same model/level in this tiny run.
        choices = []
        for start in range(len(candidates) - len(obs) + 1):
            pairs = list(zip(obs, candidates[start:]))
            if all(x >= y for x, y in pairs):
                choices.append(pairs)
        assert len(choices) == 1
        paired += choices[0]
    assert len(paired) == 20 and sum(map(len, source.values())) == 21
    out_rows = []
    for ms in (200, 250, 500, 750, 800, 1000, 2000, 5000):
        out_rows.append(
            [
                ms,
                len(paired),
                sum(y <= 1000 * ms for x, y in paired),
                sum(x <= 1000 * ms for x, y in paired),
                *stats([x - y for x, y in paired]),
            ]
        )
    write(
        out / 'boundary.csv',
        'deadline_ms n engine_in_budget caller_in_budget median_gap_us p95_gap_us max_gap_us'.split(),
        out_rows,
    )
    print('HTTP triplets', sum(map(len, sets.values())), 'client matches', len(paired))


if __name__ == '__main__':
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument('cache', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    measurements(args.cache, args.out)
