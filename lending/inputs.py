"""Only read checksum-pinned public artifacts. Never unpack third-party archives."""

import ast
import csv
import json
from collections import defaultdict
from pathlib import Path
import tarfile

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from handover.logs import SNAP, DIGEST, fetch, parse

BASE = Path(__file__).resolve().parents[1]
COMMIT = '6cb655d9652f157bbf5d8920790e069fa8330f41'
HASHES = {
    'a9_notice_buffer.py': 'd380ba5b51dd18b751f1ca3636800eb4ea3cc14f3197235e1530b33f13045d5d',
    'out/a9_notice_buffer.json': '13fa510b8cd4173fcaa1024ef9f2f26dacbc77e9c91cb450cf35a19e616a1644',
    'out/a1_slack_series.npz': 'c4570444f5d8a15f676b14df1ef240ee80a4b1fc34bf948bc274ed77c96dbded',
    'out/a2_slack_series.npz': 'bfbee6bfcdb338e7a0bc6c9521610d50238103e22e2a3fdea002b63ec1740900',
}


def sublet(cache):
    for name, digest in HASHES.items():
        fetch(
            cache / Path(name).name,
            f'https://raw.githubusercontent.com/yebof/sublet/{COMMIT}/code/analysis/{name}',
            digest,
        )
    # Run only the pure reference functions, including their exact percentile convention.
    tree = ast.parse((cache / 'a9_notice_buffer.py').read_bytes())
    env = {
        'np': np,
        'sliding_window_view': sliding_window_view,
        'SLOT_MIN': 5,
        'QUANTILES': (90, 99, 99.9),
    }
    tree.body = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name in ('drops', 'buffer_fracs', 'buffer_curve')
    ]
    exec(compile(tree, 'a9_notice_buffer.py', 'exec'), env)
    official = json.loads((cache / 'a9_notice_buffer.json').read_text())
    arrays = {}
    for label in ('a1', 'a2'):
        with np.load(cache / f'{label}_slack_series.npz', allow_pickle=False) as z:
            for k in z.files:
                s = z[k]
                if s.mean() > 0 and s.std() > 0:
                    arrays[label + ':' + k] = s
    assert set(arrays) == set(official) - {'_median_over_lenders'}
    return arrays, env, official


def events(cache):
    f = cache / 'swapsnap.tgz'
    fetch(f, 'https://codeload.github.com/abhishekdhakaab/swapserve/tar.gz/' + SNAP, DIGEST)
    blocks = defaultdict(list)
    with tarfile.open(f, 'r:gz') as archive:
        for m in archive.getmembers():
            if not m.isfile() or not m.name.endswith('.log'):
                continue
            path = m.name.split('/')[1:]
            if path[:2] != ['results', 'gb'] or path[2] not in ('g1_logs', 'g2_logs'):
                continue
            values = [t for level, _, _, t in parse(archive.extractfile(m).read()) if level == 2]
            if values:
                blocks[path[2][:2], path[-2]].append(values)
    assert sum(sum(map(len, v)) for v in blocks.values()) == 922
    return blocks


def splits(blocks):
    # Never invent an ordering between log files.
    for tag in ['mixed', 'stock', 'codec', 'host-kv']:
        a, b, x, y = [], [], [], []
        for (phase, method), logs in sorted(blocks.items()):
            if tag not in ('mixed', method):
                continue
            for v in logs:
                mid = len(v) // 2
                a.extend(v[:mid])
                b.extend(v[mid:])
                (x if phase == 'g1' else y).extend(v)
        yield tag, np.array(a), np.array(b)
        yield tag + '-transfer', np.array(x), np.array(y)


def reads():
    rows = defaultdict(list)
    with (BASE / 'joint/samples.csv').open() as f:
        for r in csv.DictReader(f):
            rows[r['system']].append([float(r['r' + str(j)]) for j in range(8)])
    return rows


def restart():
    with (BASE / 'joint/v3loads.csv').open() as f:
        return [float(r['seconds']) for r in csv.DictReader(f) if r['model'] == '70b']


def save(out, name, rows):
    rows = iter(rows)
    first = next(rows)

    def fmt(row):
        return {
            k: (round(float(v), 9) if isinstance(v, (float, np.floating)) else v)
            for k, v in row.items()
        }

    with (out / (name + '.csv')).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=first.keys(), lineterminator='\n')
        w.writeheader()
        w.writerow(fmt(first))
        for r in rows:
            assert r.keys() == first.keys()
            w.writerow(fmt(r))
