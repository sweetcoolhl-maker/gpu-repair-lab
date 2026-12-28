"""Pinned public inputs and original reference implementation."""

import ast
import csv
from io import TextIOWrapper
import tarfile
import numpy as np
from inference_evidence import fetch

GENTD = '3858992ca41bf92082e6d6522ddf0bebd14e838b'
HASHES = {
    'lora_update_latency': '15fb8a51adad7d05861fdd73174642027b3d9fed821d7e762f330cf2d81e9c38',
    'pipeline_update_latency': '464bfc59ba7d35c68e30c2cb77303ed303e9832761f8d12a45f80dda1c8dbb79',
    'basemodel_update_latency': '4a0cfd5537dc0e7e19340cc8cfc49c26d6aef0ffd85f3ed68db1f4e157811e9d',
    'pod_gpu_duty_cycle': 'c4070218189b2811995c30dd9fefb8a793a83a54dccebe7b41cab2d123916855',
}
PID = 'b729c3f5ff633bfc43f0f7ca08199b549c2573ac'


def read(cache, tag):
    stem = tag + '_anon'
    path = cache / (stem + '.tar.gz')
    fetch(
        path,
        f'https://raw.githubusercontent.com/alibaba/clusterdata/{GENTD}/cluster-trace-v2026-GenAI/{path.name}',
        HASHES[tag],
    )
    with tarfile.open(path) as tar:
        with TextIOWrapper(tar.extractfile(stem + '.csv')) as f:
            for r in csv.DictReader(f):
                yield int(float(r['timestamp_anon'])), r['container_ip'], float(r['value'])


def production(cache):
    duty = list(read(cache, 'pod_gpu_duty_cycle'))
    grid = sorted({t for t, c, v in duty})
    assert len(grid) == 1441 and np.all(np.diff(grid) == 57)
    ticks = {t: i for i, t in enumerate(grid)}
    util = {(ticks[t], c): v for t, c, v in duty}
    assert len(util) == len(duty) == 157417
    for name, count in [('pipeline', 36046), ('basemodel', 7531), ('lora', 27415)]:
        rows = sorted(read(cache, name + '_update_latency'))
        assert len(rows) == len({(t, c) for t, c, v in rows}) == count
        assert min(v for t, c, v in rows) >= 0
        yield name, [(ticks[t], c, v / 1000) for t, c, v in rows], util


def upstream(cache):
    path = cache / 'methods.py'
    fetch(
        path,
        f'https://raw.githubusercontent.com/aangelopoulos/conformal-time-series/{PID}/core/methods.py',
        '8aad182d6ec3bc16c4e632012b6f259b8e4a89722efbe4a1df576054278f6fa6',
    )
    # Only two functions. Replace the removed NumPy 1 alias and omit progress bars.
    tree = ast.parse(path.read_text().replace('np.infty', 'np.inf'))
    tree.body = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name in ('trailing_window', 'aci_clipped')
    ]
    env = {'np': np, 'tqdm': iter}
    exec(compile(tree, 'methods.py', 'exec'), env)
    return env
