"""Two independent CPU DCP restores, including a real post-restore optimizer step.

Stage from distinct files through an optional shared chunk service to local
temporary folders. The cap is injected, not a network measurement.
"""

import argparse
import multiprocessing as mp
from pathlib import Path
import random
import tempfile
import time
import torch
import torch.distributed.checkpoint as dcp

from joint_data import table

CHUNK = 256 * 1024
RULES = ('parallel', 'stage_gate', 'strict')
COLUMNS = 'block cap_MiB_s rule job first bytes begin_s staged_s ready_s correct'


def setup(rank, zero=False):
    x = torch.nn.Parameter(torch.full((1024, 1024), 0.0 if zero else float(rank + 1)))
    opt = torch.optim.SGD([x], lr=0.125, momentum=0.5)
    step(x, opt)
    return x, opt


def step(x, opt):
    opt.zero_grad()
    (x.square().sum() / 2).backward()
    opt.step()


def bundle(x, opt):
    return {'weight': x.detach(), 'optimizer': opt.state_dict()}


def stage(src, dst, link, rate):
    size = 0
    for f in sorted(src.iterdir()):
        with f.open('rb') as source, (dst / f.name).open('wb') as target:
            while True:
                data = source.read(CHUNK)
                if not data:
                    break
                if rate:
                    with link:
                        time.sleep(len(data) / (rate * 2**20))
                target.write(data)
                size += len(data)
    return size


def worker(rank, root, commands, results, link, gate, barrier):
    torch.set_num_threads(1)
    src = root / f'checkpoint{rank}'
    ref, opt = setup(rank)
    dcp.save(bundle(ref, opt), checkpoint_id=src, no_dist=True)
    step(ref, opt)
    for block, cap, rule, first in iter(commands.get, None):
        x, optimizer = setup(rank, zero=True)
        state = bundle(x, optimizer)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            barrier.wait(timeout=60)
            if rule != 'parallel' and first != rank:
                if not gate.wait(timeout=30):
                    raise RuntimeError('stalled stage')
            begin = time.perf_counter()
            n = stage(src, Path(tmp), link, cap)
            staged = time.perf_counter()
            if rule == 'stage_gate' and rank == first:
                gate.set()
            dcp.load(state, checkpoint_id=tmp, no_dist=True)
            optimizer.load_state_dict(state['optimizer'])
            step(x, optimizer)
            ready = time.perf_counter()
            if rule == 'strict' and rank == first:
                gate.set()
            valid = torch.equal(x, ref) and torch.equal(
                optimizer.state[x]['momentum_buffer'], opt.state[ref]['momentum_buffer']
            )
            results.put((rank, n, begin, staged, ready, valid))


def run(root, blocks):
    ctx = mp.get_context('spawn')
    queues = [ctx.Queue() for _ in range(2)]
    results = ctx.Queue()
    gate, link, barrier = ctx.Event(), ctx.Lock(), ctx.Barrier(3)
    workers = [
        ctx.Process(target=worker, args=(i, root, queues[i], results, link, gate, barrier))
        for i in range(2)
    ]
    rng = random.Random(2741)
    rows = []
    for w in workers:
        w.start()
    try:
        for block in range(-1, blocks):
            cases = [(cap, k) for cap in (0, 128) for k in RULES]
            rng.shuffle(cases)
            for cap, k in cases:
                first = block % 2
                gate.clear()
                for qu in queues:
                    qu.put((block, cap, k, first))
                barrier.wait(timeout=75)
                pair = sorted([results.get(timeout=45) for _ in workers])
                start = min(r[2] for r in pair)
                for rank, n, begin, staged, ready, valid in pair:
                    if not valid:
                        raise ValueError('wrong next step')
                    if block >= 0:
                        rows.append(
                            [
                                block,
                                cap,
                                k,
                                rank,
                                first,
                                n,
                                begin - start,
                                staged - start,
                                ready - start,
                                int(valid),
                            ]
                        )
    finally:
        for qu in queues:
            qu.put(None)
        for w in workers:
            w.join(timeout=10)
            if w.is_alive():
                w.terminate()
                w.join()
    if any(w.exitcode for w in workers):
        raise RuntimeError('worker failed')
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--blocks', type=int, default=12)
    args = p.parse_args()
    print('torch', torch.__version__, torch.version.git_version, flush=True)
    with tempfile.TemporaryDirectory() as temp:
        data = run(Path(temp), args.blocks)
    table(args.output, COLUMNS, data)
    print('verified next updates', len(data))
