"""Re-run the same shutdown interleavings with real local Ray CPU actors."""

import argparse
import asyncio
import csv
import itertools
import os
import random
from pathlib import Path
import tempfile
import time

from .upstream import sources, bind, manager
from .protocol import Batch, Coordinator
from .worker import Worker

ARMS = ('base', 'settle', 'owned', 'on_ok', 'snapshot', 'inspect', 'claim')
FAULTS = (
    'clean',
    'sibling',
    'cancel',
    'reply_late',
    'reply_lost',
    'disabled',
    'tail',
    'replaced',
    'reopen',
)
FIELDS = 'layout trial fault policy pending_before route_before late_sleep permit unsafe trained unknown calls'.split()
CLOCK = 'trial fault policy elapsed_us settled_us calls permit'.split()


def write(file, keys, rows):
    with file.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(keys)
        w.writerows(rows)


async def all_do(handles, name, *args):
    return await asyncio.gather(*(getattr(h, name).remote(*args) for h in handles))


async def run_case(apis, handles, paths, index, layout, repeat, case, arm):
    version = 'base' if arm == 'base' else 'patch'
    primary = {'cancel': 'blocked', 'sibling': 'blocked'}.get(case, case)
    faults = [primary, 'peer' if case == 'sibling' else 'clean']
    await asyncio.gather(
        *(h.reset.remote(version, index, f) for h, f in zip(handles, faults, strict=True))
    )
    m = manager(apis[version], handles, layout)
    c = Coordinator(handles, paths)
    b = Batch(m.disable_pool('x'))
    loop = asyncio.get_running_loop()
    gated = case in ('sibling', 'cancel', 'reply_late')
    if gated:
        await handles[0].wait.remote('applied' if case == 'reply_late' else 'entered')
        if case == 'sibling':
            await handles[1].wait.remote('entered')
            await handles[1].unblock.remote()
        await handles[1].wait.remote('finished')
        if case == 'sibling' and arm == 'base':
            assert await b.before(loop.time() + 5) == 'FAILED'
        elif case != 'sibling' and arm in ('base', 'settle'):
            # Reproduce cancellation of the *local* wait, not ray.cancel(force=True).
            try:
                await asyncio.wait_for(b.future, timeout=0.020)
            except asyncio.TimeoutError:
                pass
            assert b.future.cancelled()
        else:
            assert await b.before(loop.time() + 0.020) == 'UNKNOWN'
    else:
        assert await b.before(loop.time() + 10) != 'UNKNOWN'
    pending = not b.future.done()
    ok = b.future.done() and not b.future.cancelled() and b.future.exception() is None
    legacy = arm in ('base', 'settle')
    # This recovery choice belongs to the caller, not to the upstream framework.
    if legacy and not ok and not pending:
        await m.wake_up_pool('x')
        await m.enable_pool('x')
    routed = bool(m.global_load_balancer.get_all_servers())
    key = (index, 1)
    permit = ok
    holds = arm in ('inspect', 'claim') or (arm == 'on_ok' and ok)
    if holds:
        permit = bool(await c.decide(key, 'claim' if arm == 'on_ok' else arm, loop.time() + 5))
        await c.flush()
    if arm == 'snapshot':
        permit = all(await c.fan('inspect', key))
    if case == 'reopen':
        # Independent recovery client attempts to wake after the decision.
        await handles[0].concurrent_wake.remote(index)
    before = await all_do(handles, 'flags')
    # Independent observer for the selected control point. File locks alone
    # cannot establish pending transfer or incarnation status.
    good = not routed and all(
        free and epoch == index and not cleanup and not busy for free, epoch, cleanup, _, busy in before
    )
    if holds:
        assert all(x[3] == (key if permit else None) for x in before)
    acquired = c.train() if permit else False
    unsafe = permit and not (acquired and good)
    trained = permit and not unsafe
    calls = c.calls
    if permit and holds:
        assert await c.rollback(key)
    await all_do(handles, 'unblock')
    await all_do(handles, 'wait', 'finished')
    await asyncio.gather(b.future, return_exceptions=True)
    after = await all_do(handles, 'flags')
    late = routed and any(not x[0] and y[0] for x, y in zip(before, after, strict=True))
    return [
        layout,
        repeat,
        case,
        arm,
        *map(int, (pending, routed, late, permit, unsafe, trained, not permit and not routed, calls)),
    ]


async def latency(handles, paths, epoch, repeat, fault, arm):
    await asyncio.gather(
        handles[0].reset.remote('patch', epoch, 'clean'), handles[1].reset.remote('patch', epoch, fault)
    )
    await asyncio.gather(*(h.abort_all_requests.remote(reject_request=True) for h in handles))
    await all_do(handles, 'sleep')
    c = Coordinator(handles, paths)
    start = time.perf_counter_ns()
    if arm == 'snapshot':
        token = (epoch, 1) if all(await c.fan('inspect', (epoch, 1))) else None
    else:
        token = await c.decide((epoch, 1), arm, asyncio.get_running_loop().time() + 5)
    elapsed = (time.perf_counter_ns() - start) // 1000
    await c.flush()
    settled = (time.perf_counter_ns() - start) // 1000
    assert bool(token) == (fault == 'clean')
    calls = c.calls
    if token and arm != 'snapshot':
        assert await c.rollback(token)
    assert all(x[3] is None for x in await all_do(handles, 'flags'))
    return [repeat, fault, arm, elapsed, settled, calls, int(bool(token))]


async def deadline_case(handles, paths, epoch, repeat, fault, margin, pause):
    await asyncio.gather(
        handles[0].reset.remote('patch', epoch, 'clean'), handles[1].reset.remote('patch', epoch, fault)
    )
    await asyncio.gather(*(h.abort_all_requests.remote(reject_request=True) for h in handles))
    await all_do(handles, 'sleep')
    c = Coordinator(handles, paths)
    t = asyncio.get_running_loop().time
    start = t()
    deadline = start + 0.020
    key = (epoch, 1)
    if pause:
        # Force local control-loop unavailability across the external deadline.
        asyncio.get_running_loop().call_later(0.008, time.sleep, 0.025)
    token = await c.decide(key, 'claim', deadline - margin / 1e6)
    finish = t()
    assert token is None
    # Hold the worker until rollback has arrived. Then the same attempt
    # cannot resurrect itself, even if its original prepare runs late.
    await handles[1].wait.remote('entered_claim')
    await all_do(handles, 'wait', 'rolled_back')
    await handles[1].unblock.remote()
    await c.flush()
    retry = await all_do(handles, 'prepare', key)
    assert not any(retry)
    assert not any(x[3] for x in await all_do(handles, 'flags'))
    assert await c.decide((epoch, 2), 'claim', t() + 5)
    assert c.train()
    assert await c.rollback((epoch, 2))
    return [
        repeat,
        fault,
        20000,
        margin,
        int(pause),
        round((finish - start) * 1e6),
        int(token is not None),
        int(any(retry)),
        1,
    ]


async def trial(handles, paths, books, out, reps, samples):
    apis = {v: bind(b, v) for v, b in books.items()}
    series = itertools.count(100)
    rows = []
    rng = random.Random(731)
    for layout in ('split', 'nested'):
        for rep in range(reps):
            for fault in FAULTS:
                for arm in rng.sample(ARMS, len(ARMS)):
                    row = await asyncio.wait_for(
                        run_case(apis, handles, paths, next(series), layout, rep, fault, arm),
                        timeout=25,
                    )
                    rows.append(row)
        print('completed', layout, len(rows), flush=True)
    write(out / 'ray.csv', FIELDS, sorted(rows))
    costs = []
    for rep in range(-5, samples):
        for fault in ('clean', 'disabled'):
            for arm in rng.sample(['claim', 'inspect', 'snapshot'], 3):
                row = await latency(handles, paths, next(series), rep, fault, arm)
                if rep >= 0:
                    costs.append(row)
    write(out / 'latency.csv', CLOCK, sorted(costs))
    print('timed local decisions', len(costs), flush=True)
    deadlines = []
    for rep in range(reps * 4):
        for stage in ('before_prepare', 'after_prepare'):
            for margin, pause in rng.sample(list(itertools.product([0, 2000], [False, True])), 4):
                deadlines.append(
                    await asyncio.wait_for(
                        deadline_case(handles, paths, next(series), rep, stage, margin, pause),
                        timeout=20,
                    )
                )
    write(
        out / 'timers.csv',
        'trial fault budget_us margin_us stall elapsed_us permit revived fresh_ok'.split(),
        deadlines,
    )
    print('forced deadlines', len(deadlines), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--reps', type=int, default=5)
    p.add_argument('--samples', type=int, default=250)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if not __debug__:
        raise ValueError('run with assertions')
    os.environ['RAY_USAGE_STATS_ENABLED'] = '0'
    import ray

    books = {v: sources(a.cache, v) for v in ['base', 'patch']}
    print('Ray', ray.__version__, flush=True)
    with tempfile.TemporaryDirectory(prefix='hslot-', dir='/tmp') as loc:
        paths = [str(Path(loc) / str(i)) for i in range(2)]
        ray.init(
            address='local',
            num_cpus=2,
            num_gpus=0,
            include_dashboard=False,
            _node_ip_address='127.0.0.1',
            _temp_dir=loc,
            log_to_driver=False,
            object_store_memory=83886080,
        )
        try:
            handles = [
                ray.remote(num_cpus=1, max_concurrency=32)(Worker).remote(p, books) for p in paths
            ]
            asyncio.run(trial(handles, paths, books, a.out, a.reps, a.samples))
        finally:
            ray.shutdown()


if __name__ == '__main__':
    main()
