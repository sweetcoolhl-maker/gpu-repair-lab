"""Wall-clock, local TCP and a real cross-process file lease. No GPU."""

import argparse
import asyncio
import csv
import fcntl
import socket
import sys
import tempfile
import time
from pathlib import Path
from .adapter import Endpoint, Round, make, tokens
from .upstream import CACHE, load

CPU_CHILD = """
import sys,fcntl
with open(sys.argv[1],'r+b') as f:
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:print('blocked',flush=True)
    else:raise RuntimeError('missing owner')
    fcntl.flock(f,fcntl.LOCK_EX)
    f.write(b'reused')
    f.flush()
    print('ready',flush=True)
"""


async def trial(native, case, policy, run, lease, child):
    endpoint = Endpoint()
    worker = make(native, {'fixed0': 0, 'fixed60': 0.060}.get(policy, 0.200), endpoint)
    gate = Round(native, worker)
    handler = worker.wrap(tokens)
    jobs = []
    initial = handler({})
    await anext(initial)
    endpoint.streams = endpoint.pending = 1

    async def finish(stream, delay):
        await asyncio.sleep(delay)
        await stream.aclose()
        endpoint.streams -= 1
        await asyncio.sleep(0.012)
        endpoint.pending -= 1

    async def server(reader, writer):
        msg = await reader.readline()
        if msg.startswith(b'ack'):
            await gate.ack(1, int(msg.split()[1]))
            reply = b'ok'
        else:
            stream = handler({})
            try:
                await anext(stream)
            except native.WorkerDraining:
                reply = b'reject'
            else:
                endpoint.streams += 1
                endpoint.pending += 1
                jobs.append(asyncio.create_task(finish(stream, 0.015)))
                reply = b'admit'
        writer.write(reply)
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    listener = await asyncio.start_server(server, 'localhost', 0, family=socket.AF_INET)
    addr = listener.sockets[0].getsockname()

    async def rpc(msg):
        r, w = await asyncio.open_connection(*addr)
        try:
            w.write(msg + b'\n')
            await w.drain()
            return await r.read()
        finally:
            w.close()
            await w.wait_closed()

    async with listener:
        t0 = time.monotonic()

        def ms():
            return round((time.monotonic() - t0) * 1000, 3)

        await gate.start(1, {0, 1})
        jobs.append(asyncio.create_task(finish(initial, 0.250 if case == 'held' else 0.015)))

        async def old_dispatch():
            # One already selected dispatch, delayed beyond both discovery updates.
            await asyncio.sleep(0.105)
            return await rpc(b'work')

        async def frontend(fe):
            pending = asyncio.create_task(old_dispatch()) if fe == 1 else None
            await asyncio.sleep(0.010 if fe == 0 else 0.045)
            if pending and policy == 'receipt':
                await pending
            if policy in ('receipt', 'watch') and not (case == 'lost' and fe == 1):
                assert await rpc(b'ack ' + str(fe).encode()) == b'ok'
            return await pending if pending else None

        requests = asyncio.gather(frontend(0), frontend(1))
        cut = None
        while True:
            status = await worker.status({})
            if not status['accepting_requests'] and cut is None:
                cut = ms()
            if status['state'] == 'drained':
                break
            await asyncio.sleep(0.001)
        drained = ms()
        assert not endpoint.pending and not endpoint.streams
        await asyncio.sleep(0.020)
        released = ms()
        fcntl.flock(lease, fcntl.LOCK_UN)
        if await child.stdout.readline() != b'ready\n':
            raise RuntimeError("child failed")
        ready = ms()
        lease.seek(0)
        assert lease.read() == b'reused'
        _, answer = await requests
        await asyncio.gather(*jobs)
        assert answer in (b'admit', b'reject')
        assert (await worker.status({}))['state'] == 'drained'
        assert cut <= drained <= released <= ready
        return dict(
            case=case,
            rep=run,
            policy=policy,
            old_dispatch=answer.decode(),
            closed_ms=cut,
            drained_ms=drained,
            unlock_ms=released,
            observed_reuse_ms=ready,
        )


async def suite(cache, path):
    rows = []
    with load(cache) as native:
        for run in range(3):
            for case in ('flight', 'lost', 'held'):
                policies = ['fixed0', 'fixed60', 'fixed200', 'watch', 'receipt']
                for policy in policies[run:] + policies[:run]:
                    with tempfile.NamedTemporaryFile() as lease:
                        fcntl.flock(lease, fcntl.LOCK_EX)
                        child = await asyncio.create_subprocess_exec(
                            sys.executable,
                            '-I',
                            '-c',
                            CPU_CHILD,
                            lease.name,
                            stdout=asyncio.subprocess.PIPE,
                        )
                        try:
                            if await child.stdout.readline() != b'blocked\n':
                                raise RuntimeError("lease not held")
                            async with asyncio.timeout(5):
                                rows.append(await trial(native, case, policy, run, lease, child))
                        finally:
                            fcntl.flock(lease, fcntl.LOCK_UN)
                            await child.wait()
                        assert child.returncode == 0
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(
        len(rows),
        'CPU lease transitions, receipt rejections',
        sum(r['policy'] == 'receipt' and r['old_dispatch'] == 'reject' for r in rows),
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, default=CACHE)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    asyncio.run(suite(args.cache, args.output))
