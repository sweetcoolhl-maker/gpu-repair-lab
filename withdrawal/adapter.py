"""Optional earlier closing of admission on a pinned Dynamo WorkerDrain.

A single lifecycle owner serializes drain and resume. No new server endpoint.
This is a local experimental adapter to private fields of the pinned version.
"""

import asyncio
import math


class Round:
    def __init__(self, module, worker):
        self.module = module
        self.worker = worker
        self.epoch = None
        self.cut = None
        self.needed = set()
        self.serial = asyncio.Lock()
        self.high = 0

    async def start(self, epoch, members):
        async with self.serial:
            members = set(members)
            if self.epoch is not None or epoch <= self.high or not members:
                raise ValueError("invalid drain epoch")
            self.high = epoch
            await self.worker.drain({})
            async with self.worker._lock:
                deadline = self.worker._admission_deadline
                if deadline is None or not math.isfinite(deadline):
                    raise ValueError("not withdrawn")
                self.epoch = epoch
                self.cut = deadline
                self.needed = members

    async def ack(self, epoch, member):
        async with self.serial, self.worker._lock:
            if epoch != self.epoch or member not in self.needed:
                return False
            self.needed.remove(member)
            if self.needed:
                return False
            return self.shorten_locked()

    def shorten_locked(self):
        worker = self.worker
        now = self.module.monotonic()
        if (
            self.epoch is None
            or worker._is_stopping()
            or worker._admission_deadline != self.cut
            or now >= self.cut
        ):
            return False
        worker._admission_deadline = now
        return True

    async def quiet(self, epoch):
        async with self.serial, self.worker._lock:
            if epoch != self.epoch:
                return False
            return self.shorten_locked()

    async def resume(self):
        async with self.serial:
            async with self.worker._lock:
                self.epoch = None
                self.needed.clear()
            return await self.worker.resume({})


class Endpoint:
    def __init__(self):
        self.streams = 0
        self.pending = 0
        self.listed = True

    async def unregister_endpoint_instance(self):
        self.listed = False

    async def register_endpoint_instance(self):
        self.listed = True

    def inflight_requests(self):
        return self.streams


def make(module, grace, endpoint):
    ready = asyncio.Event()
    ready.set()
    return module.WorkerDrain(
        endpoint,
        lock=asyncio.Lock(),
        ready_event=ready,
        shutdown_event=asyncio.Event(),
        terminal_event=asyncio.Event(),
        is_paused=lambda: False,
        grace_period=grace,
        pending_engine_requests=lambda: endpoint.pending,
    )


async def tokens(request):
    yield 1
    yield 2
