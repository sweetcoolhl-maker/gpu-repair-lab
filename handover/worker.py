"""Ray CPU worker. No GPU runtime or inference backend is started."""

import asyncio
from types import SimpleNamespace as NS
from .protocol import Slot, take
from .upstream import bind


class Engine:
    def __init__(self, w):
        self.w = w

    async def sleep(self, level):
        w = self.w
        s = w.slot
        s.sleeping = True
        w.entered.set()
        try:
            if w.fault == 'peer':
                await w.gate.wait()
                raise RuntimeError('injected sibling failure')
            if w.fault == 'blocked':
                await w.gate.wait()
            if w.fp:
                w.fp.close()
            w.fp = None
            s.free = True
            if w.fault == 'tail':
                s.cleanup = 1
        finally:
            s.sleeping = False

    async def wake_up(self, tags):
        w = self.w
        if w.slot.holder is not None:
            raise RuntimeError('already reserved')
        if not w.fp:
            w.fp = take(w.path)
        if not w.fp:
            raise RuntimeError('slot already in use')
        w.slot.free = w.slot.retired = False

    async def reset_prefix_cache(self, **kw):
        return True


class Worker:
    def __init__(self, path, books):
        self.path = path
        self.fp = None
        self.servers = {k: bind(v, k).Server for k, v in books.items()}

    async def reset(self, version, epoch, fault):
        if self.fp:
            self.fp.close()
        self.fp = take(self.path)
        assert self.fp is not None
        self.slot = Slot(epoch)
        self.entered = asyncio.Event()
        self.entered_claim = asyncio.Event()
        self.rolled_back = asyncio.Event()
        self.applied = asyncio.Event()
        self.finished = asyncio.Event()
        self.gate = asyncio.Event()
        self.fault = fault
        self.server = self.servers[version]()
        self.server.node_rank = 0
        self.server.config = NS(
            free_cache_engine=fault != 'disabled', external_kv_cache_invalidation='reset'
        )
        self.server.rollout_mode = 2
        self.server.engine = Engine(self)
        return True

    async def abort_all_requests(self, **kw):
        self.slot.admission_closed = kw['reject_request']
        return dict(aborted_count=0, request_ids=[])

    async def wait_for_requests_to_drain(self):
        return True

    async def sleep(self):
        try:
            await self.server.sleep()
            self.slot.retired = self.slot.free
            if self.fault == 'replaced':
                self.slot.epoch += 1
            self.applied.set()
            if self.fault == 'reply_late':
                await self.gate.wait()
            if self.fault == 'reply_lost':
                raise RuntimeError('injected error after effect')
        finally:
            self.finished.set()

    async def wake_up(self):
        await self.server.wake_up()

    async def concurrent_wake(self, epoch):
        if not self.slot.can_wake(epoch):
            return False
        await self.server.wake_up()
        return True

    async def wait(self, marker):
        await asyncio.wait_for(getattr(self, marker).wait(), timeout=10)
        return True

    async def unblock(self):
        self.slot.cleanup = 0
        self.gate.set()
        return True

    async def flags(self):
        return (
            self.slot.free,
            self.slot.epoch,
            self.slot.cleanup,
            self.slot.holder,
            self.slot.sleeping,
        )

    async def inspect(self, key):
        return (self.path, key, "inspect") if self.slot.eligible(key) else None

    async def prepare(self, key):
        if self.fault == 'before_prepare':
            self.entered_claim.set()
            await self.gate.wait()
        verdict = self.slot.prepare(key)
        if self.fault == 'after_prepare':
            self.entered_claim.set()
            await self.gate.wait()
        return (self.path, key, "prepare") if verdict else None

    async def rollback(self, key):
        result = self.slot.rollback(key)
        self.rolled_back.set()
        return (self.path, key, "rollback") if result else None
