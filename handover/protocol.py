"""A single-owner CPU reference contract. Never infer resource transfer from timeout."""

import asyncio
from dataclasses import dataclass, field
import fcntl
from contextlib import ExitStack


def take(path):
    fp = open(path, 'a+b')
    try:
        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fp.close()
        return None
    return fp


@dataclass
class Slot:
    # One event loop per endpoint. All methods below are synchronous.
    epoch: int
    admission_closed: bool = False
    retired: bool = False
    cleanup: int = 0
    free: bool = False
    holder: tuple = None
    closed: set = field(default_factory=set)
    sleeping: bool = False

    def eligible(self, key):
        epoch, _ = key
        return bool(
            self.epoch == epoch
            and self.admission_closed
            and self.retired
            and not self.cleanup
            and self.free
            and not self.sleeping
            and key not in self.closed
            and self.holder in (None, key)
        )

    def prepare(self, key):
        if not self.eligible(key):
            return False
        self.holder = key
        return True

    def rollback(self, key):
        # A cancel delivered before a delayed prepare must also take effect.
        if key[0] == self.epoch:
            self.closed.add(key)
        if self.holder == key:
            self.holder = None
        return True

    def can_wake(self, epoch):
        return epoch == self.epoch and self.holder is None and not self.sleeping and not self.cleanup


class Batch:
    """Retain the only live transition, even if the requesting coroutine times out."""

    def __init__(self, operation):
        self.future = asyncio.create_task(operation)

    async def before(self, deadline):
        left = max(0, deadline - asyncio.get_running_loop().time())
        done, _ = await asyncio.wait([self.future], timeout=left)
        if not done:
            return 'UNKNOWN'
        if self.future.cancelled() or self.future.exception() is not None:
            return 'FAILED'
        return 'COMPLETE'


class Coordinator:
    """Two alternatives share the same authoritative endpoint facts and reservations.

    'inspect' asks each endpoint separately before prepare. 'claim' checks at prepare.
    The caller owns a unique key per attempt. Never reuse an uncertain attempt.
    """

    def __init__(self, servers, paths):
        self.servers = servers
        self.paths = paths
        if not servers or len(servers) != len(paths) or len(set(paths)) != len(paths):
            raise ValueError('empty or duplicate membership')
        self.calls = 0
        self.background = set()
        self.quarantine = set()

    async def fan(self, verb, key):
        self.calls += len(self.servers)

        async def one(server, path):
            try:
                response = await getattr(server, verb).remote(key)
                return response == (path, key, verb)
            except Exception:
                return None

        return await asyncio.gather(*(one(s, p) for s, p in zip(self.servers, self.paths)))

    async def reserve(self, key, policy):
        if policy == 'inspect':
            ok = await self.fan('inspect', key)
            if not all(ok):
                return None
        return all(await self.fan('prepare', key))

    async def rollback(self, key):
        self.quarantine.add(key)
        if all(await self.fan('rollback', key)):
            self.quarantine.discard(key)
            return True
        return False

    def _retain(self, op):
        task = asyncio.create_task(op)
        self.background.add(task)
        task.add_done_callback(self.background.discard)
        return task

    async def decide(self, key, policy, deadline):
        # No remote RPC runs synchronously on the decision path past the wait.
        # A stalled rollback can leave endpoints quarantined indefinitely.
        now = asyncio.get_running_loop().time
        if policy not in ('inspect', 'claim'):
            raise ValueError('unknown decision rule')
        if self.quarantine or now() >= deadline:
            return None
        granted = False
        untouched = False
        try:
            task = self._retain(self.reserve(key, policy))
            done, _ = await asyncio.wait([task], timeout=max(0, deadline - now()))
            untouched = bool(done and task.result() is None)
            if done and task.result() and now() < deadline:
                granted = True
                return key
            return None
        finally:
            if not granted and not untouched:
                self.quarantine.add(key)
                self._retain(self.rollback(key))

    async def flush(self):
        if self.background:
            await asyncio.gather(*list(self.background))

    def train(self):
        # Independent, nonblocking capacity test. No batch may start on a subset.
        with ExitStack() as stack:
            for path in self.paths:
                fp = take(path)
                if fp is None:
                    return False
                stack.enter_context(fp)
            # One deterministic scalar SGD update per slot while all are held.
            params = [2.0] * len(self.paths)
            params = [w - 0.25 * (2 * (w - 1)) for w in params]
            assert all(w == 1.5 for w in params)
            return True
