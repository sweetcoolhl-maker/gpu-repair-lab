"""Offline fault checks for the two-rank handover experiment."""

import asyncio
import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

from handover.logs import parse
from handover.protocol import Slot, Coordinator, Batch, take
from handover.study import schedules, read


def available():
    return Slot(epoch=2, admission_closed=True, retired=True, free=True)


class Local:
    def __init__(self, path):
        self.slot = available()
        self.path = path
        self.failure = None
        self.stall = None
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    def __getattr__(self, verb):
        async def remote(key):
            if verb == self.stall:
                self.entered.set()
                await self.release.wait()
            if verb == self.failure:
                raise TimeoutError()
            method = self.slot.eligible if verb == 'inspect' else getattr(self.slot, verb)
            if method(key):
                return self.path, key, verb

        return NS(remote=remote)


class Invariants(unittest.TestCase):
    def test_eligibility(self):
        for epoch, closed, retired, cleanup, free, sleeping in itertools.product((0, 1), repeat=6):
            slot = Slot(epoch, closed, retired, cleanup, free, sleeping=sleeping)
            expected = bool(epoch and closed and retired and not cleanup and free and not sleeping)
            self.assertEqual(slot.prepare((1, 1)), expected)

    def test_no_aba_and_delayed_rollback(self):
        s = available()
        a, b = (2, 4), (2, 5)
        self.assertTrue(s.prepare(a))
        self.assertTrue(s.prepare(a))
        self.assertFalse(s.prepare(b))
        self.assertFalse(s.can_wake(2))
        s.rollback(a)
        self.assertFalse(s.prepare(a))
        self.assertTrue(s.prepare(b))
        s.rollback(a)
        self.assertEqual(s.holder, b)
        self.assertFalse(s.can_wake(1))

    def test_rollback_before_prepare(self):
        s = available()
        s.rollback((2, 1))
        self.assertFalse(s.prepare((2, 1)))
        self.assertTrue(s.prepare((2, 2)))

    def test_abandoned_context_cannot_claim(self):
        self.assertFalse(available().prepare((1, 9)))
        self.assertFalse(available().prepare((3, 9)))

    def test_partial_capacity_failure_releases_first(self):
        with TemporaryDirectory() as tmp:
            p = [str(Path(tmp) / str(i)) for i in range(2)]
            with take(p[1]):
                self.assertFalse(Coordinator([1, 2], p).train())
                with take(p[0]) as first:
                    self.assertTrue(first)
            self.assertTrue(Coordinator([1, 2], p).train())

    def test_membership(self):
        for servers, paths in (([], []), ([1], []), ([1, 2], ['x', 'x'])):
            with self.assertRaises(ValueError):
                Coordinator(servers, paths)

    def test_event_enumeration(self):
        with TemporaryDirectory() as tmp:
            schedules(Path(tmp))
            rows = read(Path(tmp), 'orders.csv')
        self.assertEqual(len(rows), 200)
        for policy, total in [('claim', 0), ('serialized', 0), ('snapshot', 15), ('bypass', 15)]:
            self.assertEqual(sum(int(x['unsafe']) for x in rows if x['policy'] == policy), total)

    def test_parse_requires_complete_order(self):
        m = b'Sleep mode freed 1.50 GiB memory, 2.50 GiB memory is still in use.'
        t = b'It took 0.250001 seconds to fall asleep.'
        h = b'POST /sleep?level=2 HTTP/1.1 200 OK'
        self.assertEqual(parse(b'\n'.join([m, t, h])), [(2, 150, 250, 250001)])
        for seq in [[t, h], [m, t], [m, m], [h]]:
            with self.assertRaises(AssertionError):
                parse(b'\n'.join(seq))


class Transactions(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.a, self.b = Local('a'), Local('b')
        self.c = Coordinator([self.a, self.b], ['a', 'b'])
        self.key = (2, 7)
        self.end = asyncio.get_running_loop().time() + 5

    async def test_expired(self):
        self.assertIsNone(await self.c.decide(self.key, 'claim', 0))
        self.assertEqual(self.c.calls, 0)

    async def test_rank_cannot_substitute(self):
        self.b.path = 'a'
        self.assertIsNone(await self.c.decide(self.key, 'claim', self.end))
        await self.c.flush()
        self.assertIn(self.key, self.c.quarantine)
        self.assertIsNone(self.a.slot.holder)

    async def test_no_hold_on_read_failure(self):
        self.b.failure = 'inspect'
        self.assertIsNone(await self.c.decide(self.key, 'inspect', self.end))
        self.assertEqual(self.c.calls, 2)
        self.assertFalse(self.c.quarantine)

    async def test_partial_failure_and_retry(self):
        self.b.failure = 'prepare'
        self.assertIsNone(await self.c.decide(self.key, 'claim', self.end))
        await self.c.flush()
        self.assertIsNone(self.a.slot.holder)
        self.b.failure = None
        self.assertEqual(await self.c.decide((2, 8), 'claim', self.end), (2, 8))

    async def test_lost_rollback_keeps_quarantine(self):
        self.b.slot.cleanup = 1
        self.a.failure = 'rollback'
        self.assertIsNone(await self.c.decide(self.key, 'claim', self.end))
        await self.c.flush()
        self.assertEqual(self.c.quarantine, {self.key})
        self.assertEqual(self.a.slot.holder, self.key)
        self.b.slot.cleanup = 0
        self.assertIsNone(await self.c.decide((2, 8), 'claim', self.end))
        self.a.failure = None
        self.assertTrue(await self.c.rollback(self.key))
        self.assertFalse(self.c.quarantine)

    async def test_cancel_during_prepare(self):
        self.b.stall = 'prepare'
        t = asyncio.create_task(self.c.decide(self.key, 'claim', self.end))
        await self.b.entered.wait()
        t.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await t
        self.b.release.set()
        await self.c.flush()
        for worker in (self.a, self.b):
            self.assertIsNone(worker.slot.holder)
            self.assertIn(self.key, worker.slot.closed)

    async def test_owned_operation_survives_lost_waiter(self):
        gate = asyncio.Event()
        job = Batch(gate.wait())
        self.assertEqual(await job.before(0), 'UNKNOWN')
        self.assertFalse(job.future.cancelled())
        gate.set()
        self.assertEqual(await job.before(self.end), 'COMPLETE')

    async def test_stale_receipt_denied(self):
        async def stale(key):
            return 'b', (1, 7), 'prepare'

        self.b.prepare = NS(remote=stale)
        self.assertIsNone(await self.c.decide(self.key, 'claim', self.end))
        await self.c.flush()
        self.assertIsNone(self.a.slot.holder)
