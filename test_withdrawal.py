"""Regression cases for the pinned WorkerDrain and local coordination adapter."""

import asyncio
import csv
import os
import unittest
from pathlib import Path
from withdrawal import upstream
from withdrawal.adapter import Endpoint, Round, make, tokens
from withdrawal.replay import one, condition
from withdrawal.study import RESULTS


class Cases(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = upstream.load(Path(os.getenv('WITHDRAWAL_CACHE', upstream.CACHE)))
        cls.native = cls.ctx.__enter__()
        cls.addClassCleanup(cls.ctx.__exit__, None, None, None)

    def setUp(self):
        self.now = 0
        self.native.monotonic = lambda: self.now
        self.ep = Endpoint()
        self.controller = make(self.native, 5, self.ep)
        self.gate = Round(self.native, self.controller)
        self.handler = self.controller.wrap(tokens)

    async def status(self):
        return await self.controller.status({})

    def slow_unregister(self):
        entered = asyncio.Event()
        finish = asyncio.Event()

        async def unregister():
            self.ep.listed = False
            entered.set()
            await finish.wait()

        self.ep.unregister_endpoint_instance = unregister
        return entered, finish

    async def test_delayed_unregister_queues_concurrent_ack(self):
        entered, finish = self.slow_unregister()
        start = asyncio.create_task(self.gate.start(1, {0, 1}))
        await entered.wait()
        self.now = 6
        self.assertEqual((await self.status())['reason'], 'discovery_unregister_pending')
        fast = asyncio.create_task(self.gate.ack(1, 0))
        await asyncio.sleep(0)
        self.assertFalse(fast.done())
        finish.set()
        await start
        self.assertFalse(await fast)
        self.assertEqual(self.gate.cut, 11)
        self.assertTrue(await self.gate.ack(1, 1))
        self.assertEqual((await self.status())['state'], 'drained')

    async def test_failed_unregister(self):
        async def broken():
            raise OSError('simulated')

        self.ep.unregister_endpoint_instance = broken
        with self.assertRaises(OSError):
            await self.gate.start(1, {0, 1})
        self.now = 20
        self.assertTrue((await self.status())['accepting_requests'])
        self.assertFalse(await self.gate.ack(1, 0))
        self.assertFalse(await self.gate.quiet(1))
        self.assertEqual((await self.status())['reason'], 'discovery_unregister_pending')

    async def test_cancelled_caller_does_not_erase_native_operation(self):
        entered, finish = self.slow_unregister()
        start = asyncio.create_task(self.gate.start(1, {0, 1}))
        await entered.wait()
        start.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await start
        finish.set()
        await asyncio.gather(*tuple(self.controller._operations))
        self.assertFalse(await self.gate.ack(1, 0))
        self.assertEqual((await self.status())['reason'], 'routing_grace')
        self.now = 5
        self.assertEqual((await self.status())['state'], 'drained')
        with self.assertRaises(ValueError):
            await self.gate.start(1, {0, 1})

    async def test_epochs_and_timers(self):
        await self.gate.start(1, {0, 1})
        self.assertFalse(await self.gate.ack(1, 0))
        self.assertFalse(await self.gate.ack(1, 0))
        self.assertFalse(await self.gate.ack(1, 2))
        self.assertFalse(await self.gate.ack(2, 1))
        self.now = 5
        self.assertEqual((await self.status())['state'], 'drained')
        self.assertFalse(await self.gate.ack(1, 1))
        self.assertEqual((await self.gate.resume())['state'], 'serving')
        await self.gate.start(2, {0, 1})
        self.assertFalse(await self.gate.quiet(1))
        self.assertFalse(await self.gate.ack(1, 0))
        self.assertFalse(await self.gate.ack(2, 1))
        self.assertTrue((await self.status())['accepting_requests'])
        self.assertTrue(await self.gate.ack(2, 0))

    async def test_shutdown_wins(self):
        await self.gate.start(1, {0})
        self.controller.stop()
        self.assertFalse(await self.gate.ack(1, 0))
        self.assertEqual((await self.status())['state'], 'stopping')
        with self.assertRaises(self.native.DrainConflict):
            await self.gate.resume()

    async def test_unknown_or_positive_inflight_blocks_drain(self):
        await self.gate.start(1, {0})
        await self.gate.ack(1, 0)
        for runtime, engine in [(None, 0), (0, None), (1, 0), (0, 1)]:
            self.ep.streams, self.ep.pending = runtime, engine
            self.assertEqual((await self.status())['state'], 'withdrawn')

    async def test_probe_may_enter_after_drained_snapshot(self):
        await self.gate.start(1, {0})
        await self.gate.ack(1, 0)
        self.assertEqual((await self.status())['state'], 'drained')
        with self.assertRaises(self.native.WorkerDraining):
            await anext(self.handler({}))
        stream = self.handler({'request': {self.native.HEALTH_CHECK_KEY: True}})
        self.assertEqual(await anext(stream), 1)
        self.ep.streams = 1
        self.assertEqual((await self.status())['reason'], 'dynamo_inflight')
        await stream.aclose()
        self.ep.streams = 0
        self.assertEqual((await self.status())['state'], 'drained')
        await self.controller.close()
        with self.assertRaises(self.native.WorkerDraining):
            await anext(self.handler({self.native.HEALTH_CHECK_KEY: True}))

    async def test_out_of_order_dispatch(self):
        # phase=0, old requests 1 and 5 target A from FE1. The latter arrives first.
        work = [(t, 2, 1) for t in (0, 200, 201, 202, 203, 204)]
        for policy, n in [('watch', 1), ('receipt', 0), ('watermark', 0)]:
            result = await one(self.native, condition('reorder', 0), work, 0, policy, 'none')
            self.assertEqual(result['failed'], n)
            if policy == 'receipt':
                self.assertEqual(result['closed_ms'], 666)

    async def test_absent_ack_is_bounded_not_a_vote(self):
        r = await one(self.native, condition('lost_ack', 0), [], 0, 'receipt', 'none')
        self.assertEqual((r['closed_ms'], r['acks']), (5000, 1))

    async def test_retirement_error_is_not_a_rejection(self):
        for extra, expected in [
            (None, (1, 0, 0, 2)),
            (0, (0, 1, 0, 2)),
            (2000, (0, 1, 0, 1)),
            (-1, (0, 1, 1, 1)),
        ]:
            r = await one(
                self.native, condition('lag', 0), [(20, 1, 1), (30, 1, 1)], 0, 'fixed0', 'avoid', extra
            )
            self.assertEqual(
                tuple(r[k] for k in ('rejected', 'unreachable', 'failed', 'ttft_ok')), expected
            )


class Artifacts(unittest.TestCase):
    def test_lease_evidence(self):
        with (RESULTS / 'live.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 45)
        for r in rows:
            times = [float(r[k]) for k in ('closed_ms', 'drained_ms', 'unlock_ms', 'observed_reuse_ms')]
            self.assertEqual(times, sorted(times))
            self.assertGreater(times[-1], times[1])
            if r['policy'] == 'receipt':
                self.assertEqual(r['old_dispatch'], 'admit')

    def test_denominators(self):
        with (RESULTS / 'metrics.csv').open() as f:
            for r in csv.DictReader(f):
                self.assertEqual(int(r['trials']), 48)
                self.assertEqual(int(r['completed']) + int(r['failed']), int(r['offered']))
                self.assertLessEqual(int(r['recovered']), int(r['retries']))
                self.assertLessEqual(int(r['ttft_ok']), int(r['completed']))


if __name__ == '__main__':
    unittest.main()
