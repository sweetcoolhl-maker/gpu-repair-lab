"""Fast local invariants, including adverse checkpoint lifecycle and capacity cases."""

import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from itertools import product
from threading import Event, Thread

from lease_budget import estimate
from lease_store import identity, Store
from lease_choice import plan, lost
from lease_capacity import Window, KEYS, replay
from lease_notice import one, trace
from lease_value import evaluate, rollback, masses


class Files(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.p = self.root / 'state'
        self.p.write_bytes(b'one')
        self.files = {(10, 0): (self.p, identity(self.p))}
        self.s = Store(self.root / 'held', 3)

    def test_stale_generation_and_duplicate_close(self):
        t = self.s.grant(self.files, 0, 5)
        self.assertIsNone(self.s.grant(self.files, 1, 5))
        self.s.expire(5)
        u = self.s.grant(self.files, 5, 3)
        self.assertNotEqual(t, u)
        self.s.close(t)
        self.s.close(t)
        with self.s.read(u, 7) as v:
            self.assertEqual(v[10, 0].read_bytes(), b'one')
        with self.s.read(u, 8) as v:
            self.assertFalse(v)
        self.assertEqual(self.s.used, 0)

    def test_partial_rollback_and_replaced_path(self):
        self.s.limit = 99
        extra = {(10, 1): (self.root / 'absent', identity(self.p))}
        self.assertIsNone(self.s.grant({**self.files, **extra}, 0, 1))
        self.assertFalse(list(self.s.root.iterdir()))
        self.assertEqual(self.s.used, 0)
        self.p.rename(self.root / 'obsolete')
        self.p.write_bytes(b'two')
        self.assertIsNone(self.s.grant(self.files, 0, 1))
        with self.assertRaises(ValueError):
            self.s.grant({**self.files, (11, 0): (self.p, identity(self.p))}, 0, 1)

    def test_expiry_concurrent_with_reader(self):
        token = self.s.grant(self.files, 0, 4)
        acquired, done = Event(), Event()
        result = []

        def reader():
            with self.s.read(token, 2) as view:
                acquired.set()
                done.wait(5)
                result.append(view[10, 0].read_bytes())

        worker = Thread(target=reader)
        worker.start()
        self.assertTrue(acquired.wait(4))
        with self.s.read(token, 3):
            self.p.unlink()
            self.s.expire(4)
            with self.s.read(token, 4) as other:
                self.assertFalse(other)
        self.assertEqual(self.s.used, 3)
        done.set()
        worker.join(6)
        self.assertEqual(result, [b'one'])
        self.assertEqual(self.s.used, 0)

    def test_unlink_before_or_after_pin(self):
        t = self.s.grant(self.files, 0, 5)
        self.p.unlink()
        with self.s.read(t, 1) as v:
            self.assertEqual(v[10, 0].read_bytes(), b'one')
        self.s.close(t)
        self.assertIsNone(self.s.grant(self.files, 1, 5))

    def test_hard_link_does_not_isolate_mutation(self):
        t = self.s.grant(self.files, 0, 5)
        self.p.write_bytes(b'two')
        with self.s.read(t, 1) as v:
            self.assertEqual(v[10, 0].read_bytes(), b'two')


def window(gap, t=0):
    return Window(t, gap, 0, 8, 2, 0, 1)


class Costs(unittest.TestCase):
    def test_budget_reusable_at_expiry(self):
        rows = [window(301), window(4, 1), window(5, 300)]
        x = dict(zip(KEYS, replay(rows, 4, 300, 'key')))
        self.assertEqual((x['admitted'], x['denied'], x['expired'], x['hits']), (2, 1, 1, 1))
        self.assertEqual(x['gib_s'], 4 * 305)
        self.assertEqual(x['failure_gpu'], 0)

    def test_copy_spends_even_on_miss(self):
        x = dict(zip(KEYS, replay([window(2)], 4, 300, 'copy-key')))
        self.assertEqual((x['hits'], x['copy_gpu_s'], x['gib_s']), (0, 16, 8))

    def test_equal_open_and_delivery(self):
        data = [window(30), window(120), window(200), window(300)]
        tape = trace(data, 0, 1, 1, True)
        self.assertEqual(one(data, tape, 'rolling', 64)[1], 2)
        self.assertEqual(one(data, trace(data, 0, 1, 0, True), 'rolling', 64)[1], 0)
        self.assertEqual(one(data, tape, 'eager-key', 64)[1], 1)

    def test_missing_callback_cannot_reveal_deletion(self):
        events = [(0, 3, 0, True), (30, 2, 0, False), (120, 4, 0, True), (200, 1, 0, True)]
        v = one([window(200)], (events, {0}), 'rolling', 8)
        self.assertEqual((v[1], v[3], v[7]), (0, 1, 320))

    def test_retry_on_notice_after_denial(self):
        rows = [window(10), window(50, 1)]
        v = one(rows, trace(rows, 0, 1, 1, False), 'hybrid', 4)
        self.assertEqual((v[1], v[3], v[4]), (1, 2, 1))

    def test_active_reader_pressure_and_immediate_open(self):
        data = [window(0), window(20), window(30, 21)]
        v = dict(zip(KEYS, replay(data, 4, 300, 'copy-key', read_tail=20)))
        self.assertEqual((v['admitted'], v['denied'], v['gib_s']), (1, 1, 160))

    def test_notice_and_allocation(self):
        rows = [window(200)]
        tape = trace(rows, 0, 1, 1, True)
        a = one(rows, tape, 'notice-cover', 8)
        b = one(rows, tape, 'rolling', 8)
        self.assertEqual((a[1], b[1], a[7] - b[7]), (1, 1, 360))
        self.assertEqual(one(rows, tape, 'rolling', 4)[1], 0)

    def test_price_threshold(self):
        sample = [window(180)]
        a = estimate(sample, 'hit_gpu', 1, 30)
        self.assertEqual(a[0][0], 'key')
        self.assertAlmostEqual(a[0][-1], (4 * 180 / 3600 + 0.01) / (30 * 8), places=6)
        self.assertEqual(estimate(sample, 'failure_gpu', 0.001, 30)[0][0], 'reader')
        self.assertEqual(estimate(sample, 'hit_gpu', 0.01, 30, hold=True)[0][0], 'reader')

    def test_unique_cover_only_handles_local_unlinks(self):
        for m in range(16):
            if plan('writer', m, 'key')[0]:
                for h in range(4):
                    self.assertEqual(lost('writer', m, 'key', 'unlink', 1 << h), 0)
                    self.assertEqual(
                        lost('writer', m, 'key', 'failure', 1 << h),
                        lost('writer', m, 'none', 'failure', 1 << h),
                    )
                self.assertEqual(lost('writer', m, 'cover', 'purge', 15), 0)
        self.assertEqual(lost('writer', 1, 'key', 'purge', 15), 3)
        self.assertEqual(lost('writer', 1, 'key', 'expired', 2), 3)
        self.assertEqual(lost('writer', 1, 'copy-key', 'failure', 2), 0)

    def test_expected_loss_against_raw_masks(self):
        for d in (0.01, 0.2, 0.5):
            exact = {k: 0 for k in (-1, 0, 1, 2)}
            for m in range(16):
                missing = bin(m).count('1')
                k = -1 if (m & 3) == 3 or (m & 12) == 12 else missing
                exact[k] += d**missing * (1 - d) ** (4 - missing)
            for k, p in masses(d).items():
                self.assertAlmostEqual(exact[k], p)
            s = evaluate(d, 'quiet', 'quiet', 4, 0.1)
            u = 1 - (1 - d * d) ** 2
            self.assertAlmostEqual(s['save']['total'] - s['global']['total'], (2 * u + u * u) * (1 - u))
            self.assertAlmostEqual(s['joint']['total'], s['global']['total'])

    def test_closed_form_vs_independent_deletions(self):
        for k, n in product(range(3), repeat=2):
            donors = ((0,) if k else (0, 1), (2,) if k == 2 else (2, 3))
            for mode in ('frequent', 'hardware'):
                risk = 0
                for dead in product([0, 1], repeat=4):
                    good = all(
                        (i < n and mode != 'hardware') or any(not dead[h] for h in holders)
                        for i, holders in enumerate(donors)
                    )
                    risk += (not good) * 3 * 0.3 ** sum(dead) * 0.7 ** (4 - sum(dead))
                self.assertAlmostEqual(rollback(k, n, mode), risk)


if __name__ == '__main__':
    unittest.main()
