"""Synthetic boundary checks and regression checks on the public replay."""

import csv
from pathlib import Path
import unittest
import numpy as np
from signal_trace import Observation, Release, Traffic, read_rows, TTL
import signal_model as model
import signal_replay as sim
from retention_incidence import audit

DATA = Path(__file__).resolve().parent / 'signals'


def row(t=0, gap=200, n=4):
    return Release(t, 0, t - 10, n, 2, 8, 0, -1, gap, 0)


class Prefix(unittest.TestCase):
    def test_future_invariant(self):
        signal = (Observation(0, 2, 2, 1), Observation(1, 1, 1, 0))
        a = row()
        b = a._replace(group=9, gap=TTL, all_hosts=1)
        for kind in model.MODELS:
            self.assertEqual(model.features(a, signal, kind), model.features(b, signal, kind))

    def test_traffic_not_occupancy(self):
        slots = {('one', 0)}

        def read(at, end=None, submit=1):
            own = (0, 'v', [(10, 40, slots, 1)])
            other = (submit, 'v', [(at, end, slots, 1)])
            return Traffic([own, other]).observe(0, 'v', slots, 40, 30)

        self.assertEqual(read(70), read(250, 300))
        self.assertEqual(read(70).reuse, 0)
        self.assertEqual(read(40).reuse, 0)
        self.assertEqual(read(41), read(41, 42))
        self.assertEqual(read(41).reuse, 1)
        self.assertEqual(read(70, submit=70), read(80, submit=71))

    def test_purge(self):
        tr, te = model.split(
            [row(100), row(699), row(700), row(900), row(1010)._replace(group=1)], 1000
        )
        self.assertEqual((tr, te), ([0, 1], [4]))
        with self.assertRaises(AssertionError):
            model.split([row(100), row(1010)], 1000)

    def test_intercept(self):
        p = model.predict(np.ones((4, 2)), np.array([0, 1, 0, 0]), np.array([[1.0, 1.0]]))
        self.assertAlmostEqual(p[0], 0.25)


class Reservation(unittest.TestCase):
    def replay(self, rows, d, k, hold, cap=4):
        return sim.replay(rows, sim.events(rows, range(len(rows)), d), d, k, hold, cap, 0.01)

    def test_expiry_precedes_admission(self):
        v = self.replay([row(gap=300), row(t=270, gap=45)], 180, 'hold', {0, 1})
        self.assertEqual((v['covered'], v['peak'], v['full'], v['gib_s']), (1, 4, 0, 4 * 285))

    def test_early_return_protected_before_review(self):
        v = self.replay([row(gap=180)], 180, 'stop', set())
        self.assertEqual((v['covered'], v['reviews'], v['gib_s']), (1, 0, 600))

    def test_redirect_after_release(self):
        rows = [row(), row(t=150)]
        full = self.replay(rows, 180, 'hold', {0, 1})
        dropped = self.replay(rows, 180, 'stop', set())
        self.assertEqual((full['full'], full['grants']), (1, 1))
        self.assertEqual((dropped['grants'], dropped['covered'], dropped['drop']), (2, 0, 2))
        self.assertEqual(dropped['gib_s'], 1200)

    def test_no_fractional_reservation_or_gpu_credit(self):
        v = self.replay([row(n=8)], 30, 'hold', {0})
        self.assertEqual((v['full'], v['peak'], v['gpu_hits'], v['net']), (1, 0, 0, 0))

    def test_same_information_same_action(self):
        p = {'local': {0: 0.2, 1: 0.9}, 'both': {0: 0.2, 1: 0.9}}
        for q in (0, 0.001, 0.003, 0.01, 1):
            keep = [
                sim.choices([row(), row()], [0, 1], 180, k, p, 17, q)
                for k in ('local', 'both', 'select')
            ]
            self.assertEqual(keep, [keep[0]] * 3)
        self.assertEqual(sim.queries(p, 150, 30, 0.001), set())

    def test_hindsight_bound(self):
        rows = [row(i, i + 50) for i in range(0, 251, 50)]
        ids = range(len(rows))
        for d in (30, 180):
            opt = sim.choices(rows, ids, d, 'future', {}, 0, 0.001)

            def score(keep):
                return sim.replay(rows, sim.events(rows, ids, d), d, 'future', keep, 0, 0.001)['net']

            self.assertAlmostEqual(
                score(opt), max(score({i for i in ids if m >> i & 1}) for m in range(1 << len(rows)))
            )


class Ledger(unittest.TestCase):
    def test_dedup_late_and_unknown(self):
        def event(t, g, kind='retire', scope='run', v=None):
            return dict(event=kind, time=t, scope=scope, generation=g, verified_saving=v)

        log = [
            event(0, 'A', 'intent'),
            event(1, 'A'),
            event(1, 'B'),
            event(1, 'C'),
            event(1, 'D'),
            event(2, 'C', 'intent', 'other', True),
            event(2, 'A', 'intent'),
            event(2, 'A', 'intent', v=True),
            event(3, 'B', 'intent'),
            event(4, 'D', 'intent', v=False),
            event(290, 'E'),
            event(301, 'C', 'intent', v=True),
        ]
        v = audit(log, 301)
        self.assertEqual((v['mature'], v['censored'], v['requested'], v['confirmed']), (4, 1, 3, 1))
        self.assertEqual(v['verified_fraction_bounds'], [0.25, 0.5])
        with self.assertRaises(ValueError):
            audit(log[::-1], 301)
        with self.assertRaises(ValueError):
            audit([log[1], log[1]], 301)
        self.assertIsNone(audit([], 10)['request_fraction'])


class PublicReplay(unittest.TestCase):
    def test_clock(self):
        data, signals, stats = read_rows(DATA)
        self.assertEqual(len(data), 6977)
        self.assertEqual(sum(v[0].reuse for v in signals[30]), 2)
        tr, te = model.split(data, stats['trace_seconds'] * 60 // 100)
        self.assertEqual((len(tr), len(te)), (2800, 4161))
        self.assertEqual(sum(data[i].gap < TTL for i in te), 1580)
        self.assertTrue(any(data[i].gap == TTL for i in te))

    def test_grid(self):
        with (DATA / 'policy.csv').open() as f:
            grid = list(csv.DictReader(f))
        self.assertEqual(len(grid), 2 * 4 * 4 * 6 * len(sim.POLICIES))
        for v in grid:
            cap = int(v['cap'])
            self.assertTrue(not cap or int(v['peak']) <= cap)
            self.assertLessEqual(int(v['covered']), int(v['opportunities']))
            self.assertLessEqual(int(v['host_hits']), int(v['gpu_hits']))
            self.assertLessEqual(int(v['queries']), int(v['reviews']))
            self.assertAlmostEqual(float(v['net']) - float(v['net_paid']), int(v['queries']) * sim.TAX)
            if v['q'] == '0':
                self.assertLessEqual(float(v['net']), 0)

    def test_selective_information_claim(self):
        with (DATA / 'policy.csv').open() as f:
            grid = list(csv.DictReader(f))
        for cut, change in [('60', -5280), ('80', 3840)]:
            v = {
                x['rule']: x
                for x in grid
                if x['cut'] == cut
                and x['delay'] == '180'
                and int(x['cap']) == 64
                and float(x['q']) == 0.01
            }
            a, b = v['select'], v['select_node']
            for x in (a, b):
                self.assertEqual(int(x['gained_gpu']) + int(x['lost_gpu']), 0)
            self.assertEqual(a['queries'], b['queries'])
            self.assertEqual(int(a['gib_s']) - int(b['gib_s']), change)
            self.assertAlmostEqual(float(a['paid_vs_select_node']), -change / 3600)
        paid = [float(x['paid_vs_local']) for x in grid if x['rule'] == 'select']
        self.assertEqual(
            (sum(x > 0 for x in paid), sum(x == 0 for x in paid), sum(x < 0 for x in paid)),
            (17, 79, 96),
        )

    def test_guard_controls(self):
        with (DATA / 'guard.csv').open() as f:
            cases = list(csv.DictReader(f))
        self.assertEqual(len(cases), 20)
        for x in cases:
            old_remote = x['version'] == 'before' and x['storage'] == 'memory'
            removed = x['case'] == 'obsolete' or (old_remote and x['case'] != 'same_path')
            self.assertEqual(int(x['delete']), int(removed))
            self.assertEqual(int(x['read_after']), int(not removed))

    def test_uncapped_crosscheck(self):
        with (DATA / 'policy.csv').open() as f:
            grid = {
                (v['cut'], v['delay'], v['q'], v['rule']): v
                for v in csv.DictReader(f)
                if v['cap'] == '0'
            }
        with (DATA / 'paired.csv').open() as f:
            for v in csv.DictReader(f):
                key = v['cut'], v['delay'], v['q']
                a, b = [float(grid[key + (k,)]['net_paid']) for k in (v['policy'], v['base'])]
                self.assertAlmostEqual((a - b) / int(v['n']), float(v['paid_mean']), places=7)


if __name__ == '__main__':
    unittest.main()
