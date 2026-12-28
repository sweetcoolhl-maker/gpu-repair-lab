"""Temporal isolation, alert semantics, matched budgets and independent replay checks."""

import csv
from pathlib import Path
import unittest
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from calibration.account import counts, ratios, frontier
from calibration.capacity import margins, sliding, loan, matched
from calibration.episodes import monitors, threshold, alarms
from calibration.stream import Monitor
from calibration.switch import History, replay

ROOT = Path(__file__).resolve().parent / 'calibration/results'


class Timing(unittest.TestCase):
    def test_no_future_edge(self):
        s = np.random.default_rng(11).integers(0, 1500, size=1310).astype(float)
        z = s.copy()
        z[1211:] = 90000

        def forecast(series):
            d = series[:-6] - sliding_window_view(series, 7).min(axis=1)
            return margins(series, d, np.array([1210]))

        a, b = forecast(s), forecast(z)
        for k in a:
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)

    def test_mature_label_cut(self):
        x = np.full(1030, 400.0)
        d = np.zeros(len(x) - 6)
        d[1014:] = 399
        t = np.array([1020])
        self.assertEqual(margins(x, d, t, 0)['mature'][0], 399)
        self.assertEqual(margins(x, d, t, 1)['mature'][0], 0)

    def test_rounding(self):
        sample = np.arange(100)[None, :]
        self.assertEqual(sliding(sample, (0.99,))[0, 0], 99)
        np.testing.assert_array_equal(
            loan(np.array([8.0, 17.0, 21.9]), np.array([0.1, 1.0, 2.0]), 8), [0, 16, 16]
        )

    def test_gap_is_not_data(self):
        p = Monitor()
        for i in range(1005):
            self.assertIsNone(p.observe(i, 17))
        self.assertEqual(p.observe(1005, 17)['w1000'], 16)
        with self.assertRaises(ValueError):
            p.observe(1005, 18)
        self.assertIsNone(p.observe(1008, 19))
        with self.assertRaises(ValueError):
            p.observe(1009, float('nan'))

    def test_recent_ties(self):
        # All starts equally close. Only the newest 300 may influence this local margin.
        s = np.full(1030, 400.0)
        d = np.zeros(len(s) - 6)
        d[:500] = 100
        self.assertEqual(margins(s, d, np.array([1010]))['local'][0], 0)

    def test_timestamp_batch(self):
        h = History()
        for i in range(6):
            h.add(i // 2, i)
        self.assertEqual(h.tail(3), [2, 3, 4, 5])

    def test_switch_information(self):
        def study(change):
            rows = [(t, j, change if t >= 930 else (1 + t % 9)) for t in range(1441) for j in range(4)]
            util = {(t, j): float(t % 3 > 0) for t, j, v in rows}
            t, y, f, *_ = replay(rows, util, 2)
            return {k: v[t < 932] for k, v in f.items()}

        a, b = study(10), study(5000)
        for k in a:
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)


class Accounting(unittest.TestCase):
    def test_partial_and_new_failures(self):
        z = counts(np.array([5, 5, 5, 5]), np.array([4, 6, 6, 4]), np.array([3, 7, 3, 5]))
        self.assertEqual(
            [z[k] for k in ('tp', 'fp', 'fn', 'prevented', 'introduced', 'breaches')],
            [2, 0, 0, 1, 1, 2],
        )
        self.assertEqual(z['extra_idle'], 1)
        self.assertEqual(ratios(z)['cost99'], 50)

    def test_no_borrow_not_success(self):
        z = counts(np.array([-8]), np.array([0]), np.array([-16]), np.array([16]))
        self.assertEqual(ratios(z)['miss_rate'], '')
        self.assertEqual(z['prevented'], 1)
        self.assertEqual(z['idle'], 8)

    def test_mixture(self):
        def row(k, x, y):
            return dict(family='spot', policy=k, lent=x, idle=10 - x, short=y, breaches=y)

        table = [row('w100', 8, 5), row('w300', 2, 1), row('local', 5, 2)]
        self.assertEqual(next(frontier(table))['saved'], 1)
        r = next(matched([], table))
        self.assertEqual(r['weight_low'], 0.5)
        self.assertEqual(r['delta'], 1)

    def test_null_budget_and_causality(self):
        z = np.arange(100) % 10
        c, p = threshold(z, 0.05)
        self.assertAlmostEqual((z > c).mean() + p * (z == c).mean(), 0.05)
        self.assertTrue(alarms(np.array([[10]]), c, p, np.array([0.9])).item())
        x = np.zeros((1, 900), dtype=bool)
        x[:, 500:] = True
        for k, v in monitors(x):
            np.testing.assert_array_equal(v[:, :500], 0)
            self.assertGreater(v[0, 500], 0)

    def test_published_invariants(self):
        for table in ('capacity', 'latency', 'capacity_blocks', 'sensitivity'):
            with (ROOT / (table + '.csv')).open() as f:
                for row in csv.DictReader(f):
                    self.assertEqual(
                        int(row['reference_misses']) - int(row['prevented']) + int(row['introduced']),
                        int(row['breaches']),
                    )
                    self.assertEqual(int(row['tp']) + int(row['fn']), int(row['reference_misses']))
                    self.assertLessEqual(int(row['breaches']), int(row['admit']))
                    self.assertLessEqual(float(row['lent']), float(row['free']))
        with (ROOT / 'stream.csv').open() as f:
            self.assertEqual(sum(int(r['mismatches']) for r in csv.DictReader(f)), 0)


if __name__ == '__main__':
    unittest.main()
