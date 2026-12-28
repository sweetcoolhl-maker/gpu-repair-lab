"""Independent small oracles for the replay. No network calls."""

import csv
import itertools
from math import inf
import unittest

import numpy as np
from lending.capacity import calibrated, replay, ratios
from lending.inputs import BASE, reads, restart, splits
from lending.observed import audit
from lending.model import Law, Group, Plan, Offer, evaluate
from lending.robustness import counts
from lending.study import Case, distributions, decisions


class GroupOracle(unittest.TestCase):
    def test_enumeration(self):
        # Enumerate ordered draws including ties, blocks, group stalls and spare races.
        for n, d in [(1, 1), (2, 1), (2, 2), (4, 2), (4, 4)]:
            g = Group.build([1, 2, 4], n, d, (0.2, 3))
            for b, h, grace in itertools.product((1.0, 2.5, 4.0), (0.0, 0.5, 1.0, inf), (0.0, 1.0)):
                exact = np.zeros(4)
                for tup in itertools.product([1, 2, 4], repeat=d):
                    for lag, p in ((0, 0.8), (3, 0.2)):
                        t = sorted([v + lag for v in tup] * (n // d), reverse=True)
                        last, second = t[0], (t + [0])[1]
                        effective = min(last, max(second, b + h))
                        wait = max(effective - b, 0)
                        exact += (
                            p / 3**d * np.array([wait > 0, wait, wait > grace, second <= b + h < last])
                        )
                np.testing.assert_allclose(g.exposure(b, grace, h), exact, atol=1e-11)

    def test_zero_cost_on_ties(self):
        law = Law.sample([2] * 99 + [4])
        self.assertEqual(law.quantile(0.99), 2)
        np.testing.assert_allclose(law.after(2), (0.01, 0.02))
        self.assertEqual(law.after(4)[0], 0)

    def test_group_tail(self):
        g = Group.build([2] * 99 + [5], 8, 8)
        self.assertAlmostEqual(g.maximum.after(2)[0], 1 - 0.99**8)
        self.assertEqual(g.maximum.quantile(0.99), 5)
        self.assertEqual(Group.build([2] * 99 + [5], 8, 1).maximum.quantile(0.99), 2)

    def test_only_restart_charges_replay(self):
        g = Group.build([4], 2, 2)
        wait = evaluate(g, Offer(12, 1, -1), 2, 13)
        self.assertEqual(wait['net'], wait['credit_gpu'] - 64 * 2)
        fail = evaluate(g, Offer(12, 1, 120), 2, 13)
        self.assertEqual(fail['net'], wait['net'] - 64 * (13 + 120))
        self.assertEqual(evaluate(g, Offer(12, 1, 120), 3, 13)['restart'], 0)
        self.assertEqual(evaluate(g, Offer(12, 1, 120), None, 13)['net'], 0)

    def test_critical_points(self):
        for h in (0, 0.5, inf):
            g = Group.build([2] * 999 + [5], 2, 2)
            plan = Plan(g, 2, 1, h)
            for age, credit in itertools.product((-1, 0, 60), (0.01, 0.2, 1)):
                o = Offer(15, credit, age, width=2, spare=h)
                candidate = plan.choose(o, 10)['priced']
                check = [evaluate(g, o, b, 10)['net'] for b in np.arange(2, 7, 0.25)]
                self.assertAlmostEqual(evaluate(g, o, candidate, 10)['net'], max(0, max(check)))

    def test_same_information(self):
        prefix = np.array([20, 50, 90])

        def chosen(suffix):
            c = Case()
            g, t = distributions(c, {'mixed': (prefix, np.array(suffix))})
            return [(r['policy'], r['admit'], r['lead']) for r in decisions(c, g, t)]

        self.assertEqual(chosen([1, 3, 5]), chosen([4000000, 9000000]))

    def test_split_by_file(self):
        d = {('g1', 'stock'): [[5, 6, 1], [7, 8]], ('g2', 'codec'): [[9, 10]]}
        _, a, b = next(splits(d))
        self.assertEqual(list(a), [5, 7, 9])
        self.assertEqual(list(b), [6, 1, 8, 10])

    def test_observed_intact(self):
        result = audit([[1, 1]] * 49 + [[1, 2], [2, 2], [1, 3]], 50)
        self.assertEqual(result['worker']['late_groups'], 2)
        self.assertEqual(result['group']['late_groups'], 1)
        self.assertEqual(result['group']['mean_late_seconds_per_offer'], 0.5)
        for rows in ([[1], [float('nan')]], [[0], [1, 2]], [[1], [-1]], [[0]]):
            with self.assertRaises(ValueError):
                audit(rows, 1)

    def test_shocks(self):
        for n in (50, 200, 1000):
            w = counts(n, 0.005)
            self.assertAlmostEqual(w[0], 0.995**n)
            self.assertAlmostEqual(np.arange(len(w)) @ w, 0.005 * n)


class CapacityOracle(unittest.TestCase):
    def test_integer_reserve(self):
        rows = replay(np.array([10.0, 16.8, 23.2]), np.array([4.0, 15.99, 8.0]), 1.1, 8)
        self.assertEqual(rows['held'], 6)
        self.assertEqual(rows['lent'], 32)
        self.assertEqual(rows['recalled'], 16)
        self.assertEqual(rows['breaches'], 2)
        self.assertEqual(ratios(rows)['conditional'], 2 / 3)
        self.assertEqual(ratios(replay(np.array([7]), np.array([0]), 0, 8))['conditional'], '')

    def test_admitted_by_brute_force(self):
        rng = np.random.default_rng(19)
        for _ in range(30):
            x = rng.uniform(0, 40, 512)
            low = np.maximum(0, x - rng.exponential(1, len(x)))
            for width in (1, 4, 8):
                for minimum in (1, 300):
                    brute = None
                    for b in range(2, 41):
                        r = replay(x, low, b, width)
                        if r['admit'] >= minimum and r['breaches'] * 100 <= r['admit']:
                            brute = b
                            break
                    self.assertEqual(calibrated(x, low, width, 1.9, minimum), brute)

    def test_inventory_conservation(self):
        with (BASE / 'lending/results/capacity.csv').open() as f:
            for r in csv.DictReader(f):
                self.assertEqual(int(r['free']), sum(int(r[k]) for k in ('lent', 'held', 'fragment')))
                self.assertEqual(int(r['lent']) % int(r['width']), 0)
                self.assertLessEqual(int(r['recalled']), int(r['lent']))
                self.assertLessEqual(int(r['breaches']), int(r['admit']))

    def test_inputs_and_spare_rent(self):
        self.assertEqual(len(restart()), 10)
        self.assertEqual([len(x) for x in reads().values()], [10, 10])
        with (BASE / 'lending/results/spares.csv').open() as f:
            for r in csv.DictReader(f):
                self.assertAlmostEqual(float(r['increment_full']), float(r['saved']) - 42)
                self.assertAlmostEqual(float(r['net_full']), float(r['net_before_rent']) - 42)


if __name__ == '__main__':
    unittest.main()
