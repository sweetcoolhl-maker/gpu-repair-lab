"""Offline regressions for the audit and the scheduling boundary."""

import csv
import io
from itertools import product
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import decision
import guard
import placement
import reclaim
import route_audit


class Checks(unittest.TestCase):
    def test_original_program(self):
        with (route_audit.ROOT / 'ages.csv').open() as f:
            ages = [list(map(int, r)) for r in list(csv.reader(f))[1:]]
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            out = Path(tmp)
            reclaim.locality(ages, out)
            route_audit.original(out)
            with (out / 'locality.csv').open() as f:
                actual = {
                    (int(r['hour']), int(r['deficit']), r['method']): int(r['cost'])
                    for r in csv.DictReader(f)
                    if r['scenario'] == 'shared56'
                }
            with (out / 'ablation.csv').open() as f:
                for row in csv.DictReader(f):
                    for policy in ('ignore', 'finish', 'joint'):
                        key = (int(row['second']) // 3600, int(row['k']), policy)
                        self.assertEqual(actual[key], int(row[policy]))

    def test_bounds_with_overlapping_intervals(self):
        for limits in product(((1, 1), (1, 2), (0, 2), (2, 3)), repeat=3):
            for values in product(*(range(a, b + 1) for a, b in limits)):
                winner, count = decision.bounded(*zip(*limits), values.__getitem__)
                self.assertEqual(winner, decision.pick(values))
                self.assertLessEqual(count, 3)

    def test_empty_replacements_only(self):
        inv = [set(), {0, 1}, {2, 3}, set()]
        self.assertRaises(ValueError, placement.options, guard.NEW, inv, {0, 1})
        opts = placement.options(guard.NEW, inv, {0, 3})
        self.assertIsNone(placement.choose(opts, 'fixed'))
        self.assertEqual(placement.choose(opts), (3, 1, 2, 0))
        self.assertIsNone(
            placement.choose(placement.options(guard.NEW, inv, {0, 3}, [{i} for i in range(4)]))
        )

    def test_nonmonotone_remap(self):
        # Losing a second holder frees a second role, allowing a complementary swap.
        self.assertEqual(guard.predict(1, 'match'), 3)
        self.assertEqual(guard.predict(9, 'match'), 0)
        self.assertFalse(guard.can_switch([2, 4], [(2, 2), (1, 4)], 0, 1))

    def test_single_loss_boundary(self):
        # Per-job ranges overlap, but both costs cannot change together under one fault.
        self.assertTrue(guard.can_switch([1, 4], [(1, 4), (1, 4)], 0, 1))
        self.assertFalse(guard.can_switch([1, 3], [(1, 4), (1, 3)], 0, 1))


if __name__ == '__main__':
    unittest.main()
