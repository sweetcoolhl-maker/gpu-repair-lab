"""Offline checks on synthetic counterexamples and the released evidence."""

import csv
import json
import unittest
import numpy as np
from shrink import supply
from shrink.audit import gate, score, vllm_rows
from shrink.measure import blend
from shrink.supply import LOW, HIGH, PATHS

HERE = supply.ROOT / 'shrink'


def rows(name):
    with (HERE / 'results' / f'{name}.csv').open() as f:
        return list(csv.DictReader(f))


def slow(active, n):
    return [
        [
            (
                int(i > 0 and j < active[i - 1, -1]),
                sum(j < x for x in r),
                int(i + 1 < len(active) and j < active[i + 1, 0]),
            )
            for j in range(n)
        ]
        for i, r in enumerate(active)
    ]


class Supply(unittest.TestCase):
    def test_histogram_and_matched_intersection(self):
        rng = np.random.default_rng(29)
        for n in (1, 2, 7, 70):
            a, b = [np.sort(rng.integers(0, n + 1, size=(33, 6)), axis=1)[:, ::-1] for _ in range(2)]
            x, y = slow(a, n), slow(b, n)
            exp = [[l.count(p) for p in PATHS] for l in x]
            np.testing.assert_array_equal(supply.histories(a, n), exp)
            same = [sum(j == k == p for r, s in zip(x, y) for j, k in zip(r, s)) for p in PATHS]
            self.assertEqual(supply.same_path(a, b, n), same)
            self.assertEqual(sum(supply.same_path(a, a, n)), len(a) * n)

    def test_no_reentry(self):
        with self.assertRaises(AssertionError):
            supply.histories(np.array([[2, 1, 1, 2, 1, 1]]), 2)

    def test_overrun_changes_weight(self):
        data = {LOW: np.array([0, 1, 10]), HIGH: np.array([0, 1, 20]), 'local': np.array([2, 1, 15])}
        result = blend(data, ['return_lag'], 0.5)
        self.assertEqual(result['promised'][-1], 15)
        self.assertEqual(result['exposure'][-1], 17)

    def test_starts_and_exits(self):
        for r in rows('supply'):
            self.assertEqual(
                float(r['starts']),
                sum(float(r[k]) for k in ('midwithdrawals', 'renewal_exits', 'last')),
            )
            self.assertLessEqual(float(r['seconds']), float(r['promised']) * 1800)

    def test_two_distinct_controls(self):
        costs = rows('supply')

        def total(k, m):
            return sum(float(r[m]) for r in costs if r['policy'] == k)

        for metric, a, b in [('short', LOW, HIGH), ('breaches', 'w300_q1000', 'frozen')]:
            w = supply.old_weight(metric)
            mix = lambda j: w * total(a, j) + (1 - w) * total(b, j)
            self.assertAlmostEqual(mix('promised'), total('local', 'promised'), delta=0.01)
            if metric == 'short':
                self.assertAlmostEqual(1 - total('local', 'short') / mix('short'), 0.2887, places=4)
                self.assertLess(total('local', 'misses'), mix('misses'))
                self.assertGreater(total('local', 'starts'), mix('starts'))
            else:
                self.assertGreater(total('local', 'misses'), mix('misses'))


class Audit(unittest.TestCase):
    def test_failed_short_and_stalled(self):
        obj = json.loads((HERE / 'example.json').read_text())
        s = score(vllm_rows(obj), obj['duration'])
        self.assertEqual(
            (s['attempts'], s['completed'], s['good'], s['good_if_short_fails'], s['smooth_lower']),
            (3, 2, 2, 1, 1),
        )
        self.assertEqual(s['good_rate'], 2 / 3)

    def test_cli_gate(self):
        x = dict(attempts=10, smooth_lower=7, smooth_upper=9)
        self.assertEqual([gate(x, t) for t in (0.7, 0.8, 0.9, 1)], [0, 3, 3, 1])
        with self.assertRaises(ValueError):
            gate(x, 1.1)

    def test_chunked_is_unknown(self):
        obj = dict(output_lens=[4], ttfts=[0.2], latencies=[0.24], itls=[[0.04]], errors=[''])
        s = score(vllm_rows(obj), 1)
        self.assertEqual((s['smooth_lower'], s['smooth_upper']), (0, 1))
        obj['errors'] = []
        with self.assertRaises(ValueError):
            score(vllm_rows(obj), 1)

    def test_dynamo_missing_and_inclusive(self):
        rec = dict(
            terminal_status='completed',
            ttft_ms=2000,
            output_length=11,
            e2e_latency_ms=2500,
            max_gap_ms=250,
        )
        s = score(
            [rec, dict(rec, itl_ms=None), dict(rec, first_admit_ms=None), dict(status='failed')], 4
        )
        self.assertEqual((s['good'], s['completed'], s['smooth_lower']), (1, 2, 1))
        for rows, duration in [([{}], 1), ([rec], 0), ([], 1), ([dict(rec, ttft_ms=float('nan'))], 1)]:
            with self.assertRaises(ValueError):
                score(rows, duration)

    def test_public_rows_match_both_references(self):
        r = rows('upstream')
        for row in r:
            self.assertEqual(row['vllm'], row['dynamo_skip'])
            self.assertEqual(row['vllm'], row['audit'])
        a = [z for z in r if '_' in z['source'] and z['ttft_ms'] == '2000']
        self.assertEqual(
            [sum(int(z[k]) for z in a) for k in ('attempted', 'audit', 'good_but_stalled')],
            [882, 244, 78],
        )
        paired = rows('paired')
        for gap, net in [('0', 8), ('250', 4)]:
            block = [r for r in paired if r['gap_ms'] == gap]
            self.assertEqual(sum(int(x['n']) for x in block), 441)
            self.assertEqual(sum(int(x['prefetch_only']) - int(x['resident_only']) for x in block), net)


class Service(unittest.TestCase):
    def test_all_paths(self):
        data = rows('paths')
        self.assertEqual(len(data), 2 * 5 * 4 * 12 * 28)
        for r in data:

            def n(k):
                return int(r[k])

            self.assertEqual(n('complete') + n('drop') + n('queue_fail'), n('offered'))
            self.assertLessEqual(n('smooth'), n('good'))
            self.assertLessEqual(n('good'), n('complete'))
            self.assertEqual(n('interrupted'), n('retried') + n('drop'))
            self.assertEqual(n('retried'), n('recovered'))
            self.assertLessEqual(n('good_retry'), n('recovered'))
            self.assertGreaterEqual(float(r['return_lag']), 0)

    def test_exposure_and_changed_subset(self):
        full = {(r['trace'], r['rate'], r['mode'], r['control']): r for r in rows('delta')}
        for r in rows('changed'):
            ref = full[r['trace'], r['rate'], r['mode'], r['control']]
            if r['control'] == 'exposure':
                self.assertAlmostEqual(float(ref['gpu_s_per_lane']), 0, places=7)
            for k in ('good_rate', 'rps', 'tokens_s', 'failed'):
                self.assertAlmostEqual(
                    float(ref[k]), float(r[k]) * float(r['changed_fraction']), delta=2e-9
                )

    def test_identity_without_borrowing(self):
        ref = {}
        for r in rows('service'):
            if r['policy'] != 'none' or r['mode'] == 'pooled':
                continue
            k = r['trace'], r['rate']
            self.assertEqual(float(r['gpu_s_per_lane']), 0)
            self.assertEqual(ref.setdefault(k, r['good_rate']), r['good_rate'])


if __name__ == '__main__':
    unittest.main()
