"""Network-free conformance tests for the streaming audit and evidence tables."""

from itertools import combinations, product, accumulate
from pathlib import Path
import csv
import json
import math
import subprocess
import sys
import unittest
from flow.audit import wait, bounds, report, gym_export

HERE = Path(__file__).resolve().parent / 'flow'
EXAMPLE = HERE / 'example.json'


def data(name, **kw):
    with (HERE / 'results' / (name + '.csv')).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in kw.items())]


def total(rows, k):
    return sum(int(float(r[k])) for r in rows)


class Timing(unittest.TestCase):
    def test_identical_multisets(self):
        g = [0.32] + [0.01] * 8
        self.assertAlmostEqual(wait(g, 10), 0.22)
        self.assertAlmostEqual(wait(g[::-1], 10), 0)
        self.assertAlmostEqual(wait(g[::-1], 10, 0.1), 0.12)

    def test_wait_equivalent_to_max_prefix_deficit(self):
        for gaps in product((0, 0.01, 0.1, 0.31), repeat=5):
            expected = max([0] + [x - i * 0.1 for i, x in enumerate(accumulate(gaps), 1)])
            self.assertAlmostEqual(wait(gaps, 10), expected)

    def test_exhaustive_chunk_assignments(self):
        # Enumerate all positive integer compositions, then expand simultaneous arrivals.
        for n in range(1, 10):
            for m in range(1, min(5, n) + 1):
                for g in product((0.03, 0.24), repeat=m - 1):
                    possibilities = []
                    for c in combinations(range(1, n), m - 1):
                        indices = (0,) + c + (n,)
                        sizes = [b - a for a, b in zip(indices, indices[1:])]
                        times = [v for v, k in zip(accumulate([0] + list(g)), sizes) for _ in range(k)]
                        possibilities.append(wait([b - a for a, b in zip(times, times[1:])], 10))
                    lo, hi = bounds(g, n, 10)
                    self.assertAlmostEqual(lo, min(possibilities))
                    self.assertAlmostEqual(hi, max(possibilities))

    def test_invalid_observations(self):
        for g, n, r in [([0.3], 1, 4), ([math.nan], 2, 4), ([-0.1], 2, 4), ([], 0, 1), ([], 1, 0)]:
            with self.assertRaises(ValueError):
                bounds(g, n, r)
        obj = json.loads(EXAMPLE.read_text())
        obj['itls'][0][0] = 2
        with self.assertRaises(ValueError):
            report(obj, 10, 0.1)

    def test_cli_interval(self):
        obj = json.loads(EXAMPLE.read_text())
        z = report(obj, 10, 0.1, True)
        self.assertEqual(
            (z['attempts'], z['failed'], z['over'], z['within'], z['unknown']), (4, 1, 1, 1, 1)
        )
        self.assertEqual((z['pass_rate_lower'], z['pass_rate_upper']), (0.25, 0.5))
        for target, status in [('.25', 0), ('.5', 3), ('.51', 1)]:
            run = subprocess.run(
                [
                    sys.executable,
                    '-m',
                    'flow.audit',
                    str(EXAMPLE),
                    '--rate',
                    '10',
                    '--budget-ms',
                    '100',
                    '--target',
                    target,
                    '--events',
                ],
                capture_output=True,
                cwd=HERE.parent,
            )
            self.assertEqual(run.returncode, status)
            self.assertEqual(json.loads(run.stdout), z)

    def test_do_not_infer_bursts_without_event_contract(self):
        z = dict(output_lens=[10], ttfts=[0.1], latencies=[0.5], itls=[[0.12, 0.12, 0.16]], errors=[''])
        self.assertEqual(report(z, 10, 0.1)['unknown'], 1)
        self.assertEqual(report(z, 10, 0.1, True)['within'], 1)

    def test_gym_export(self):
        item = dict(status='completed', output_length=10, ttft_ms=200, e2e_latency_ms=600)
        a = report(gym_export([item]), 10, 0.1)
        self.assertEqual(a['unknown'], 1)
        with self.assertRaises(ValueError):
            gym_export([item], True)
        row = dict(item, content_gaps_ms=[320] + [10] * 8)
        b = report(gym_export([row, dict(status='failed')]), 10, 0.1)
        self.assertEqual((b['over'], b['failed'], b['unknown']), (1, 1, 0))
        with self.assertRaises(ValueError):
            gym_export([dict(item, itl_ms=None)])
        with self.assertRaises(ValueError):
            gym_export([{}])

    def test_single_token_and_failure(self):
        obj = dict(
            output_lens=[1, 0], ttfts=[0.2, 0], latencies=[0.2, 0], itls=[[], []], errors=['', 'failed']
        )
        self.assertEqual(report(obj, 10, 0)['pass_rate_lower'], 0.5)


class Reproduction(unittest.TestCase):
    def test_native_alignment(self):
        d = data('official')
        self.assertEqual(len(d), 8)
        self.assertEqual(
            (total(d, 'requests'), total(d, 'vllm'), total(d, 'pr_max_itl')), (1764, 594, 490)
        )
        for r in d:
            self.assertEqual(r['vllm'], r['gym_relaxed_skip'])
        for r in data('permutation'):
            self.assertEqual((r['vllm'], r['pr_max_itl']), ('1', '0'))
            self.assertEqual(
                int(r['etalon_misses']) > 0, r['case'] == 'early' and r['ignore_first'] == '1'
            )

    def test_prior_cohort(self):
        for cap, hit in [('unlimited', 4), ('2.0', 62)]:
            z = [
                r
                for r in data(
                    'thresholds', speed=10, cut_ms=250, budget_ms=100, cohort='mean_ok', cap=cap
                )
                if r['arm'] in ('resident-keep', 'prefetch')
            ]
            self.assertEqual(total(z, 'hit'), hit)
            self.assertEqual(total(z, 'false_alert') + hit, 78)
            self.assertEqual(sum(total(z, k) for k in ('hit', 'false_alert', 'missed', 'clear')), 244)

    def test_export_comparison(self):
        d = data('exports', speed=10)
        self.assertEqual(
            (total(d, 'gym_unknown'), total(d, 'vllm_within'), total(d, 'vllm_over')), (579, 588, 6)
        )
        for r in d:
            self.assertEqual(r['vllm_within'], r['augmented_within'])

    def test_masking(self):
        for r in data('coalescing'):
            self.assertLessEqual(int(r['endpoint_known']), int(r['known']))
            self.assertLessEqual(int(r['mean_endpoint_known']), int(r['mean_known']))
            self.assertEqual(int(r['known']), int(r['within']) + int(r['over']))

    def test_same_windows(self):
        counts = {}
        for r in data('windows'):
            key = tuple(r[k] for k in ('workload', 'rate', 'grid', 'phase', 'begin'))
            self.assertEqual(counts.setdefault(key, r['arrivals']), r['arrivals'])
            self.assertLessEqual(int(r['fast']), int(r['qualified']))
            self.assertLessEqual(int(r['qualified']), int(r['slow']))
            if r['recall'] == '0':
                self.assertEqual(float(r['lag_s']), 0)
                self.assertEqual(int(r['affected']), 0)
        self.assertEqual(len(counts), 640)

    def test_bandwidth_counterexample(self):
        for g in [0, 1]:
            z = {r['policy']: r for r in data('recovery', workload='all', recall=1, begin=-30, grid=g)}
            self.assertGreater(int(z['hybrid_500ms']['delta']), 0)
            self.assertEqual(float(z['hybrid_500ms']['over100ms']), 0)
            self.assertGreater(float(z['half_90pct']['over100ms']), 0)
            self.assertEqual(float(z['half_margin']['over100ms']), 0)
            self.assertLess(int(z['drain10']['delta']), 0)


if __name__ == '__main__':
    unittest.main()
