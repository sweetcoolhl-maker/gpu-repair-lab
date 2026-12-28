"""Offline invariants. The source replay additionally runs the framework tests."""

import csv
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'handback'


def read(file):
    with (ROOT / file).open() as f:
        return list(csv.DictReader(f))


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read('results/cases.csv')

    def pick(self, case, arm):
        return [r for r in self.rows if r['case'] == case and r['arm'] == arm]

    def test_complete_pairs(self):
        self.assertEqual(len(self.rows), 357)
        seen = {(r['case'], r['dp'], r['tp'], r['index'], r['arm']) for r in self.rows}
        self.assertEqual(len(seen), 357)
        for case, dp, tp, i, _ in seen:
            for arm in ('patch', 'stock', 'client'):
                self.assertIn((case, dp, tp, i, arm), seen)

    def test_every_proper_ready_subset(self):
        for arm in ('stock', 'client', 'patch'):
            rows = self.pick('mixed', arm)
            self.assertEqual(len(rows), 44)
            for r in rows:
                before = int(r['index']).bit_count() * int(r['tp'])
                self.assertEqual(int(r['kv_before']), before)
                self.assertEqual(int(r['kv_after']), 0 if arm == 'stock' else before)
                self.assertEqual(r['route_status'], 'skip' if arm == 'client' else '400')
                self.assertEqual(r['continued'], '0')
                self.assertEqual(r['settled'], 'restoring' if arm == 'stock' else 'prepared')
                self.assertEqual(r['status_after_drain'], '503' if arm == 'stock' else '200')
                self.assertEqual(r['next_explicit_restore'], 'running')

    def test_failed_peer_stays_failed(self):
        for r in self.pick('tp_failure', 'patch'):
            self.assertEqual(r['settled'], 'failed')
            self.assertEqual(r['initial'], r['after'])
            self.assertEqual(r['resumed'], '0')
            self.assertEqual(r['status_after_drain'], '500')

    def test_happy_and_retry(self):
        for arm in ('stock', 'client', 'patch'):
            for case in ('ready', 'redeliver', 'disabled', 'running'):
                for r in self.pick(case, arm):
                    self.assertEqual(r['settled'], 'running')
                    self.assertEqual(r['continued'], '1' if case in ('ready', 'redeliver') else '0')
                    self.assertEqual(r['route_status'], '200')

    def test_older_preflight_can_expire(self):
        for r in self.pick('stale_poll', 'client'):
            self.assertGreater(int(r['resumed']), 0)
        for r in self.pick('stale_poll', 'patch'):
            self.assertEqual(r['resumed'], '0')
        # A group already back at PREPARED cannot distinguish an old command.
        for r in self.pick('old_restore', 'patch'):
            self.assertEqual(r['settled'], 'running')

    def test_progress_race_can_cost_an_extra_retry(self):
        for r in self.pick('progress', 'patch'):
            self.assertEqual(r['route_status'], '400')
            self.assertEqual(r['resumed'], '0')
            self.assertEqual(r['settled'], 'prepared')
            self.assertEqual(r['next_explicit_restore'], 'running')

    def test_all_compatibility_controls_run(self):
        checks = read('results/checks.csv')
        self.assertEqual(len(checks), 36)
        self.assertEqual([r['arm'] for r in checks if r['outcome'] != 'pass'], ['stock_new_tests'] * 2)

    def test_missing_training_metric_stays_missing(self):
        complete, partial = read('results/public.csv')
        self.assertEqual(complete['step_metric_s'], '150')
        self.assertEqual(partial['step_metric_s'], '')
        self.assertEqual(partial['oom_text'], '1')
        self.assertEqual(partial['visible_after_wake_reports'], '2')


if __name__ == '__main__':
    unittest.main()
