"""Independent arithmetic, leakage and regression tests for joint recovery."""

import csv
import random
from statistics import median
import unittest
from joint_data import Arrival, Candidate, ROOT, inputs, read
from joint_clock import proximity
from joint_observe import audit
from joint_sim import Case, Request, rates, run, deferred, requests, opportunities, metric
from joint_fill import assign, evaluate
from joint_study import CASES, SEEDS, RULES


def req(i, t=0, d=10, g=1, domain=0):
    return Request(i, t, d, 1, g, domain, 0, i, 120, i / 100)


def a(t, job, end=100):
    return Arrival(t, job, 0, 8, end - t, 1, 1)


class Clocks(unittest.TestCase):
    def test_distinct_and_half_open(self):
        self.assertEqual(proximity([a(0, 1), a(0, 1)], (1,)), [[]])
        self.assertEqual(proximity([a(0, 1), a(0, 2)], (1,)), [[0, 1]])
        self.assertEqual(proximity([a(0, 1, 3), a(3, 2)], (20,)), [[]])
        self.assertEqual(proximity([a(0, 1), a(4, 2)], (4, 5)), [[], [0, 1]])
        self.assertEqual(proximity([a(0, 1), a(0, 2)._replace(vc=1)], (1,), same=True), [[]])

    def test_frequency_vs_pair_enumeration(self):
        rng = random.Random(72)
        group = [a(rng.randint(0, 40), rng.randint(0, 6)) for _ in range(40)]
        got = proximity(group, (1, 3, 9))
        for width, result in zip((1, 3, 9), got):
            ref = {
                i
                for i, x in enumerate(group)
                for y in group
                if x.job != y.job and abs(x.at - y.at) < width
            }
            self.assertEqual(ref, set(result))


class Queue(unittest.TestCase):
    def test_waterfill_and_conservation(self):
        self.assertEqual(rates(2, {0: 8, 1: 1, 2: 1}), {0: 1, 1: 0.5, 2: 0.5})
        for width in (0.2, 1, 2, 3, 10):
            r = rates(width, {0: 1, 1: 3, 2: 5})
            self.assertAlmostEqual(sum(r.values()), min(width, 3))
            self.assertTrue(all(0 < x <= 1 for x in r.values()))

    def test_two_simultaneous(self):
        stream = [req(0), req(1)]
        c = Case('test')
        self.assertEqual(run(stream, c, 'fair'), {0: (0, 20), 1: (0, 20)})
        self.assertEqual(run(stream, c, 'fifo'), {0: (0, 10), 1: (10, 20)})
        self.assertEqual(run(stream, Case('two', slots=2), 'fair'), {0: (0, 10), 1: (0, 10)})
        self.assertEqual(run(stream, Case('two', slots=2), 'ticket'), {0: (0, 10), 1: (0, 10)})
        self.assertEqual(run([req(0), req(1, domain=1)], c, 'fifo'), {0: (0, 10), 1: (0, 10)})

    def test_partial_overlap(self):
        stream = [req(0), req(1, 5)]
        self.assertEqual(run(stream, Case('test'), 'fair'), {0: (0, 15), 1: (5, 20)})
        self.assertEqual(run(stream, Case('test'), 'fifo'), {0: (0, 10), 1: (10, 20)})

    def test_size_estimates_not_future_duration(self):
        c = Case('test')
        for demand in (1, 20):
            plan = run([req(0), req(1, d=demand, g=4)], c, 'ticket')
            self.assertEqual(plan[1][0], 0)
        plan = run([req(0), req(1, 1, g=8)], c, 'ticket')
        self.assertEqual(plan[0][1], 10)

    def test_concurrency_can_win(self):
        s = [req(0), req(1)]
        c = Case('two', slots=2)
        self.assertLess(run(s, c, 'fair')[1][1], run(s, c, 'fifo')[1][1])
        self.assertAlmostEqual(run(s, Case('slow', penalty=0.25), 'fair')[0][1], 25)

    def test_issuers_agree(self):
        rng = random.Random(4)
        s = [req(i, rng.randrange(90), rng.uniform(0.5, 20), rng.randrange(1, 6)) for i in range(54)]
        s.sort(key=lambda x: (x.time, x.tie))
        for k in ('fair', 'weighted', 'short', 'fifo', 'ticket'):
            v = run(s, Case('test'), k)
            self.assertAlmostEqual(
                max(end for _, end in v.values()), s[0].time + sum(x.demand for x in s)
            )
        independent = deferred(s, 0)
        for key, (start, end) in v.items():
            self.assertAlmostEqual(start, independent[key][0])
            self.assertAlmostEqual(end, independent[key][1])

    def test_handoff_propagates(self):
        s = [req(i) for i in range(3)]
        v = deferred(s, 1)
        self.assertEqual(v, {0: (0, 10), 1: (10, 21), 2: (21, 32)})
        self.assertEqual(metric(s, v, deferred(s, 0))[-2], 63)


class Backfill(unittest.TestCase):
    def setUp(self):
        self.s = [req(i) for i in range(3)]
        self.base = deferred(self.s, 0)

    def test_available_only_once(self):
        p = [Candidate(-3, 50, 9, 1), Candidate(1, 45, 3, 0)]
        self.assertEqual(assign(self.s, self.base, p, True, 3), {})
        self.assertEqual(assign(self.s, self.base, p, False, 3), {1: [0]})
        self.assertEqual(opportunities(self.s, self.base, p), [1, 1, 9, 9])

    def test_no_oracle_and_no_double_credit(self):
        p = [Candidate(-10, 40, 11, 0), Candidate(-5, 3, 4, 0)]
        chosen = assign(self.s, self.base, p, False, 1)
        self.assertEqual(chosen, {1: [0], 2: [1]})
        self.assertEqual(
            chosen, assign(self.s, self.base, [x._replace(duration=1) for x in p], False, 1)
        )
        trial = evaluate(self.s, self.base, p, chosen, 1)
        self.assertEqual(trial[:10], [2, 2, 0, 0, 13, 13, 2, 2, -2, 11])
        self.assertEqual(trial[11], 3)  # one committed five-second block minus two seconds

    def test_no_supply_zero_credit(self):
        v = evaluate(self.s, self.base, [], {}, 10)
        self.assertTrue(all(value == 0 for value in v))

    def test_commit_tail(self):
        p = [Candidate(-1, 60, 7, 0)]
        # 1s startup + 5s + 1s commit + 2s tail + 1s commit fits exactly.
        self.assertEqual(evaluate(self.s, self.base, p, {1: [0]}, 0)[11], 7)
        self.assertEqual(evaluate(self.s, self.base, [p[0]._replace(duration=8)], {1: [0]}, 0)[11], 5)


class Observed(unittest.TestCase):
    def event(self, ident, job, t=0, domain='store'):
        return dict(
            kind='restore',
            id=ident,
            job=job,
            start=t,
            end=t + 4,
            complete=True,
            reads=[dict(domain=domain, start=t, end=t + 3)],
        )

    def test_shared_under_pressure(self):
        x = self.event('one', 'a')
        x['reads'] *= 2
        y = self.event('two', 'b', 1)
        cached = dict(self.event('three', 'c'), reads=[])
        p = dict(kind='pressure', domain='store', start=2, end=5)
        summary = audit([x, y, cached, p])
        self.assertEqual(summary['overlapping_under_pressure'], 2)
        self.assertAlmostEqual(summary['overlap_fraction'], 2 / 3)
        y['include'] = False
        self.assertEqual(audit([x, y])['overlapping'], 1)
        y['complete'] = False
        self.assertIsNone(audit([x, y])['overlap_fraction'])

    def test_different_paths_and_endpoints(self):
        x = self.event('one', 'a')
        for y in [
            self.event('two', 'a'),
            self.event('two', 'b', 3),
            self.event('two', 'b', domain='net'),
        ]:
            self.assertEqual(audit([x, y])['overlapping'], 0)
        with self.assertRaises(ValueError):
            audit([x, x])


class Published(unittest.TestCase):
    def test_inputs(self):
        clock, _, d = inputs(ROOT)
        self.assertEqual([len(z) for z in d.values()], [10] * 6)
        self.assertEqual(sum(x.retry for x in clock), 3805)
        self.assertEqual(len(requests(clock, d, CASES[0], SEEDS[0])), 2471)
        self.assertEqual(len(read(ROOT / 'probe.csv')), 144)
        for _, _, _, _, _, _, _, _, _, valid in read(ROOT / 'probe.csv'):
            self.assertEqual(valid, '1')

    def test_results(self):
        with (ROOT / 'policies.csv').open() as f:
            results = list(csv.DictReader(f))
        self.assertEqual(len(results), len(CASES) * len(SEEDS) * len(RULES))
        for x in results:
            self.assertGreaterEqual(float(x['gpu_s']), float(x['queue_gpu_s']))
            self.assertLessEqual(float(x['p95']), float(x['worst']))
            if x['case'] == 'isolated':
                self.assertAlmostEqual(float(x['pct_less_vs_fair']), 0)
        with (ROOT / 'fill.csv').open() as f:
            rows = [
                v
                for v in csv.DictReader(f)
                if v['case'] == 'main' and v['same_vc'] == '0' and float(v['delay']) == 1
            ]
        self.assertEqual(len(rows), 10)
        self.assertTrue(all(float(z['net_complete']) < 0 for z in rows))
        self.assertTrue(all(float(z['net_q5']) > 0 for z in rows))
        self.assertAlmostEqual(median(float(z['net_complete']) for z in rows), -459.5, places=1)


if __name__ == '__main__':
    unittest.main()
