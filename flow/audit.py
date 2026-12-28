"""Audit streaming results locally. All internal durations are seconds."""

import argparse
import json
from pathlib import Path
from shrink.audit import vllm_rows, validate


def wait(gaps, rate, cap=None):
    """Seconds spent waiting after the first token. cap bounds usable credit in seconds."""
    if validate(rate) == 0:
        raise ValueError("positive consumer rate required")
    if cap is not None:
        validate(cap)
    balance = total = 0.0
    for g in gaps:
        balance += 1 / rate - validate(g)
        if balance < 0:
            total -= balance
            balance = 0.0
        if cap is not None:
            balance = min(cap, balance)
    return total


def bounds(gaps, count, rate):
    """Exact extremes when each event delivers >=1 token and all events are observed."""
    if validate(rate) == 0 or count < 1 or int(count) != count or len(gaps) >= count:
        raise ValueError("infeasible event and token counts")
    dt = 1 / rate
    hidden = count - 1 - len(gaps)
    u = wait(gaps, rate)
    return max(0.0, u - hidden * dt), u


def classify(lo, hi, budget):
    if lo > budget + 1e-9:
        return 'over'
    if hi <= budget + 1e-9:
        return 'within'
    return 'unknown'


def interval(obj, i, n, rate, events):
    g = obj['itls'][i]
    if len(g) == n - 1:
        return bounds(g, n, rate)
    if events:
        return bounds(g, n, rate)
    # The terminal clock upper bounds every interval, even with no event timing.
    return 0.0, max(0.0, validate(obj['latencies'][i] - obj['ttfts'][i]) - 1 / rate)


def report(obj, rate, budget, events=False, ttft=2, tpot=0.05):
    for x in (ttft, tpot, budget):
        validate(x)
    if validate(rate) == 0:
        raise ValueError("positive consumer rate required")
    summary = dict(
        attempts=0,
        failed=0,
        mean_pass=0,
        within=0,
        over=0,
        unknown=0,
        incomplete=0,
        wait_lower_s=0.0,
        wait_upper_s=0.0,
    )
    for i, item in enumerate(vllm_rows(obj)):
        summary['attempts'] += 1
        if item['terminal_status'] != 'completed':
            summary['failed'] += 1
            continue
        n = item['output_length']
        first = obj['ttfts'][i]
        tail = validate(obj['latencies'][i] - first)
        gaps = obj['itls'][i]
        if sum(validate(v) for v in gaps) > tail + 1e-6:
            raise ValueError("intervals exceed observed latency")
        if len(gaps) != n - 1:
            summary['incomplete'] += 1
        lo, hi = interval(obj, i, n, rate, events)
        if first > ttft or (n > 1 and tail / (n - 1) > tpot):
            continue
        summary['mean_pass'] += 1
        summary[classify(lo, hi, budget)] += 1
        summary['wait_lower_s'] += lo
        summary['wait_upper_s'] += hi
    n = summary['attempts']
    if not n:
        raise ValueError("empty run")
    summary.update(
        pass_rate_lower=summary['within'] / n,
        pass_rate_upper=(summary['within'] + summary['unknown']) / n,
    )
    return summary


def gym_export(rows, events=False):
    """Use actual lengths and explicit status. Missing timing is never synthesized as an even stream."""
    obj = {k: [] for k in ('output_lens', 'ttfts', 'latencies', 'itls', 'errors')}
    for r in rows:
        status = r.get('terminal_status') or r.get('status')
        if not status:
            raise ValueError("explicit terminal status required")
        if status != 'completed' or ('first_admit_ms' in r and r['first_admit_ms'] is None):
            values = (0, 0, 0, [], 'failed')
        else:
            n = r['output_length']
            if int(n) != n or n < 1:
                raise ValueError("positive actual output length required")
            first = validate(r['ttft_ms'])
            if n == 1:
                tail = 0
            elif 'itl_ms' in r:
                if r['itl_ms'] is None:
                    raise ValueError("null mean ITL on a multi-token completion")
                tail = validate(r['itl_ms']) * (n - 1)
            else:
                tail = validate(r['e2e_latency_ms'] - first)
            if events and n > 1 and 'content_gaps_ms' not in r:
                raise ValueError("cannot certify chunks from mean-only records")
            gaps = [validate(v) / 1000 for v in r.get('content_gaps_ms', [])]
            values = (n, first / 1000, (first + tail) / 1000, gaps, '')
        for k, v in zip(obj, values):
            obj[k].append(v)
    return obj


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('file', type=Path, help="one vLLM detailed JSON result or Planner Gym request JSONL")
    p.add_argument('--format', choices=['vllm', 'gym'], default='vllm')
    p.add_argument('--rate', type=float, required=True, help='consumed tokens/s')
    p.add_argument(
        '--budget-ms', type=float, required=True, help='tolerable cumulative post-first wait'
    )
    p.add_argument(
        '--events',
        action='store_true',
        help='certify all content events captured, each delivers >=1 token',
    )
    p.add_argument('--ttft-ms', type=float, default=2000.0)
    p.add_argument('--tpot-ms', type=float, default=50.0)
    p.add_argument('--target', type=float, help='minimum pass fraction, including failures')
    a = p.parse_args()
    if a.target is not None and not 0 <= a.target <= 1:
        p.error('target outside [0,1]')
    with a.file.open() as f:
        obj = (
            json.load(f)
            if a.format == 'vllm'
            else gym_export((json.loads(line) for line in f if line.strip()), a.events)
        )
    z = report(
        obj,
        a.rate,
        a.budget_ms / 1000,
        a.events,
        a.ttft_ms / 1000,
        a.tpot_ms / 1000,
    )
    print(json.dumps(z, indent=2))
    if a.target is not None:
        if z['pass_rate_upper'] < a.target:
            raise SystemExit(1)
        if z['pass_rate_lower'] < a.target:
            raise SystemExit(3)


if __name__ == '__main__':
    main()
