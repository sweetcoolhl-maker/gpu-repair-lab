"""Score local vLLM detailed JSON or Dynamo per-request JSONL. No network or log uploads."""

import argparse
import json
import math
from pathlib import Path


def validate(value):
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid request measurement")
    return value


def vllm_rows(obj):
    fields = ['output_lens', 'ttfts', 'latencies', 'itls', 'errors']
    if not all(isinstance(obj.get(k), list) for k in fields):
        raise ValueError("expected detailed vLLM generation results")
    n = len(obj['ttfts'])
    if any(len(obj[k]) != n for k in fields):
        raise ValueError("misaligned arrays")
    for i in range(n):
        count, ttft, e2e, intervals, error = (obj[k][i] for k in fields)
        if error or count == 0:
            yield dict(terminal_status='failed')
            continue
        if e2e < ttft:
            raise ValueError("latency before first token")
        if count < 1 or int(count) != count:
            raise ValueError("invalid length")
        yield dict(
            terminal_status='completed',
            output_length=count,
            ttft_ms=1000 * validate(ttft),
            e2e_latency_ms=1000 * validate(e2e),
            max_gap_ms=(
                1000 * max((validate(v) for v in intervals), default=0)
                if len(intervals) == count - 1
                else None
            ),
        )


def score(records, duration, ttft=2000, tpot=50, gap=250):
    if validate(duration) == 0:
        raise ValueError("need positive elapsed time")
    for v in (ttft, tpot, gap):
        validate(v)
    n = success = good = short = missing = stalled = total = 0
    for item in records:
        n += 1
        status = item.get('terminal_status')
        if status is None:
            status = item.get('status')
        if status is None:
            raise ValueError("explicit terminal status required")
        if status != 'completed' or ('first_admit_ms' in item and item['first_admit_ms'] is None):
            continue
        count = item['output_length']
        if count <= 0 or int(count) != count:
            raise ValueError("positive actual output length required")
        success += 1
        total += count
        first = validate(item['ttft_ms'])
        if count == 1:
            avg = 0
        elif 'itl_ms' in item:
            if item['itl_ms'] is None:
                continue
            avg = validate(item['itl_ms'])
        else:
            avg = validate(item['e2e_latency_ms'] - first) / (count - 1)
        if first <= ttft and avg <= tpot:
            good += 1
            if count == 1:
                short += 1
            elif item.get('max_gap_ms') is None:
                missing += 1
            elif validate(item['max_gap_ms']) > gap:
                stalled += 1
    if not n:
        raise ValueError("empty evaluation")
    return dict(
        attempts=n,
        completed=success,
        output_tokens=total,
        rps=success / duration,
        tokens_s=total / duration,
        good=good,
        goodput=good / duration,
        good_rate=good / n,
        good_if_short_fails=good - short,
        qualified_gap_unknown=missing,
        qualified_with_stall=stalled,
        smooth_lower=good - stalled - missing,
        smooth_upper=good - stalled,
    )


def gate(result, minimum):
    """0 meets the target, 1 certainly misses it, 3 requires more evidence."""
    if not 0 <= minimum <= 1:
        raise ValueError("rate must be in [0,1]")
    if result['smooth_lower'] / result['attempts'] >= minimum:
        return 0
    if result['smooth_upper'] / result['attempts'] < minimum:
        return 1
    return 3


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('format', choices=['vllm', 'dynamo'])
    p.add_argument('file', type=Path)
    p.add_argument('--duration', type=float)
    for k, v in [('ttft', 2000), ('tpot', 50), ('gap', 250)]:
        p.add_argument('--' + k, type=float, default=v, help='milliseconds')
    p.add_argument(
        '--min-smooth-rate', type=float, help='CI target in [0, 1]. Exit 3 if gaps are inconclusive.'
    )
    args = p.parse_args()
    if args.min_smooth_rate is not None and not 0 <= args.min_smooth_rate <= 1:
        p.error('expected --min-smooth-rate between zero and one')
    with args.file.open() as f:
        if args.format == 'vllm':
            obj = json.load(f)
            rows = vllm_rows(obj)
            duration = obj['duration'] if args.duration is None else args.duration
        else:
            if args.duration is None:
                p.error('Dynamo JSONL needs --duration in seconds')
            rows = (json.loads(line) for line in f if line.strip())
            duration = args.duration
        result = score(rows, duration, args.ttft, args.tpot, args.gap)
        print(json.dumps(result, indent=2))
        if args.min_smooth_rate is not None:
            raise SystemExit(gate(result, args.min_smooth_rate))


if __name__ == '__main__':
    main()
