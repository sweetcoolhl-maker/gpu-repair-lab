"""Parity checks against pinned upstream functions and a measured public GPU log."""

import ast
import contextlib
import csv
from dataclasses import dataclass
import io
import json
import math
import tarfile
from types import SimpleNamespace
import warnings
import numpy as np
import __future__

from inference_evidence import fetch, SNAP
from handover.logs import DIGEST
from .audit import vllm_rows, score
from lending.inputs import save

VLLM = '1bb2b81397493e7f94f678392d748780b5377398'
DYNAMO = 'd904f5439aa9f7607710e1a4eda6577629945376'
SOURCES = {
    'serve.py': ('serve.py', '1c056b81329d68f06179978e89a334edd7f35670d4509634139d26f2b556b103'),
    'utils.py': ('lib/utils.py', '117b8cc925e69dfabe9101cc43b6114a3a36f587330bedc7e8c63a8a75ce40aa'),
    'autoscaling_arena/scorecard.py': (
        'src/autoscaling_arena/scorecard.py',
        '4238ba76fc10607687926f83b9b4d4d6646729fb32d7bd8fa1da181831cf00fb',
    ),
    'autoscaling_arena/measurement.py': (
        'src/autoscaling_arena/measurement.py',
        'e7173f39023161f3bd4d70e96b2a99009d0d3756ec52af50a11fd80e8a4d8c0e',
    ),
    'test_scorecard.py': (
        'tests/test_scorecard.py',
        'bfa0658fa3659e5940e3d21a970d12a9aa39d98d209189550fd595647bea788f',
    ),
}


def fetch_sources(cache):
    for key, (path, sha) in SOURCES.items():
        prefix = (
            f'vllm-project/vllm/{VLLM}/vllm/benchmarks/'
            if key in ('serve.py', 'utils.py')
            else f'ai-dynamo/dynamo/{DYNAMO}/gyms/planner-gym/'
        )
        fetch(cache / key, 'https://raw.githubusercontent.com/' + prefix + path, sha)
    fetch(
        cache / 'swapsnap.tgz',
        'https://codeload.github.com/abhishekdhakaab/swapserve/tar.gz/' + SNAP,
        DIGEST,
    )


def references(cache):
    env = dict(
        __name__=__name__,
        np=np,
        dataclass=dataclass,
        isfinite=math.isfinite,
        warnings=warnings,
        TERM_PLOTLIB_AVAILABLE=False,
        MILLISECONDS_TO_SECONDS_CONVERSION=1000,
    )
    for key, names in [
        ('utils.py', 'LatencyStats summarize_latencies_ms compute_tpot'),
        ('serve.py', 'BenchmarkMetrics calculate_metrics'),
        (
            'autoscaling_arena/scorecard.py',
            'SLOProfile request_itl_ms _validate_short_output_itl _within_limit request_is_good goodput_for_profile',
        ),
    ]:
        module = ast.parse((cache / key).read_bytes())
        module.body = [
            n
            for n in module.body
            if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names.split()
        ]
        assert len(module.body) == len(names.split())
        exec(compile(module, key, 'exec', flags=__future__.annotations.compiler_flag), env)
    return env


def details(source):
    with source.open() as f:
        for x in csv.DictReader(f):
            failed = x['failed'] == 'true'
            itls = []
            if not failed:
                for group in x['itl_runs'].split():
                    a, b = group.split('x')
                    itls.extend([float(a)] * int(b))
                assert len(itls) == int(x['output']) - 1
            yield (
                float(x['start']),
                int(x['prompt']),
                int(x['output']),
                failed,
                float(x['ttft']),
                float(x['latency']),
                itls,
            )


def measured(cache):
    with tarfile.open(cache / 'swapsnap.tgz') as tar:
        for rate in ('0.1', '0.2'):
            trace = 'azure_r' + rate + '_s0.jsonl'
            (original,) = [m for m in tar if m.isfile() and m.name.endswith('/traces/eval/' + trace)]
            expected = {r['request_id']: r for r in map(json.loads, tar.extractfile(original))}
            for mode in ('resident-keep', 'prefetch'):
                name = '/results/gb/requests/' + mode + '_quota_azure_r' + rate + '_s0.jsonl'
                (member,) = [m for m in tar if m.isfile() and m.name.endswith(name)]
                meta, *rows = [json.loads(l) for l in tar.extractfile(member)]
                assert meta['mock'] is False and meta['trace'] == trace
                assert len(rows) == len(expected) and {x['request_id'] for x in rows} == set(expected)
                data = []
                for x in sorted(rows, key=lambda row: row['request_id']):
                    ref = expected[x['request_id']]
                    assert all(ref[k] == x[k] for k in ('arrival_s', 'model', 'output_tokens'))
                    a = x['arrival_s']
                    if a < 30:
                        continue
                    t = x['token_times_s']
                    assert a <= t[0] and len(t) == x['output_tokens'] and t == sorted(t)
                    data.append(
                        (a, 0, len(t), False, t[0] - a, t[-1] - a, [y - x for x, y in zip(t, t[1:])])
                    )
                yield mode + '_' + rate, data


def compare(env, name, data, duration):
    outputs = [
        SimpleNamespace(
            start_time=a,
            prompt_len=p,
            output_tokens=n,
            success=not failure,
            latency=e,
            ttft=f,
            itl=l,
            input_audio_duration=0.0,
            error='interrupted' if failure else '',
        )
        for a, p, n, failure, f, e, l in data
    ]
    obj = {
        k: [getattr(x, v) for x in outputs]
        for k, v in [
            ('ttfts', 'ttft'),
            ('itls', 'itl'),
            ('output_lens', 'output_tokens'),
            ('latencies', 'latency'),
            ('errors', 'error'),
        ]
    }
    rows = list(vllm_rows(obj))
    for f, g in [(2000, 50), (500, 15)]:
        profile = env['SLOProfile']('audit', ttft_ms=f, itl_ms=g)
        own = score(rows, duration, f, g)
        with contextlib.redirect_stdout(io.StringIO()):
            native, lengths = env['calculate_metrics'](
                [], outputs, duration, None, [99], {'ttft': f, 'tpot': g}
            )
        ref = lambda policy: int(
            env['goodput_for_profile'](rows, duration, len(rows), profile, short_output_itl=policy)[
                'good_count'
            ]
        )
        assert own['good'] == ref('skip') == round(native.request_goodput * duration)
        assert own['good_if_short_fails'] == ref('fail')
        assert own['completed'] == native.completed and own['output_tokens'] == sum(lengths)
        yield dict(
            source=name,
            ttft_ms=f,
            tpot_ms=g,
            attempted=len(rows),
            complete=own['completed'],
            vllm=round(native.request_goodput * duration),
            dynamo_skip=ref('skip'),
            dynamo_fail=ref('fail'),
            audit=own['good'],
            good_but_stalled=own['qualified_with_stall'],
            unknown=own['qualified_gap_unknown'],
        )


def check(cache, folder, out):
    fetch_sources(cache)
    env = references(cache)
    evidence = []
    for tag in ('copy', 'fail', 'rebuild'):
        data = list(details(folder / (tag + '.csv')))
        results = list(compare(env, tag, data, 1800))
        with (folder / 'paths.csv').open() as f:
            raw = next(
                r
                for r in csv.DictReader(f)
                if r['trace'] == 'conv'
                and float(r['rate']) == 1
                and r['phase'] == '0'
                and r['mode'] == tag
                and r['prev'] == '1'
                and r['length'] == '3'
                and r['next'] == '0'
            )
        assert results[0]['audit'] == int(raw['good']) and results[1]['audit'] == int(raw['strict'])
        evidence.extend(results)
    paired = []
    outcomes = {}
    for name, data in measured(cache):
        # Compare counts only, using a common dummy duration for the reference scorers.
        evidence.extend(compare(env, name, data, 1))
        mode, rate = name.rsplit('_', 1)
        for guard in (0, 100, 250, 500, 1000):
            outcomes[mode, rate, guard] = np.array(
                [
                    f <= 2
                    and (n == 1 or (e - f) / (n - 1) <= 0.05)
                    and (not guard or max(l, default=0) <= guard / 1000)
                    for _, _, n, _, f, e, l in data
                ]
            )
            if mode == 'prefetch':
                a, b = [outcomes[k, rate, guard] for k in ('resident-keep', 'prefetch')]
                paired.append(
                    dict(
                        rate=rate,
                        gap_ms=guard,
                        n=len(a),
                        both=int((a & b).sum()),
                        resident_only=int((a & ~b).sum()),
                        prefetch_only=int((~a & b).sum()),
                        neither=int((~a & ~b).sum()),
                    )
                )
    save(out, 'paired', paired)
    edge = [
        (0, 1, 1, False, 0.1, 0.1, []),
        (1, 1, 3, True, 0, 0, []),
        (2, 1, 10, False, 0.1, 0.5, [0.32] + [0.01] * 8),
    ]
    evidence.extend(compare(env, 'edge', edge, 3))
    save(out, 'upstream', evidence)
