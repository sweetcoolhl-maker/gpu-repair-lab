"""Execute pinned scoring code and check each public G2 run before comparison."""

import ast
import __future__
from contextlib import redirect_stdout
from dataclasses import dataclass
import io
import json
import tarfile
from types import SimpleNamespace
import numpy as np

from shrink.upstream import fetch_sources, references
from inference_evidence import fetch

PR = 'ea46c026503c264ba20bd297cbc39ab9a41d42bb'
ETALON = 'aeb65b2509e73b5450fb16d7f5fe9fc664431b33'
EXTRA = {
    'audio.py': (
        'vllm-project/guidellm/b997c7b2fcd3f9137e1415d92576c02d10e8ecfc/src/guidellm/utils/audio.py',
        '5e7a5097c2cdadda2f6abc1c735b9efc89a92f4c3cc7f679f52b7efaba860b2a',
    ),
    'proposed.py': (
        f'vllm-project/vllm/{PR}/vllm/benchmarks/serve.py',
        'df7ff7b738e16d399fb23ab6a9a0c325764b9dd8a86d74c51fdc1fe4913d8d66',
    ),
    'etutils.py': (
        f'project-etalon/etalon/{ETALON}/etalon/metrics/metric_utils.py',
        '7a0d74d1cd20c1c9c5e0c570a00a13b04e643e245ad53ee509a4e62d16c40739',
    ),
}
ARMS = {'sleep-l2': 'drain', 'pinned-codec': 'drain', 'resident-keep': 'quota', 'prefetch': 'quota'}
PAIRS = [('sleep-l2', 'pinned-codec'), ('resident-keep', 'prefetch'), ('pinned-codec', 'prefetch')]


def load_funcs(code, names):
    env = dict(
        __name__=__name__,
        DEFAULT_AUDIO_UNDERRUN_THRESHOLD_SEC=0.1,
        np=np,
        dataclass=dataclass,
        TERM_PLOTLIB_AVAILABLE=False,
        MILLISECONDS_TO_SECONDS_CONVERSION=1000,
    )
    tree = ast.parse(code)
    tree.body = [
        n
        for n in tree.body
        if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names.split()
    ]
    assert len(tree.body) == len(names.split())
    exec(compile(tree, 'reference', 'exec', flags=__future__.annotations.compiler_flag), env)
    return env


def sources(cache):
    fetch_sources(cache)
    for name, (path, digest) in EXTRA.items():
        fetch(cache / name, 'https://raw.githubusercontent.com/' + path, digest)
    src = references(cache)
    src['proposal'] = load_funcs(
        (cache / 'proposed.py').read_bytes(), 'BenchmarkMetrics calculate_metrics'
    )['calculate_metrics']
    src['etalon'] = load_funcs(
        (cache / 'etutils.py').read_bytes(), 'get_request_level_deadline_miss_rate'
    )['get_request_level_deadline_miss_rate']
    src['play'] = load_funcs(
        (cache / 'audio.py').read_bytes(), 'AudioContinuityStats compute_audio_continuity'
    )['compute_audio_continuity']
    return src


@dataclass
class Sample:
    start: float
    first: float
    gaps: list

    @property
    def n(self):
        return 1 + len(self.gaps)

    @property
    def passed(self):
        return self.first <= 2 and sum(self.gaps) <= 0.05 * len(self.gaps)

    @property
    def longest(self):
        return max(self.gaps, default=0.0)


def measured(cache):
    """Require a complete matched cohort in each rate/variant, including warmup."""
    with tarfile.open(cache / 'swapsnap.tgz') as tar:
        paths = {m.name.split('/', 1)[1]: m for m in tar if m.isfile()}

        def read(path):
            return tar.extractfile(paths[path]).read()

        env = load_funcs(read('bench/metrics.py'), 'Result fluidity')
        summaries = {}
        for group in ('stock', 'codec', 'hostkv'):
            manifest = json.loads(read(f'results/gb/g2_{group}.json'))
            assert manifest['kv_gb'] == 6 and len(manifest['models']) == 3
            for s in manifest['rows']:
                summaries[s['trace'], s['strategy']] = s
        assert len(summaries) == 8
        for rate in ('0.1', '0.2'):
            trace = 'azure_r' + rate + '_s0.jsonl'
            expected = [json.loads(l) for l in read('traces/eval/' + trace).splitlines()]
            assert len({x['request_id'] for x in expected}) == len(expected)
            for name, scheduler in ARMS.items():
                s = summaries[trace, name]
                assert s['scheduler'] == scheduler and s['undelivered_tokens'] == 0
                meta, *stream = map(
                    json.loads, read(f'results/gb/requests/{name}_{scheduler}_{trace}').splitlines()
                )
                assert (
                    meta['mock'] is False
                    and meta['variant'] == name + ':' + scheduler
                    and meta['trace'] == trace
                )
                records = {r['request_id']: r for r in stream}
                assert len(records) == len(stream) == len(expected)
                native = []
                cohort = []
                for ref in sorted(expected, key=lambda x: (x['arrival_s'], x['request_id'])):
                    r = records[ref['request_id']]
                    assert all(r[k] == ref[k] for k in ('model', 'arrival_s', 'output_tokens'))
                    t = r['token_times_s']
                    assert (
                        len(t) == r['output_tokens'] > 0 and r['arrival_s'] <= t[0] and t == sorted(t)
                    )
                    native.append(env['Result'](**{k: v for k, v in r.items() if k != 'kind'}))
                    if r['arrival_s'] >= 30:
                        cohort.append(
                            Sample(
                                r['arrival_s'], t[0] - r['arrival_s'], [b - a for a, b in zip(t, t[1:])]
                            )
                        )
                result = env['fluidity'](native, warmup_s=30)
                for k in ('fluidity', 'request_attainment'):
                    assert abs(s[k] - result[k]) < 1e-10
                assert len(cohort) == s['requests'] and sum(x.n for x in cohort) == s['tokens']
                yield rate, name, cohort, s


def native(src, data):
    out = [
        SimpleNamespace(
            start_time=x.start,
            prompt_len=0,
            latency=x.first + sum(x.gaps),
            ttft=x.first,
            itl=x.gaps,
            output_tokens=x.n,
            success=True,
            input_audio_duration=0.0,
            error='',
        )
        for x in data
    ]
    cfg = dict(ttft=2000, tpot=50)

    def run(k, conf):
        with redirect_stdout(io.StringIO()):
            obj, _ = src[k]([], out, 1, None, [99, 99.9, 100], conf)
        return obj

    v = run('calculate_metrics', cfg)
    p = run('proposal', dict(cfg, max_itl=250))
    records = [
        dict(
            output_length=x.n,
            terminal_status='completed',
            ttft_ms=1000 * x.first,
            e2e_latency_ms=1000 * (x.first + sum(x.gaps)),
        )
        for x in data
    ]

    def gym(policy, first=2000):
        profile = src['SLOProfile']("test", ttft_ms=first, itl_ms=50)
        return int(
            src['goodput_for_profile'](records, 1, len(data), profile, short_output_itl=policy)[
                'good_count'
            ]
        )

    assert int(v.request_goodput) == gym('skip') == sum(x.passed for x in data)
    assert int(p.request_goodput) == sum(x.passed and x.longest <= 0.25 for x in data)
    itl = dict(v.percentiles_itl_ms)
    return dict(
        vllm=int(v.request_goodput),
        gym_relaxed_fail=gym('fail'),
        gym_relaxed_skip=gym('skip'),
        gym_interactive_fail=gym('fail', 300),
        pr_max_itl=int(p.request_goodput),
        vllm_p99_ms=itl[99],
        vllm_p999_ms=itl[99.9],
        vllm_max_ms=itl[100],
    )
