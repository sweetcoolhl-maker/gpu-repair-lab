"""Turn two independent public datasets and the earlier ticket replay into inputs."""

import ast
from collections import defaultdict
import csv
from datetime import datetime
from hashlib import sha256
from io import StringIO
from pathlib import Path
from statistics import mean, median
import subprocess

from joint_data import ROOT as JOINT, inputs, table
from joint_sim import Case, requests, deferred, EPS
from joint_study import SEEDS

ROOT = Path(__file__).resolve().parent / 'inference'
AZURE = '77ed9f007086c68a9780a2091a1259523fef508d'
VIDUR = 'abae7f63aa857300f5cdc6f5e0d27860cd24721b'
PROFILE = 'data/profiling/compute/a100/meta-llama/Meta-Llama-3-8B/'
PINS = {
    'code.csv': '54e9a6d2a4bd06ba1e060304b900abbc74cbea53de96506e60fe5bb4f2277fb6',
    'conv.csv': '2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8',
    'attention.csv': '9d57142a293156a15e14fdf69a597fdaa7ff2b478baf4c431b20a9491a19a87a',
    'mlp.csv': '98c26488298e324e89db7349e213f75c856ae83dc6b17548a68636d2cb5efff0',
    'base_entity.py': 'c49ba989ad1c5aee228eebbab90b9cb3b5a84500ae2d5d3bf18523023c49d1cb',
    'execution_time.py': 'ee0107d989e10abc5fda6990a8010bb8b0b477a321f8c5951cfdf665368c9504',
}


def public(cache, name):
    if name in ('conv.csv', 'code.csv'):
        path = cache / name
        loc = f'Azure/AzurePublicDataset/{AZURE}/data/AzureLLMInferenceTrace_{name}'
    else:
        relative = (PROFILE if name.endswith('.csv') else 'vidur/entities/') + name
        path = cache / 'vidur' / relative
        loc = f'microsoft/vidur/{VIDUR}/{relative}'
    if path.exists():
        body = path.read_bytes()
    else:
        body = subprocess.check_output(
            [
                'curl',
                '--proto',
                '=https',
                '--proto-redir',
                '=https',
                '-fsSL',
                '--retry',
                '2',
                'https://raw.githubusercontent.com/' + loc,
            ]
        )
    if sha256(body).hexdigest() != PINS[name]:
        raise ValueError('source mismatch: ' + name)
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(body)
    return body.decode()


def azure(cache, dest):
    for label in ('conv', 'code'):
        stream = []
        for r in csv.DictReader(StringIO(public(cache, label + '.csv'))):
            t = datetime.fromisoformat(r['TIMESTAMP'][:26])
            p, g = int(r['ContextTokens']), int(r['GeneratedTokens'])
            if 0 < p and 0 < g <= 2048 and p + g <= 8192:
                stream.append((t, p, g))
        stream.sort(key=lambda x: x[0])
        table(
            dest / (label + '.csv'),
            'arrival_s prompt output',
            [((t - stream[0][0]).total_seconds(), p, g) for t, p, g in stream],
        )


def timing(cache, dest):
    # Use the upstream execution-time arithmetic directly, avoiding a training
    # pass for the RF and avoiding unrelated plotting and cluster dependencies.
    env = {}
    for n in ('base_entity.py', 'execution_time.py'):
        tree = ast.parse(public(cache, n))
        (cls,) = [z for z in tree.body if isinstance(z, ast.ClassDef)]
        exec(compile(ast.Module(body=[cls], type_ignores=[]), n, 'exec'), env)

    def ms(**params):
        return env['ExecutionTime'](32, **params).model_time_ms

    import inspect

    fields = list(inspect.signature(env['ExecutionTime']).parameters)[1:]

    def cost(**values):
        return ms(**{k: values.get(k, 0.0) for k in fields})

    def rows(name):
        return [
            x
            for x in csv.DictReader(StringIO(public(cache, name + '.csv')))
            if x['num_tensor_parallel_workers'] == '1'
        ]

    def stat(r, op):
        return float(r['time_stats.' + op + '.median'] or '0')

    profile = defaultdict(list)
    for r in rows('mlp'):
        v = cost(
            attention_rope_execution_time=stat(r, 'attn_rope'),
            attention_layer_pre_proj_execution_time=stat(r, 'attn_pre_proj'),
            attention_layer_post_proj_execution_time=stat(r, 'attn_post_proj'),
            mlp_layer_up_proj_execution_time=stat(r, 'mlp_up_proj'),
            mlp_layer_down_proj_execution_time=stat(r, 'mlp_down_proj'),
            mlp_layer_act_execution_time=stat(r, 'mlp_act'),
            attn_norm_time=stat(r, 'input_layernorm'),
            mlp_norm_time=stat(r, 'post_attention_layernorm'),
            add_time=stat(r, 'add'),
        )
        profile['dense', 0, int(r['num_tokens'])].append(v)
    for r in rows('attention'):
        n, chunk, kv = [int(r[k]) for k in ('batch_size', 'prefill_chunk_size', 'kv_cache_size')]
        if r['is_prefill'] == 'True' and kv == 0 and n == 1:
            profile['prompt', 1, chunk].append(
                cost(
                    attention_prefill_execution_time=stat(r, 'attn_prefill'),
                    attention_kv_cache_save_execution_time=stat(r, 'attn_kv_cache_save'),
                )
            )
        if r['is_prefill'] == 'False' and n <= 16 and kv <= 8192:
            profile['decode', n, kv].append(
                cost(
                    attention_decode_execution_time=stat(r, 'attn_decode'),
                    attention_kv_cache_save_execution_time=stat(r, 'attn_kv_cache_save'),
                )
            )
    table(
        dest / 'timing.csv',
        'kind batch tokens layer_sum_ms',
        [[*key, median(samples)] for key, samples in sorted(profile.items())],
    )


STORES = [
    Case('flare'),
    Case('daos', 'daos'),
    Case('aistore', '8b'),
    Case('quarter', participation=0.25),
    Case('heldout'),
]


def gaps(dest):
    clock, _, d = inputs(JOINT)
    for c in STORES:
        values = d[c.profile]
        sampled = d
        if c.name == 'heldout':
            train = values[len(values) // 2 :]
            sampled = dict(d, flare=values[: len(values) - len(train)])
            values = train
        output = []
        for seed in SEEDS:
            stream = requests(clock, sampled, c, seed)
            ticket = deferred(stream, 0)
            order = sorted(stream, key=lambda r: ticket[r.i][0])
            positions = {r.i: i for i, r in enumerate(order)}
            # Reconstruct only the active read and already-arrived jobs ahead.
            # No future jobs or actual remaining lengths enter the estimate.
            active = 0
            for r in stream:
                t = r.time
                while active < len(order) and ticket[order[active].i][1] <= t + EPS:
                    active += 1
                rank = positions[r.i]
                grant, end = ticket[r.i]
                count = sum(y.time <= t + EPS for y in order[active:rank])
                elapsed = max(0.0, t - ticket[order[active].i][0]) if count else 0.0
                estimate = max(0.0, mean(values) * count - elapsed)
                safe = max(0.0, min(values) * count - elapsed)
                assert (grant > t + EPS) == (count > 0)
                output.append([seed, r.i, t, r.gpus, rank, count, elapsed, estimate, safe, grant, end])
        table(
            dest / (c.name + '.csv'),
            'seed id arrival gpus order ahead elapsed mean_hint floor_hint grant finish',
            output,
        )
