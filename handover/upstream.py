"""Load selected, digest-pinned production methods without GPU dependencies."""

import logging
import ast
import asyncio
from contextvars import ContextVar
from hashlib import sha256
import subprocess
from types import SimpleNamespace as NS
from typing import Any

FILES = ('llm_server.py', 'replica.py', 'vllm/vllm_async_server.py', 'router.py')
PINS = {
    'base': (
        '3cdcb2e40651f37034a983d16bf958845811e3bb',
        'c55a29fc293c104884123a7c8d2eb17d058f30d7d5d612140d4899366bf82bf7',
        '8877de7c0f15d06e5ae564d204de6a9f1887a0be490b60132cb5d3396a50649f',
        '591c223b26526d01519bb79c59a413266cb7f7d8c1214bea5097f80aaf13f881',
        'e6caf097cb6d2efdb88d1d55c773446cb0c00ac7d39dee26a81657258feb3261',
    ),
    'patch': (
        '00ef3b92bcb0709c7147feb3e9d2dda6dd5439da',
        '86d16cc9eab88461ee20b1309aabe096c2d6bb688c43ec3871317b4f5794fcb4',
        '778996f773f3b8f4d8c8b6017f32bfbf262ec665c1e753dab542276308c8a581',
        '85a5f349443fab95eabd2de2a109af0a89267744f08015e2f1ac59b703ad4c91',
        'e6caf097cb6d2efdb88d1d55c773446cb0c00ac7d39dee26a81657258feb3261',
    ),
}


def sources(cache, version):
    commit, *hashes = PINS[version]
    result = []
    if len(FILES) != len(hashes):
        raise ValueError('file count')
    for path, digest in zip(FILES, hashes):
        relative = 'verl/workers/rollout/' + path
        file = cache / version / relative
        if not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    'curl',
                    '--proto',
                    '=https',
                    '--proto-redir',
                    '=https',
                    '-fsSL',
                    '--retry',
                    '2',
                    f'https://raw.githubusercontent.com/verl-project/verl/{commit}/{relative}',
                    '-o',
                    str(file),
                ],
                check=True,
            )
        data = file.read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(path)
        result.append(data)
    return result


def bind(data, version):
    trees = []
    if len(data) != len(FILES):
        raise ValueError('source count')
    for digest, body in zip(PINS[version][1:], data):
        if sha256(body).hexdigest() != digest:
            raise ValueError('unverified source')
        trees.append(ast.parse(body))
    env = dict(
        asyncio=asyncio,
        Any=Any,
        logger=logging.getLogger('handover'),
        RolloutPool=lambda **kwargs: NS(transition_lock=asyncio.Lock(), **kwargs),
        _disabling_pool=ContextVar('disabling_pool', default=False),
        RolloutMode=NS(HYBRID=1, COLOCATED=2, STANDALONE=3),
    )

    def methods(index, owner, names):
        group = trees[index].body
        if owner:
            group = next(
                cls for cls in group if isinstance(cls, ast.ClassDef) and cls.name == owner
            ).body
        result = {}
        for name in names.split():
            (fn,) = [
                fn
                for fn in group
                if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn.name == name
            ]
            fn.decorator_list = []
            # Keep the original body. Strip the tracing wrapper and postpone type resolution.
            import __future__

            exec(
                compile(
                    ast.Module(body=[fn], type_ignores=[]),
                    FILES[index],
                    'exec',
                    flags=__future__.annotations.compiler_flag,
                ),
                env,
            )
            result[name] = env[name]
        return result

    names = 'finish_replicas_after_drain'
    if version == 'patch':
        names += ' wait_for_replica_tasks gather_server_calls disable_replicas'
    methods(1, None, names)
    mgr = methods(
        0,
        'LLMServerManager',
        '_pool _call_pool disable_pool enable_pool wake_up_pool release_kv_cache_pool _register_pool',
    )
    base = methods(1, 'RolloutReplica', 'wake_up drain_requests sleep_engines abort_all_requests')
    dp = methods(2, 'vLLMReplica', 'drain_requests disconnect_kv_transfer_peers abort_all_requests')
    server = methods(
        2, 'vLLMHttpServer', 'sleep _engine_sleep wake_up _get_wake_up_tags _reset_prefix_cache'
    )
    route = methods(
        3, 'GlobalRequestLoadBalancer', 'get_all_servers add_servers remove_servers get_inflight_count'
    )
    return NS(
        Routes=type('Routes', (), route),
        Manager=type('Manager', (), mgr),
        Replica=type('Replica', (), base),
        DP=type('DP', (), dict(base, **dp)),
        Server=type('Endpoint', (), server),
    )


def routes(api, handles):
    bal = api.Routes()
    bal._inflight_requests = {}
    bal._servers = {}
    bal.add_servers(dict(enumerate(handles)))
    return bal


def manager(api, handles, layout):
    mgr = api.Manager()
    replicas = []
    for group in [handles] if layout == 'nested' else [[h] for h in handles]:
        r = api.Replica() if layout == 'nested' else api.DP()
        r.servers = group
        r._is_ascend_platform = lambda: False
        replicas.append(r)
    mgr._pools = {
        'x': NS(
            replicas=replicas,
            server_handles=handles,
            server_addresses=list(range(len(handles))),
            transition_lock=asyncio.Lock(),
        )
    }
    mgr._pool_lock = asyncio.Lock()
    mgr.global_load_balancer = routes(api, handles)
    return mgr
