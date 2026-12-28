"""Replay seven pinned upstream CPU test cases in the source-slice fixture."""

import __future__
import argparse
import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace
import pytest

from inference_evidence import fetch
from .upstream import PINS, bind, routes, sources


def check(cache):
    api = bind(sources(cache, 'patch'), 'patch')
    path = 'tests/workers/rollout/test_llm_server_manager_actor_on_cpu.py'
    commit = PINS['patch'][0]
    test = cache / 'patch' / path
    fetch(
        test,
        f'https://raw.githubusercontent.com/verl-project/verl/{commit}/{path}',
        '6309af172b3bc8e8029f3c566495d23cfbce84993ff599691eecee6ba4aac5f7',
    )
    ordered = 'test_disable_pool_unroutes_then_rejects_then_sleeps'
    sibling = 'test_failed_disable_waits_for_siblings_before_reenabling'
    checkpoint = 'test_checkpoint_release_still_reports_failure_while_a_sibling_is_pending'
    names = {'_ReplicaStub', '_record_pool', ordered, sibling, checkpoint}
    env = dict(
        asyncio=asyncio,
        pytest=pytest,
        SimpleNamespace=SimpleNamespace,
        GlobalRequestLoadBalancer=api.Routes,
    )
    nodes = [x for x in ast.parse(test.read_bytes()).body if getattr(x, 'name', None) in names]
    assert len(nodes) == len(names)
    exec(
        compile(
            ast.Module(nodes, type_ignores=[]), path, 'exec', flags=__future__.annotations.compiler_flag
        ),
        env,
    )

    def fixture():
        m = api.Manager()
        m._next_replica_rank = 0
        m._pools = {}
        m.HYBRID_POOL = 'hybrid'
        m.STANDALONE_POOL = 'standalone'
        m.rollout_config = SimpleNamespace()
        m.global_load_balancer = routes(api, [])
        return m

    with pytest.MonkeyPatch.context() as mp:
        env[ordered](fixture(), mp)
    count = 1
    for name in (sibling, checkpoint):
        (marker,) = env[name].pytestmark
        assert marker.name == 'parametrize'
        for method in marker.args[1]:
            env[name](fixture(), method)
            count += 1
    assert count == 7
    print('passed', count, 'upstream test cases in isolated fixture')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--cache', type=Path, required=True)
    check(p.parse_args().cache)
