"""Run pinned upstream control logic without importing the GPU serving stack."""

import argparse
import ast
import asyncio
from contextlib import contextmanager
import csv
from enum import Enum
from hashlib import sha256
from http import HTTPStatus
import logging
from pathlib import Path
import subprocess
import tarfile
import tempfile
from types import SimpleNamespace, ModuleType
from typing import List, Literal, Optional
import unittest
import msgspec

HERE = Path(__file__).resolve().parent
SHA = '8998452f67ffba3496d4330f5c2ab532122fd005'
DIGEST = 'aa4d70a3bbad6da5a0c657f5a459e9ebaafd79a137192b571f0eb45724e04785'
BASE = 'python/sglang/srt/'
IO = BASE + 'managers/io_struct.py'
CTRL = BASE + 'managers/tokenizer_control_mixin.py'
MAN = BASE + 'managers/scheduler_components/checkpoint_manager.py'
TEST = 'test/registered/unit/managers/test_scheduler_checkpoint_manager.py'
WEIGHTS = BASE + 'managers/scheduler_components/weight_updater.py'
GATE = BASE + 'managers/scheduler_components/kv_release_gate.py'
HTTP = BASE + 'entrypoints/http_server.py'
CONSTANTS = BASE + 'constants.py'
CACHE = HERE.parent / '.lab/owner/sg'
OUT = HERE / 'results'


def save(folder, file, rows):
    with (folder / file).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def download(cache):
    archive = cache / 'src.tgz'
    if not archive.is_file():
        cache.mkdir(exist_ok=True, parents=True)
        with tempfile.NamedTemporaryFile(dir=cache) as tmp:
            subprocess.run(
                [
                    'curl',
                    '-fsSL',
                    '--retry',
                    '2',
                    '--proto',
                    '=https',
                    '--proto-redir',
                    '=https',
                    'https://codeload.github.com/sgl-project/sglang/tar.gz/' + SHA,
                    '-o',
                    tmp.name,
                ],
                check=True,
            )
            data = Path(tmp.name).read_bytes()
            if sha256(data).hexdigest() != DIGEST:
                raise ValueError('source digest mismatch')
            archive.write_bytes(data)
    if sha256(archive.read_bytes()).hexdigest() != DIGEST:
        raise ValueError('source digest mismatch')
    return archive


def stage(cache, path):
    with tarfile.open(download(cache)) as t:
        for f in (IO, CTRL, MAN, TEST, HTTP, CONSTANTS, WEIGHTS, GATE):
            member = t.getmember('sglang-' + SHA + '/' + f)
            if not member.isfile():
                raise ValueError(f)
            target = path / f
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(t.extractfile(member).read())


def compile_fixture(root, control):
    """Keep original class/method bodies. Narrow imports and route registration."""
    module = ModuleType('sg_fixture')
    ns = vars(module)
    ns.update(
        asyncio=asyncio,
        Enum=Enum,
        HTTPStatus=HTTPStatus,
        msgspec=msgspec,
        List=List,
        Literal=Literal,
        Optional=Optional,
        logger=logging.getLogger('sg_fixture'),
        ORJSONResponse=lambda **kw: SimpleNamespace(**kw),
        register_cpu_ci=lambda **kw: None,
    )
    ns['logger'].disabled = True

    def run(file, body):
        tree = ast.Module(body=body, type_ignores=[])
        exec(compile(tree, file, 'exec', flags=__import__('__future__').annotations.compiler_flag), ns)

    def nodes(file):
        return ast.parse((root / file).read_text()).body

    run(
        CONSTANTS,
        [
            n
            for n in nodes(CONSTANTS)
            if isinstance(n, ast.Assign)
            and any(getattr(t, 'id', '').startswith('GPU_MEMORY_') for t in n.targets)
        ],
    )
    names = {
        'BaseReq',
        'CheckpointReqType',
        'CheckpointReqInput',
        'CheckpointReqOutput',
        'CheckpointState',
        'ReleaseMemoryOccupationReqInput',
        'ReleaseMemoryOccupationReqOutput',
        'ResumeMemoryOccupationReqInput',
        'ResumeMemoryOccupationReqOutput',
        'ContinueGenerationReqInput',
        'PauseGenerationReqInput',
    }
    run(IO, [n for n in nodes(IO) if isinstance(n, ast.ClassDef) and n.name in names])
    manager = next(
        n for n in nodes(WEIGHTS) if getattr(n, 'name', '') == 'SchedulerWeightUpdaterManager'
    )
    manager.decorator_list = []
    manager.body = [
        n
        for n in manager.body
        if getattr(n, 'name', '') in {'release_memory_occupation', 'resume_memory_occupation'}
    ]
    run(WEIGHTS, [manager])
    run(GATE, [n for n in nodes(GATE) if getattr(n, 'name', '') == 'KVReleaseGate'])
    run(
        MAN,
        [
            n
            for n in nodes(MAN)
            if isinstance(n, ast.ClassDef) and n.name == 'SchedulerCheckpointManager'
        ],
    )
    cls = next(
        n
        for n in ast.parse(control).body
        if isinstance(n, ast.ClassDef) and n.name == 'TokenizerControlMixin'
    )
    cls.body = [
        n
        for n in cls.body
        if getattr(n, 'name', '')
        in {
            '_call_checkpoint',
            'checkpoint_state',
            'checkpoint_prepare',
            'checkpoint_restore',
            '_refuse_continue_during_checkpoint',
        }
    ]
    assert len(cls.body) == 5
    run(CTRL, [cls])
    actions = [
        n
        for n in nodes(HTTP)
        if getattr(n, 'name', '') in {'checkpoint_restore', 'checkpoint_status', '_checkpoint_response'}
    ]
    for n in actions:
        n.decorator_list = []
    run(HTTP, actions)
    run(
        TEST,
        [
            n
            for n in nodes(TEST)
            if not (isinstance(n, ast.ImportFrom) and n.module.startswith('sglang'))
        ],
    )
    return module


@contextmanager
def fixtures(cache):
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        stage(cache, root)
        raw = (root / CTRL).read_text()
        original = compile_fixture(root, raw)
        subprocess.run(['git', 'apply', '--check', str(HERE / 'sglang.patch')], cwd=root, check=True)
        subprocess.run(['git', 'apply', str(HERE / 'sglang.patch')], cwd=root, check=True)
        yield original, compile_fixture(root, raw), compile_fixture(root, (root / CTRL).read_text())


def tests(modules):
    rows = []
    expected = {
        'test_refused_restore_leaves_prepared_dp_rank_alone',
        'test_failed_peer_prevents_partial_restore',
    }
    for label, m in zip(('original', 'stock_new_tests', 'patched'), modules, strict=True):
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(m.TestCheckpointManager)
        failed = set()
        for case in suite:
            result = unittest.TestResult()
            case.run(result)
            if result.errors:
                raise RuntimeError(result.errors)
            if result.failures:
                failed.add(case._testMethodName)
            rows.append(
                dict(
                    arm=label,
                    case=case._testMethodName,
                    outcome='pass' if result.wasSuccessful() else 'fail',
                )
            )
        if failed != (expected if label == 'stock_new_tests' else set()):
            raise AssertionError((label, failed))
        print(label, suite.countTestCases(), 'tests,', len(failed), 'failures')
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--cache', type=Path, default=CACHE)
    with fixtures(p.parse_args().cache) as modules:
        tests(modules)
