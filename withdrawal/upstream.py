"""Select original Python modules from one verified upstream commit."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import importlib
import os
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / '.lab/withdraw/cache'
SHA = 'd904f5439aa9f7607710e1a4eda6577629945376'
DIGEST = '6f7b54720348f5758041de931b718fce635507c79788e1e6dc8a45bc6f684f10'
MODULES = ['sglang/' + k + '.py' for k in ('drain', 'engine_routes', 'drain_controls', 'shutdown')]
TESTS = ['sglang/tests/test_worker_drain' + k + '.py' for k in ('', '_controls', '_shutdown')]
SHIM = """# Only the type annotation and the exception imported by this fixture.
class DistributedRuntime:
    pass

class WorkerDraining(Exception):
    pass
"""


def stage(cache, dest):
    folder = dest / 'dynamo'
    archive = cache / 'dynamo.tgz'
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
                    'https://codeload.github.com/ai-dynamo/dynamo/tar.gz/' + SHA,
                    '-o',
                    tmp.name,
                ],
                check=True,
            )
            if sha256(Path(tmp.name).read_bytes()).hexdigest() != DIGEST:
                raise ValueError("archive mismatch")
            archive.write_bytes(Path(tmp.name).read_bytes())
    if sha256(archive.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("archive mismatch")
    with tarfile.open(archive) as tar:
        for f in MODULES + TESTS + ['common/utils/graceful_shutdown.py', 'health_check.py']:
            base = 'lib/bindings/python/src/' if f == 'health_check.py' else 'components/src/'
            member = tar.getmember('dynamo-' + SHA + '/' + base + 'dynamo/' + f)
            assert member.isfile()
            target = folder / f
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(tar.extractfile(member).read())
    (folder / '__init__.py').touch()
    (folder / '_core.py').write_text(SHIM)
    return folder


@contextmanager
def load(cache=CACHE):
    if 'dynamo' in sys.modules:
        raise RuntimeError("use a fresh interpreter without dynamo imported")
    with tempfile.TemporaryDirectory() as temp:
        stage(cache, Path(temp))
        sys.path.insert(0, temp)
        try:
            yield importlib.import_module("dynamo.sglang.drain")
        finally:
            sys.path.remove(temp)
            for name in list(sys.modules):
                if name == 'dynamo' or name.startswith('dynamo.'):
                    del sys.modules[name]


def run_tests(cache):
    with tempfile.TemporaryDirectory() as t:
        folder = stage(cache, Path(t))
        env = dict(os.environ, PYTHONPATH=t, PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
        for key in ('DYN_GRACEFUL_SHUTDOWN_GRACE_PERIOD_SECS', 'PYTEST_ADDOPTS'):
            env.pop(key, None)
        subprocess.run(
            [
                sys.executable,
                '-m',
                'pytest',
                '-p',
                'pytest_asyncio.plugin',
                '-q',
                '-p',
                'no:cacheprovider',
                '-o',
                'asyncio_default_fixture_loop_scope=function',
                '--disable-warnings',
                *[str(folder / f) for f in TESTS],
            ],
            cwd=t,
            env=env,
            check=True,
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=CACHE)
    run_tests(parser.parse_args().cache)
