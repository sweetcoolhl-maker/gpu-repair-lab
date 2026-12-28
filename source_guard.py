"""Replay two pinned Lightning predicates with local files and fsspec memory://."""

import argparse
import ast
import csv
import hashlib
from pathlib import Path, PurePosixPath
import subprocess
import tempfile
from types import SimpleNamespace
import uuid

import fsspec
from fsspec.core import url_to_fs

REPO = 'https://raw.githubusercontent.com/Lightning-AI/pytorch-lightning'
PINS = {
    'before': (
        '47d7854f47f0b1967e804b393b6db844eae5da6a',
        '416ed3208f3d49962a0008dc7195a39dd56b8cae2c31df3a3d69e45392988d4e',
    ),
    'merged': (
        '3eaae29bf55a756eccabfaf65cc110b9332ca64e',
        '77a17e86b76286deba746256d2d8aa60f871aa9b2998b70e2f1c836928a3e668',
    ),
}
IO_HASH = '8eb580ca7a6d900cefb4d93ef798461696f3c6bac30d5d197c70a94ec385f254'
RESULT = Path(__file__).resolve().parent / 'signals' / 'guard.csv'


def load(cache, version):
    sha, digest = PINS[version]
    env = dict(Path=Path, PurePosixPath=PurePosixPath, _PATH=str, fsspec=fsspec, url_to_fs=url_to_fs)
    for suffix, src, expected, name in (
        ('-io', 'fabric/utilities/cloud_io.py', IO_HASH, '_is_local_file_protocol'),
        ('', 'pytorch/callbacks/model_checkpoint.py', digest, '_should_remove_checkpoint'),
    ):
        path = cache / (sha + suffix + '.py')
        if not path.exists():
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
                    f'{REPO}/{sha}/src/lightning/{src}',
                ]
            )
        else:
            body = path.read_bytes()
        if hashlib.sha256(body).hexdigest() != expected:
            raise ValueError(f'pin mismatch in {src}')
        if not path.exists():
            path.write_bytes(body)
        # Execute only the audited definitions. Avoid importing the trainer stack.
        (fn,) = [
            n for n in ast.walk(ast.parse(body)) if isinstance(n, ast.FunctionDef) and n.name == name
        ]
        exec(compile(ast.Module(body=[fn], type_ignores=[]), src, 'exec'), env)
    return env['_should_remove_checkpoint']


def probe(policy, base, case):
    directory = base + '/active'
    source = directory + '/source'
    old = {
        'explicit_here': source,
        'explicit_elsewhere': base + '/prior/source',
        'other_root': base + '/prior/extra',
        'obsolete': directory + '/expired',
        'same_path': directory + '/latest',
    }[case]
    trainer = SimpleNamespace(ckpt_path=old if case.startswith('explicit') else source)
    manager = SimpleNamespace(dirpath=directory)
    fs, p = url_to_fs(old)
    fs.makedirs(p.rsplit('/', 1)[0], exist_ok=True)
    payload = b'fixture'
    fs.pipe_file(p, payload)
    try:
        remove = policy(manager, trainer, old, directory + '/latest')
        if remove:
            fs.rm(p)
        readable = fs.exists(p) and fs.cat_file(p) == payload
        return [int(remove), int(readable)]
    finally:
        if fs.exists(p):
            fs.rm(p)


def run(cache, out):
    cache.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as local, out.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow('version storage case delete read_after'.split())
        for version in PINS:
            policy = load(cache, version)
            for name, root in [('local', local), ('memory', 'memory://' + uuid.uuid4().hex)]:
                for case in (
                    'explicit_here',
                    'explicit_elsewhere',
                    'other_root',
                    'obsolete',
                    'same_path',
                ):
                    w.writerow([version, name, case, *probe(policy, root, case)])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, default=Path('.lab/plcheck'))
    p.add_argument('--output', type=Path)
    opts = p.parse_args()
    with tempfile.TemporaryDirectory() as t:
        out = opts.output or Path(t) / 'guard.csv'
        run(opts.cache, out)
        if not opts.output:
            if out.read_bytes() != RESULT.read_bytes():
                raise ValueError('guard.csv')
            print('reproduced 20 Lightning predicate cases')
