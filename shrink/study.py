"""Regenerate the shrink study and compare published tables. No engine installation required."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from . import measure, supply, upstream

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def run(cache, out):
    if not __debug__:
        raise SystemExit("run without -O to enable invariant checks")
    out.mkdir(exist_ok=True, parents=True)
    weights, common = supply.build(cache, out)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for f in [ROOT / 'inference/engine/data.go', *(HERE / 'engine').glob('*.go')]:
            shutil.copyfile(f, folder / f.name)
        env = dict(os.environ, GO111MODULE='off')
        for cmd in [
            ['go', 'test', '-count=1', '.'],
            ['go', 'vet', '.'],
            ['go', 'build', '-o', 'replay', '.'],
            [str(folder / 'replay'), str(ROOT / 'inference'), str(folder)],
        ]:
            subprocess.run(cmd, env=env, cwd=folder, check=True)
        measure.run(weights, common, folder / 'paths.csv', out)
        upstream.check(cache, folder, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=ROOT / '.lab/shrink/cache')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.out:
        run(args.cache, args.out)
        return
    with tempfile.TemporaryDirectory() as folder:
        result = Path(folder)
        run(args.cache, result)
        expected = HERE / 'results'
        if {p.name for p in result.glob('*.csv')} != {p.name for p in expected.glob('*.csv')}:
            raise SystemExit('table set changed')
        for f in sorted(result.glob('*.csv')):
            data = f.read_bytes()
            if data != (expected / f.name).read_bytes():
                raise SystemExit('mismatch ' + f.name)
            print('verified', f.name, len(data.splitlines()) - 1)


if __name__ == '__main__':
    main()
