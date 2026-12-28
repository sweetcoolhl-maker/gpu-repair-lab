"""Reproduce pinned framework tests, paired controls and numeric evidence."""

import argparse
from pathlib import Path
import tempfile
from .fixture import CACHE, HERE, OUT, fixtures, save, tests
from .chain import stages
from .matrix import matrix
from .evidence import public, training


def main():
    if not __debug__:
        raise RuntimeError('Use default assertion mode')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, default=CACHE)
    p.add_argument('--issues', type=Path, help='also verify the pinned public issue bodies')
    p.add_argument(
        '--output', type=Path, help='generate into a separate directory instead of comparing'
    )
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = args.output or Path(tmp)
        folder.mkdir(parents=True, exist_ok=True)
        with fixtures(args.cache) as modules:
            save(folder, 'checks.csv', tests(modules))
            print(len(matrix(modules, folder)), 'control cases')
        if args.issues:
            public(args.issues, folder)
        training(folder)
        stages(folder)
        if not args.output:
            files = list(folder.rglob('*.csv'))
            assert len(files) == (11 if args.issues else 9)
            for f in files:
                rel = f.relative_to(folder)
                expected = (HERE if 'training' in rel.parts else OUT) / rel
                if f.read_bytes() != expected.read_bytes():
                    raise AssertionError(rel)
            print(len(files), 'tables reproduced')


if __name__ == '__main__':
    main()
