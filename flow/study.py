"""Reproduce public run comparisons and controlled handoffs. Compare published bytes by default."""

import argparse
from pathlib import Path
import tempfile
from .observed import get_runs
from .simulation import replay

HERE = Path(__file__).resolve().parent


def run(cache, out):
    if not __debug__:
        raise SystemExit("enable invariant checks by running without -O")
    out.mkdir(exist_ok=True, parents=True)
    get_runs(cache, out)
    replay(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=HERE.parent / '.lab/flow/cache')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.out:
        run(args.cache, args.out)
        return
    with tempfile.TemporaryDirectory() as folder:
        result = Path(folder)
        run(args.cache, result)
        expected = HERE / 'results'
        if {f.name for f in result.glob('*.csv')} != {f.name for f in expected.glob('*.csv')}:
            raise SystemExit('table set changed')
        for f in sorted(result.glob('*.csv')):
            data = f.read_bytes()
            if data != (expected / f.name).read_bytes():
                raise SystemExit('mismatch ' + f.name)
            print('verified', f.name, len(data.splitlines()) - 1)


if __name__ == '__main__':
    main()
