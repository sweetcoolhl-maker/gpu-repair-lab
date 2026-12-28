"""Reproduce the online calibration study, comparing every published table by default."""

import argparse
from pathlib import Path
import tempfile
from . import capacity, episodes, switch
from .stream import Monitor
from lending.inputs import sublet, save
import numpy as np
import csv


def validate(cache, out):
    arrays, env, _ = sublet(cache)
    with (out / 'capacity.csv').open() as f:
        lookup = {(r['pool'], r['policy']): r for r in csv.DictReader(f)}
    for name, s in arrays.items():
        mid = len(s) // 2
        monitor = Monitor()
        t = np.arange(mid, len(s) - 6, 6)
        d = env['drops'](s, 30)
        eligible = np.floor(s[t] / 8) * 8
        safe = np.floor((s[t] - d[t]) / 8) * 8
        fast = capacity.margins(s, d, t, full=False)
        issued = []
        for j in range(mid - 1005, len(s) - 6):
            if j < mid or (j - mid) % 6:
                # Update history at every tick. Emission is only needed at offer boundaries.
                monitor.observe(j, float(s[j]), emit=False)
            else:
                issued.append(monitor.observe(j, float(s[j])))
        for policy in issued[0]:
            loans = np.array([r[policy] for r in issued])
            offline = capacity.loan(s[t], fast[policy], 8)
            np.testing.assert_array_equal(loans, offline)
            assert np.all(loans <= eligible)
            ref = lookup[name, policy]
            assert loans.sum() == float(ref['lent']) and (loans > safe).sum() == int(ref['breaches'])
            yield dict(
                pool=name, policy=policy, decisions=len(t), mismatches=int(np.sum(loans != offline))
            )


HERE = Path(__file__).resolve().parent


def run(cache, out):
    out.mkdir(exist_ok=True, parents=True)
    capacity.run(cache, out)
    save(out, 'stream', validate(cache, out))
    switch.run(cache, out)
    episodes.run(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=HERE.parent / '.lab' / 'online' / 'cache')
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
