"""Run the second study. Only public inputs and the Python standard library."""

import csv
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from statistics import mean
from collections import defaultdict

import retry_audit
import reclaim

ROOT = Path(__file__).resolve().parent
PHILLY = 'https://media.githubusercontent.com/media/msr-fiddle/philly-traces/29a1b87fa2d9ed80b83c9e3a37f3a88d382b031d/trace-data.tar.gz'
SOURCE = 'https://codeload.github.com/hkust-adsl/kubernetes-scheduler-simulator/tar.gz/8f3d6417353c5083c6d56617f255fadd8dc306bc'
DATA = 'https://raw.githubusercontent.com/alibaba/clusterdata/3858992ca41bf92082e6d6522ddf0bebd14e838b/cluster-trace-gpu-v2023/csv/'
PINS = {
    'src.tgz': 'cb365f95464499b10cf01c5248352bf6cc17dfc96df1360c238ed72407d067a7',
    'openb_node_list_gpu_node.csv': '2beca64b4d3dfa342036a34b56a495c6cef9225db836c81f541282cb1df320b5',
    'openb_pod_list_default.csv': '1ee7ed79c27a3b0861cda8ddba86a004c6aba904caafa329a76ae93ca63834a8',
    'openb_pod_list_gpuspec33.csv': 'eca4f746db1e5b25864ad021b55ece3943e101a3ebd4574d09dcb95c46117652',
    'philly.tgz': '2037ccf63a725a02be718b0e1aeee6142c90b7f62d0d849295120e9f6ba13d2c',
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def fetch(cache, name):
    path = cache / name
    if not path.exists():
        url = {'src.tgz': SOURCE, 'philly.tgz': PHILLY}.get(name, DATA + name)
        tmp = cache / (name + '.part')
        subprocess.run(['curl', '-fsSL', '--retry', '3', url, '-o', tmp], check=True)
        if sha(tmp) != PINS[name]:
            raise ValueError(name)
        tmp.replace(path)
    if sha(path) != PINS[name]:
        raise ValueError(name)
    return path


def philly(cache, out):
    if not all((cache / n).exists() for n in retry_audit.HASH):
        with tarfile.open(fetch(cache, 'philly.tgz'), 'r|gz') as archive:
            for member in archive:
                n = member.name.split('/')[-1]
                if n in retry_audit.HASH and member.isfile():
                    body = archive.extractfile(member).read()
                    if hashlib.sha256(body).hexdigest() != retry_audit.HASH[n]:
                        raise ValueError(n)
                    (cache / n).write_bytes(body)
    samples, alternate = retry_audit.audit(cache, out)
    reclaim.control(alternate)
    evaluate(samples, out)


def evaluate(samples, out):
    reclaim.run(samples, out)
    reclaim.locality(samples, out)
    reclaim.perturb(samples, out)


def openb(cache, out):
    for name in PINS:
        if name != 'philly.tgz':
            fetch(cache, name)
    src = out / 'simulator'
    src.mkdir()
    subprocess.run(['tar', '-xzf', cache / 'src.tgz', '-C', src, '--strip-components=1'], check=True)
    plugin = 'pkg/simulator/plugin'
    for n in ('repair', 'challenge', 'oracle', 'drift'):
        shutil.copy(ROOT / (n + '_test.go'), src / plugin)
    env = dict(
        os.environ,
        GOWORK='off',
        CGO_ENABLED='0',
        GOPROXY='off',
        GOFLAGS='',
        OPENB=str(cache),
        DRIFT=str(out / 'drift.csv'),
    )
    result = subprocess.run(
        [
            'go',
            'test',
            '-p',
            '5',
            '-mod=vendor',
            '-vet=off',
            '-buildvcs=false',
            '-v',
            '-count=1',
            '-run',
            '^TestDrift',
            './' + plugin,
        ],
        cwd=src,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
    )
    if result.returncode:
        print(result.stdout)
        result.check_returncode()
    for n in ('Drift', 'DriftSafety', 'DriftFence'):
        assert '--- PASS: Test' + n + ' ' in result.stdout
    summarize(out / 'drift.csv')


def summarize(path):
    groups = defaultdict(dict)
    with path.open() as f:
        for r in csv.DictReader(f):
            key = tuple(r.pop(k) for k in ('event', 'trace', 'layout', 'seed'))
            name = r.pop('method')
            assert name not in groups[key]
            groups[key][name] = {k: int(v) for k, v in r.items()}
    assert len(groups) == 2432
    with (ROOT / 'validation.csv').open() as f:
        for row in csv.DictReader(f):
            if row['method'] == 'hybrid':
                z = groups[row['order'], 'gpuspec33', row['layout'], row['seed']]['card']
                assert all(
                    z[k] == int(row[v])
                    for k, v in [
                        ('initial', 'initial'),
                        ('jobs', 'jobs'),
                        ('final', 'final'),
                        ('area', 'post_milli'),
                        ('wait', 'post_jobs'),
                    ]
                )
    for g in groups.values():
        assert set(g) == {'host', 'bfd', 'card', 'card-bfd', 'atomic'}
        for k in ('initial', 'displaced', 'jobs', 'changed', 'occupied'):
            assert len({z[k] for z in g.values()}) == 1
        for z in g.values():
            assert 0 <= z['final'] <= z['initial'] <= z['displaced']
            assert z['final'] * 8 <= z['area'] <= z['initial'] * 8
    print(
        'OpenB cases, active, cases with residue (host/card/bfd/card-bfd/atomic), mean final milli for bfd ALL cases'
    )
    for event in sorted(set(k[0] for k in groups)):
        rows = [g for k, g in groups.items() if k[0] == event]
        print(
            event,
            len(rows),
            sum(bool(g['host']['initial']) for g in rows),
            *(
                sum(bool(g[m]['final']) for g in rows)
                for m in ('host', 'card', 'bfd', 'card-bfd', 'atomic')
            ),
            round(mean(g['bfd']['final'] for g in rows), 3)
        )
    for label, fn in [
        ('old', lambda s: s < 500),
        ('stress', lambda s: s >= 500),
        ('all', lambda s: True),
    ]:
        rows = [
            g for k, g in groups.items() if fn(int(k[3])) and (label != 'stress' or '-' not in k[0])
        ]
        print(
            label, 'W/T/L and mean delta (final milli, area milli-waves, late pods), lower is better'
        )
        for m, b in [('card', 'host'), ('card-bfd', 'bfd'), ('atomic', 'bfd'), ('bfd', 'host')]:
            for field in ('final', 'area', 'late'):
                d = [g[m][field] - g[b][field] for g in rows]
                print(
                    m,
                    b,
                    field,
                    sum(v < 0 for v in d),
                    d.count(0),
                    sum(v > 0 for v in d),
                    round(mean(d), 4),
                )
        for c in (0, 38):
            # W=30 seconds per step. Unfinished work is censored, so only compare
            # cells with both policies clearing the same full pending population.
            d = []
            for g in rows:
                a, b = g['atomic'], g['bfd']
                if a['initial'] and not a['final'] and not b['final']:
                    d.append(
                        (30 * (a['area'] - b['area']) - c * (a['local'] - b['local'])) / a['initial']
                    )
            print(
                'atomic vs bfd, reload advantage, paired complete cases, mean GPU-weighted seconds',
                c,
                len(d),
                round(mean(d), 6),
            )
    for k, g in groups.items():
        if g['atomic']['final'] != g['bfd']['final']:
            print('exception', *k, 'atomic/bfd', g['atomic']['final'], g['bfd']['final'])


def main():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', choices=['openb', 'philly', 'both', 'quick'], default='both')
    parser.add_argument('--cache', type=Path, default=ROOT / '.lab')
    args = parser.parse_args()
    cache = args.cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    (ROOT / '.lab').mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=ROOT / '.lab'))
    print('Local outputs:', out, file=sys.stderr)
    if args.only == 'quick':
        with (ROOT / 'ages.csv').open() as f:
            samples = [tuple(map(int, row)) for row in list(csv.reader(f))[1:]]
        evaluate(samples, out)
    if args.only in ('openb', 'both'):
        openb(cache, out)
    if args.only in ('philly', 'both'):
        philly(cache, out)
    expected = {}
    for line in (ROOT / 'FOLLOWUP_RESULTS.txt').read_text().splitlines():
        if line.endswith('.csv') and len(line.split()[0]) == 64:
            digest, name = line.split()
            expected[name] = digest
    files = sorted(out.glob('*.csv'))
    assert len(files) == dict(quick=3, openb=1, philly=5, both=6)[args.only]
    for path in files:
        actual = sha(path)
        print(actual, path.name)
        if expected.get(path.name) != actual:
            raise ValueError('Replay mismatch for ' + path.name)


if __name__ == '__main__':
    main()
