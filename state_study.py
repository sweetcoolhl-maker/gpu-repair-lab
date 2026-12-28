"""Reproduce the recovery study in a temporary directory. Never modify the reference evidence."""

import argparse
import csv
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import cpu_summary
import route_audit
import decision
import guard

ROOT = Path(__file__).resolve().parent
REF = ROOT / 'evidence'
REV = '3fca07dad0020c802f4e4bb0fae990a1426f65f8'
SHA = '428a6f914a8c1fa091001a2d4490fb9338325ae4ff3fe289fbdbdf953e5a87bd'
NATIVE = ('gloo', 'late', 'placements', 'routing', 'deletions', 'dcp')


def source_environment(tmp, archive):
    if sys.version_info < (3, 12):
        raise RuntimeError('Use Python 3.12 or later for safe archive extraction')
    if archive is None:
        archive = tmp / 'nvrx.tar.gz'
        url = f'https://codeload.github.com/NVIDIA/nvidia-resiliency-ext/tar.gz/{REV}'
        subprocess.run(
            ['curl', '-fsSL', '--retry', '3', '--max-time', '120', '-o', str(archive), url],
            check=True,
        )
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA:
        raise ValueError('NVRx archive digest mismatch')
    with tarfile.open(archive, 'r:gz') as tg:
        tg.extractall(tmp, filter='data')
    src = tmp / f'nvidia-resiliency-ext-{REV}' / 'src'
    assert (src / 'nvidia_resiliency_ext').is_dir()
    env = dict(os.environ, PYTHONPATH=str(src), PYTHONNOUSERSITE='1')
    env.setdefault('GLOO_SOCKET_IFNAME', 'lo0' if sys.platform == 'darwin' else 'lo')
    return env


def native(tmp, out, archive):
    env = source_environment(tmp, archive)
    subprocess.run(
        [sys.executable, str(ROOT / 'nvrx_probe.py'), str(out)],
        check=True,
        cwd=ROOT,
        env=env,
        timeout=240,
    )
    subprocess.run(
        [sys.executable, str(ROOT / 'dcp_probe.py'), str(out)],
        cwd=ROOT,
        env=env,
        check=True,
        timeout=240,
    )


def rows(out, name):
    with (out / (name + '.csv')).open() as f:
        return list(csv.DictReader(f))


def check(out):
    masks = rows(out, 'placements')
    assert len(masks) == 6400
    assert all(r['first'] == r['scarce'] == r['minimum'] for r in masks)
    print('8 ranks, complete fixed first scarce minimum first_moves scarce_moves moves')
    print(
        *(
            sum(int(r[k] or 0) for r in masks)
            for k in 'global fixed first scarce minimum first_moves scarce_moves moves'.split()
        )
    )
    print('4 ranks, policy, global, reject masks, latest, steps redone')
    for policy in ('fixed', 'preflight', 'match', 'writer'):
        g = [r for r in rows(out, 'gloo') if r['policy'] == policy]
        assert len(g) == 16
        print(
            policy,
            sum(r['found'] == '10' for r in g),
            sum(r['planner_rejecting_ranks'] != '0' for r in g),
            sum(r['loaded'] == '10' for r in g),
            sum(int(r['replay_steps']) for r in g),
        )
    print('12 deletions, reuse, retried, total reads')
    for reuse in ('0', '1'):
        g = [r for r in rows(out, 'deletions') if r['reuse'] == reuse]
        assert len(g) == 12
        print(reuse, sum(r['attempts'] == '2' for r in g), sum(int(r['local_reads']) for r in g))
    print('ages 1,2,3, stress, save regret, global regret, probes, stale wins/ties/losses')
    for r in rows(out, 'decisions'):
        if r['universe'] == 'stress' and r['ages'] == '1-2-3':
            print(
                *(
                    r[k]
                    for k in 'policy save_excess global_excess queries late_win late_tie late_loss'.split()
                )
            )


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--quick', action='store_true', help='read recorded Gloo outcomes, no downloads or torch'
    )
    p.add_argument('--archive', type=Path, help='use this local NVRx source tarball')
    p.add_argument('--output', type=Path, help='keep raw results in a new directory')
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError('Assertions are required. Disable -O')
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        out = args.output or tmp / 'out'
        out.mkdir(parents=True, exist_ok=False)
        if args.quick:
            print('Offline audit. Reusing recorded native outcomes.')
            for name in NATIVE:
                shutil.copyfile(REF / (name + '.csv'), out / (name + '.csv'))
        else:
            native(tmp, out, args.archive)
        route_audit.run(out)
        decision.run(out)
        guard.run(out)
        check(out)
        for name in ('ablation', 'paths', 'validity', 'decisions', 'guard') + (
            () if args.quick else NATIVE
        ):
            f = name + '.csv'
            if (out / f).read_bytes() != (REF / f).read_bytes():
                raise ValueError(f + ' differs from published reference')
            print('reproduced', f)
        for suffix in ('', '2', '3') if args.quick else ('',):
            source = REF if args.quick else out
            print('Timing', ('recorded' if args.quick else 'fresh'), suffix or '1')
            cpu_summary.report(source / f'cpu{suffix}.csv')
            cpu_summary.tax(source / f'tax{suffix}.csv')
        if args.quick:
            print('Exploratory timings before shape/type checks')
            for f in sorted((REF / 'initial').glob('cpu*.csv')):
                print(f.name)
                cpu_summary.report(f)
            cpu_summary.tax(REF / 'initial/tax.csv')


if __name__ == '__main__':
    run()
