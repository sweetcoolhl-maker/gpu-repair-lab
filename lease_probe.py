"""Pinned NVRx CPU/Gloo read exercise. All files are trusted, generated inside the test."""

from datetime import timedelta
import csv
import os
from pathlib import Path
import random
import sys
import tempfile
import time

from nvrx_probe import (
    torch,
    dist,
    mp,
    SAVE,
    SESSION,
    LocalCheckpointManager,
    CliqueReplicationStrategy,
    gather,
    exchange,
    train,
)
from lease_store import Store, identity

CASES = (
    'quiet',
    'partial',
    'promote',
    'new-bad',
    'promote-loss',
    'one',
    'purge',
    'physical',
    'rack',
    'expired',
    'reading',
    'active',
    'two-notices',
    'miss-second',
    'unannounced',
)
RULES = (
    'reader',
    'key',
    'cover',
    'all',
    'copy-key',
    'copy-cover',
    'owner-cover',
    'notice-cover',
    'rolling',
)


def manager(root, pg):
    return LocalCheckpointManager(root, session_id=SESSION, repl_strategy=CliqueReplicationStrategy(pg))


def name(m, step, s):
    return m._local_ckpt_path_from_id((step, s, SESSION))


def trial(rank, pg, root, case, rule):
    # Rank 0 is a replacement. Rank 1 alone holds {0,1}. Both 2 and 3 hold {2,3}.
    m = manager(root / 'local', pg)
    owners = {0: (), 1: (0, 1), 2: (2, 3), 3: (2, 3)}[rank]
    for s in owners:
        m._save(train(s, 10), (10, s, SESSION))
    torch.save(train(rank, 7), root / f'fallback-{rank}.pt')
    assert m.find_latest() == 10
    keep = rule == 'all' or (
        rule not in ('reader', 'notice-cover', 'rolling')
        and (rank == 1 or (rank == 2 and rule.endswith('cover')))
    )
    selected = {(10, s): (p, identity(p)) for s in owners if keep for p in [name(m, 10, s)]}
    if rule == 'owner-cover' and rank >= 2:
        selected = {(10, rank): (name(m, 10, rank), identity(name(m, 10, rank)))}
    copied = rule.startswith('copy')
    st = Store(root / f'pins-{rank}', 1 << 20)
    tok = st.grant(selected, now=0, ttl=10, copy=copied)
    assert (tok is not None) == bool(selected)
    held = st.used

    def notice(removing, clock):
        # The fixture has disjoint removal batches. Only one grant per local worker is needed.
        nonlocal tok, held, selected
        if rule not in ('rolling', 'notice-cover'):
            return
        present = gather([s for s in owners if name(m, 10, s).exists()])
        files = {}
        for s in range(4):
            sources = [i for i, shards in enumerate(present) if s in shards]
            if not sources or (rule == 'rolling' and not set(sources) <= removing):
                continue
            if rank == min(sources, key=lambda r: (r != s, r)):
                p = name(m, 10, s)
                files[10, s] = (p, identity(p))
        if not tok and files:
            selected = files
            tok = st.grant(files, now=clock, ttl=10 - clock)
            assert tok is not None
            held = st.used
        dist.barrier()  # GC must not remove unacknowledged paths while a grant is pending.

    if case in ('promote', 'partial', 'new-bad', 'promote-loss'):
        for s in owners:
            if case != 'partial' or s != 0:
                m._save(train(s, 11), (11, s, SESSION))
        checked = manager(root / 'local', pg).find_latest()
        if case == 'partial':
            assert checked == 10
            m._cleanup_failed_save(11)
        else:
            assert checked == 11
            notice(set(range(4)), 3)
            m._cleanup(11)
            if case == 'new-bad' and rank == 1:
                # New generation alone has lost a shard after the completeness check.
                name(m, 11, 0).unlink()
    if case in ('one', 'expired', 'two-notices', 'miss-second'):
        notice({1}, 3)
    if case in ('purge', 'reading'):
        notice(set(range(4)), 3)
    if case in ('two-notices', 'miss-second'):
        if rank == 1:
            for s in owners:
                name(m, 10, s).unlink()
        dist.barrier()
        if case == 'two-notices':
            notice({2, 3}, 6)
        if rank >= 2:
            for s in owners:
                name(m, 10, s).unlink()
    if (
        (case in ('unannounced', 'one', 'expired') and rank == 1)
        or case in ('purge', 'reading')
        or (case in ('physical', 'promote-loss') and rank == 1)
        or case == 'rack'
    ):
        for s in owners:
            for step in (10, 11):
                name(m, step, s).unlink(missing_ok=True)
        # Domain-loss injection removes local aliases too. The independent copy survives.
        if case in ('physical', 'promote-loss', 'rack') and not copied:
            st.close(tok)
    dist.barrier()
    view = manager(root / 'ready', pg)
    size = blocks = extra = 0
    with st.read(tok, 10 if case == 'expired' else 9) as aliases:
        if case == 'reading':
            st.expire(10)
            assert st.used == held
        view._ensure_dir()
        for k, p in aliases.items():
            raw = name(m, *k)
            if not raw.exists() or not os.path.samefile(p, raw):
                size += p.stat().st_size
                blocks += p.stat().st_blocks * 512
                extra += 1
        # At open every policy acquires the same short-lived reader view.
        for s in owners:
            for step in (10, 11):
                raw = name(m, step, s)
                src = raw if raw.exists() else aliases.get((step, s))
                if src is not None:
                    os.link(src, name(view, step, s))
        if case == 'active':
            # All arms already have a reader reference when the names disappear.
            for s in owners:
                name(m, 10, s).unlink()
        step = view.find_latest()
        if step == -1:
            step = 7
            value = torch.load(root / f'fallback-{rank}.pt', weights_only=True)
            sends = 0
        else:
            plan = view.repl_strategy.retrieve_plan(
                view.globally_available_ids, [(step, rank, SESSION)]
            )
            value, sends = exchange(plan, view, rank, pg)
        assert torch.equal(value, train(rank, step))
        assert torch.equal(train(rank, 12, value), train(rank, 12))
        assert len(set(gather(step))) == 1
        for s in owners:
            for v in (10, 11):
                name(view, v, s).unlink(missing_ok=True)
    st.close(tok)
    assert st.used == 0 and not st.live
    totals = [sum(col) for col in zip(*gather((len(selected), extra, sends, held, size, blocks)))]
    return [case, rule, step, 12 - step, *totals]


def run_rank(rank, base):
    torch.set_num_threads(1)
    base = Path(base)
    dist.init_process_group(
        'gloo',
        init_method=(base / 'init').as_uri(),
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=90),
    )
    try:
        for members in SAVE:
            group = dist.new_group(list(members), backend='gloo')
            if rank in members:
                pg = group
        rows = []
        for case in CASES:
            for rule in RULES:
                root = base / f'{case}-{rule}'
                root.mkdir(exist_ok=True)
                rows.append(trial(rank, pg, root, case, rule))
        if rank == 0:
            for suffix, k in [('native', 7), ('blocks', 10)]:
                with (base / (suffix + '.csv')).open('w', newline='') as f:
                    w = csv.writer(f, lineterminator='\n')
                    w.writerow(
                        'case policy loaded replay reserved_files additional_files sends reserved_bytes additional_bytes allocated_bytes'.split()[
                            :k
                        ]
                    )
                    w.writerows(row[:k] for row in rows)
    finally:
        dist.destroy_process_group()


def clocks(out):
    # Local critical path of acquiring + verifying + closing a file view, no training clock.
    with tempfile.TemporaryDirectory() as d, (out / 'clocks.csv').open('w', newline='') as f:
        root = Path(d)
        st = Store(root / 'pins', 64 << 20)
        w = csv.writer(f, lineterminator='\n')
        w.writerow('bytes_per_file block position policy files acquire_ns read_ns release_ns'.split())
        rng = random.Random(553)
        for n in (12288, 3145728):
            files = {}
            for i in range(6):
                p = root / f'{i}'
                p.write_bytes(os.urandom(n))
                files[(10, i)] = (p, identity(p))
            import hashlib

            want = {i: hashlib.sha256(p.read_bytes()).digest() for (_, i), (p, _) in files.items()}
            for b in range(-1, 16):
                order = list(RULES[:6])
                rng.shuffle(order)
                for j, policy in enumerate(order + order[::-1]):
                    k = {
                        'reader': 0,
                        'key': 2,
                        'cover': 4,
                        'all': 6,
                        'copy-key': 2,
                        'copy-cover': 4,
                        'owner-cover': 4,
                    }[policy]
                    t = time.perf_counter_ns()
                    token = st.grant(dict(list(files.items())[:k]), 0, 10, policy.startswith('copy'))
                    a = time.perf_counter_ns()
                    with st.read(token, 1) as v:
                        for i in range(4):
                            assert (
                                hashlib.sha256(v.get((10, i), files[(10, i)][0]).read_bytes()).digest()
                                == want[i]
                            )
                    m = time.perf_counter_ns()
                    st.close(token)
                    end = time.perf_counter_ns()
                    assert not st.used
                    if b >= 0:
                        w.writerow([n, b, j, policy, k, a - t, m - a, end - m])


if __name__ == '__main__':
    out = Path(sys.argv[1])
    with tempfile.TemporaryDirectory() as root:
        mp.spawn(run_rank, args=(root,), nprocs=4, join=True)
        for f in ('native.csv', 'blocks.csv'):
            (out / f).write_bytes((Path(root) / f).read_bytes())
    clocks(out)
