"""Run on CPU with pinned NVRx on PYTHONPATH. Only deserialize this run's own tensors."""

import csv
import pickle
import hashlib
import time
import random
from datetime import timedelta
from pathlib import Path
import tempfile
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from nvidia_resiliency_ext.checkpointing.local.ckpt_managers.local_manager import (
    LocalCheckpointManager,
)
from nvidia_resiliency_ext.checkpointing.local.replication.group_utils import (
    GroupWrapper,
    parse_group_sequence,
)
from nvidia_resiliency_ext.checkpointing.local.replication.strategies import (
    CliqueReplicationStrategy,
    NoReplicasAvailableError,
)
from placement import choose, options, translated, enumerate_cases, domains

SAVE = [(0, 1), (2, 3)]
READ = [(0, 2), (1, 3)]
SESSION = 'probe'


# Momentum and weights at step 10, detached from device-specific containers.
def train(rank, step, initial=None):
    if initial is None:
        w = torch.arange(1024, dtype=torch.float32) / 1024 + rank
        m = torch.zeros_like(w)
        start = 0
    else:
        w, m = initial[1:].unbind()
        start = int(initial[0, 0])
    for _ in range(start, step):
        m = 0.9 * m + (w - (rank + 1))
        w = w - 0.01 * m
    return torch.stack((torch.full_like(w, float(step)), w, m))


def gather(x):
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, x)
    return values


def exchange(plan, manager, rank, group, staged=None, width=1024):
    # CPU transport adapter. Upstream execute_plan explicitly moves tensors to CUDA.
    value = None
    transfers = 0
    for e in plan.entries:
        if e.sender == rank:
            state = manager._load(e.id_) if staged is None else staged[e.id_]
            if rank == e.receiver:
                value = state
            else:
                dist.send(state, dst=e.receiver, group=group)
                transfers += 1
        elif e.receiver == rank:
            value = torch.empty((3, width))
            dist.recv(value, src=e.sender, group=group)
    assert value is not None
    return value, transfers


def digest(x):
    if (
        not isinstance(x, torch.Tensor)
        or x.layout != torch.strided
        or x.device.type != "cpu"
        or not x.is_contiguous()
        or x.dtype != torch.float32
        or x.requires_grad
    ):
        return None
    return tuple(x.shape), hashlib.sha256(x.numpy().tobytes()).hexdigest()


def exclude(candidates, fail):
    for holder, entries in enumerate(fail):
        for ck in entries:
            candidates[holder].remove(ck)


def stage(m, plan, selected, expected, reuse):
    """Do not enter point-to-point transfer until every planned sender agrees."""
    from nvidia_resiliency_ext.checkpointing.local.ckpt_managers.base_manager import (
        CheckpointingException,
    )

    if not reuse:
        selected.clear()
    required = plan.required_ids()
    for key in set(selected) - required:
        del selected[key]
    reads = 0
    bad = []
    for ck in sorted(required):
        if ck in selected:
            continue
        reads += 1
        try:
            data = m._load(ck)
        except (CheckpointingException, EOFError, OSError, pickle.UnpicklingError, RuntimeError):
            bad.append(ck)
            continue
        if expected is not None and (ck != (10, ck[1], SESSION) or digest(data) != expected[ck[1]]):
            bad.append(ck)
            continue
        selected[ck] = data
    return gather(bad), reads


def measure(rank, work):
    rows = []
    order = random.Random(653)
    for width in (1024, 262144):

        def fixture(i):
            return train(i, 10).repeat(1, width // 1024)

        expected = [digest(fixture(i)) for i in range(4)]
        for fault in ('clean', 'gone'):
            m = LocalCheckpointManager(
                work / f'bench-{width}-{fault}',
                session_id=SESSION,
                repl_strategy=CliqueReplicationStrategy(dist.group.WORLD),
            )
            if rank:
                for i in range(4):
                    m._save(fixture(i), (10, i, SESSION))
            assert m.find_latest() == 10
            if fault == 'gone':
                sid = (10, 0, SESSION)
                p = m.repl_strategy.retrieve_plan(m.globally_available_ids, [(10, rank, SESSION)])
                if rank == next(e.sender for e in p.entries if e.id_ == sid):
                    m._local_ckpt_path_from_id(sid).unlink()
            for block in range(-1, 24):
                first = order.randrange(2)
                for rep in (0, 1):
                    for pos in (0, 1):
                        reuse = bool(first ^ rep ^ pos)
                        selected = {}
                        reads = 0
                        dist.barrier()
                        start = time.perf_counter_ns()
                        candidates = [list(z) for z in m.globally_available_ids]
                        for turn in range(2):
                            plan = m.repl_strategy.retrieve_plan(candidates, [(10, rank, SESSION)])
                            bad, count = stage(m, plan, selected, expected, reuse)
                            reads += count
                            if not any(bad):
                                break
                            exclude(candidates, bad)
                        assert not any(bad)
                        v, _ = exchange(plan, m, rank, dist.group.WORLD, selected, width)
                        dist.barrier()
                        elapsed = max(gather(time.perf_counter_ns() - start))
                        assert torch.equal(v, fixture(rank))
                        total = sum(gather(reads))
                        assert total == (4 if fault == 'clean' else (5 if reuse else 8))
                        if block >= 0:
                            rows.append(
                                (width * 12, fault, block, rep, pos, int(reuse), total, elapsed)
                            )
    if rank == 0:
        with (work / 'cpu.csv').open('w', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow('bytes fault block rep position reuse local_reads nanoseconds'.split())
            w.writerows(rows)


def late_reads(rank, work):
    # This world is a single valid 4-way clique. Holders 1,2,3 have all shards.
    # Source 0's primary is absent. Only copies of shard 0 are faulted.
    from nvidia_resiliency_ext.checkpointing.local.ckpt_managers.base_manager import (
        CheckpointingException,
    )

    sid = (10, 0, SESSION)
    expected = [digest(train(i, 10)) for i in range(4)]  # trusted commit manifest in this fixture
    output = []
    for fault in (
        'clean',
        'gone',
        'wrong-step',
        'silent',
        'wrong-shape',
        'wrong-dtype',
        'truncated',
        'two-gone',
        'all-gone',
    ):
        for method in ('abort', 'retry-all', 'reuse', 'two-retries'):
            m = LocalCheckpointManager(
                work / f'{fault}-{method}',
                session_id=SESSION,
                repl_strategy=CliqueReplicationStrategy(dist.group.WORLD),
            )
            if rank:
                for owner in range(4):
                    m._save(train(owner, 10), (10, owner, SESSION))
            assert m.find_latest() == 10
            candidates = [list(z) for z in m.globally_available_ids]
            selected = {}
            reads = 0
            attempts = 0
            budget = {'abort': 1, 'retry-all': 2, 'reuse': 2, 'two-retries': 3}[method]
            success = False
            for turn in range(budget):
                try:
                    plan = m.repl_strategy.retrieve_plan(candidates, [(10, rank, SESSION)])
                except NoReplicasAvailableError:
                    break
                attempts += 1
                source = next(e.sender for e in plan.entries if e.id_ == sid)
                if turn == 0 and fault != 'clean':
                    # Fail after the same visibility snapshot and plan in every arm.
                    other = max(i for i in (1, 2, 3) if i != source)
                    target = (
                        rank == source
                        or (fault == 'two-gone' and rank == other)
                        or (fault == 'all-gone' and rank != 0)
                    )
                    if target:
                        m._local_ckpt_path_from_id(sid).unlink()
                        if fault == 'wrong-shape':
                            m._save(train(0, 10).reshape(1024, 3), sid)
                        if fault == 'wrong-dtype':
                            m._save(train(0, 10).view(torch.int32), sid)
                        if fault == 'truncated':
                            m._save(train(0, 10), sid)
                            with m._local_ckpt_path_from_id(sid).open('r+b') as f:
                                f.truncate(19)
                        if fault == 'wrong-step':
                            m._save(train(0, 9), sid)
                        if fault == 'silent':
                            x = train(0, 10)
                            x[2, 7] += 1  # same shape and step, altered momentum
                            m._save(x, sid)
                fail, count = stage(
                    m, plan, selected, expected, method == 'reuse' or method == 'two-retries'
                )
                reads += count
                if not any(fail):
                    success = True
                    break
                exclude(candidates, fail)
            minimum_attempts = {'clean': 1, 'two-gone': 3, 'all-gone': 4}.get(fault, 2)
            assert success == (budget >= minimum_attempts)
            if success:
                value, _ = exchange(plan, m, rank, dist.group.WORLD, selected)
                step = 10
            else:
                value = torch.load(work / f'durable-{rank}.pt', weights_only=True)
                step = 7
            assert torch.equal(value, train(rank, step))
            assert torch.equal(train(rank, 11, value), train(rank, 11))
            assert len(set(gather(step))) == 1
            output.append((fault, method, attempts, sum(gather(reads)), step, 10 - step))
    if rank == 0:
        with (work / 'late.csv').open('w', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow('fault policy attempts local_read_attempts step replay_steps'.split())
            w.writerows(output)


def controls(rank, work):
    all_rows = []
    for holder in (1, 2, 3):
        for shard in range(4):
            root = work / f'drop-{holder}-{shard}'
            m = LocalCheckpointManager(
                root, session_id=SESSION, repl_strategy=CliqueReplicationStrategy(dist.group.WORLD)
            )
            expected = [digest(train(i, 10)) for i in range(4)]
            if rank:
                for i in range(4):
                    m._save(train(i, 10), (10, i, SESSION))
            assert m.find_latest() == 10
            for reuse in (False, True):
                reads = 0
                candidates = [list(z) for z in m.globally_available_ids]
                selected = {}
                for turn in range(2):
                    plan = m.repl_strategy.retrieve_plan(candidates, [(10, rank, SESSION)])
                    if not reuse and turn == 0 and rank == holder:
                        m._local_ckpt_path_from_id((10, shard, SESSION)).unlink()
                    bad, count = stage(m, plan, selected, expected, reuse)
                    reads += count
                    if not any(bad):
                        break
                    exclude(candidates, bad)
                assert not any(bad)
                v, _ = exchange(plan, m, rank, dist.group.WORLD, selected)
                assert torch.equal(train(rank, 11, v), train(rank, 11))
                total = sum(gather(reads))
                all_rows.append((holder, shard, int(reuse), turn + 1, total))
    if rank == 0:
        with (work / 'deletions.csv').open('w', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow('holder shard reuse attempts local_reads'.split())
            w.writerows(all_rows)
    rows = []
    for width in (1024, 262144):
        m = LocalCheckpointManager(
            work / f'clean-{width}',
            session_id=SESSION,
            repl_strategy=CliqueReplicationStrategy(dist.group.WORLD),
        )
        fixtures = [train(i, 10).repeat(1, width // 1024) for i in range(4)]
        expected = list(map(digest, fixtures))
        if rank:
            for i, x in enumerate(fixtures):
                m._save(x, (10, i, SESSION))
        assert m.find_latest() == 10
        for block in range(-1, 12):
            methods = ['plain', 'gate', 'verified']
            order = methods[block % 3 :] + methods[: block % 3]
            for pos, method in enumerate(order + order[::-1]):
                selected = {}
                dist.barrier()
                start = time.perf_counter_ns()
                plan = m.repl_strategy.retrieve_plan(m.globally_available_ids, [(10, rank, SESSION)])
                if method == 'plain':
                    selected = {ck: m._load(ck) for ck in sorted(plan.required_ids())}
                else:
                    bad, _ = stage(
                        m, plan, selected, expected if method == 'verified' else None, True
                    )
                    assert not any(bad)
                value, _ = exchange(plan, m, rank, dist.group.WORLD, selected, width)
                dist.barrier()
                elapsed = max(gather(time.perf_counter_ns() - start))
                assert torch.equal(value, fixtures[rank])
                if block >= 0:
                    rows.append((width * 12, block, pos, method, elapsed))
    if rank == 0:
        with (work / 'tax.csv').open('w', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow('bytes block position method nanoseconds'.split())
            w.writerows(rows)


def run_rank(rank, work):
    torch.set_num_threads(1)
    work = Path(work)
    dist.init_process_group(
        'gloo',
        init_method=(work / 'init').as_uri(),
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=60),
    )
    groups = {}
    for parts in (SAVE, READ):
        for members in parts:
            g = dist.new_group(list(members), backend='gloo')
            if rank in members:
                groups[tuple(parts)] = g
    output = []
    try:
        # Logical holder IDs remain fixed. Only empty replacement workers can change roles.
        for loss in range(16):
            lost = {r for r in range(4) if loss >> r & 1}
            root = work / str(loss)
            writer = LocalCheckpointManager(root, session_id=SESSION)
            if rank not in lost:
                for owner in domains(SAVE)[rank]:
                    writer._save(train(owner, 10), (10, owner, SESSION))
            torch.save(train(rank, 7), work / f'durable-{rank}.pt')
            dist.barrier()

            def open_checkpoint(parts):
                group = groups[tuple(parts)]
                strategy = CliqueReplicationStrategy(group)
                m = LocalCheckpointManager(root, session_id=SESSION, repl_strategy=strategy)
                latest = m.find_latest()
                return group, strategy, m, latest

            group, strategy, m, latest = open_checkpoint(READ)
            ids = m.globally_available_ids
            inv = [{r for step, r, s in found if s == SESSION and step == 10} for found in ids]
            edges = options(READ, inv, lost)
            assert (latest == 10) == (len(set().union(*inv)) == 4)
            for method in ('fixed', 'preflight', 'match', 'writer'):
                if method == 'writer':
                    group, strategy, m, latest = open_checkpoint(SAVE)
                    route = tuple(range(4)) if latest == 10 else None
                elif method == 'match':
                    route = choose(edges)
                    if route:
                        group, strategy, m, latest = open_checkpoint(translated(READ, route))
                elif method == 'preflight':
                    route = choose(edges, 'fixed')
                else:
                    route = tuple(range(4)) if latest == 10 else None
                rejected = False
                plan = None
                if route:
                    try:
                        plan = strategy.retrieve_plan(m.globally_available_ids, [(10, rank, SESSION)])
                    except NoReplicasAvailableError:
                        rejected = True
                # Global agreement before any sends. Upstream planning error is observed,
                # fallback and the agreement barrier belong to this test harness.
                failures = sum(gather(rejected))
                if method != 'fixed':
                    assert failures == 0
                if route and not failures:
                    state, transfers = exchange(plan, m, rank, group)
                    step = 10
                else:
                    state = torch.load(work / f'durable-{rank}.pt', weights_only=True)
                    step = 7
                    transfers = 0
                assert torch.equal(train(rank, 11, state), train(rank, 11))
                assert torch.equal(state, train(rank, step))
                sent = sum(gather(transfers))
                assert len(set(gather(step))) == 1
                output.append((loss, method, latest, failures, step, 10 - step, sent))
        late_reads(rank, work)
        measure(rank, work)
        controls(rank, work)
        if rank == 0:
            with (work / 'gloo.csv').open('w', newline='') as f:
                w = csv.writer(f, lineterminator='\n')
                w.writerow(
                    'mask policy found planner_rejecting_ranks loaded replay_steps transfers'.split()
                )
                w.writerows(output)
    finally:
        dist.destroy_process_group()


def routing(path):
    # Only object gathering is replaced by recorded one-ID requests.
    class Requests(GroupWrapper):
        def __init__(self, ranks):
            self.members = ranks

        @property
        def ranks(self):
            return self.members

        def all_gather_object(self, wanted):
            return [[(10, r, SESSION)] for r in self.members]

    with path.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(
            'factor lost_hosts rule transfers max_sender max_receiver equal_rate_bound'.split()
        )
        for factor in (2, 3, 4):
            parts = parse_group_sequence(8, factor, 8 * factor)
            for lost in range(1, factor):
                available = {
                    r: [] if r // 8 < lost else [(10, j, SESSION) for j in group]
                    for group in parts
                    for r in group
                }
                for method in ('upstream', 'stripe', 'least'):
                    src = [0] * factor
                    dst = [0] * factor
                    for group in parts:
                        plan = CliqueReplicationStrategy(Requests(group)).retrieve_plan(
                            available, [(10, group[0], SESSION)]
                        )
                        for e in plan.entries:
                            if e.sender == e.receiver:
                                continue
                            choices = [r for r in group if e.id_ in available[r]]
                            if method == 'stripe':
                                sender = choices[(e.receiver % 8 + e.receiver // 8) % len(choices)]
                            elif method == 'least':
                                sender = min(choices, key=lambda r: (src[r // 8], r))
                            else:
                                sender = e.sender
                            assert sender in choices
                            src[sender // 8] += 1
                            dst[e.receiver // 8] += 1
                    assert sum(src) == sum(dst) == 8 * lost
                    w.writerow(
                        [factor, lost, method, sum(src), max(src), max(dst), max(max(src), max(dst))]
                    )


def main(out):
    enumerate_cases(parse_group_sequence, out / 'placements.csv')
    routing(out / 'routing.csv')
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(run_rank, args=(d,), nprocs=4, join=True)
        for name in ('cpu.csv', 'late.csv', 'gloo.csv', 'tax.csv', 'deletions.csv'):
            (out / name).write_bytes((Path(d) / name).read_bytes())
    with (out / 'gloo.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 64
    print('Gloo: eligible masks, masks with plan errors, latest loads, repeated steps')
    for method in ('fixed', 'preflight', 'match', 'writer'):
        q = [r for r in rows if r['policy'] == method]
        print(
            method,
            sum(int(r['found']) == 10 for r in q),
            sum(int(r['planner_rejecting_ranks']) > 0 for r in q),
            sum(int(r['loaded']) == 10 for r in q),
            sum(int(r['replay_steps']) for r in q),
        )


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
