#!/usr/bin/env python3
"""Local CPU DDP handback test. Run on Linux or macOS with a fresh working directory."""
import argparse
from contextlib import contextmanager
import datetime
import fcntl
import hashlib
import json
import mmap
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import tempfile
import time

LOCK, FREE = fcntl.LOCK_EX | fcntl.LOCK_NB, fcntl.LOCK_UN
POLICIES = ("wait_all", "prefetch", "local")
SCENARIOS = ("hot_equal", "hot_late", "restore_equal", "restore_late",
             "denied", "residual", "lost", "veto")
SUCCESS = set(SCENARIOS[:4])
NS = 1_000_000
clock = time.monotonic_ns


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def sleep_until(deadline):
    delay = deadline - clock()
    if delay > 0:
        time.sleep(delay / 1e9)


def slot(config, rank):
    return config["base"] / f"slot-{rank}"


def init_model(torch, width):
    torch.manual_seed(1307)
    return torch.nn.Linear(width, width, bias=False)


def objective(torch, model, rank, n, width):
    # Distinct, disjoint columns avoid reduction-order differences in the CPU oracle.
    x = torch.zeros(4, width)
    x[:, rank::n] = 0.25
    return (model(x) - float(rank + 1)).square().mean()


def load_verified(torch, config):
    state = torch.load(config["checkpoint"], map_location="cpu", weights_only=True)
    if digest(state["weight"].numpy()) != config["initial"]:
        raise RuntimeError("Checkpoint content changed")
    return state


def lender(config, rank, link, gate, start, signals, flags):
    n = config["world"]
    initial = (config["base"] / "initial.bin").read_bytes()
    blank = bytes(len(initial))
    with slot(config, rank).open("r+b") as file, mmap.mmap(file.fileno(), 0) as buf:
        while True:
            task = link.recv()
            if task is None:
                return
            scenario, _ = task
            fcntl.flock(file, LOCK)
            # The loan preserves the model for hot cases. It overwrites it otherwise.
            buf[:len(initial)] = initial if scenario.startswith("hot") else blank
            buf[-1] = 1
            link.send("ready")
            gate.wait()
            last = rank == n - 1
            lag = config["lag"] if last and (scenario.endswith("late") or scenario == "denied") else 0
            sleep_until(start.value + lag * NS)
            blocked = last and scenario in ("denied", "residual")
            if not blocked:
                buf[-1] = 0
                fcntl.flock(file, FREE)
            released_at = clock() if not blocked else None
            if not (last and scenario == "lost"):
                flags[rank] = -1 if last and scenario == "denied" else 1
                signals[rank].set()
            # A residual holder remains active even though it reported release.
            if link.recv() != "finish":
                raise RuntimeError("Bad lender command")
            if blocked:
                buf[-1] = 0
                fcntl.flock(file, FREE)
            link.send(released_at)


def trainer(config, rank, link, gate, start, signals, flags):
    import torch
    import torch.distributed as dist
    torch.set_num_threads(1)
    n, width = config["world"], config["width"]
    store = dist.FileStore(str(config["base"] / "store"), n)
    dist.init_process_group("gloo", rank=rank, world_size=n, store=store,
                            timeout=datetime.timedelta(seconds=45))
    with slot(config, rank).open("r+b") as file:
        buf = mmap.mmap(file.fileno(), 0)
        fcntl.flock(file, LOCK)
        model = init_model(torch, width)
        backed = torch.frombuffer(buf, dtype=torch.float32, count=width * width).view(width, width)
        backed.copy_(model.weight.detach())
        model.weight = torch.nn.Parameter(backed)
        ddp = torch.nn.parallel.DistributedDataParallel(model)
        optimizer = torch.optim.SGD(ddp.parameters(), lr=0.04)
        calls = [0]

        def counted(_optimizer, _args, _kwargs):
            calls[0] += 1

        optimizer.register_step_post_hook(counted)
        blank = bytes(width * width * 4)
        if model.weight.data_ptr() != backed.data_ptr():
            raise RuntimeError("Parameters must use the leased mapping")
        fcntl.flock(file, FREE)

        def vote(ok):
            ballot = torch.tensor(int(ok), dtype=torch.int32)
            dist.all_reduce(ballot, op=dist.ReduceOp.MIN)
            return bool(ballot.item())

        link.send("boot")
        while True:
            task = link.recv()
            if task is None:
                break
            scenario, policy = task
            restore = not scenario.startswith("hot")
            state = None
            optimizer.zero_grad(set_to_none=True)
            calls[0] = 0
            before = clock()
            if restore and policy in ("prefetch", "prefetch_vote", "local"):
                # An equally generous, fully staged host-side copy for both contenders.
                state = load_verified(torch, config)
            prefetch_ns = clock() - before if state is not None else 0
            link.send("ready")
            gate.wait()
            deadline = start.value + config["deadline"] * NS
            reason = "ok"
            watched = (rank,) if policy in ("local", "prefetch_vote") else range(n)
            for i in watched:
                if not signals[i].wait(max(0.0, (deadline - clock()) / 1e9)):
                    reason = "no_report"
                    break
                if flags[i] != 1:
                    reason = "refused"
                    break
            # Alternative all-clear baseline. Everyone observes its own signal and
            # the Gloo vote replaces waiting on a shared last event.
            if policy == "prefetch_vote" and not vote(reason == "ok") and reason == "ok":
                reason = "peer_unavailable"
            lock_at = ready_at = None
            if reason == "ok":
                try:
                    fcntl.flock(file, LOCK)
                    lock_at = clock()
                except BlockingIOError:
                    reason = "busy"
            if lock_at is not None:
                if buf[-1] != 0:
                    raise RuntimeError("Loan holder still active")
                if restore:
                    if state is None:
                        state = load_verified(torch, config)
                    model.load_state_dict(state, strict=True)
                ready_at = clock()
            prepared = vote(ready_at is not None)
            group_at = clock()
            backward = False
            commit = False
            if prepared:
                loss = objective(torch, ddp, rank, n, width)
                loss.backward()  # DDP gradient synchronization
                backward = True
                veto = scenario == "veto" and rank == n - 1
                commit = vote(not veto)
                if commit:
                    optimizer.step()
                    dist.barrier()
            done_at = clock()
            if calls[0] != int(commit):
                raise RuntimeError("Observed optimizer call count differs from the decision")
            if lock_at is not None:
                # The optimizer is plain SGD without momentum. A failed restore
                # returns the lender's blank working area, with no model commit.
                if not commit and restore:
                    buf[:len(blank)] = blank
                fcntl.flock(file, FREE)
            unlock_at = clock()
            state = None
            link.send(dict(rank=rank, reason=reason, backward=backward, step=bool(calls[0]),
                           prefetch_ns=prefetch_ns, lock_at=lock_at, ready_at=ready_at,
                           group_at=group_at, done_at=done_at, unlock_at=unlock_at))
        dist.destroy_process_group()


def oracle(config):
    import torch
    torch.set_num_threads(1)
    model = init_model(torch, config["width"])
    weight = model.weight.detach().numpy()
    config["initial"] = digest(weight)
    config["checkpoint"] = config["base"] / "model.pt"
    torch.save(model.state_dict(), config["checkpoint"])
    (config["base"] / "initial.bin").write_bytes(weight.tobytes())
    config["blank"] = digest(bytes(weight.nbytes))
    # Compute the same step once in a single process without DDP or the lease protocol.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.04)
    n = config["world"]
    for i in range(n):
        (objective(torch, model, i, n, config["width"]) / n).backward()
    optimizer.step()
    config["updated"] = digest(model.weight.detach().numpy())
    if config["updated"] in (config["initial"], config["blank"]):
        raise RuntimeError("Invalid training oracle")
    config["torch"] = str(torch.__version__)


def receive(link):
    if not link.poll(100):
        raise TimeoutError("Child process did not respond")
    return link.recv()


@contextmanager
def launch(config):
    ctx = mp.get_context("spawn")
    n = config["world"]
    for rank in range(n):
        with slot(config, rank).open("wb") as f:
            f.truncate(config["width"] ** 2 * 4 + 1)
    gate = ctx.Event()
    start = ctx.Value("q", 0)
    signals = [ctx.Event() for _ in range(n)]
    flags = ctx.Array("i", n)
    links, children = [], []
    try:
        for kind in (trainer, lender):
            for rank in range(n):
                parent, child = ctx.Pipe()
                process = ctx.Process(target=kind, args=(config, rank, child, gate, start, signals, flags))
                process.start()
                child.close()
                links.append(parent)
                children.append(process)
        for link in links[:n]:
            if receive(link) != "boot":
                raise RuntimeError("DDP failed to boot")
        yield links, gate, start, signals, flags
        for link in links:
            link.send(None)
        for child in children:
            child.join(20)
            if child.exitcode != 0:
                raise RuntimeError(f"Bad child exit {child.exitcode}")
    finally:
        for child in children:
            if child.is_alive():
                child.kill()
            child.join()
        for link in links:
            link.close()


def trial(config, context, task, repeat, ordinal):
    n = config["world"]
    links, gate, start, signals, flags = context
    scenario, policy = task
    gate.clear()
    for i in range(n):
        signals[i].clear()
        flags[i] = 0
    for link in links:
        link.send(task)
    for link in links:
        if receive(link) != "ready":
            raise RuntimeError("A participant was not ready")
    start.value = clock()
    gate.set()
    rows = [receive(link) for link in links[:n]]
    for link in links[n:]:
        link.send("finish")
    releases = [receive(link) for link in links[n:]]
    success = scenario in SUCCESS
    expected = config["updated"] if success else config["blank"]
    observed = []
    for i, r in enumerate(rows):
        if r["step"] != success or r["backward"] != (success or scenario == "veto"):
            raise RuntimeError(f"Unexpected decision {task} {rows}")
        if r["lock_at"] is not None and (releases[i] is None or r["lock_at"] < releases[i]):
            raise RuntimeError("A training lease overlapped an active borrower")
        with slot(config, i).open("r+b") as f:
            fcntl.flock(f, LOCK)
            with mmap.mmap(f.fileno(), 0) as data:
                if data[-1] != 0:
                    raise RuntimeError("Loan marker remained")
                observed.append(digest(memoryview(data)[:-1]))
            fcntl.flock(f, FREE)
        if observed[-1] != expected:
            raise RuntimeError(f"Wrong model digest after {task}: {observed[-1]} != {expected}")
    if scenario in ("lost", "residual", "denied"):
        required = dict(lost="no_report", residual="busy", denied="refused")[scenario]
        if rows[-1]["reason"] != required:
            raise RuntimeError("Failure injection did not fire")
    for row in rows:
        row["release_at"] = releases[row["rank"]]
        for key in list(row):
            if key.endswith("_at") and row[key] is not None:
                row[key] -= start.value
    held = [r for r in rows if r["lock_at"] is not None]
    last_release = max(r["release_at"] for r in rows) if success else None
    return dict(world=n, width=config["width"], torch=config["torch"], repeat=repeat, ordinal=ordinal,
                scenario=scenario, policy=policy, injected_lag_ms=config["lag"] if
                scenario.endswith("late") or scenario == "denied" else 0, report_timeout_ms=config["deadline"],
                updated_sha256=config["updated"], expected_sha256=expected, slot_sha256=observed,
                success=success, ranks=rows,
                first_step_ms=max(r["done_at"] for r in rows)/NS if success else None,
                post_last_release_ms=(max(r["done_at"] for r in rows)-last_release)/NS if success else None,
                last_release_ms=last_release/NS if success else None,
                prefetch_max_ms=max(r["prefetch_ns"] for r in rows)/NS,
                all_prepared_ms=max(r["group_at"] for r in rows)/NS if success else None,
                held_before_vote_rank_ms=sum(r["group_at"] - r["lock_at"] for r in held)/NS,
                ready_wait_rank_ms=sum(r["group_at"] - r["ready_at"] for r in held)/NS,
                total_held_rank_ms=sum(r["unlock_at"] - r["lock_at"] for r in held)/NS,
                finish_ms=max(r["unlock_at"] for r in rows)/NS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--lag", type=int, default=40)
    parser.add_argument("--deadline", type=int, default=125)
    parser.add_argument("--seed", type=int, default=19705)
    parser.add_argument("--output", type=Path, default=Path("trials.jsonl"))
    parser.add_argument("--add-vote", action="store_true")
    args = parser.parse_args()
    policies = POLICIES + (("prefetch_vote",) if args.add_vote else ())
    os.environ.update(GLOO_SOCKET_IFNAME="lo0" if sys.platform == "darwin" else "lo",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if args.deadline <= args.lag or args.lag < 0 or args.repeats < 1:
        parser.error("Require 0 <= lag < deadline and positive repeats")
    with args.output.open("w") as out:
        for n in args.worlds:
            with tempfile.TemporaryDirectory() as tmp:
                config = dict(base=Path(tmp), world=n, width=args.width, lag=args.lag, deadline=args.deadline)
                oracle(config)
                rng = random.Random(args.seed + n)
                with launch(config) as context:
                    for repeat in range(-1, args.repeats):
                        order = [(scenario, policy) for scenario in SCENARIOS for policy in policies]
                        rng.shuffle(order)
                        if repeat == -1:
                            order = [("restore_equal", policy) for policy in policies]
                        for ordinal, task in enumerate(order):
                            row = trial(config, context, task, repeat, ordinal)
                            if repeat >= 0:
                                out.write(json.dumps(row, separators=(",", ":")) + "\n")
                        out.flush()
                        print("world", n, "repeat", repeat, flush=True)


if __name__ == "__main__":
    main()
