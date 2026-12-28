"""One CPU chain from Dynamo WorkerDrain to a synchronized PyTorch step."""
import argparse
import asyncio
import fcntl
import json
import mmap
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import tempfile
from unittest.mock import patch

from withdrawal.adapter import Endpoint, make, tokens
from withdrawal.upstream import SHA, load
from . import owner_step as owner
from .owner_step import clock, trainer as run_trainer

SCENARIOS = ("restore_equal", "restore_late", "residual", "lost", "stale", "veto")
POLICIES = ("prefetch", "prefetch_vote", "local")
EVENTS = ("admitted", "withdrawn", "refused_new", "stream_closed", "pending_seen",
          "drained", "cleared", "actual_unlock", "reported", "accepted",
          "stale_rejected", "forward", "optimizer_start", "optimizer_end")


def mark(config, rank, name):
    events = config["events"][name]
    if events[rank]:
        raise RuntimeError(f"Duplicate event: {name}")
    now = clock()
    events[rank] = now
    return now


class Receipt:
    """Replace the wait operation, retaining the trainer's exact acquisition and vote path."""

    def __init__(self, config, rank, member, event):
        self.config, self.rank, self.member, self.event = config, rank, member, event

    def wait(self, timeout):
        if not self.event.wait(timeout):
            return False
        valid = self.config["issued"][self.member] == self.config["epoch"].value
        if not valid:
            mark(self.config, self.rank, "stale_rejected")
            return False
        if self.member == self.rank:
            mark(self.config, self.rank, "accepted")
        return True


def trainer(config, rank, link, gate, start, signals, flags):
    import torch
    from torch.nn.modules.module import register_module_forward_pre_hook
    from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook

    def forward(module, inputs):
        if isinstance(module, torch.nn.parallel.DistributedDataParallel):
            mark(config, rank, "forward")

    def before_step(*args):
        mark(config, rank, "optimizer_start")

    def after_step(*args):
        mark(config, rank, "optimizer_end")

    hooks = [register_module_forward_pre_hook(forward), register_optimizer_step_pre_hook(before_step),
             register_optimizer_step_post_hook(after_step)]
    protected = [Receipt(config, rank, i, e) for i, e in enumerate(signals)]
    try:
        run_trainer(config, rank, link, gate, start, protected, flags)
    finally:
        for hook in hooks:
            hook.remove()


async def borrow(module, config, rank, link, gate, start, signals, flags):
    size = config["width"] ** 2 * 4
    kv, blank = bytes([165]) * size, bytes(size)
    last = rank == config["world"] - 1
    with owner.slot(config, rank).open("r+b") as file, mmap.mmap(file.fileno(), 0) as buf:
        while True:
            task = link.recv()
            if task is None:
                return
            case, _ = task
            epoch = config["epoch"].value
            fcntl.flock(file, owner.LOCK)
            buf[:size], buf[-1] = kv, 1
            endpoint = Endpoint()
            worker = make(module, 0, endpoint)
            handler = worker.wrap(tokens)
            stream = handler({})
            if await anext(stream) != 1:
                raise RuntimeError("Missing initial token")
            endpoint.streams = endpoint.pending = 1
            mark(config, rank, "admitted")
            link.send("ready")
            gate.wait()
            status = await worker.drain({})
            if endpoint.listed or status["reason"] != "dynamo_inflight" or status["accepting_requests"]:
                raise RuntimeError("Inflight stream was not fenced")
            mark(config, rank, "withdrawn")
            try:
                await anext(handler({}))
            except module.WorkerDraining:
                mark(config, rank, "refused_new")
            else:
                raise RuntimeError("New work admitted after drain")
            if await anext(stream) != 2:
                raise RuntimeError("Outstanding stream failed to finish")
            await stream.aclose()
            endpoint.streams -= 1
            mark(config, rank, "stream_closed")
            if (await worker.status({}))["reason"] != "sglang_inflight":
                raise RuntimeError("Pending engine work was ignored")
            mark(config, rank, "pending_seen")
            endpoint.pending -= 1
            status = await worker.status({})
            if status["state"] != "drained" or status["accepting_requests"]:
                raise RuntimeError("Unexpected drain state")
            mark(config, rank, "drained")

            # Simulated KV contents occupy the same file region as the training parameters.
            if last and case == "restore_late":
                await asyncio.sleep(config["lag"] / 1000)
            buf[:size] = blank
            mark(config, rank, "cleared")
            residual = last and case == "residual"
            if not residual:
                buf[-1] = 0
                fcntl.flock(file, owner.FREE)
                released = mark(config, rank, "actual_unlock")
            else:
                released = None
            missing = last and case == "lost"
            stale = missing and config["stale"].value
            if not missing or stale:
                # A positive status can be stale or false. It never grants the actual lease.
                flags[rank] = 1
                config["issued"][rank] = epoch - 1 if stale else epoch
                mark(config, rank, "reported")
                signals[rank].set()
            if link.recv() != "finish":
                raise RuntimeError("Bad lender command")
            if residual:
                buf[-1] = 0
                fcntl.flock(file, owner.FREE)
                mark(config, rank, "actual_unlock")
            link.send(released)


def lender(*args):
    with load() as module:
        asyncio.run(borrow(module, *args))


def run_case(config, context, case, policy, repeat, ordinal):
    config["epoch"].value += 1
    epoch = config["epoch"].value
    config["stale"].value = case == "stale"
    for i in range(config["world"]):
        config["issued"][i] = 0
        for stamps in config["events"].values():
            stamps[i] = 0
    # An obsolete report is treated by the unchanged training code as no valid report.
    task = ("lost" if case == "stale" else case, policy)
    row = owner.trial(config, context, task, repeat, ordinal)
    row.update(epoch=epoch, scenario=case, dynamo_sha=SHA)
    start = context[2].value
    for rank, data in enumerate(row["ranks"]):
        data["receipt_epoch"] = config["issued"][rank] or None
        for event, stamps in config["events"].items():
            data[event + "_at"] = stamps[rank] - start if stamps[rank] else None
    validate(row)
    return row


def validate(row):
    case, n, ranks = row["scenario"], row["world"], row["ranks"]
    assert row["dynamo_sha"] == SHA and case in SCENARIOS and row["policy"] in POLICIES
    assert len(ranks) == n and n in (2, 4)
    assert row["width"] == 1024 and row["report_timeout_ms"] == 125
    assert row["injected_lag_ms"] == (40 if case == "restore_late" else 0)
    offset = 0 if row["repeat"] < 0 else len(POLICIES) * (1 + row["repeat"] * len(SCENARIOS))
    assert row["epoch"] == 1 + offset + row["ordinal"]
    assert 0 <= row["ordinal"] < len(SCENARIOS) * len(POLICIES)
    success = case in ("restore_equal", "restore_late")
    train = success or case == "veto"
    assert row["success"] == success
    blank = owner.digest(bytes(row["width"] ** 2 * 4))
    assert len(row["updated_sha256"]) == 64 and row["updated_sha256"] != blank
    expected = row["updated_sha256"] if success else blank
    assert row["slot_sha256"] == [expected] * n and row["expected_sha256"] == expected
    for i, r in enumerate(ranks):
        last = i == n - 1
        assert r["rank"] == i and r["step"] == success and r["backward"] == train
        assert r["admitted_at"] <= 0 <= r["withdrawn_at"] <= r["refused_new_at"]
        assert r["refused_new_at"] <= r["stream_closed_at"] <= r["pending_seen_at"]
        assert r["pending_seen_at"] <= r["drained_at"] <= r["cleared_at"] <= r["actual_unlock_at"]
        assert r["group_at"] <= r["done_at"] <= r["unlock_at"]
        if last and case == "restore_late":
            assert r["cleared_at"] - r["drained_at"] >= 40 * owner.NS
        if case != "stale":
            assert r["stale_rejected_at"] is None
        if last and case == "residual":
            assert r["reason"] == "busy" and r["release_at"] is None
            assert r["cleared_at"] <= r["reported_at"] <= r["accepted_at"] <= r["group_at"]
            assert r["actual_unlock_at"] >= max(x["unlock_at"] for x in ranks)
            assert r["lock_at"] is None
        else:
            assert r["release_at"] == r["actual_unlock_at"]
            if r["reported_at"] is not None:
                assert r["actual_unlock_at"] <= r["reported_at"]
        if last and case in ("lost", "stale"):
            assert r["receipt_epoch"] == (None if case == "lost" else row["epoch"] - 1)
            assert r["accepted_at"] is None and r["reason"] == "no_report"
            assert r["lock_at"] is None
            if case == "stale":
                assert r["reported_at"] <= r["stale_rejected_at"] <= r["group_at"]
            else:
                assert r["reported_at"] is None
        else:
            assert r["receipt_epoch"] == row["epoch"]
            assert r["reported_at"] <= r["accepted_at"] <= r["group_at"]
        if r["lock_at"] is not None:
            assert r["reported_at"] <= r["accepted_at"] <= r["lock_at"] <= r["ready_at"] <= r["group_at"]
            assert r["actual_unlock_at"] <= r["lock_at"] and r["reason"] == "ok"
            if row["policy"] != "local":
                assert all(x["reported_at"] is not None and x["reported_at"] <= r["lock_at"]
                           and x["receipt_epoch"] == row["epoch"] for x in ranks)
        else:
            assert r["ready_at"] is None
        if train:
            assert r["group_at"] <= r["forward_at"] <= r["done_at"]
            assert r["forward_at"] >= max(x["ready_at"] for x in ranks)
        else:
            assert r["forward_at"] is None
        if success:
            assert max(x["forward_at"] for x in ranks) <= r["optimizer_start_at"]
            assert r["optimizer_start_at"] <= r["optimizer_end_at"] <= r["done_at"]
        else:
            assert r["optimizer_start_at"] is None and r["optimizer_end_at"] is None
    if success:
        assert row["first_step_ms"] == max(r["done_at"] for r in ranks) / owner.NS
        assert min(r["done_at"] for r in ranks) >= max(r["optimizer_end_at"] for r in ranks)
    else:
        assert row["first_step_ms"] is None


def suite(path, repeats):
    os.environ.update(GLOO_SOCKET_IFNAME="lo0" if sys.platform == "darwin" else "lo",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    ctx = mp.get_context("spawn")
    with path.open("w") as output:
        for n in (2, 4):
            with tempfile.TemporaryDirectory() as temp:
                config = dict(world=n, base=Path(temp), width=1024, lag=40, deadline=125,
                              epoch=ctx.Value("q", 0), stale=ctx.Value("i", 0),
                              issued=ctx.Array("q", n),
                              events={k: ctx.Array("q", n, lock=False) for k in EVENTS})
                owner.oracle(config)
                rng = random.Random(19705 + n)
                with patch.object(owner, "lender", lender), patch.object(owner, "trainer", trainer), \
                        owner.launch(config) as context:
                    for rep in range(-1, repeats):
                        cases = [(case, p) for case in SCENARIOS for p in POLICIES]
                        rng.shuffle(cases)
                        if rep < 0:
                            cases = [("restore_equal", p) for p in POLICIES]
                        for ordinal, (case, policy) in enumerate(cases):
                            row = run_case(config, context, case, policy, rep, ordinal)
                            if rep >= 0:
                                output.write(json.dumps(row, separators=(",", ":")) + "\n")
                        output.flush()


def audit(path, repeats):
    seen = set()
    count = 0
    epochs, digests = set(), {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            validate(row)
            key = (row["world"], row["scenario"], row["policy"], row["repeat"])
            assert key not in seen
            seen.add(key)
            epoch = row["world"], row["epoch"]
            assert epoch not in epochs
            epochs.add(epoch)
            assert digests.setdefault(row["world"], row["updated_sha256"]) == row["updated_sha256"]
            count += row["success"]
    assert seen == {(n, s, p, i) for n in (2, 4) for s in SCENARIOS
                    for p in POLICIES for i in range(repeats)}
    print("Verified", len(seen), "groups,", count, "steps,", len(seen) - count, "rollbacks")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without Python -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("bridge.jsonl"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if not args.verify_only:
        suite(args.output, args.repeats)
    audit(args.output, args.repeats)
