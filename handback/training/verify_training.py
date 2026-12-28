#!/usr/bin/env python3
"""Offline validation and descriptive summaries. Uses only the Python standard library."""
import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import statistics

SCENARIOS = ("hot_equal", "hot_late", "restore_equal", "restore_late",
             "denied", "residual", "lost", "veto")
POLICIES = ("wait_all", "prefetch", "local")
NS = 1_000_000


@lru_cache
def blank(width):
    return hashlib.sha256(bytes(4 * width ** 2)).hexdigest()


def validate(row):
    world, scenario, policy = row["world"], row["scenario"], row["policy"]
    assert scenario in SCENARIOS and policy in POLICIES + ("prefetch_vote",)
    assert row["world"] in (2, 4) and row["width"] == 1024
    assert row["injected_lag_ms"] == (40 if scenario in {"hot_late", "restore_late", "denied"} else 0)
    assert row["report_timeout_ms"] == 125
    ranks = row["ranks"]
    assert [r["rank"] for r in ranks] == list(range(world))
    success = scenario in SCENARIOS[:4]
    assert row["success"] == success
    initial_blank = blank(row["width"])
    assert row["updated_sha256"] != initial_blank and len(row["updated_sha256"]) == 64
    expected = row["updated_sha256"] if success else initial_blank
    assert row["expected_sha256"] == expected and row["slot_sha256"] == [expected] * world
    acquired = []
    for rank, r in enumerate(ranks):
        assert r["step"] == success
        assert r["backward"] == (success or scenario == "veto")
        assert r["group_at"] <= r["done_at"] <= r["unlock_at"]
        prefetch = policy != "wait_all" and not scenario.startswith("hot")
        assert (r["prefetch_ns"] > 0) == prefetch
        last = rank == world - 1
        assert (r["release_at"] is None) == (last and scenario in ("denied", "residual"))
        reason = "ok"
        if scenario in ("lost", "denied") and (last or policy != "local"):
            reason = "no_report" if scenario == "lost" else "refused"
            if not last and policy == "prefetch_vote":
                reason = "peer_unavailable"
        elif last and scenario == "residual":
            reason = "busy"
        assert r["reason"] == reason
        if reason == "ok":
            assert 0 <= r["release_at"] <= r["lock_at"] <= r["ready_at"] <= r["group_at"]
            if policy != "local":
                assert r["lock_at"] >= max(x["release_at"] or 0 for x in ranks)
            acquired.append(r)
        else:
            assert r["lock_at"] is None and r["ready_at"] is None
    last_ready = max((r["ready_at"] for r in acquired), default=0)
    assert min(r["group_at"] for r in ranks) >= last_ready
    metric = {
        "prefetch_max_ms": max(r["prefetch_ns"] for r in ranks),
        "finish_ms": max(r["unlock_at"] for r in ranks),
        "held_before_vote_rank_ms": sum(r["group_at"] - r["lock_at"] for r in acquired),
        "ready_wait_rank_ms": sum(r["group_at"] - r["ready_at"] for r in acquired),
        "total_held_rank_ms": sum(r["unlock_at"] - r["lock_at"] for r in acquired),
    }
    if success:
        last = max(r["release_at"] for r in ranks)
        first_step = max(r["done_at"] for r in ranks)
        metric.update(last_release_ms=last, first_step_ms=first_step,
                      post_last_release_ms=first_step - last,
                      all_prepared_ms=max(r["group_at"] for r in ranks))
        assert min(r["done_at"] for r in ranks) >= metric["all_prepared_ms"]
    else:
        assert all(row[k] is None for k in ("first_step_ms", "post_last_release_ms",
                                             "last_release_ms", "all_prepared_ms"))
    for k, v in metric.items():
        assert row[k] == v / NS, k
    # Occupancy before obtaining a complete set, or all occupied time for partial failure.
    if len(acquired) == world:
        last_lock = max(r["lock_at"] for r in acquired)
        row["partial_rank_ms"] = sum(last_lock - r["lock_at"] for r in acquired) / NS
    else:
        row["partial_rank_ms"] = row["total_held_rank_ms"]
    return row


def read(path, policies=POLICIES):
    cases = defaultdict(dict)
    order = defaultdict(set)
    digests = defaultdict(set)
    with path.open() as stream:
        for line in stream:
            row = validate(json.loads(line))
            n, repeat = row["world"], row["repeat"]
            key = (n, row["scenario"], row["policy"])
            assert repeat not in cases[key]
            cases[key][repeat] = row
            order[n, repeat].add(row["ordinal"])
            digests[n].add(row["updated_sha256"])
    assert set(cases) == {(n, s, p) for n in (2, 4) for s in SCENARIOS for p in policies}
    assert all(len(v) == 1 for v in digests.values())
    assert all(v == set(range(len(SCENARIOS)*len(policies))) for v in order.values())
    assert all(set(case) == set(range(21)) for case in cases.values())
    return cases


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(cases, output, policies=POLICIES):
    comparisons = [("prefetch", "wait_all"), ("local", "prefetch")]
    if "prefetch_vote" in policies:
        comparisons += [("prefetch_vote", "prefetch"), ("local", "prefetch_vote")]
    medians, pairs = [], []
    metrics = ("first_step_ms", "last_release_ms", "post_last_release_ms", "all_prepared_ms",
               "prefetch_max_ms", "partial_rank_ms", "ready_wait_rank_ms",
               "held_before_vote_rank_ms", "total_held_rank_ms", "finish_ms")
    for n in (2, 4):
        for scenario in SCENARIOS:
            for policy in policies:
                rows = list(cases[n, scenario, policy].values())
                entry = dict(world=n, scenario=scenario, policy=policy,
                             count=len(rows), steps=sum(r["success"] for r in rows))
                for k in metrics:
                    vals = [r[k] for r in rows if r[k] is not None]
                    entry[k] = round(statistics.median(vals), 4) if vals else ""
                medians.append(entry)
            for candidate, baseline in comparisons:
                cand = cases[n, scenario, candidate]
                base = cases[n, scenario, baseline]
                for k in ("first_step_ms", "post_last_release_ms", "partial_rank_ms",
                          "ready_wait_rank_ms", "total_held_rank_ms", "finish_ms"):
                    values = sorted(cand[i][k] - base[i][k] for i in cand if cand[i][k] is not None)
                    if not values:
                        continue
                    # Paired within a randomized block. Sign-count interval for the median
                    # assumes independent blocks, which may be imperfect on one host.
                    size = len(values)
                    low = max(i for i in range(size//2) if
                              2 * sum(math.comb(size, j) for j in range(i + 1)) / 2**size <= .05)
                    pairs.append(dict(world=n, scenario=scenario, candidate=candidate,
                                      baseline=baseline, metric=k, n=size,
                                      median_delta=round(statistics.median(values), 4),
                                      lo=round(values[low], 4), hi=round(values[-1-low], 4),
                                      lower_count=sum(v < 0 for v in values)))
    output.mkdir(exist_ok=True, parents=True)
    write_csv(output / "medians.csv", medians)
    write_csv(output / "paired.csv", pairs)
    print("Verified", sum(x["count"] for x in medians), "trials,",
          sum(x["steps"] for x in medians), "complete steps,", len(cases), "cells")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python without -O so all assertions execute")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=Path("trials.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument("--add-vote", action="store_true")
    args = parser.parse_args()
    policies = POLICIES + (("prefetch_vote",) if args.add_vote else ())
    summarize(read(args.input, policies), args.out, policies)
