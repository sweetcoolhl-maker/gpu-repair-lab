# One chain from a Dynamo drain to the first training step

Run these commands from the repository root. Reuse the Python and PyTorch environment documented in the training README. The first command verifies the stored evidence without PyTorch. A fresh run uses withdrawal.upstream.load(), which verifies the upstream archive and downloads it if missing.

```sh
python -m handback.training.bridge --verify-only --output handback/training/bridge.jsonl
python -m unittest handback.training.test_bridge
python -m handback.training.bridge --output bridge-rerun.jsonl
```

The test reuses owner_step.launch, trial, the mmap-backed DDP trainer, CPU reference model and SGD step. In each lender subprocess it loads the pinned Dynamo Python WorkerDrain. Endpoint, the two-token generator, pending-engine counts and import shim come from the local CPU test harness. There is no native HTTP server, SGLang engine, GPU or real KV allocator in this experiment.

In each round the borrower holds a real cross-process flock on the training parameter file. A first token has already been consumed when the common clock starts. WorkerDrain with zero grace unregisters the endpoint, refuses a new request and reports dynamo_inflight. The original generator yields its second token and closes. The controller must report sglang_inflight while the simulated engine is still pending. Clearing that counter permits drained. The lender then overwrites the simulated 4 MiB cache region with zeroes. In the normal path it unlocks the actual file and publishes a per-rank generation value before signaling. Every signal and issued generation is cleared for the next round. An epoch mismatch suppresses admission.

Trainers use the unchanged three host-prefetch paths. They either wait for every report, vote collectively on single-rank reports, or acquire as soon as a local report is valid. Every path must obtain its actual nonblocking file lock and pass a collective prepare vote before DDP forward. Hooks timestamp the real DDP forward and both sides of the optimizer call. All ranks run backward and collectively authorize the first SGD step. The controller reacquires the same files and checks every parameter digest against the independent single-process reference or the blank rollback state.

## Recorded checks

Run one untimed equal-release warmup per policy, then five randomized blocks per world size with two and four ranks. There are 180 measured group attempts and 540 rank traces. The six scenarios use 30 group attempts each.

| Scenario | Result |
|---|---|
| restore_equal | All 30 synchronized steps matched the reference |
| restore_late | Inject 40 ms between drained and clearing on the last lender. All 30 steps completed after actual unlock |
| residual | Last lender signals success with a current generation but keeps flock. All 30 detect busy, return their leases and roll back |
| lost | Last lender unlocks but issues no report. All 30 abort without forward |
| stale | Last lender unlocks but publishes the old generation. All 30 reject it |
| veto | Every rank runs backward before one rank vetoes the commit. No optimizer runs in any of the 30 groups |

Per-rank timestamps ending in _at are nanoseconds relative to the common monotonic start. admitted_at is negative. accepted_at records the trainer seeing its own generation, not a device grant. release_at is the real lender unlock visible during the attempt. actual_unlock_at also captures a residual holder unlocking only after the group has aborted. lock_at is a trainer's successful flock. unlock_at records trainer completion, including the time after a possible unlock. A null lock_at means that no trainer lease was obtained. first_step_ms includes the barrier after the optimizer. Records contain no wall-clock dates, process IDs, host names or filesystem paths.

This is a functional integration check. Failure scenarios have equal representation by construction. They do not estimate deployment frequency or performance. A veto before a step cannot establish atomicity if a process crashes inside an optimizer.
