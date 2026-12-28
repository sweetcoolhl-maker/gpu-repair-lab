# Does preparing early help the first synchronized training step?

CPU handback experiment using real PyTorch DistributedDataParallel, Gloo, mmap-backed parameters and process-level advisory locks. The workload is a small deterministic training step. The resource is an exclusive file mapping that cooperating processes agree to protect. No GPU, memory allocator or Kubernetes device claim is exercised.

## Reproduce

Tested on macOS arm64, Python 3.12.14 and PyTorch 2.16.0. Use a local filesystem with flock, POSIX process spawning, loopback sockets and enough memory for four PyTorch processes. Gloo uses lo0 on macOS and lo on Linux. The checked-in records need only Python's standard library for offline verification.

```sh
python3 -B -m unittest -q test_evidence
python3 verify_training.py trials.jsonl --out audit
python3 verify_training.py replication.jsonl --add-vote --out audit/repeat
diff -u medians.csv audit/medians.csv
diff -u paired.csv audit/paired.csv
diff -u repeat/medians.csv audit/repeat/medians.csv
diff -u repeat/paired.csv audit/repeat/paired.csv
```

To rerun on a host with a matching PyTorch wheel, from this directory run

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.16.0 numpy==2.5.5
python owner_step.py --output new.jsonl
python owner_step.py --add-vote --seed 19706 --output new-repeat.jsonl
python verify_training.py new.jsonl --out fresh
python verify_training.py new-repeat.jsonl --add-vote --out fresh/repeat
```

Independent replays will vary in timing. The validator enforces the published matrix. Its default workload is two and four ranks, 21 randomized blocks per rank count, 1,024 squared float32 weights and a 125 ms report deadline. The first run uses seed 19705 and three policies. A second run adds a fourth policy to isolate wake-up costs. Each policy gets one untimed restore-and-step warmup. In each block the script shuffles the entire policy-by-scenario grid. A worker group remains warm across trials. Each trial restarts from a clean model state.

## What the processes actually do

* One borrower process per rank obtains flock and updates a marker in an mmap. In hot cases the model is preserved. In recovery cases its mapped weight storage is overwritten with zeroes. A separate trainer process maps the same file. The mapping exists before acquisition, but trainers touch its live parameters in a trial only after an affirmative report and successful nonblocking flock.
* The controller starts a common release window after the lenders are ready and any requested host prefetch has completed. Both prefetch variants and local use a separate 4 MiB host tensor per rank. They read an actual local torch.save checkpoint and verify its tensor digest before the clock starts. The maximum of the individual read and validation times is reported. This grants all three strategies the same advance notice and extra host memory. The wait-all policy pays this work inside the measured window.
* Each successful prepare copies the tensor into the leased model with load_state_dict. Hot cases require no copy. All policies use a Gloo all-reduce MIN vote on actual prepare success before a forward pass. They run a four-example, bias-free linear layer with rank-specific inputs, DDP backward, a second all-rank commit vote, SGD with no momentum, and a final barrier. A PyTorch optimizer post-hook records the actual step count. Each rank uses one PyTorch compute thread.
* Under failure, every acquired mapping returns to its original blank state and its lock is released. For denied or residual cases the lender intentionally keeps the last lock until trainers finish. After both sides return, the controller independently reacquires each file with nonblocking flock, checks the marker, and hashes the entire weight region. The successful digest must equal a separate single-process SGD oracle over the rank losses. Disjoint input columns avoid floating-point summation order drift. Forward and backward still execute real dense tensors and a real DDP gradient collective.
* The veto case tests a cooperative rejection after backward and before any optimizer call. The experiment does not cover a rank dying halfway through optimizer.step, process-group recovery, optimizer state restoration, or full crash atomicity.

## Policies

| Policy | Host checkpoint | When each trainer may request its exclusive slot |
|---|---|---|
| wait_all | Read and verify after acquiring its slot | After seeing every report |
| prefetch | Ready before release starts | After seeing every report |
| prefetch_vote | Same prefetch | After every trainer sees its own report and a collective vote returns unanimous approval |
| local | Same prefetch | Immediately after its own affirmative report |

All trainers acquire concurrently. The all-report baselines do not acquire one rank at a time. The extra-vote baseline avoids waking every trainer on one event at the cost of one additional collective. None can infer a release when the notification is missing.

## Scenarios

| Case | Injection |
|---|---|
| hot_equal | All slots released together, model already resident |
| hot_late | Resident model, last release delayed by 40 ms |
| restore_equal | No injected release skew, restore mapped weights |
| restore_late | Restore mapped weights, last release delayed by 40 ms |
| denied | Last borrower refuses after a 40 ms delay |
| residual | Last borrower sends a false positive while still holding flock |
| lost | Last borrower unlocks but drops the report |
| veto | All prepare and run backward, then one rank vetoes before step |

The release skew and timeout are explicit fault-injection settings. Sleep occurs only in the borrower delay. There are no synthetic waits for training, restore, agreement, or commit. No production probability is assigned to any scenario.

## Metrics and interpretation

The raw per-rank fields ending in _at are monotonic nanoseconds relative to the common start. A missing release or acquisition is null. first_step_ms ends after a post-step barrier. post_last_release_ms starts at the last real unlock timestamp and helps expose host timer noise. finish_ms includes rollback and unlocking. The lock timestamps are sampled immediately after acquisition and exit.

partial_rank_ms sums time holding a subset before the final lock arrives. If a full set is never obtained, it counts all acquired lock time. ready_wait_rank_ms sums each prepared rank's time until the global prepare vote returns, including synchronization. total_held_rank_ms sums full exclusive occupancy through unlocking. These are occupancy measures. Real opportunity cost depends on whether an alternative job could use those slots.

medians.csv contains cell medians. paired.csv subtracts the baseline from the candidate within each block before taking the median. Negative values favor the candidate for the listed cost. lower_count counts strict improvements. lo and hi are the sixth and sixteenth ordered paired differences out of 21, a conservative sign-based median interval under independent blocks. They describe one host and many comparisons. They do not establish general performance or a production confidence bound.

## What survived the second run

The two runs cover 2,352 trials. All 1,176 successful groups matched the independent CPU reference bit for bit. Each of the 1,176 injected failures left every slot blank and reacquirable with no optimizer calls. That includes 294 pre-commit veto trials in which all ranks ran backward. These are fault-injection checks, not a production reliability estimate.

When all releases had zero injected skew and weights needed restoration, host prefetch moved 3.85 and 3.37 ms off the median paired first-step path at two ranks across the two runs. The corresponding four-rank changes were 3.70 and 3.41 ms. This benefit requires prior notice and extra host memory. It is a shift of work to an earlier point in time.

With four ranks and one 40 ms late release, local reservation beat the ordinary prefetch baseline by a median paired 3.53 ms in the first run and 8.30 ms in the second. Against the second run's collective all-clear baseline, the improvement fell to 4.20 ms, with 16 of 21 pairs faster. Even measured from the final real release, the median difference was 3.81 ms. The additional prepared-rank wait was 134.23 rank-ms. At two ranks the analogous comparison was inconclusive. With already-resident weights and simultaneous releases, early reservation had no repeatable advantage. These results do not isolate checkpoint copy as the cause of a latency difference. Wake-up schedules and CPU contention also differ.

The four-rank local policy spent an additional 165.53 rank-ms in exclusive occupancy on a denial and 384.99 rank-ms when a report was lost in the second run. Neither case completed a training step. Prefer staging verified host state in advance and waiting for clearance before exclusive acquisition. Consider local reservation only where the value of an earlier first step demonstrably outweighs time holding an incomplete group.
