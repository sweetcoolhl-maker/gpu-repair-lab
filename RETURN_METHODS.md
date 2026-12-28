# Reproducing the training handover audit

[中文报告](RETURN.md) · [Design record](RETURN_PROTOCOL.md) · [Tests](test_handover.py) · [Results](handover/results/)

## Reproduction

The offline path checks the recorded experiments with the standard library on a POSIX system. Run from the repository root, with assertions enabled.

```sh
python3 -m unittest -v test_handover
python3 -m handover.study
```

The live path was tested on macOS arm64, CPython 3.12.14, Ray 2.61.0 and pytest 9.2.0. It requires curl, local subprocesses, file locking and a writable temporary directory. The experiment runs locally on CPU. Use the default trial counts when comparing to the recorded events.

```sh
python3.12 -m venv .lab/return-env
. .lab/return-env/bin/activate
python -m pip install ray==2.61.0 pytest==9.2.0
python -m handover.study --cache .lab/return-data
python -m handover.upstream_checks --cache .lab/return-data
python -m handover.ray_trial --cache .lab/return-data --out .lab/return-live
python -m handover.study --live .lab/return-live
```

The cache command fetches the pinned public source files and SwapServe archive and checks digests. The upstream test command additionally fetches one test module. The Ray command starts a fresh local instance with two CPU workers, disables usage statistics, and shuts down that instance. The last command requires identical event outcomes and checks timer invariants. It does not expect identical wall time. Pass `--output NEW_DIRECTORY` to the analysis command to keep the new summary tables. Use three independent launches for a timing comparison. Reusing an output path for the Ray command replaces that path's three observation files.

## What ran

The [source loader](handover/upstream.py) checks SHA-256 before using AST to extract selected original bodies from [verl base 3cdcb2e](https://github.com/verl-project/verl/tree/3cdcb2e40651f37034a983d16bf958845811e3bb/verl/workers/rollout) and [PR 9576 head 00ef3b9](https://github.com/verl-project/verl/tree/00ef3b92bcb0709c7147feb3e9d2dda6dd5439da/verl/workers/rollout). The [upstream PR](https://github.com/verl-project/verl/pull/9576) was open at the time of the audit. The base is the PR comparison revision. The [main snapshot inspected](https://github.com/verl-project/verl/blob/414dbe46c2368fe39a4a17266e327047e10067bd/verl/workers/rollout/llm_server.py) also used the original gather path.

* Original bodies include pool lookup, disable, enable, wake, inner drain, replica fan-out and router table operations. The PR's scoped task context, nested gather and disable helpers run on the patched path. Tracing decorators are removed and type names postponed. Pool records, manager initialization, logging and config are stand-ins. Only a single manager is present.
* [Seven upstream cases](handover/upstream_checks.py) run from the pinned [CPU module](https://github.com/verl-project/verl/blob/00ef3b92bcb0709c7147feb3e9d2dda6dd5439da/tests/workers/rollout/test_llm_server_manager_actor_on_cpu.py#L1046-L1155) with its stub replica and test bodies, a reduced manager fixture and original registration and router methods. Cases cover phase ordering, four sibling failures and two checkpoint interleavings. This is a source-slice run, not a full installation or a full upstream CI run.
* [Ray trial](handover/ray_trial.py) uses the in-process manager pattern and two real remote actors. Split uses two replicas, one server each, with vLLM replica abort, drain and disconnect bodies and the non-Ascend path. Nested puts two servers in one default replica to isolate inner fan-out. Each endpoint models a separate rank-zero colocated server. These are not tensor-parallel ranks. [Worker adapter](handover/worker.py) runs the original colocated vLLM server sleep/wake wrappers around a CPU engine substitute. No production vLLM process, model, physical memory release, native scheduler, cluster routing, cancellation of a real transfer or RDMA is exercised.
* The [controller](handover/protocol.py) reserves a worker slot with a key of generation and attempt number. Receipt equality includes endpoint identity, key and verb. The operation ID is supplied by the single experiment driver. A synchronous worker check and state change run on one actor event loop. A second check uses nonblocking POSIX file locks across processes. The driver tries to hold the entire set before performing one scalar gradient update per slot. An observer counts success only with correct generation, released slots, no active sleep or outstanding cleanup and no routes. The file-lock probe alone cannot validate these conditions. No real training throughput or convergence is measured.

## Policies and comparisons

Seven arms share the same membership, event gates and target. Each layout and fault is repeated five times in a shuffled arm order with RNG seed 731. The [630 decision rows](handover/results/ray.csv) matched byte for byte across three new local Ray sessions. Only one identical copy is stored. The ten rows per cell cover two topologies, not ten field incidents. The source and protocol were refined after pilots. The earlier [plan](RETURN_PROTOCOL.md) did not fix every fault or threshold.

| Arm | Behavior |
|---|---|
| base | Original gather. A caller cancels a timed-out local wait and compensates by calling wake then enable on a finished failure |
| settle | Same caller with PR 9576. An ordinary sibling failure stays pending until settlement |
| owned | Patched transition remains alive after the caller stops waiting. No automatic compensation. Trust a completed successful call for the admission decision |
| on_ok | Owned, with conditional reservation only if the original transition completed successfully |
| snapshot | Owned, with an independent check of current worker state even when the original reply is absent. No hold |
| inspect | Same facts as snapshot, followed by an independently validated conditional hold on every worker if all answered yes |
| claim | Same authority and facts as inspect, combining check and hold in a single round |

Only the first two arms exercise the eager caller reversal. The controller does not treat successful routing changes as evidence of available memory. The `base`, `settle` and `owned` clients deliberately test what would follow from trusting disable success. The framework does not promise sufficient memory for arbitrary training allocations. Compare base with settle to isolate sibling failure handling, settle with owned for caller cancellation, on_ok with claim for lost responses, snapshot with claim for a racing writer and inspect with claim for the number of rounds. A conservative client can always decline an uncertain transfer.

| Gate | Injected interleaving |
|---|---|
| clean | All endpoints finish and acknowledge |
| sibling | The first server blocks inside sleep, then a sibling fails. The base caller observes the error. For the patched path the observer checks that the original task is still pending |
| cancel | Both RPCs have been issued. One sleep remains blocked. After the other finishes, the eager client cancels its local task through a 20 ms wait. Owned variants time out only the local observation |
| reply_late | Sleep is effective and locally recorded, but a response is held. Timed as in cancel |
| reply_lost | One endpoint raises after recording its effect, modeling a failed acknowledgement. No network packet was dropped |
| disabled | Set the real server configuration flag free_cache_engine to false on one endpoint. Its sleep method returns without releasing |
| tail | One modeled cleanup remains after the engine call, held until after observation |
| replaced | Substitute a different generation after the sleep effect |
| reopen | An independent wake is attempted on one worker between decision and use. It observes active reservations |

The event suite observes a controlled point, not a common end-to-end SLO. The 20 ms gate starts after RPC markers. Reconciliation gets a separate 5 s safety limit and then the test observes cleanup. External gates are always released for teardown. Pending means the original local transition has not finished at observation. A route restored before an older sleep takes effect counts as late_sleep. Permit is the caller's decision. Unsafe counts a permit invalid at use. Trained counts a valid permit followed by successful CPU acquisition. Unknown means neither a training permit nor active routing. Unknown does not count as a successful release. Calls count additional endpoint RPCs up to decision and failed-prepare cleanup. They exclude observation instrumentation, original framework calls and release after successful use.

## Timing and negative controls

For each fresh launch discard five warmup iterations, then run 250 randomized repetitions per condition and policy on two actors. Time starts after the modeled sleep call, includes the extra check or reservation round trips, and stops at the decision. Settled time additionally includes failed-prepare cleanup. Both exclude successful post-use unlock and resource setup. [All costs](handover/results/all_cost.csv) and [paired deltas](handover/results/all_pairs.csv) use microseconds. Pair by repetition and condition before subtracting. The three launches reuse the same shuffled order. The first launch is the primary table. Durations are host-dependent and not cluster latency.

An additional [timer campaign](handover/results/all_deadline.csv) withholds one prepare immediately before or after the worker applies it. It permits rollback to arrive while the prepare is held and checks a retry with the same key and a fresh attempt. For each of the two positions, both margin values and both stall settings are run 20 times per launch. The observer measures elapsed monotonic time around the decision only. The 20 ms deadline is an artificial test budget. A 25 ms synchronous pause scheduled 8 ms into the decision tests event-loop availability. The 2 ms early stop was chosen after an initial timing probe. No stall-free upper bound is inferred.

First launch raw [decisions](handover/results/latency.csv) and [timers](handover/results/timers.csv), second [decisions](handover/results/repeat2/latency.csv) and [timers](handover/results/repeat2/timers.csv), third [decisions](handover/results/repeat3/latency.csv) and [timers](handover/results/repeat3/timers.csv) are included.

[Finite enumeration](handover/study.py) considers each total order in which both rank checks precede commit, with zero, one or two competing wake attempts, at most one per rank. Count only actions before commit. These are 2 + 8 + 40 unweighted orders with some identical prefixes. Serialized prevents independent wakes from the first check until commit. Claim holds only slots already checked. Bypass ignores holds. Count blocked actions as well as unsafe and useful permits. This is a bounded counterexample search, not a proof for arbitrary failures or a distribution of production races.

The prototype assumes stable membership for a trial, one allocation authority per slot, unique attempts, no controller crash, truthful reports and cooperating writers. In-flight attempts are kept alive. A rollback can arrive first and records a tombstone until the epoch ends. A missing rollback confirmation quarantines that coordinator. Waiting for background cleanup may take indefinitely. There is no durable log, restart recovery, automatic epoch allocation, consensus, cross-host lease expiry or mechanism for forcibly stopping unresponsive GPU work. A real system needs enforcement at the allocator, durable generation checks, prevention of stale effects after rejoin and a capacity fallback. The synchronous claim callback, remote completion and a later training step are different time boundaries.

## GPU evidence

[Parser](handover/logs.py) reads the SHA-256-pinned [SwapServe archive](https://github.com/abhishekdhakaab/swapserve/tree/5d16d911bffbafc4767dac7f8f766340508fbf25/results) using the existing [public input verifier](inference_evidence.py). This is an independent reanalysis of public A40 data from the same project studied in [the prior experiment](INFERENCE.md). No raw log, request ID, host identifier or model input is redistributed. For every log under the g and gb runs containing sleep events, require the order memory report, executor timing, HTTP success. Require the vLLM version banner. Report each phase, setup and sleep level separately. Do not pool different paths as if they shared a workload. Logs without HTTP receipts such as phase0 are excluded.

In [gpu.csv](handover/results/gpu.csv), time is in microseconds and memory in hundredths of a GiB. The upstream [worker](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu_worker.py#L340-L357) samples device-wide usage. The [executor](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/executor/abstract.py#L435-L447) times a collective. The [threshold sweep](handover/results/thresholds.csv) checks observed time and hypothetical maximum total used memory at the reported precision. Measurement does not prove allocation or persistence. Thresholds are sensitivities selected after viewing ranges. All counts condition on logged successes.

The g phase stock client file contains 20 caller measurements. Match within each model and level by contiguous order, requiring client duration at least as long as executor time. Only one contiguous alignment satisfies this check in each group. One extra initial Qwen level-1 engine event lacks a client match. The [paired boundary table](handover/results/boundary.csv) excludes it, the engine tables retain it. This alignment is an inference without unique event IDs. The clock gap must not be interpreted as a network or scheduling overhead estimate for other deployments.
