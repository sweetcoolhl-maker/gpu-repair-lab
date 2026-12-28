# GPU Repair Lab

## Can Snapshot tell when SGLang is safe to capture?

[Decision and evidence](snapshot-gate/README.md) · [Reproduce](snapshot-gate/REPRODUCE.md) · [Review draft](snapshot-gate/REVIEW.md) · [Timing data](snapshot-gate/evidence/public-ci.json)

The proposed Snapshot guide can admit a server whose checkpoint preparation is pending or failed. All three idle recipe controls passed. Checking authenticated status prevented five premature or failed-state admissions across nine deliberately chosen cases. The same seven cases reached serving readiness either way. The separate SGLang restore fix prevented one refused operation from resuming a peer. No production error rate or GPU speedup is inferred.

## SGLang checkpoint restore regression

[Review the candidate](sglang-restore/README.md) · [PR draft](sglang-restore/PR_BODY.md) · [Patch](sglang-restore/restore.patch) · [Reproduce](sglang-restore/evidence/README.md)

A refused restore can resume a prepared rank. After the last peer drains, the original API reports **503 restoring** where the patch reports **200 prepared**. A client that follows the documented polling sequence sees the same successful behavior in both versions. The candidate passes all 12 registered checkpoint tests and preserves redelivery. These are control-plane results. Production frequency and GPU impact are unknown.

## Can training actually use the returned devices?

An [earlier version of the SGLang patch](handback/sglang.patch) prevents a refused checkpoint restore from resuming KV on already prepared peers. Across **44** mixed DP/TP readiness cases, the original control path issued 117 partial resumes. The patch issued zero, with no extra normal-path fan-out. A fresh client preflight also avoided those cases but could become stale.

A separate CPU test follows Dynamo's Python WorkerDrain through a real process lock to a PyTorch DDP optimizer step. In 30 injected cases every current-generation report said success while a resource remained held. Actual acquisition caught all 30. Two other campaigns paired 2,352 training trials and measured the time spent holding incomplete groups. GPU performance remains unmeasured.

```sh
python3 -m handback.training.bridge --verify-only --output handback/training/bridge.jsonl
```

[中文结论](HANDBACK.md) · [Reproduce](HANDBACK_METHODS.md) · [Protocol](HANDBACK_PROTOCOL.md) · [CPU training](handback/training/) · [Cases](handback/results/groups.csv)

## Does Dynamo need every frontend to acknowledge withdrawal?

[Issue #19705](https://github.com/ai-dynamo/dynamo/issues/19705) asks how to borrow training GPUs for inference. In a native two-frontend CPU check with one deliberately stale discovery view, enabling one migration recovered **24/24** requests versus **22/24** with migration disabled at either tested grace. Each configuration ran once.

In a separate paired replay over 5,637 arrivals, immediate closure with a viable retry path drained **1.17 s sooner** on average than waiting for dispatch receipts, at matched first-token attainment. With retries disabled, receipts saved **608 ms** against a hindsight-tuned quiet timer. Both reached drained within five seconds in **160/192** rounds. No GPU handback speedup is established.

```sh
python3 withdrawal/native/verify_native.py
```

[中文结论](WITHDRAWAL.md) · [Reproduction](WITHDRAWAL_METHODS.md) · [Linux transport](withdrawal/native/) · [Protocol](WITHDRAWAL_PROTOCOL.md) · [Validation](withdrawal/results/validation.csv)

## Would the reader actually run out of text?

A 250 ms gap is a useful diagnostic, with no universal link to perceived waiting. Of 78 previously flagged public A40 records, **4** exceeded 100 ms cumulative waiting for a modeled 10-token/s reader using all available text. **62** exceeded it when useful lead was capped at two seconds. Neither number is a user rating.

Four matched SwapServe strategies at two loads show lower mean first-token delay with pinned host recovery versus disk reload, and with prefetch versus keeping state alone. A separate CPU replay tests 320 forced returns. Even a 10% transfer-rate error breaks a tight release budget.

The offline checker accepts vLLM detailed results or Planner Gym request JSONL. It reports uncertainty when streamed event sizes are missing. Try the synthetic example with plain Python.

```sh
python3 -m flow.audit flow/example.json --rate 10 --budget-ms 100 --events
```

[中文研究结论](FLOW.md) · [Methods and CLI](FLOW_METHODS.md) · [Protocol](FLOW_PROTOCOL.md) · [Results](flow/results/) · [Tests](test_flow.py)

## Does a smaller GPU shortfall help inference?

At the same promised loan volume, the earlier 28.87% reduction in missing GPUs came with **46.13% more replica starts** in a partial-shrink replay. After matching occupied GPU seconds, only 2 of 10 workloads gained any SLO attainment. Neither gained more than 0.000014 percentage points. Keep the capacity heuristic in shadow evaluation.

In separate public SwapServe GPU records, **78 of 244** requests meeting the first-token and mean token-time targets still had a gap above 250 ms. The local audit checks vLLM detailed results and Dynamo Planner Gym request records, including failures and incomplete gap evidence. It needs only Python. The capacity and inference traces were recorded separately.

```sh
python3 -m shrink.audit vllm shrink/example.json
```

[中文结论](SHRINK.md) · [Run the audit and study](SHRINK_METHODS.md) · [Design](SHRINK_PROTOCOL.md) · [Results](shrink/results/) · [CLI](shrink/audit.py) · [Tests](test_shrink.py)

## Can the scheduler see a tail shift in time?

With six decisions of feedback delay, a cumulative detector missed 66.65% of simulated changes from 1% to 2% risk over 300 steps at a 5% false-alarm budget. An isolated first spike was indistinguishable from the paired null until feedback arrived.

In four Spot pools, conditioning on current headroom cut the **size** of the shortage by 28.87% at matched aggregate loan volume against a hindsight mixture of simple controls. It did not cut the **number** of insufficient windows. The advantage did not transfer to the MaaS pools. We also replayed time-ordered production model-switch records separately from the capacity experiment.

[中文报告与决策](ONLINE.md) · [Design](ONLINE_PROTOCOL.md) · [Reproduce](ONLINE_METHODS.md) · [Results](calibration/results/) · [Streaming monitor](calibration/stream.py)

## When is a historical P99 enough to lend GPUs?

An eight-worker return margin matched cost-aware admission on the base replay. Extra pricing helped when a **modeled** rare stall repeatedly forced expensive restarts. A two-margin rule captured nearly all of that gain. When the stall first appeared in evaluation the extra gain disappeared.

We reproduced 468 published Sublet buffer estimates. In a separate forward split, a 30-minute P99 reserve left insufficient capacity in 19 of 3,340 accepted MaaS windows and 272 of 9,319 Spot windows for eight-GPU groups. These are simulated commitments against public capacity series. They do not measure training restarts.

[中文研究报告](BORROW.md) · [Protocol](BORROW_PROTOCOL.md) · [Reproduce](BORROW_METHODS.md) · [Results](lending/results/) · [Audit aligned return times](lending/observed.py)

## When can training safely take the GPUs back?

**A timeout stops a local wait. A remote sleep can still finish later.** We replayed pinned verl manager, replica and server methods using two local Ray CPU actors. Waiting for sibling operations handled the ordinary exception. Cancelling the local wait and immediately reversing the transition still let an older sleep land after routing resumed. Retaining the transition was enough for this case.

With independent writers, checking a worker and reserving it in the same call matched a two-round protocol on the fault suite. It saved a round on success and required extra cleanup on rejection. A single serialized owner also worked in the bounded model. Neither a response timer nor a reservation proves a GPU will be available by a hard deadline.

[中文研究报告](RETURN.md) · [Protocol](RETURN_PROTOCOL.md) · [Methods and replay](RETURN_METHODS.md) · [Fault outcomes](handover/results/faults.csv) · [GPU log audit](handover/results/gpu.csv) · [Prototype](handover/protocol.py)

```sh
python3 -m unittest test_handover
python3 -m handover.study  # offline checks on published observations
```

## Can interruptible inference use a training recovery window?

**A busy borrowed GPU can save very little work.** Under a favorable storage estimate, the median conversation window was 18.42 s. After charging for weight activation and return, the simulated borrower computed for 13.39 s. The median net capacity credit per opportunity was just 0.32 GPU-s. With code traffic the median window saw zero compute. Holding out storage samples reversed the conversation result.

The new experiment compares continuous batching, time budgets, storage hints, KV transfer and whole-gang delays. With the same storage hint, adding prompt admission won five of ten conversation replays on net capacity. A separate reanalysis checks public A40 switch and client logs. These data do not establish the frequency of reusable windows in a production cluster.

[中文结论与反例](INFERENCE.md) · [Methods and reproduction](INFERENCE_METHODS.md) · [Original plan](INFERENCE_PROTOCOL.md) · [Paired results](inference/paired.csv) · [Go replay](inference/engine/)

```sh
python3 inference_study.py  # offline, Python standard library and Go
```

## When several jobs restart, should the scheduler intervene?

**First separate storage ordering from the ability to reuse waiting GPUs.** Of 3,805 public Philly multi-host retries, 115 had another job retry in the same second. The trace cannot establish checkpoint reads or congestion. We pair those clocks with independent MLCommons Storage samples, test two local CPU checkpoint readers and stress the limits of delayed GPU binding.

A deliberately saturated model reduces GPU-weighted wait by 4.46% through storage-side admission alone. Issuing identical tickets from the scheduler adds nothing. Using the wait to run other work only helps under specific assumptions about saved progress and GPU handoff time. This is a simulation and a local mechanism test, not a fleet speedup or an official benchmark score.

[中文结论、论文及上游实现](JOINT.md) · [Methods and reproduction](JOINT_METHODS.md) · [Design](JOINT_PROTOCOL.md) · [Results](joint/summary.csv) · [Dispatch tradeoffs](joint/fill.csv) · [Production log audit](joint_observe.py)

```sh
python3 -m unittest test_joint
python3 joint_study.py  # offline, standard library
```

## Does checkpoint cleanup need a scheduler?

**Keep known recovery sources safe in the runtime first.** Two training reports describe losing an explicit source. Neither gives a production rate. We checked the removal predicate before and after Lightning's remote-path fix in 20 file cases.

A fresh replay starts from **6,977 public multi-host releases**, including jobs with no subsequent start. In one 64 GiB scenario, selectively adding cluster activity to a node signal covered exactly the same 1,565 restarts and saved 1.47 GiB-hours. On a later split it used 1.07 GiB-hours more. Recorded starts are real, retention and prices are modeled. The logs do not identify old-checkpoint demand. We found no stable case for putting the scheduler on the cleanup path.

[中文研究结论与论文、Issue、PR](SIGNALS.md) · [Reproduction and limits](SIGNAL_METHODS.md) · [Design and revisions](SIGNAL_PROTOCOL.md) · [Paired results](signals/paired.csv) · [Full grid](signals/policy.csv) · [Production event audit](retention_incidence.py)

```sh
python3 -m unittest test_signals
python3 signal_study.py  # offline, needs NumPy
```

## Is it worth keeping a checkpoint alive between preemption and restart?

**Start with the original reader groups and a cheap completeness check.** In 225 of 300 calibrated model cells, jointly choosing a victim and protection tied the same runtime behind that simple selector. The largest extra saving in the grid was 0.030 equivalent training steps per decision. Risk estimation errors produced regressions.

Four local CPU/Gloo processes ran 135 NVRx-backed cases. Normal checkpoint cleanup with a usable newer generation needed no lease. In a two-stage purge, protecting only the current last copies failed when the second notice went missing. Holding one complete generation from the first notice worked. A local hard link could not survive loss of its storage domain.

A separate replay uses **4,060 public Philly retry intervals**. Only the workload clock and allocation shapes come from the log. Faults, prices and capacity are modeled. With reliable notices, incremental protection saved reservation space but very little net cost against retaining a complete set on first notice. At 90% delivery that comparison reversed in the two-deletion example. No GPU speedup claim.

[中文结论与上游证据](RETENTION.md) · [Methods](LEASE_METHODS.md) · [Protocol](LEASE_PROTOCOL.md) · [Results](LEASE_RESULTS.txt) · [Raw evidence](retention/)

```sh
python3 -m unittest -v test_state test_lease
python3 lease_study.py  # offline models and recorded native outcomes
python3 lease_budget.py --event hit_gpu --probability 0.01 --gain 30  # illustrative inputs
```

## Can the preempted job actually recover?

**The earlier 24.9% depended on constructed fast paths.** A hot-first rule reproduces all 5,034 original finish-first decisions. With the same information, optimizing total disruption saves another 0.234% in that model. A partial-read control erases the route benefit when reading a missing shard overlaps the peer transfer.

* **Commit.** With a local PyTorch DCP writer stopped mid-overwrite, a successful load returned step-10 weights with step-7 momentum. Independent reproduction of [an upstream issue](https://github.com/pytorch/pytorch/issues/204632). Writing a new generation before switching a pointer avoided all four interruption cases.
* **Reachability.** Four CPU/Gloo processes ran NVIDIA NVRx discovery and planning. After deliberately changing the replication groups, 8 of 9 globally complete inventories had no executable fixed plan. Reusing writer groups recovered all 9 when permitted. In the larger enumeration simple greedy replacement matched exact assignment on feasibility.
* **Decision.** On a synthetic three-job grid, the best fresh decision saved 705 replay steps over last-save order under fixed changed groups. Across the separate grid of one additional failure per event it lost 64 steps in total. A conservative rule protected the reference by never switching in that configuration.
* **Cost.** Reusing verified reads helped when a selected file disappeared. In separate healthy-path controls, agreement and hashing more than doubled the local 3 MiB read-path latency. No fleet-level or GPU speedup is established.

[中文报告与反例](STATE.md) · [Methods](STATE_METHODS.md) · [Protocol](STATE_PROTOCOL.md) · [Raw evidence](evidence/) · [Audit output](STATE_RESULTS.txt)

```sh
python3 -m unittest -v test_state
python3 state_study.py --quick  # standard library, recorded native outcomes
```

## Follow-up · Is preserving card identity worth it?

**Recommendation after testing stronger baselines: use device identity for validation. Start with legal host affinity for placement.** The earlier 0.55% was a FIFO remainder relative to a waiting subset. It does not measure the value of retaining card assignments.

* On 1,310 OpenB cases with pending work (2,432 including empty cells), historical card replay with whole-host fallback achieved **0 wins, 1,309 ties, 1 loss** on final GPU demand vs host affinity with best-fit decreasing. We varied replacement, competing allocations and quarantine. Cases reuse seeds and are correlated.
* In the Microsoft Philly log, 709 of 4,060 filtered multi-host retry pairs had another job recorded on an old slot when the next attempt began. These are ordinal conflicts, with no failure cause or UUID. Actual retries had already obtained an allocation.
* In a separate 60-node **simulation**, joint victim selection accounts for parallel release and checkpoint rollback. Against a simple cost score, mean savings across 16 release redraws were **−0.049%, +0.307% and +0.610%** at 2, 10 and 30 minute checkpoint periods. No claim of production speedup. A conservative switch avoids modeled regressions only with valid bounds and accurate progress.

[中文结论、反例与生产依据](DECISION.md) · [Methods and limits](METHODS.md) · [Follow-up results](FOLLOWUP_RESULTS.txt) · [Protocol](FOLLOWUP.md)

```sh
python3 followup.py --only quick  # offline, standard library, 2,517 hourly age triples
python3 followup.py               # full replay including ~1 GiB Philly archive and OpenB
```

The quick run checks the reclaim model only. The original study and its reproduction instructions follow.

## Original study · Why can recovery leave a deficit?

**All failed hosts came back. Why are some GPU requests still pending?**

A reproducible placement study using Alibaba OpenB and two original HKUST simulator scorers. [中文研究报告与上游证据](RESEARCH.md) · [Protocol and amendments](PROTOCOL.md) · [Computed tables](RESULTS.txt)

Take two cards with 1,000 units each. Before failure each held 400 + 600. Restart 400, 400, 600, 600 on their original **host** with tight packing and the last 600 no longer fits. Preserving the original **card assignments** is sufficient. [Executable counterexample](challenge_test.go#L172-L192).

This project tests how often that broader problem of irreversible repacking appears in controlled replays, what information prevents it, and what the guarantee costs. A trace replay cannot estimate fleet incident rates.

## The result that changed the design

First try FIFO packing on survivors. As hosts return empty, restore still-waiting owners of this wave to their old cards, then backfill other requests. Call this **reserve and backfill**. It needs an ownership record and a clean host generation. It needs no forecast of which host comes back next.

Independent validation on 32 new seeds, each replayed with two return orders. Eight waves, 90% offered GPU demand, 10% node outage, gpuspec33. Each row within a layout sees the same survivors and pending set. Lower is better in all four columns.

| Prelayout / return rule | Cases still pending after full return | GPU backlog | Pod backlog | Median planner µs |
|---|---:|---:|---:|---:|
| First fit / FIFO | 37/64 | 29.153% | 29.904% | 246 |
| First fit / constrained then large | 59/64 | 28.641% | 34.939% | 328 |
| First fit / reserve + FIFO | 0/64 | 29.008% | 29.605% | 192 |
| First fit / reserve + large | 0/64 | 28.914% | 30.105% | 238 |
| First fit / reserve + constrained then large | 0/64 | 28.871% | 30.041% | 247 |
| Tight pack / FIFO | 0/64 | 14.545% | 12.511% | 42 |
| Tight pack / reserve + FIFO | 0/64 | 14.843% | 12.332% | 36 |
| Tight pack / reserve + large | 0/64 | 14.498% | 13.142% | 42 |
| Tight pack / reserve + constrained then large | 0/64 | 14.498% | 13.142% | 43 |

Backlog is the mean remaining fraction after waves 1–8, relative to pending work at wave 0, then averaged across cases. GPU uses milli-GPU and Pod uses counts. A nonzero final case can be small. [All rows](validation.csv) include absolute final milli-GPU. Planner timings cover all eight waves on one Apple M4, Go 1.27.5, GOMAXPROCS=1, with two reversed repetitions. They exclude metadata collection and restart I/O.

* **Guarantee.** Each returning host's pending owners form a subset of its original feasible assignment. Restore this subset before filling spare capacity. By induction no owner remains past its home wave. This requires identical empty returns, stable card identity, unchanged demands, local constraints, no competing admissions, and atomic plans. It says nothing about training progress or gang readiness.
* **Trade-off.** Against reserve + FIFO, constrained then large cuts GPU backlog by 0.137 percentage points on first fit (paired seed bootstrap 95% interval −0.204 to −0.075), at a cost of 0.437 points of Pod backlog. On tight pack the GPU gain is 0.344 points, entirely matched by sorting on size alone. This comparison only ranks backfill rules conditional on reservation. See the follow-up above for the comparison against host affinity.
* **Challenge the explanation.** Simple host affinity also cleared every tested first-fit case in the 24-seed exploratory run. Trace evidence alone does not establish a need for card records. The two-card example establishes a worst-case distinction. Matching the intersection of jobs accepted by both layouts eliminated all first-fit waiting work. The layout comparison is confounded by admission. Do not interpret 37/64 as a causal effect of first fit.

## Two other hypotheses

| Test | Result on the original tight-pack panel | Decision |
|---|---|---|
| Protect the last feasible host of later jobs | 6 wins, 138 ties against packing on recovered GPU. Mean −0.449 points vs constrained-first large-first. | Reject as a default. Counting endangered jobs ignores their size. |
| Skip requests dominated by an easier failed shape | Identical placements, median paired planning time −8.72% vs exact negative cache. Slower in 17/144 cases. | Consider only with many failures. |
| Recheck only newly returned hosts after exhaustive failure | Identical placements to full FIFO rescan, median paired wave planning time −94.85% in 120 active cases. | Use only under monotone depletion between return events. Compare with indexed schedulers before claiming operational gains. |

All are simulator measurements. The first panel itself had **zero** final FIFO deficits. Two cases in a separate first-fit sensitivity panel motivated the subsequent stress tests. The later results are conditional on that choice.

## Reproduce

From the repository root on a Unix host with Python 3.9+, Go (tested 1.27.5), curl and tar, run

```sh
python3 analysis.py
python3 reproduce.py
```

The first reads the seven original CSVs offline. The second downloads four SHA-256 pinned inputs, runs five upstream tests **before** adding the three Go test files to a disposable plugin checkout, runs property and counterexample tests, rebuilds all panels and compares every field except elapsed nanoseconds. Go uses the vendored dependencies. Allow several minutes for a cold build. Outputs stay in the printed directory under .lab. Pass a directory containing the four files named in [reproduce.py](reproduce.py) as its first argument for offline replay with a local Go toolchain. A changed archive hash stops the run.

[Study harness](repair_test.go) · [Differential checks](oracle_test.go) · [Return policies](challenge_test.go) · [Paired analysis](analysis.py)

* [OpenB v2023](https://github.com/alibaba/clusterdata/tree/3858992ca41bf92082e6d6522ddf0bebd14e838b/cluster-trace-gpu-v2023) supplies resource shapes. Both variants share a base. Synthetic failures, ordering and return waves are ours.
* Weng et al., [Beware of Fragmentation](https://www.usenix.org/conference/atc23/presentation/weng), USENIX ATC 2023. We call the original [FGD scoring code](https://github.com/hkust-adsl/kubernetes-scheduler-simulator/blob/8f3d6417353c5083c6d56617f255fadd8dc306bc/pkg/simulator/plugin/fgd_score.go#L62-L86) and BestFit function in the static recovery panel. The return experiment is a new benchmark with its own filters and tie breaks. No endorsement by the authors, reproduction of their end-to-end results, Kubernetes deployment or GPU execution is implied.
* Original study code is [Apache-2.0](LICENSE). Upstream code and data retain their own terms. The [inference ledger](INFERENCE_METHODS.md) identifies derived Azure request tables, Vidur timings and the licenses that apply. Original archives and logs are downloaded separately.
