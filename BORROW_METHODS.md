# GPU lending audit

[Findings in Chinese](BORROW.md) · [Prior design record](BORROW_PROTOCOL.md) · [Inputs and hashes](lending/inputs.py) · [Tests](test_lending.py)

## Reproduce

Run at the repository root. Tested with CPython 3.12.14 and NumPy 2.5.5. The only external command used on cache misses is curl. No GPU, cluster, PyTorch, Ray or Go dependency for this experiment.

```sh
python3.12 -m venv .lab/lending-env
.lab/lending-env/bin/python -m pip install numpy==2.5.5
.lab/lending-env/bin/python -m unittest -v test_lending
.lab/lending-env/bin/python -m lending.study
```

The last command fetches five checksum-pinned files on first use, regenerates 13 tables in a temporary directory and compares their bytes with [results](lending/results/). A warm cache works offline. Use `--cache DIR` to select a different input folder or `--out .lab/new-run` to save a fresh run instead of comparing. CSV floats are rounded to nine decimal places. The deterministic calculations use no simulation seeds. The tests include exhaustive joint outcomes and a separate brute-force reserve search.

To audit your own already aligned groups, pipe a headerless numeric CSV into the local tool. Use one chronological row per complete group, durations in seconds from the same withdrawal trigger to confirmed readiness of each worker. Keep width and operating regime fixed. Split by group, never by worker. The tool reports the held-out chance of delay, excess time and cases with only one laggard. Do not silently drop timeouts, failed handoffs or censored observations. The tool assumes fully observed durations. It has no network or persistence step.

```sh
grep '^flare_n1x8,' joint/samples.csv | cut -d, -f3-10 | .lab/lending-env/bin/python -m lending.observed --fit 5
```

This smoke test uses rank read times to demonstrate the format. It should report one late group out of five, with zero single-laggard groups.

## Two experiments with separate targets

### A. Known return deadline

We model a training gang pausing while another role temporarily borrows B workers. The decision uses the announced window, a known credit rate and checkpoint age, and earlier timing samples. Assume enough interruptible demand, no contention with the remaining trainers and no online serving penalty beyond the credit discount. We do not predict the true window, estimate that discount or simulate request routing. See the separate [inference experiment](INFERENCE.md) for why GPU busy time can overstate useful work. The [handover protocol](RETURN.md) remains necessary even after economic admission.

**Data path.** [SwapServe snapshot](https://github.com/abhishekdhakaab/swapserve/tree/5d16d911bffbafc4767dac7f8f766340508fbf25/results/gb) via the existing [parser and archive hash](handover/logs.py). Keep all matched level-2 events in g1_logs and g2_logs, excluding smoke logs and the distinct g experiment. Nineteen log files yield 922 events. Sleep duration covers only one component. Prefix length is floor(n/2) within each file. A second partition fits g1 and evaluates g2. Neither creates a global wall clock across files. Both include stock, codec and host-kv, pooled and separately.

Anchor activation and return to the 2B Rollouter-on-TrainPoll row of [BiDiRL Table 5](https://arxiv.org/abs/2607.09207v2), 5.54 and 4.20 seconds, with a 4B check at 7.70 and 5.59 seconds. For each event, add sleep time minus the fit median to the egress anchor. This transports jitter between platforms as a sensitivity assumption. The paper does not provide the distribution used here. Normal state restoration is inside the anchor. Only a forced, additional reload draws on [MLCommons Storage v3 70B load times](joint/v3loads.csv), using the first five for costing and the last five for evaluation. Mean cost is exact for a linear penalty with independent loads. The larger checkpoint intentionally stresses a cost mismatch. No GPU model or training workload is claimed to match across artifacts. The intact-rank check uses the first five versus last five reads per system from [MLCommons Storage v2](joint/samples.csv). See [input provenance](JOINT_METHODS.md) for both.

**Exact law.** For d independent equal-size domains, each domain has one draw from the discrete worker CDF F. The largest time has CDF F^d. If each domain has one worker, the second largest has CDF F^d + d(1−F)F^(d−1). Otherwise it equals the largest. A single borrowed worker has a zero runner-up. The stress model adds a common 5 s stall with probability p after taking these order statistics. Empirical quantiles use the first CDF crossing. Ties succeed. No resampling of individual workers increases the real sample size. Even observing zero misses at a fixed threshold would need 299 independent groups for a one-sided 95% upper binomial bound below 1%, since 0.99^299 < 0.05. Reusing the calibration set or assuming stationarity after a workload switch would invalidate that interpretation.

**Accounting.** W is the announced duration, A ingress, b the lead, u useful credit, G training width, M and S the largest two returns. On early demand, subtract the surprise from b only in the delay calculation. In these cells recall has already started before the surprise.

```text
gross     = B × u × (W − A − b)
delay     = max(0, M − b)
with_hot  = max(0, min(M, max(S, b + activation)) − b)
restart   = restart_enabled and delay > grace
net       = gross − G × (delay + restart × (age + extra_read)) − rent
```

For a substitute use with_hot as delay. Evaluate its mean by subtracting the excess of M above b + activation and adding back the excess of S there. A hit means exactly one outstanding worker at activation. Partial delay reduction can also occur if multiple workers are still pending then. The target is readiness of the whole training job. A substitute never frees the original device. Holding one substitute costs the entire W on every offer including refusals, or 300 seconds under the fixed-cycle sensitivity. This favors substitutes by ignoring any further occupancy, shard rebuilding and subsequent join costs. The no-spare cases charge no rent. A refused offer has zero gross and training loss. Restart cost comes after waiting for release and does not overlap with it. Age is uncommitted progress at the pause, with no future checkpoint while paused. Age −1 disables restart. A real runtime might recover in parallel or retain state, making the penalty smaller.

**Decision rules.** Compare `none`, mean group time, worker and group P99, worker quantile 1−0.01/B (union bound), historical maximum and group P99 + 1 second. Reject nonpositive gross. `fixed` chooses one extra margin from 0, 0.1, 0.25, 0.5, 1, 2 or 5 seconds using only fit cost over the same scenario mix. `veto` also rejects nonpositive expected net at group P99. `priced` searches above that floor over support points, support minus grace and, if applicable, support minus activation and the fixed margin grid. Abstention is always available. Expected utility is piecewise linear between these breakpoints. `cliff` uses max(group P99, historical maximum − grace). `pair` compares that and group P99 under the same cost calculation. Both are post-hoc simplicity checks. A spare never relaxes the original P99 floor for these policies.

[Cases](lending/results/cases.csv) gives all 30 environments including 1–64 borrowers, common domains, surprise timing and shifted stalls. The base has B=8, G=64, d=8, grace=1 s. Cross 10/12/20/30/60/120 s with u in 0.02/0.1/0.5/1 and age in −1/0/30/120/600. [Groups](lending/results/groups.csv) reports per-opportunity means, with `conditional` measured among accepted offers only. A blank denominator is undefined. `wins`, `losses` and `changes` compare paired cells with group P99. Equal grid weights are a diagnostic. [Offers](lending/results/offers.csv) contains decisions for six representative environments. [Spares](lending/results/spares.csv) compares matching policies with and without capacity, including reoptimization. Break-even is gross incremental net before rent divided by average reserved duration.

The [history check](lending/results/history.csv) integrates over binomial counts for the 0.5% stress case, truncating below 1e−12 remaining mass, then fitting p as observed stalls divided by group count. Other timing inputs stay fixed. [Influence](lending/results/influence.csv) removes one prefix file at a time. [Events](lending/results/sleep.csv) and [ranks](lending/results/ranks.csv) use unshifted observations. These are sensitivity tests, with no inferred population incidence.

### B. Capacity that can shrink during a loan

[Sublet artifact](https://github.com/yebof/sublet/tree/6cb655d9652f157bbf5d8920790e069fa8330f41/code/analysis) provides the source, reference JSON and two derived arrays. The loader executes only the pinned pure functions drops, buffer_fracs and buffer_curve. It independently checks every drop and compares the three quantiles over six horizons for 26 series to the authors' [reference](https://github.com/yebof/sublet/blob/6cb655d9652f157bbf5d8920790e069fa8330f41/code/analysis/out/a9_notice_buffer.json) to 1e−12 absolute and relative tolerance. [Reproduction](lending/results/sublet.csv) uses full series for that check only. The paper includes its own held-out comparison in Supplement S-F.6. This study asks a separate question about conditional exposure of integer group loans.

* [Alibaba Spot GPU](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2026-spot-gpu), via [a1](https://github.com/yebof/sublet/blob/6cb655d9652f157bbf5d8920790e069fa8330f41/code/analysis/a1_lender_spotgpu.py). Node capacity less high-priority demand reconstructed from submission time, duration and requested resources, clipped at zero after a one-week warmup. Each series has 50,993 slots. Use the four Figure 2 pools for Spot, with A10 and GPU-series-1 shown separately.
* [Alibaba MaaS](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2026-maas), via [a2](https://github.com/yebof/sublet/blob/6cb655d9652f157bbf5d8920790e069fa8330f41/code/analysis/a2_lender_maas.py). Top 20 clusters, 2,016 slots each. Treat offline work as deferrable. Weekly peak total allocation proxies for fixed capacity. This full-week normalization uses retrospective information. A constant capacity offset cancels in absolute drops but affects inventory and fractional rules. Neither dataset establishes placement feasibility.

Starting at floor(N/2), issue one offer each H slots while the full horizon fits. For slack x and minimum y over the current and next H slots, fit the historical drop x−y. Windows share boundary observations. Calibration uses only complete windows ending before the split. The reference P99 and P99.9 use the upstream nondecreasing envelope over shorter horizons. A zero history has zero absolute drops. Round reserves up, inventory down, and lend every remaining whole group. Exposed groups are the positive difference between lent groups and floor(y/width). We count each affected offer once regardless of deficit size. Reserved inventory plus fragments plus lent inventory equals total whole inventory. No deduction for mid-window service duration and no causal claim of eviction.

Compare maximum drop, fractional loss, a median split on starting slack with a global fallback below 300 slots, rolling daily updates on the preceding half-length and the two endpoint policies. A post-hoc rule raises the P99 buffer to the smallest integer with at least 300 admitted calibration slots and at most 1% conditional misses. It abstains when infeasible. Both numerator and denominator change, so the code enumerates integer reserves by cumulative counts. Fit windows overlap and are not independent. The six start offsets are robustness checks on the same observations. Whole-group counts and pooled fractions are in [capacity](lending/results/capacity.csv), [pools](lending/results/pools.csv), [calibration](lending/results/calibration.csv) and [offsets](lending/results/offsets.csv).

The two-bin, rolling and fractional controls do not have access to future values. The additional admitted rule, offsets, file deletions, finite history and two-margin comparisons were added after seeing the main results. No result here is a benchmark endorsement or a full serving-system comparison.
