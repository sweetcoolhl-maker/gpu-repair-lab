# Online lending calibration audit

[Chinese report](ONLINE.md) · [Design record](ONLINE_PROTOCOL.md) · [Published tables](calibration/results/) · [Tests](test_calibration.py)

## Reproduce

From the repository root with CPython 3.12.14, NumPy 2.5.5 and curl.

```sh
python3.12 -m venv .lab/online-env
.lab/online-env/bin/python -m pip install numpy==2.5.5
.lab/online-env/bin/python -m unittest -v test_calibration
.lab/online-env/bin/python -m calibration.study
```

The study checks nine public files by SHA-256, regenerates 15 CSVs in a temporary directory and compares all bytes. Use `--cache DIR` for an alternative cache or `--out DIR` to write tables instead. Warm runs need no network. Only the synthetic episodes use randomness. No cluster or model weights are needed. Source revision IDs and hashes are in [sources.py](calibration/sources.py) and [the existing Sublet loader](lending/inputs.py).

The [streaming implementation](calibration/stream.py) receives consecutive five-minute observations for one pool. It makes no scheduling changes. Supply the actual time index. It rejects duplicates and resets on gaps. None indicates insufficient history, never a positive admission. With 1,000 complete historical starts and six slots per horizon the first output arrives on the 1,006th sample. Compare the four integer GPU suggestions only at a commitment boundary. Independent overlapping loans would double count the same slack.

```python
from calibration.stream import Monitor

policy = Monitor(horizon=6, width=8)
for tick in range(1006):
    advice = policy.observe(tick, 80)
assert advice["w1000"] == advice["local"] == 80
```

## What is observed at a decision?

**Capacity.** Use the pinned [Sublet artifact](https://github.com/yebof/sublet/tree/6cb655d9652f157bbf5d8920790e069fa8330f41/code/analysis) with the [same input limitations](BORROW_METHODS.md). The four primary Alibaba Spot series approximate slack from submitted high-priority demand. Two additional series are separate. The 20 MaaS series assume deferrable offline jobs and use full-week peak allocation as a retrospective capacity proxy. Absolute differences cancel this constant. Available inventory and conditional features still depend on the proxy. No trace reveals rack, GPU compatibility or parallel recovery. No online stream was collected here.

For slack x, the score for a start j is x[j] minus the minimum over j through j+h inclusive. At t use starts through t−h−lag only. Offers every h steps from floor(N/2) while labels fit. At extra reporting lag the current inventory remains visible, and historical drop features wait. Skip any first offer with fewer than 1,000 scores and compare with fresh1000 on those same starts. At each offer lend the positive remainder after rounding slack down, reserve up and inventory down to whole groups. An offer breaches if the future low cannot support the loan. Overlapping history is correlated. Adjacent test offers share a boundary. Different phases are repeated views of the same data.

* `w100`, `w300`, `w1000` use the upper order statistic at index ceil((n−1)q) from zero, q=0.99. `_q995` means q=0.995. `maximum` uses the largest of 1,000. For 100 samples P99 equals the maximum under this convention. `linear` checks interpolation. `frozen` is the earlier Sublet historical envelope. `selected` minimizes the 99-weighted validation loss over the three P99 windows in the latter part of the training prefix. It falls back to 1,000 with fewer than 100 validation offers.
* [Conformal PID reference](https://github.com/aangelopoulos/conformal-time-series/blob/b729c3f5ff633bfc43f0f7ca08199b549c2573ac/core/methods.py) by Angelopoulos et al., [paper](https://arxiv.org/abs/2307.16895v1). Run the original trailing_window and aci_clipped functions at every start with alpha 0.01, length 1,000, ahead 6. ACI learning rate 0.001 and burn-in 100. Replace the removed NumPy infinity alias and progress bar only. Check our rolling result against the original at all 28,834 primary offer boundaries. Keep the author's update order and clipping behavior. This is a reference implementation, distinct from the more recent delayed-feedback methods.
* `mature` raises the 1,000-start P99 to at least the largest of the most recent h completed drops. `partial` raises it to the largest drop already observed from one of the unfinished starts, never the eventual drop. `both` applies both. `last` uses the last completed drop. `two_windows` takes the larger P99 from 100 and 1,000.
* `local` uses 300 nearest starting inventories within the completed 1,000, breaking ties by most recent start. `local995` uses 99.5%. `local_guard` adds the completed-drop floor. `rel` computes a rolling quantile of drop divided by max(1, starting slack), scaled back by current slack. `fraction` is rel1000_990. `bin` chooses the same side of the median starting slack, ties on the low side, falling back to the full window below 100 samples. The streaming implementation is checked against the batch replay on every offer for four rules, including both tie cases in the unit tests.

**Switching times.** [Alibaba GenTD26](https://github.com/alibaba/clusterdata/tree/3858992ca41bf92082e6d6522ddf0bebd14e838b/cluster-trace-v2026-GenAI). Credit to Lin et al., *Understanding Diffusion Model Serving in Production*, SoCC 2025, and Lin et al., *FlexPipe*, EuroSys 2026. Use pipeline, base model, LoRA update and GPU duty observations. Values are anonymized and scaled. Keep timestamp order on the released 1,441-point grid, with 57 nominal seconds between samples. Convert published milliseconds to seconds. No identifiers or raw traces are redistributed. Loading records can be correlated across components and containers. They are not independent training handoffs.

Score positive records at ticks 720 onward. Also test zero-inclusive pipeline data. Exclude neither slow suffixes nor busy periods. At tick t all records through t−delay are visible. Never split a timestamp batch, even at the back of a sample window. Default delay two ticks is longer than the largest nominal duration. The trace lacks true arrival timestamps, so one and six ticks are alternative assumptions. Forecast every record on the same tick before seeing any of its outcomes. `frozen` uses the available prefix at tick 720. `clock` uses 60 ticks with a 100-record minimum. `duty` conditions on the same container's t−delay utilization (zero, positive, missing), using the last 1,000 observations of the relevant category. Both fall back to w1000. `adaptive` updates the tail level by 0.005 times (0.01 minus the observed fraction exceeding the originally issued threshold) per matured nonempty batch, clipped to [0,0.1]. This variant has no claimed coverage guarantee. Select window length on ticks 360 through 720−delay, after warmup. The first two of six time blocks are diagnostic prefix blocks. Only the final four count toward the main score.

## Fairness and alarms

For capacity let S be the maximum safe whole-group count in GPU units and L the actual promise. Idle equals max(S−L,0) and short equals max(L−S,0). For latency use margin minus observed duration for idle and the reverse for short. The latter are seconds of forecast slack, with no evidence that a GPU was actually kept idle. Never pool units. Score (idle + k × short) / opportunities for k in 9, 49, 99, 199. These are exchange rates for sensitivity, with 99 corresponding to the 0.99 quantile loss. No conversion to money, restart probability or training speedup.

Warnings count conservative actions relative to w1000. `tp` and `fp` count actions on baseline failures and successes. `fn` counts baseline failures without protection. `prevented` requires eliminating the failure. A relaxed action can produce an `introduced` failure. The identity breaches = reference_misses − prevented + introduced holds in every replay. `extra_idle` counts positive differences only. Miss rate conditions on admission. Blank cells denote undefined ratios or an unavailable budget match.

[Matched loans](calibration/results/matched.csv) use one global mixture per family or per individual pool, including the frozen baseline. [Stronger controls](calibration/results/context.csv) also allow relative and median-bin controls. Enumerate all pairs whose total loans bracket the target. Choose the mixing probability to hit that target in expectation and minimize each outcome separately. This gives the control test-set hindsight. The two optimal mixtures can differ. It is a finite benchmark, with no optimality claim outside these controls. [Capacity](calibration/results/pool_frontier.csv) and [switch](calibration/results/latency_frontier.csv) frontiers use idle budget instead, allowing any cheaper single control. In particular, equal volume does not imply the same admitted windows or conditional failure rate. The 28.87% comparison is computed from the pooled short row for Spot and local in context.csv. Phase, pool and block results describe sensitivity, not independent replications.

**Episode test.** [Code](calibration/episodes.py) uses NumPy seed 2701, disjoint calibration and test draws of 4,096 paths each, 500 steps of warmup and 300 monitored decisions. Bernoulli threshold violations have probability 0.01 before onset. At onset use the same random draws with probability 0.01, 0.02, 0.05 or force a single violation. For lag d the latest available event is t−d. Compare trailing counts over 50, 100 and 300 decisions with the reset-at-zero log likelihood ratio for 0.05 versus 0.01. Fit cutoffs to 5% probability of any alarm in the null interval. Use one independent uniform per test path to break threshold ties with the calibrated probability. Count alarms from the first decision including coincidental alarms, setting unobserved delays to 300 for the restricted mean. Repeated alarm ticks are not new incidents. They are also scored against instantaneous events in separate columns. This experiment identifies change onset, not measured GPU incident rates.

**Exploratory choices.** The second pass added LoRA, extra window sizes and quantiles, interpolation, two windows, last-drop and local guard ablations, relative and median-bin controls, alternative 15/60-minute commitments, and the matched-volume comparisons. No new holdout was created for those choices. The strongest capacity result has not been independently replicated on another physical fleet.
