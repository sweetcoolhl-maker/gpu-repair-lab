# Measuring a partial inference withdrawal

[中文决策](SHRINK.md) · [Pre-scoring design](SHRINK_PROTOCOL.md) · [Evidence](shrink/results/) · [Checks](test_shrink.py)

The prior 28.87% deficit reduction survived reproduction. Its translation into better request service failed the matched GPU-time test. This experiment compares allocation rules inside a serving model. There is no head-to-head runtime benchmark against an installed serving stack.

## Audit an existing run locally

Python standard library only. Run from the repository root.

```sh
python3 -m shrink.audit vllm shrink/example.json
python3 -m shrink.audit vllm detailed.json --ttft 2000 --tpot 50 --gap 250 --min-smooth-rate 0.95
python3 -m shrink.audit dynamo requests.jsonl --duration 60
```

The included [synthetic example](shrink/example.json) has three attempts, one failure, one single-token success and one completion with a 320 ms stall. Two pass the joint mean-latency test, only one passes with the stall guard. The last two commands expect local files. The tool emits aggregate JSON only and makes no network calls. Detailed files can contain generated text and error messages. Keep them local.

* For [vLLM generation results](https://github.com/vllm-project/vllm/blob/1bb2b81397493e7f94f678392d748780b5377398/vllm/benchmarks/serve.py#L1452-L1469), save a single JSON object using `vllm bench serve --save-result --save-detailed` with the usual model and load flags. Supply aligned `output_lens`, `ttfts`, `latencies`, `itls`, `errors` and elapsed `duration` in seconds. The adapter treats nonempty errors or zero successful tokens as failures. It requires one observed interval per adjacent token to claim a known maximum. Chunked streams may lack this evidence. Even aligned streaming chunks can differ from actual device token times.
* For [Dynamo Planner Gym](https://github.com/ai-dynamo/dynamo/blob/d904f5439aa9f7607710e1a4eda6577629945376/gyms/planner-gym/src/autoscaling_arena/scorecard.py#L72-L166), export one aligned JSON object per offered request with explicit `terminal_status` or `status`. A completed row needs actual positive `output_length`, `ttft_ms` and, for multiple tokens, `itl_ms` or legacy `e2e_latency_ms`. A present null ITL fails that constraint. Include `max_gap_ms` if measured independently. Include failed rows and set elapsed seconds. An explicit null `first_admit_ms` fails admission. This adapter expects the window and cohort to be selected before export.
* Thresholds are inclusive milliseconds. The primary convention waives ITL for one token. The stricter count uses the Dynamo default on ordinary rows with undefined single-token ITL. For multiple tokens the mean uses (last − first)/(emitted − 1) unless an explicit ITL is supplied. The gap guard bounds the largest reported adjacent-token gap. Unknown gaps enter the upper bound only. With `--min-smooth-rate`, exit 0 when the lower fraction meets the target, 1 when even the upper fraction misses, 3 when more evidence is needed. Without the flag, the CLI reports counts without a threshold decision.
* Preserve one terminal row per logical request and time from original arrival. Separate attempts must be joined by the caller before scoring. The CLI cannot discover silent omissions, deduplicate retries or infer why a stall occurred. Compare runs with equal arrivals, durations, model, hardware, output lengths, warmup, deadlines and charged GPU time. Also report owner release violations.

## Reproduce the paper checks and replay

Tested on CPU with CPython 3.12.14, NumPy 2.5.5, Go 1.18.3 and curl. Run in a fresh virtual environment. Go uses only the standard library. First run downloads pinned public artifacts. Later runs can use the verified cache offline.

```sh
python3.12 -m venv .lab/shrink-env
. .lab/shrink-env/bin/activate
python -m pip install numpy==2.5.5
python -m unittest -v test_shrink
python -Werror -m shrink.study
python -m pip install pytest
PYTHONPATH=.lab/shrink/cache python -m pytest -q .lab/shrink/cache/test_scorecard.py
```

The study copies [the existing timing reader](inference/engine/data.go) and [the new replay](shrink/engine/) into a temporary Go package, runs tests and vet, rebuilds all 12 tables, and compares bytes. Use `--cache DIR` to change cache, `--out DIR` to keep a separate run. The last command is optional. It ran 54 upstream tests, with three unregistered mark warnings outside the upstream test suite. Compiling selected pinned functions executes third-party code. Hashes and exact paths are in [the upstream adapter](shrink/upstream.py) and [the Sublet loader](lending/inputs.py).

[Provenance and regeneration of the checked-in arrival and timing inputs](INFERENCE_METHODS.md) include the original Azure license, authors, source links and Vidur attribution. See [the capacity audit](ONLINE_METHODS.md) for the history and timing rules. These sources were observed independently. No row associates an actual serving request with a real spot withdrawal. No prompts, third-party client logs or model weights are distributed in this study.

## Reconstruct each allocation

1. Use the four Alibaba Spot slack proxies in [Sublet](https://github.com/yebof/sublet/tree/6cb655d9652f157bbf5d8920790e069fa8330f41/code/analysis). Take every sixth five-minute sample starting halfway through each trace, requiring the endpoint to exist. At each decision, the latest complete training label starts six samples earlier. Compute all 91 policy and control histories with the original [margin code](calibration/capacity.py). Recheck the previous promised and shortage totals per policy and pool.
2. Round inventory down and reserve up, then lend whole groups of eight. Lower indices first. Each active group provides eight independent TP1 replicas. Physical supply within a lease follows its running minimum. A withdrawn group cannot reenter until renewal. At the boundary only the new assignment matters for serving. The older shortage metric also includes this endpoint. Count positive boundary changes as starts and negative ones as renewal exits. Starts equal all mid-lease withdrawals plus renewal exits plus final active replicas.
3. Fix a permanent worker per possible borrowed index. For workload normalization only, the width of each pool is its observed maximum rounded down to groups of eight. The 6,336 lanes are synthetic. Availability per lane is fully described for this finite replay by previous activity, 0–6 consecutive active slots, and next activity. At dataset boundaries missing neighbors are off. [Supply code](shrink/supply.py) counts exact intersections of prefix ranges for all 28 histories. For the changed subset it subtracts identical paths at the same pool, index and time. Tests compare both calculations to direct enumeration. This is exact for this assignment and warmup model. It does not model rack placement, physical identity loss or cross-pool routing.

## Replay a request cohort

* Use 19,365 Azure conversation and 8,819 code invocations. Keep positive lengths with prompt plus output up to 8,192 and output up to 2,048. Cycle length is last arrival plus one second. Divide offsets and cycle by load multiplier. Rotate by 0, ¼, ½ and ¾ cycle. Input is common to all arms. Score arrivals in [0, 1800) after 300 seconds of warmup. Previous activity supplies a warm borrowed worker at −300. Warmup models a constant previous final slot. There are no arrivals after the cohort, and remaining work drains under the next boundary assignment. The no-new-traffic tail makes recovery optimistic. This estimator gives eventual cohort completions per offered second. It does not measure steady-state departures per wall second.
* Admit first attempts FIFO within a lane, preferring the permanent worker on ties. Fail first admission after 10 seconds. Up to eight live sequences per worker. Use an atomic prefill and decode batches of up to 16 steps, stopping at a completion or after an iteration straddles recall. No length-based admission. The [timing table](inference/timing.csv) interpolates A100 Llama-3-8B TP1 costs with a 0.5 ms charge per prefill or decode step. Long prompts can delay decoding. The pooled sensitivity shares a queue across two lanes with a second traffic phase offset by ⅜ cycle. Both borrowed workers have the same history. Normalize paired totals by two. This is a local pooling test.
* On withdrawal, let an in-flight kernel finish, release the source after any serialized KV export, and prioritize ready recoveries on permanent workers at the next free slot. Original arrival and first emitted token persist. Retries cannot be withdrawn again. Rebuild uses prompt plus emitted prefix minus one token in a new prefill. Restart regenerates the prefix, suppressing duplicates under deterministic generation. Copy rounds live KV to 16-token blocks at 8,192 tokens/GiB for BF16 keys and values, 32 layers, eight KV heads and dimension 128. The destination can resume without extra allocation or deserialization cost. There is no idle-session cache, shared-link contention, admission oracle or model loading interference.
* Service counts belong to the arrival cohort. Device costs belong to transitions in [0, 1800), including the previous lease ending at zero. Charge startup inside occupied time and add release overrun, including KV egress. A withdrawal at 1800 may affect cohort outcomes, but its device cost belongs to the next window. The final artificial exit has no next cost window. Finite service histories truncate older queue state. A simulator with continuous traffic and actual GPU release acknowledgements could change the estimates.

| Mode | Timing assumptions |
|---|---|
| rebuild | 10 s activation and 50 ms retry delay, illustrative |
| warm | 1.2736475 s, [median weight wake only](inference/switches.csv) in ten A40 cycles |
| slow | 111.3 s, [ShuntServe](https://arxiv.org/abs/2606.18600v1) 70B node replacement scale |
| copy, congested | 10 or 0.63 GiB/s per source plus 50 ms retry. The latter approximates 3.9 GiB / 6.2 s in [Portix](https://arxiv.org/abs/2612.31839v1) |
| restart, retry500 | 500 ms retry, with full regeneration or prefix rebuild respectively |
| fail, instant | abandon live work, or ideal zero activation, transfer and retry delays with kernel overrun retained |
| pooled | rebuild with two lanes sharing a queue |
| drain2, drain10 | rebuild with admission to every borrowed worker paused in the last 2 or 10 s before renewal, even if renewed |

The slow and warm numbers come from different systems and models. Transfer cost need not scale linearly. These are stress axes. The lead time, queue timeout, launch charge, SLOs, synthetic widths and routing assumptions require workload-specific validation. We added lower rates ⅛ and ¼, pooling, changed-only comparisons, the explicit second historic comparator and drain trials after seeing initial results. No holdout or statistical independence is claimed.

## Inspect the evidence

* [Supply](shrink/results/supply.csv), [weights](shrink/results/weights.csv) and [common histories](shrink/results/common.csv) reproduce device transitions. Column pALB is the previous bit A, length L, next bit B. [Raw paths](shrink/results/paths.csv) contain 13,440 rows, two workloads × five rates × four phases × twelve modes × 28 histories. Aggregate phases before taking ratios. Weighted copies of a request are not independent observations.
* [Service](shrink/results/service.csv) reports absolute results. [Deltas](shrink/results/delta.csv) subtract each control from local. Rates are fractions. Multiply changes by 100 for percentage points. Completions and useful tokens exclude failed requests. TTFT, TPOT and gap misses use attempts as denominator and may overlap. Goodput is jointly qualified requests per second. Strict uses 500/15 ms. Smooth adds the 250 ms gap limit to 2000/50 ms. GPU seconds per lane are borrowed occupancy including late release. Goodput per GPU also charges one permanent GPU per lane.
* Promised uses the [original shortfall mixture](calibration/results/context.csv), 0.506447983 of rel300_995 and the rest rel300_975. Breaches uses 0.077324136 of w300_q1000 and the rest frozen. Whole trajectories are mixed across hypothetical fleets. Exposure reweights the first pair separately per scenario using observed occupied GPU seconds. This grants hindsight and may change promised volume and training risk. Neither comparator jointly fixes both budgets. [Frontier](shrink/results/frontier.csv) maximizes each outcome separately at equal exposure across listed simple rolling, relative, binned, frozen and zero-loan controls. Values there are per offered request.
* [Changed](shrink/results/changed.csv) excludes identical lane histories. [Sensitivity](shrink/results/sensitivity.csv) splits the main experiment by pool, six contiguous blocks or phase. Missing exposure rows mean the control pair cannot bracket the target, including block 5. [Drain](shrink/results/drain.csv) subtracts normal rebuild from each pause policy on the same allocation.
* [Reference counts](shrink/results/upstream.csv) run selected unmodified vLLM and Planner Gym scoring functions on the same observations, three simulated cohorts, four measured logs and a boundary case, under both profiles. Native tests cover the Dynamo scorecard separately. Durations for public records are placeholders for count checks only. [Paired results](shrink/results/paired.csv) join [SwapServe records](https://github.com/abhishekdhakaab/swapserve/tree/5d16d911bffbafc4767dac7f8f766340508fbf25/results/gb/requests) to the expected IDs, models, arrivals and lengths. Discard the first 30 s. A zero gap value disables the guard. Counts compare one resident and one prefetch run per rate, not repeated trials or a loan intervention.
