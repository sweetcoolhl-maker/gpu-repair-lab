# Streaming regression audit and handoff replay

[Findings in Chinese](FLOW.md) · [Design chronology](FLOW_PROTOCOL.md) · [Tests](test_flow.py) · [Data](flow/results/)

## Audit local results

Run from the repository root. No third-party package or network access is needed for the CLI.

```sh
python3 -m flow.audit flow/example.json --rate 10 --budget-ms 100 --events
python3 -m flow.audit detailed.json --rate 10 --budget-ms 100 --target 0.95
python3 -m flow.audit requests.jsonl --format gym --rate 5 --budget-ms 200
```

The first command is self-contained. Two complete streams have the same gaps in different order, one has unknown chunk sizes, and one fails. Expect one certain pass, one known budget violation and one unknown among three mean-qualified requests. The joint pass fraction among all four attempts is 25–50%. With a target, exit 0 for certain pass, 1 for certain miss and 3 for ambiguous evidence.

The other commands expect local data. Use one logical row per request, preserving initial arrival through any retry. Include failures. Deduplication and cohort selection must happen before import. No raw text is printed. Keep original files private.

* vLLM uses one detailed generation JSON object from `bench serve --save-result --save-detailed`. See [field contract](SHRINK_METHODS.md). Use the supplied TTFT and latency clocks. If a client queue is excluded upstream this tool cannot reconstruct it. Default limits are 2000 and 50 ms, adjustable with `--ttft-ms` and `--tpot-ms`. A single token waives TPOT. Explicit failures remain in the denominator.
* Planner Gym uses one JSON object per line with explicit terminal status, actual output length, TTFT and mean ITL or legacy E2E, all times in ms. Null ITL on a multi-token success is rejected. Optional `content_gaps_ms` is our event sidecar field. Native mean-only exports generally give a wide interval. Do not derive a uniform event sequence from the mean.
* A vector of N−1 valid gaps for N output tokens is treated as a complete stream. Confirm the backend's event semantics first. For other lengths the default bound uses zero and the post-first duration minus one consumption interval, floored at zero. Pass `--events` only if all content events are present, TTFT refers to the first one, each event delivered at least one visible token, and N excludes hidden or unstreamed tokens. It is inappropriate for missing events, metadata, unaligned EOS, reasoning or tool chunks. See [vLLM #27485](https://github.com/vllm-project/vllm/issues/27485) and [the stream fixtures proposal](https://github.com/vllm-project/vllm/issues/66974).
* The consumer rate and cumulative budget are deliberately required. Mean failures cannot qualify, even under a favorable burst assignment. Wait sums, unlike pass fractions, are for mean-qualified rows only. A CI threshold on this proxy needs product-specific validation. The original [gap checker](shrink/audit.py) is still appropriate for a literal maximum-event-gap contract.

## What the bound means

Assume consumption starts at the first visible token, at r tokens/s. For gap g, add 1/r to existing credit, subtract g and charge the negative part as time waiting. Carry only nonnegative credit. The finite-credit sensitivity clips that balance to 2 seconds after each gap. Unlimited credit gives total wait equal to the maximum positive prefix deficit, max over j of (elapsed after first − j/r), with j starting at one for the second token. TTFT is added separately for the total waiting proxy. No slack from a fast TTFT offsets an interruption.

With m observed content events and N ≥ m tokens there are N−m extra tokens. Let U be the wait when each event has one token. The tight upper bound U is attained by placing all extras in the last event. Placing all extras in the first event gives the tight lower bound max(0, U−(N−m)/r). This follows because every later prefix has at most N−m extra tokens available and the first-event allocation achieves that maximum at every prefix. The statement assumes unlimited usable credit. Tests exhaust integer allocations for up to nine tokens and five events, and compare the recurrence with direct prefix deficits.

[Coalescing](flow/results/coalescing.csv) groups the original delivery times into chunks of 2, 4 or 8, emitting each at its last timestamp. The final chunk can be shorter. Recompute first response, mean and exact waits under that changed transport. Hide sizes and compare the interval to that same changed stream. The endpoint control knows elapsed time E and N, giving bounds max(0, E−(N−1)/r) and max(0, E−1/r). The event control additionally knows event times, without knowing the grouping rule. Equal event and token counts are excluded. This test measures recoverable information. It does not estimate how often production clients coalesce events.

## Full replication

Tested with CPython 3.12.14, NumPy 2.5.5, Go 1.18.3 and curl. No model weights or cluster required. The study downloads public sources and executes allowlisted scoring functions from hash-pinned files. Subsequent runs with that cache are offline.

```sh
python3.12 -m venv .lab/flow-env
. .lab/flow-env/bin/activate
python -m pip install numpy==2.5.5
python -m unittest -v test_flow test_shrink
python -Werror -m flow.study
python -Werror -m shrink.study --cache .lab/flow/cache
```

Default study mode rebuilds nine CSVs in a temporary directory and compares all bytes. Use `--out DIR` to save a separate run or `--cache DIR` to change the verified download location. The last command verifies that extending the engine did not change the previous twelve tables. Go tests and vet run inside temporary packages.

### Public measurements and native controls

[Reference loader](flow/reference.py) and [prior pins](shrink/upstream.py) specify hashes, paths and commits. [SwapServe G2](https://github.com/abhishekdhakaab/swapserve/blob/5d16d911bffbafc4767dac7f8f766340508fbf25/scripts/g2_serve_trace.py) uses ShareGPT conversations, Azure Functions derived arrivals, three 7–8B models and one A40. This is unrelated to the Azure LLM arrivals used for the simulated handoffs. Verify non-mock metadata, full ID coverage, model, arrival, actual and required output lengths and ordered [client timestamps](https://github.com/abhishekdhakaab/swapserve/blob/5d16d911bffbafc4767dac7f8f766340508fbf25/bench/replay.py). Drop the first 30 s for request metrics. Swap counters and cumulative times include warmup. Do not infer per-request preemption from the client switches field, which is set to zero.

[Official](flow/results/official.csv) checks SwapServe's 10 s/100 ms fluidity against the recorded summary and the [Etalon function](https://github.com/project-etalon/etalon/blob/aeb65b2509e73b5450fb16d7f5fe9fc664431b33/etalon/metrics/metric_utils.py#L9-L47). Evaluate actual vLLM and Planner Gym functions plus the [closed maximum-gap patch](https://github.com/vllm-project/vllm/blob/ea46c026503c264ba20bd297cbc39ab9a41d42bb/vllm/benchmarks/serve.py#L691-L727) with identical rows. A one-second placeholder converts goodput to counts only. These are scoring checks, not installed server benchmarks. [Exports](flow/results/exports.csv) remove event timing from those same records and restore it via the sidecar. [Permutation](flow/results/permutation.csv) isolates order with ten tokens and TTFT 200 ms.

[Playback](flow/results/playback.csv) compares cumulative wait to the original Etalon miss indicator with TTFT ignored, and the [GuideLLM playback function](https://github.com/vllm-project/guidellm/blob/b997c7b2fcd3f9137e1415d92576c02d10e8ecfc/src/guidellm/utils/audio.py#L440-L496) with one abstract unit per token. The latter always uses unlimited buffering and reports peak starvation. Compare only matching unlimited-credit rows. [Thresholds](flow/results/thresholds.csv) crosses ten gap limits, five cumulative budgets, three rates, two credit assumptions and all versus mean-qualified cohorts. The reference is a consumer model, never a human label. [Comparisons](flow/results/comparisons.csv) subtract left from right. The visible metric is first wait plus starvation. The within metric requires both mean qualification and at most 100 ms cumulative starvation. Split ordered requests into six contiguous equal-count blocks and omit each once. These are sensitivity checks, not independent replications or confidence intervals.

### Controlled withdrawals

Use the existing [Azure data, Vidur attribution and kernel assumptions](INFERENCE_METHODS.md) and [single-worker admission model](SHRINK_METHODS.md). Only the withdrawal clock changes. Both TP1 replicas are warm from −300 s. A real notice removes the borrowed worker at 0, a false notice leaves it running. Input is periodic through 360 s. Score arrivals in [−30,60) and [−60,300) separately, drain to completion and never combine the nested cohorts. Failed and timed-out requests are charged. The same streams run on every arm. Initial phases are j/16 and offset phases (2j+1)/32, j=0…15. Reusing traces means these are dependent sensitivity runs. The first protocol preceded scoring, the second preceded the offset pass. The extra 500 ms bandwidth stress, export and coalescing checks are exploratory.

[Raw windows](flow/results/windows.csv) and [aggregates](flow/results/recovery.csv) repeat owner costs once per cohort. Select a single begin, recall and either workload=all or individual rows. Grid 0 is initial, 1 is offset. For one policy at one recall status each grid contains 160 events. Totals weight arrivals, including heavy overload. Compare phase wins and per-rate deltas for heterogeneity. Only successful requests earn completion, tokens and joint attainment. First and wait sums on completed requests cannot be used alone to reward failures. Qualified uses 10 tokens/s, uncapped and 100 ms cumulative wait. Slow and fast use 5 and 20 tokens/s. Capped limits credit to 2 s. Gap-ok uses 250 ms instead of the cumulative condition.

[Policies](flow/engine/main.go) include immediate rebuild with 50 ms retry, retry500 and a matched restart with 500 ms backoff, failure, full KV transfer at 10 or 0.63 GiB/s and admission pauses. Pauses never discard live requests. The hybrid uses the same pause, then copies all live KV only when remaining kernel time plus total rounded bytes divided by estimated bandwidth fits the 100 ms owner allowance. Otherwise it rebuilds on the survivor. No future output lengths are passed to this decision. The model gives perfect remaining kernel time, optimistic transfer startup, no background DMA, fixed throughput per event and no allocator or control-plane lag. The real owner would need device-ready acknowledgement. False alerts for hybrid and plain pause are identical because no handoff occurs. Model-load costs are measured separately in G2 and are not charged again to this hot-replica intervention.

The half-prefixed stress rows use a 500 ms pause. Estimated/actual GiB/s pairs are 10/9 for half_90pct, 8/9 for half_margin, 10/0.63 for half_shift and 0.63/0.63 for half_slow. None establishes a reliable bandwidth floor. There is no hard release guarantee or real training recovery measurement.
