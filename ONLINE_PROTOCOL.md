# When can the scheduler know?

Local design record before running the new controllers. This reuses previously examined capacity traces. An independent check already exposed the aggregate rolling-window baselines (100, 300 and 1,000) for the primary capacity split. We have seen GenTD26 schema, counts and scales. This is an engineering audit with a chronological holdout, not a blind trial.

## Decisions and stopping criterion

Start with the simplest policy that targets a 1% miss budget. Compare earlier information, finer context and feedback with recalculating the P99 on every opportunity. A lower miss rate bought with greater idle capacity alone does not count as a win. Seek a reduction in both shortfall and waste at comparable or lower risk against the long window and a window selected before the test. Check persistence across pools, time blocks and delays. Compare equal-cost and equal-exposure alternatives and show when they reverse. Prefer the window if there is no consistent advantage. Keep any positive result scoped to its data source. Do not claim production handover gains.

## Capacity

Use all Sublet slack arrays. Focus on the paper's four Spot and twenty MaaS series. Report the remaining two separately. Keep the previous forward half split, 30-minute commitments every six samples and eight-GPU groups. At time t slack through t is visible. A label for start j is the maximum drop through j+6. Use only labels whose ends have arrived. Every control gets the same timestamps, including refused offers. Compare a frozen P99, sliding 100/300/1000 matured starts (higher empirical quantile), higher static protection, a history-selected window, feedback using old predictions, and headroom context. Test an early warning using the proven lower bound on the unfinished drops. Include the same warning using completed observations only. Check additional label latency, narrower and wider gangs and alternate start phases.

Score any lost group against all offers and admitted offers separately. Report lent share, excess promises and unused capacity that could have survived the whole horizon in GPU slots. Price one excess unit at 99 idle units, also vary this exchange rate. A warning is a strictly more conservative action than the rolling reference before the next outcome. Its target is a would-be shortfall under that reference. Count false alarms, uncovered events, partial reductions, newly introduced misses and extra idle capacity. Do not count lower exposure as recovery performance.

## Switching times

Use the public GenTD26 diffusion pipeline update and base model latency files as separate production proxies. Keep chronological timestamp batches intact. Use the latter half of the time grid for scoring. Main split uses positive observations, with a zero-inclusive sensitivity. Start with two ticks of reporting delay and test alternatives. Compare short/long and history-selected P99, online error feedback, and stratification by prior GPU duty where available. No same-tick covariates. Compare excess seconds and unused margin, threshold crossings, warnings and failures. Report results by blocks of time rather than treating simultaneous measurements as independent. Loading is only a proxy for GPU return. There are no actual loans, rejected action labels or synchronized training restarts here.

## Timeliness

Separately inject a change with known onset, a stationary null and a one-off shock. Count alarms, missed episodes and detection delay including late feedback. Compare simple recent counts and cumulative evidence at similar false-alarm rates. No real series provides a labelled start time for a change in risk. Distinguish detecting a sustained shift from forecasting the first event. Publish failures as well as benefits, raw summary counts, executable policies, source checks and a finite recommendation.
