# Recovery contract study

Local protocol. The 24.921% decomposition and toy four-rank and sender concentration examples are already known. This is an adversarial follow-up, not blind confirmation.

1. Recreate the original paired 2 × 2 (route visibility × objective). Compare with lexicographic hot-first, single-group restore, partially warm jobs, stale hints and the same estimated makespan objective. Vary candidate coverage from zero to three, validity across dependencies, common bottlenecks, probe penalty and slow-path cost. Do not weight scenarios by assumed production frequency. Use a per-shard fallback control. A claim about an algorithm requires beating a baseline with the same information.
2. Exercise actual NVIDIA NVRx local checkpoint discovery and clique planning on pinned code and real CPU collectives. Keep session, logical ranks and shapes fixed. Change only the replica groups after writing, remove one holder, and test if global ID coverage implies an executable plan. Include untouched groups, loss of all copies, strict vs expanded communication scope and a durable earlier checkpoint. Check recovered tensor values. Report failures by phase, no GPU claims.
3. Enumerate all holder-loss masks for small worlds. Compare topology preflight with a cheap fixed-clique check and with preserving the original read groups where legal. Charge fallback in lost steps. Compare routing at replication factors 2–4 with deterministic striping, accounting for the receiving bottleneck. Report modeled byte bottlenecks separately from measured timing.
4. Reject a general performance claim if a simple rule ties or if it depends on isolated fast-path candidates, guaranteed valid hints, free verification or unrealistic network headroom. No PR to upstream.

## Added before running the multi-process experiment

Test a placement-side intervention under hard read domains. Keep live holders fixed. Only unstarted replacement roles are interchangeable. Compare fixed, sorted first-fit, fewest-options first, minimum-change matching, and permission to reuse writer groups. Count necessary and avoidable durable fallbacks separately. Exhaust feasible placements independently. This abstracts restart placement before rank launch, with no in-flight renumbering.

## Paired time experiment after reading the counts

The single missing-source example needed 8 local attempts for full retry and 5 with reuse. Before timing, fix 24 paired blocks per size and fault, reverse order within each block, one excluded warm-up block, clean and one disappeared file, 12 KiB and 3 MiB per shard. Check fixed input, equal manifest verification, same Gloo protocol, payload equality and timing losses. Time only planning through CPU receive and agreement, excluding earlier discovery. Report all rows. Do not extrapolate a savings percentage from read counts.

## Decision audit after the Gloo mask outcomes

Use the 16 measured recovery outcomes as an input to a separate, synthetic victim choice test inspired by Kueue #18825. Three equally eligible four-rank jobs. Free exactly one gang. Same release time and training throughput. Vary every combination of the three loss masks. Separate clean, one missing holder per job, and full stress grid. Set ages since last save to (1,2,3) or (1,4,7) steps to put the gap inside or outside the three-step fallback interval. Compare progress, save, global discovery, fixed-domain and writer-domain recovery. Test whether a lower-bound ordered scan can match full information using fewer runtime queries. Include one extra loss after the scan. Price the queries and report when even a correct decision costs too much. No frequencies or traces for this section.

## Additional negative controls after observing the first three timings

Deleting a selected file guarantees a retry. Enumerate deletion of each of the twelve files (not only the four selected ones). Match both retry methods on the same plans. Separately time healthy reads against a plain planner with no hash or gate, and a gate without hashing. Use 12 blocks with rotated and reversed order per size, and one excluded warm-up block. Include the clean-path tax. These controls are exploratory. Preserve the first three paired runs above.

## Review amendment

An independent review found that hashing raw bytes alone missed dtype and shape aliases. Keep the three early timing runs plus the additional control run in initial/. Repeat three times with schema validation and inject wrong dtype, shape, and truncated files. Count a query as an additional feasibility evaluation only. Once the full location map is available a controller may compute feasibility locally. With unchanged writer domains even this computation is unnecessary given global coverage.

## Separate DCP control

The upstream PyTorch #204632 reproduction was already known. Exercise the installed CPU wheel with a single writer and reader in fresh local directories. Stop a child after the first file closes or after all data files close, before metadata publication. Compare overwriting one path with publishing a new generation by replacing a pointer. Measure stale pointers, actual values loaded and storage cost with both default packing and separate files. This reproduces an existing issue, with no claim of novelty or a production storage protocol.

## Robustness test after seeing stale decisions

The exact fresh choice can lose after another holder disappears. Use the measured 4-rank layout to test a no-regression rule against each fixed reference (save, global). Only switch for a strict benefit now and nonnegative benefit after every single extra holder loss, computed from partitions and masks. Include two additional lost holders as an out-of-contract stress test. Report when the guard simply abstains. No oracle identifying which holder will fail.
