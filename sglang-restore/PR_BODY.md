# [Fix] checkpoint: Preserve prepared ranks on refused restore

## Motivation

A refused [checkpoint request](https://github.com/sgl-project/sglang/blob/77f0a90153afcded1083401b527b97b79da478ff/python/sglang/srt/managers/io_struct.py#L2253-L2275) promises no change. With two data-parallel ranks, let one finish draining while the other is still preparing. Send restore before the status probe turns green.

Both versions return HTTP 400 with `preparing`. On main, rank 0 nevertheless resumes its KV cache. When rank 1 drains, the next status is **503 restoring**. A controller waiting for a safe capture can keep polling indefinitely without another transition. With this change the same poll returns **200 prepared**.

The documented sequence in [#44523](https://github.com/sgl-project/sglang/issues/44523) already avoids this ordering. This fixes the effect of a rejected request, including an in-place restore, without changing that sequence. No production incident is assumed.

## Modifications

Use the group state already read under `checkpoint_lock`. Refuse `PREPARING` with the existing message and return the existing failure on `FAILED`. Neither case sends a restore command. Keep dispatching for `RESTORING` so a retry can finish partial progress. The state query also reports prepare-specific preconditions, so a generic success check would be too broad.

The decision uses the observed state. If the final rank drains just after the read, the caller may need one retry where main could have succeeded. This does not fence other controllers or roll back failures after dispatch.

## Accuracy Tests

No model math changes. The existing registered CPU module exercises real managers and tokenizer methods with simulated rank communication and memory callbacks.

```sh
PYTHONPATH="$PWD/python" SGLANG_USE_CPU_ENGINE=1 python -m pytest -q \
  test/registered/unit/managers/test_scheduler_checkpoint_manager.py
```

- Base [eefd3368](https://github.com/sgl-project/sglang/commit/eefd3368f5a670e2969a9718e2662d49308f0314) passed 10/10. With just the test diff, 10 passed and 2 failed. With the complete diff, 12/12 passed.
- The DP regression checks a refused restore followed by drain, status and a normal restore. The extended TP case checks a failure on a non-replying rank. The retry test catches a guard that also blocks `RESTORING`.
- Retested on [77f0a901](https://github.com/sgl-project/sglang/commit/77f0a90153afcded1083401b527b97b79da478ff) with local candidate `60baa948a051434bc76140b1e880b27b6a9a8009` and the same two-file diff. All 12 passed, also on [34b66b97](https://github.com/sgl-project/sglang/commit/34b66b97824235f180cb9fc7fb9b436d7f63b747). [Reproduction and logs](https://github.com/sweetcoolhl-maker/gpu-repair-lab/tree/main/sglang-restore) include the five in-process ASGI scenarios. No live GPU or process snapshot was used.

## Speed Tests and Profiling

No changes to token generation. In the valid restore trace both versions issue one state query and one restore command. A known refusal issues only the query with this change. These are control messages, not latency measurements.

## Checklist

- [x] Ran the repository pre-commit hooks and targeted Ruff checks on both files.
- [x] Verified across-rank consistency and idempotent redelivery in the existing test module under the [unit test rules](https://github.com/sgl-project/sglang/blob/77f0a90153afcded1083401b527b97b79da478ff/.claude/rules/unit-test-admission.md).
- [x] Reviewed the API documentation. Callers still poll status before capture.
- [x] Reviewed model accuracy and performance scope. No inference benchmarks apply to this control change.
- [x] Checked the code style and reviewed the diff using the [simplification guide](https://github.com/sgl-project/sglang/blob/77f0a90153afcded1083401b527b97b79da478ff/.agents/skills/simplify-pr/SKILL.md).
