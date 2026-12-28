# Reproduce the handback experiments

[Chinese report](HANDBACK.md) · [Design](HANDBACK_PROTOCOL.md) · [SGLang diff](handback/sglang.patch) · [Training setup](handback/training/README.md) · [Same-round bridge](handback/training/BRIDGE.md)

## Quick verification

Use Python 3.12 with assertions enabled. The offline evidence checks need only the standard library. They do not replay a model.

```sh
python3.12 -m unittest -q test_handback handback.training.test_evidence handback.training.test_bridge
python3.12 -m handback.training.bridge --verify-only --output handback/training/bridge.jsonl
```

For the SGLang replay use Git, curl and msgspec. Run from the repository root. The first invocation fetches the pinned public archive. For offline runs supply a directory containing that archive named src.tgz with the --cache option.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install msgspec==0.19.0
python -m handback.study
python -m handback.study --issues .lab/owner/data
```

The first study compares nine rebuilt tables byte for byte, including the framework results and two training summaries per launch. The second also fetches three issue bodies if absent, requires exact SHA-256 matches and checks two numeric extracts. If an issue body has changed, use the first command and inspect the new source separately. Never commit the data cache. Use --output with a new directory to keep rebuilt tables. The two intentionally failing tests appear only when the new regression tests are run against the unmodified mixin. All original tests and all patched tests must pass.

To rerun actual PyTorch CPU/Gloo work, use the [training instructions](handback/training/README.md) and [bridge instructions](handback/training/BRIDGE.md). Use an environment with local loopback, process spawning, POSIX file locks, sufficient local memory and a compatible CPU PyTorch wheel. The bridge downloads the pinned Dynamo code through [the previous study's loader](withdrawal/upstream.py) if needed. Expect different timings. The bridge validates causality, current generations, complete group decisions and parameter digests.

## Isolating the proposed upstream change

Pinned [SGLang tree](https://github.com/sgl-project/sglang/tree/8998452f67ffba3496d4330f5c2ab532122fd005). Apply the patch in a disposable checkout with the upstream test dependencies if the full environment is available.

```sh
patch_file="$PWD/handback/sglang.patch"
git clone https://github.com/sgl-project/sglang.git .lab/sglang-review
cd .lab/sglang-review
git checkout --detach 8998452f67ffba3496d4330f5c2ab532122fd005
git apply --check "$patch_file"
git apply "$patch_file"
PYTHONPATH=python python -m pytest -q test/registered/unit/managers/test_scheduler_checkpoint_manager.py
```

This full-package command is provided for upstream review. Locally [fixture.py](handback/fixture.py) verifies the entire source archive, selects exact method and message class bodies via Python AST, and runs the upstream unittest fixture. It loads the checkpoint manager, the relevant tokenizer methods, HTTP response mapping, actual msgspec structures, release/resume methods and KV gate. The import graph is narrowed. Response serialization is replaced by a namespace, route decorators and class initialization of the weight updater are omitted, and the CI registration function does nothing. The upstream CPU fixture supplies threads, test communicators, and pause/continue callbacks. The matrix adds no-op device synchronization, no real model runners, and recorded memory saver callbacks. The release-failure case uses the upstream test's failure callback so a deliberately failed rank does not strand a peer in a device barrier. These tests run no actual CUDA frees or remote HTTP requests.

Three suites check the [original 10 tests, added tests on stock, and patched code](handback/results/checks.csv). The new tests cover a busy DP peer, a failed nonleader TP peer and permissible redelivery after partial progress. [matrix.py](handback/matrix.py) adds all proper nonempty DP masks at sizes 2, 3 and 4 crossed with TP sizes 1 and 2. The 27 failure cases inject once per logical rank across these six shapes. The 48 controls span eight schedules at each shape. Across three policies this yields 357 rows. These are exhaustive small-state cases for those masks and chosen interleavings, without population rates.

- Stock executes the original restore. Client uses a fresh state preflight and skips if preparing or failed. Patch makes the same decision inside the existing lock using the query already in the method. Count scheduler fan-outs of the operation and optional client preflight, excluding instrumentation. Each is a logical call, not a measured network RTT.
- The index in mixed cases is a DP readiness bit mask. In tp_failure it is the flat failed rank. KV counts track closed release gates. Blank counts identify mocked failure cases. A refusal with a resume callback is distinct from other ranks making normal progress while a command is processed.
- In stale_poll another owner restores and starts a new partially prepared cycle after any preflight. In old_restore the delayed command arrives in a later fully prepared cycle. In progress the last peer becomes ready between the first STATE sample and subsequent action. A second explicit restore is reported separately, outside the main counts.
- The assumed lifecycle is one tokenizer control owner per group. The patch does not add a distributed transaction, a durable generation identifier or a fence against direct calls through another control path. It preserves the existing aggregate treatment of RESTORING. No assertions about crash atomicity or cross-tokenizer serialization are made.

## Data and limitations

[Extraction code](handback/evidence.py) verifies the bodies of [slime #1136](https://github.com/THUDM/slime/issues/1136), [slime #1497](https://github.com/THUDM/slime/issues/1497) and [vLLM #59055](https://github.com/vllm-project/vllm/issues/59055) against their pinned digests. The issue search used both release_memory_occupation and wake_up in the bodies of THUDM/slime, radixark/miles and verl-project/verl. These two examples have a visible release response and later timers. Timestamps from concurrent processes are only second-resolution and may be reordered. A visible training metric is weaker evidence than a durable commit. The vLLM figures are separate author-reported ranges, with original units preserved. No raw issue body, user logs, model inputs, host addresses or VM images are redistributed.

The [lead-time diagnostic](handback/results/lead.csv) charges a prefetched trial the positive remainder of its largest measured per-rank host preparation time after a hypothetical advance notice. This does not rerun contention. The [same-round table](handback/results/milestones.csv) derives from bridge trials using [chain.py](handback/chain.py). Its last column is for the designated last rank, including delayed owner cleanup after a rejected handback. Bridge trials and the two training campaigns have separate clocks. Neither is a measurement on a real GPU.

Prior work was checked in [TIDE v1, Table 3](https://arxiv.org/pdf/2611.17924v1#page=10) and [Clasp v1, Figure 18](https://arxiv.org/pdf/2612.14743v1#page=11). Duplicate screening covered SGLang issue and PR searches for checkpoint_restore, PREPARING, PREPARED, RESTORING, partial restore and DP rank, plus [#44523](https://github.com/sgl-project/sglang/issues/44523), [#45769](https://github.com/sgl-project/sglang/pull/45769), [#51398](https://github.com/sgl-project/sglang/pull/51398), [#56332](https://github.com/sgl-project/sglang/pull/56332), [#58195](https://github.com/sgl-project/sglang/pull/58195) and [#59239](https://github.com/sgl-project/sglang/pull/59239). This is a bounded search as of 2026-12-28.
