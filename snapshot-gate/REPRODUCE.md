# Reproduce the comparison

The [manifest](sources.json) pins five public source archives by commit and SHA-256. Only the [Snapshot guide PR](https://github.com/ai-dynamo/snapshot/pull/1436) tree supplies the proposed YAML and its resume handler. The Go implementation is the [Snapshot main revision](https://github.com/ai-dynamo/snapshot/commit/c0ab5c184d20cd37842c26a5b8424e5478bd2e30). The replay checks the controller readiness file, post-restore controller file, container configuration types and Go lifecycle hook files against the PR.

## One command after environment setup

Start in this directory. Tested on macOS arm64 with Python 3.12.14, Go 1.27.5 and BSD patch. Use a disposable virtual environment. The two extra wheel lists are import dependencies for this test, not complete server distributions. No live model, GPU, Kubernetes or Docker is needed. The first run downloads public sources, wheels and Go modules. The replay starts transient servers only on loopback and uses a fresh in-memory admin value. Review the pinned sources before executing them.

```sh
set -eu
scratch="$(mktemp -d)"
python3.12 -m venv "$scratch/venv"
. "$scratch/venv/bin/activate"
e=../sglang-restore/evidence
python -m pip install --only-binary=:all: -r "$e/requirements-macos-arm64.txt"
python -m pip check
python -m pip install --only-binary=:all: --no-deps --target "$scratch/http" -r "$e/http-extra-macos-arm64.txt"
python -m pip install --only-binary=:all: --no-deps --target "$scratch/tests" -r evidence/test-extra.txt
python -B verify.py --cache "$scratch/cache" --extra "$scratch/http" --test-extra "$scratch/tests"
python -B evaluate.py
```

After the first pass, keep the archive cache and Go module cache for an offline replay with `GOPROXY=off`. Prepositioned archives are named `snap.tgz`, `guide.tgz`, `night.tgz`, `release.tgz` and `sg.tgz`. A different archive digest stops the replay. A change in GitHub's archive format can require a fresh audit. All source modifications use temporary copies.

### Independent public GPU data

The [CI artifact](https://github.com/ai-dynamo/snapshot/actions/runs/49109036532/artifacts/16676963696) may require a GitHub login and may expire. The recorded [aggregate result](evidence/public-ci.json) includes only a selection of timing and hardware fields. With the original ZIP, pass `--ci /path/to/report.zip` to the command above or run `python -B artifact.py /path/to/report.zip`. The ZIP digest must match. The controller experiments are independent of that download.

### Record layout

| File | Unit of observation |
|---|---|
| [observations.csv](evidence/observations.csv) | Three logical polls for each of nine stationary scripts. Columns include the authenticated reference, direct unauthenticated status, readiness, release callbacks and exit code of the exact Python check in the documentation diff. |
| [controller.csv](evidence/controller.csv) | Actual Snapshot gate calls against seven Qwen-based states. With time held at 0, 999 and 1000 ms, the controller stops on its first grant. A zero status indicates no request was due. |
| [handoff.csv](evidence/handoff.csv) and [restore-patch.csv](evidence/restore-patch.csv) | Each row restarts the in-process scheduler fixture. Only the first successful grant leads to notification attempts. A tick of -1 means the gate stayed closed for all three polls. The hook sequence contains HTTP replies. For pipeline parallelism the first stage alone owns the public state. Later stage fields do not represent independent replicas. |
| [race.csv](evidence/race.csv) | A second controller completes the transition between the prepare POST and a hypothetical startup waiter's first read. No process was terminated. |
| [pairs.csv](evidence/pairs.csv) | Controlled comparisons stratified by supplied layouts, injected one-rank conditions and topology changes. The aggregate rows are counts across intentionally chosen cases, not sample estimates. |
| [sensitivity.csv](evidence/sensitivity.csv) | A separate deterministic 1,000-phase calculation. No empirical distribution is inferred. |
| [Go HTTP hook tests](loopback-probe/probe-tests.txt) and [gate tests](controller/gate-tests.txt) | Standalone Go regression output. See the [driver](loopback-probe/README.md) and [gate harness](controller/README.md). |

### What executes

1. The [replay](verify.py) compiles both Go probes inside a fresh upstream tree. The [controller test](controller/guide_gate_test.go) uses the entire original `checkpoint_readiness.go`. On macOS a named-file build links unused Kubernetes event and status symbols to functions that panic on use. No gate behavior is substituted. Reconciliation beyond the readiness gate is outside scope.
2. [chain.py](chain.py) loads the SGLang HTTP app with Uvicorn and the upstream checkpoint test fixture. It enters `_mark_server_up` after simulated warmup, with memory saver and startup prepare enabled and generation checks disabled. Authentication and loopback requests execute. The pause flag is mirrored for the upstream readiness method. The fatal startup handler raises in the harness. Models, actual worker processes, rank transport and device effects are represented by upstream fixtures.
3. The [Go driver](loopback-probe/main.go) resolves the real target port before mapping it to loopback. The [read-only alternative](relay.py) checks health then authenticated status, accepts only 200 and prepared, and returns no engine data. In this test only the local path and port are overridden. No public endpoint or Snapshot API field was added. The manual Python code in the [guide patch](guide.patch) is separately executed with only the port changed.
4. The controller check and handoff are distinct experiments. The latter uses the upstream one-shot hooks and a fixed three-tick driver. The [resume handler](https://github.com/ai-dynamo/snapshot/blob/58d2a46a0ed2e856c0059dcee4884aed5838de46/docs/using-snapshot/sglang/restore/8-gpu.yaml#L79-L107) comes from the hash-checked PR manifest. Only binding and the port change. There is no CRIU image. An immediate in-place notification deliberately exposes ordering. A real capture and restore may take much longer. A tick counts a possible attempt, with no claim about actual retry latency.
5. The fixed SGLang nightly source, v1.0.1 and main must match every recorded row. Main with the [restore patch](../sglang-restore/restore.patch) must match the alternate handoff table and the same other three tables. The fixture spans TP=1 or TP=8 as specified in each recipe. It does not simulate expert traffic, load the container images or run tensor computation.
