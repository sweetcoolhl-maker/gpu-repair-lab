# Native SGLang checkpoint manager test matrix

The three logs run the complete registered CPU test module against intact [SGLang source at eefd3368](https://github.com/sgl-project/sglang/tree/eefd3368f5a670e2969a9718e2662d49308f0314). They import the actual scheduler checkpoint manager, request structures and tokenizer control mixin. No test harness extracts methods, substitutes packages or rewrites imports. Source and patch hashes are recorded in matrix.json.

| Source | Pass | Fail | Observation |
|---|---:|---:|---|
| Unmodified source and tests | 10 | 0 | Original coverage |
| Tests only | 10 | 2 | A prepared peer resumes when another peer is still preparing or has failed |
| Full patch | 12 | 0 | The two regressions pass and the partial-restore redelivery case is preserved |

The new redelivery test passes even on the original implementation. It protects an existing behavior. The other failures consist of one new case and an additional assertion path in an existing case.

## Replay

Use Python 3.12 on macOS arm64 with a local patch command and a disposable virtual environment. Run in this directory. The argument pointing to restore.patch can be adjusted to its local path.

```sh
set -eu
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements-macos-arm64.txt
python -m pip check
rev=eefd3368f5a670e2969a9718e2662d49308f0314
curl -fsSL "https://codeload.github.com/sgl-project/sglang/tar.gz/$rev" -o sglang.tgz
python run_pytest_matrix.py sglang.tgz ../restore.patch
```

The replay verifies the input digests and the four relevant files per variant, then runs pytest in fresh source trees. It requires the same test outcomes as the logs, including the two failures on the tests-only tree. Each pytest invocation uses the following command from its source root with the virtual environment activated.

```sh
PYTHONPATH="$PWD/python" PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
SGLANG_USE_CPU_ENGINE=1 HF_HUB_OFFLINE=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -B -m pytest -p no:cacheprovider -v test/registered/unit/managers/test_scheduler_checkpoint_manager.py
```

The requirements file is the complete package snapshot of the isolated environment used to collect the logs. It is a subset of the broader SGLang distribution sufficient for this test. The recorded platform is CpuSRTPlatform. PyTorch also detected Apple MPS, activating SGLang's own Apple compatibility support during import. The tests do not perform GPU work. Local paths in the logs are replaced with placeholders and trailing whitespace removed. Timings describe test execution only.

## Boundary

The [registered test](https://github.com/sgl-project/sglang/blob/eefd3368f5a670e2969a9718e2662d49308f0314/test/registered/unit/managers/test_scheduler_checkpoint_manager.py) supplies the scheduler callbacks and threading barriers for multiple ranks. The injected OOM exception is intentional. The matrix checks lifecycle behavior at Python control-plane level. It cannot establish distributed process liveness, checkpoint durability, physical KV release or GPU memory recovery.

## Additional checks

From this directory, keep the environment and archive created above. The first command checks the redelivery test against an intentionally overbroad guard. It modifies only a fresh temporary tree. The optional second run also exercises HTTP and repeats the guard check.

```sh
python -B ../verify_extra.py sglang.tgz
# Optional HTTP replay on the recorded Apple Silicon host
python -m pip install --no-deps --only-binary=:all: --target .http-deps -r http-extra-macos-arm64.txt
python -B ../verify_extra.py sglang.tgz --http-extra .http-deps
```

[repro.py](../repro.py) enters the real SGLang ASGI application through HTTPX in memory. It publishes a dummy model configuration and creates a random per-run bearer value for the framework's admin middleware. No server port is opened. It binds the checkpoint methods to the upstream test fixture. The launch lifecycle, process capture, model loading, hardware and real distributed communication are outside this check. HTTP imports use SGLang's default Apple platform with the forced CPU engine disabled. The extra wheel list records the import environment for this narrow route probe. It is not a complete inference installation.

Each CSV records the response state alongside the two rank states immediately after the request. The `rpc` and `callbacks` columns include only events within the request. Draining a lagging rank outside a request and delivering the first partial restore are explicit steps in the fixture. In the boundary scenario, drain occurs inside the state read after the reply is formed. In the failure scenario, a stack trace for an injected exception on standard error is expected. [verify_extra.py](../verify_extra.py) checks every row against [main](http-main.csv) and [patched](http-patched.csv), including responses to retries.

To see the minimal trace directly from a clean checkout of the pinned source, set `LAB` to the absolute path of the `sglang-restore` directory and run the following before and after applying the patch.

```sh
SGLANG_USE_CPU_ENGINE=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONPATH="$PWD/python:$LAB/evidence/.http-deps" python -B "$LAB/repro.py"
```

The [additional baselines](recheck.txt) were checked separately using Git. The recorded candidate is a local commit in a private working copy. The tree can be regenerated with `git apply --index` as shown in the [review notes](../README.md). The GitHub project contains only the two-file patch and the review materials for this change.
