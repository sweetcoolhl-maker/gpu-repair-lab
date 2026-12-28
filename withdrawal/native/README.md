# Native two-frontend withdrawal check

A functional test of Dynamo's TCP request and response planes, file discovery, HTTP service and retry path. It runs the upstream CPU worker with a TinyLlama tokenizer fixture. No GPU kernels, weights, external database or Kubernetes cluster are used. SIGKILL followed by wait confirms death of one child process. It does not confirm device release or a successful allocation to a replacement job.

## Reproduction

Use a disposable Linux arm64 VM with loopback enabled. The measurements used QEMU TCG, two virtual CPUs, Debian 12 arm64 and CPython 3.11. The virtual machines had no network adapter or host mount. Install the packages and fetch the stock source before isolating the guest. Reserve loopback ports 8001, 8002, 8031, 8032, 8051 and 8052. Run from this directory, with a clean Python environment. Elapsed time in emulation is unsuitable for latency comparisons.

```sh
set -eu
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install ai-dynamo-runtime==1.8.0 pydantic==2.12.5 uvloop==0.24.0 \
  pydantic-core==2.41.5 annotated-types==0.9.0 typing-extensions==4.16.0 typing-inspection==0.4.5
rev=d904f5439aa9f7607710e1a4eda6577629945376
curl -fLsS "https://codeload.github.com/ai-dynamo/dynamo/tar.gz/$rev" -o dynamo.tar.gz
tar -xzf dynamo.tar.gz
src="$PWD/dynamo-$rev"
mkdir -p runs
for migration in 0 1; do
  for grace in 0 5; do
    python native_withdrawal.py --source "$src" --migration "$migration" --grace "$grace" \
      >"runs/p$grace$migration.log" 2>&1
  done
  python native_withdrawal.py --source "$src" --migration "$migration" --grace 5 --exit-first \
    >"runs/p5${migration}exit.log" 2>&1
done
python verify_native.py runs/p*.log > rerun.jsonl
python verify_native.py
```

The last command checks the bundled six stale-discovery cases and three live-discovery controls. The preceding command extracts each rerun record, checks HTTP success against the cumulative business count on the surviving worker and counts retry events in native logs. A rerun can legitimately differ. Startup readiness, file observation, retry suppression and connection invalidation use real timers. Do not compare traces byte for byte.

The arm64 wheel SHA-256 was `38274c65610c8f78d91268d69ad40175316bc38af8c8c5dd340e2b3c9fbe4885`. The seven Python source files checked by the launcher were identical in the upstream snapshot and v1.8.0. The compiled Rust service is the PyPI 1.8.0 release. Direct dependencies include the official runtime and uvloop. The launcher uses the default asyncio loop. The six stale-discovery observations used the launcher before adding the optional observer branch. The branch is off by default and the stale path has the same bounded client and request order. The launcher calls make_engine and run_input directly, bypassing the CLI. It loads the unmodified worker and only the hash-checked _DiscoveryMirror class from the upstream integration test.

## Protocol

Both frontends share workers A and B, round robin and the same migration limit. The live frontend watches the worker discovery directory. For the stale frontend the upstream mirror refreshes files every 100 ms and suppresses deletions throughout the run. This is deliberate fault injection. Each frontend warms up with two two-token nonstreaming chat requests. The worker counters must each reach two. The harness requests manual drain of A, then polls until drained. It does not send traffic during the grace period.

For the four standard cases run four batches of four chats in the fixed order live, stale, live, stale. Confirm that A has stopped accepting requests, then kill only the child process for A and wait for its exit. Send four more chats to live, then four to stale. In the two exit-first cases omit all 16 pre-exit chats. Every HTTP 200 must contain a stop finish reason. Migration events are read from the native logs. Worker rejection is checked separately, since a dead process cannot reject a request.

There is one observation per case. Built-in retries can change depending on whether the second stale request arrives while a failed route is still temporarily suppressed. No effect size or production failure rate can be inferred. The fixed live-first order favors the stale frontend by granting it extra observation time. There are no concurrent business requests, streams with emitted tokens or active jobs at drain. The test isolates two failure paths under the same worker population. It does not implement an acknowledgment protocol or measure its overhead.

## Observer-only extension

For a second, separate matrix both frontends read the live directory. There is no mirror in these three runs. Keep the same worker pair, warmup, 16 sequential drained chats, worker exit and eight post-exit requests. All three cases disable migration. They all use an identical temporary copy of the CPU worker with one added test route. The live source tree is left alone. The new route accepts only the specified worker ID during finite routing grace. Under the worker lock it brings the local admission deadline forward. This endpoint is a test-only single-drain fixture. It is not a supported API and has no production epoch, identity or restart protocol.

The harness first checks that a local observer client in each frontend sees both A and B. A side thread then polls their view of the endpoint membership, starting just before the drain request. Both observers must report exactly B. This does **not** certify that a production router has applied the update, that a previously selected request has reached its destination or that in-flight work has completed. Passive cases do not wait for observers before traffic. The acknowledgment case can trigger early closure only after both observer replies. All cases wait for the ordinary worker state to become drained before starting requests and confirm child exit separately.

```sh
python native_withdrawal.py --source "$src" --migration 0 --grace 5 --observe ack > runs/oack.log 2>&1
for grace in 0 5; do
  python native_withdrawal.py --source "$src" --migration 0 --grace "$grace" --observe passive \
    >"runs/obase$grace.log" 2>&1
done
python verify_native.py runs/o*.log > observer-rerun.jsonl
```

All observer times use one monotonic clock in each guest, relative to initiating drain. The observer fields report when the test harness received a response with only B. The drain field reports when a poll first returned drained. The reap field includes 16 chat requests and the subsequent SIGKILL and wait. These are records of event ordering under emulation, not deadline guarantees, GPU timing or a release-latency benchmark.

## Evidence format

Each JSONL row corresponds to one disposable guest. The log verifier joins each native HTTP ingress event, migration decision and HTTP response using the HTTP request span identifier. It checks the client status sequence, the survivor's cumulative request count and the admission invariant before producing the sanitized rows. Trace counts include the four warmups. The event request number is one-based and excludes warmups. Each event carries the retry reason, decision, attempt field and tokens already completed. The logs require Dynamo's normal INFO output. The data intentionally exclude run identifiers, URLs, worker IDs, request IDs and emulation boot logs. The packaged rows can be audited offline, while a fresh run allows verifying the join against the generated raw logs.

## Source checks

- The [upstream withdrawal test](https://github.com/ai-dynamo/dynamo/blob/d904f5439aa9f7607710e1a4eda6577629945376/tests/runtime/test_worker_withdrawal_e2e.py#L40-L82) defines the mirror that suppresses deletes. Its [CPU fixture](https://github.com/ai-dynamo/dynamo/blob/d904f5439aa9f7607710e1a4eda6577629945376/tests/runtime/withdrawal_worker.py#L24-L105) provides the worker handler and counters.
- [WorkerDrain](https://github.com/ai-dynamo/dynamo/blob/d904f5439aa9f7607710e1a4eda6577629945376/components/src/dynamo/sglang/drain.py#L164-L188) makes repeated drains idempotent and starts the grace interval after unregistration. This is why the observer extension uses a separate test route.
- [Client instance IDs](https://github.com/ai-dynamo/dynamo/blob/d904f5439aa9f7607710e1a4eda6577629945376/lib/runtime/src/component/client.rs#L614-L652) come from the discovery source. The [routing snapshot](https://github.com/ai-dynamo/dynamo/blob/d904f5439aa9f7607710e1a4eda6577629945376/lib/runtime/src/component/client.rs#L915-L957) updates asynchronously on source changes or a reconciliation timer. The [default interval](https://github.com/ai-dynamo/dynamo/blob/d904f5439aa9f7607710e1a4eda6577629945376/lib/runtime/src/component/client.rs#L23-L46) and the worker's grace interval are independent.
