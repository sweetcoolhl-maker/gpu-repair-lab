# Snapshot checkpoint gate with the SGLang guide

The test compiles the entire unchanged [checkpoint_readiness.go](https://github.com/ai-dynamo/snapshot/blob/c0ab5c184d20cd37842c26a5b8424e5478bd2e30/agent/internal/controller/checkpoint_readiness.go#L88-L151). It calls newCheckpointGate, the actual handler's Check, then runProbeIfDue using an injected reconciliation time and a real HTTP server on loopback. The test loads the [guide's Qwen SnapshotJob](https://github.com/ai-dynamo/snapshot/blob/58d2a46a0ed2e856c0059dcee4884aed5838de46/docs/using-snapshot/sglang/capture/qwen3-0.6b-snapshotjob.yaml) and applies the [CRD defaults](https://github.com/ai-dynamo/snapshot/blob/c0ab5c184d20cd37842c26a5b8424e5478bd2e30/api/v1alpha1/container_config_types.go#L41-L65) absent from the YAML. The fixture replaces the pod IP and remaps the named api port after verifying its original value of 8000. The container's Ready bit stays false.

## Replay

Use the pinned Snapshot and guide archives from the [Go driver instructions](../loopback-probe/README.md). Use absolute paths for both roots. Start in this directory with Go 1.27.5 on PATH. These commands expect both archives to be unpacked under the sibling loopback-probe directory.

```sh
set -eu
src="$(cd ../loopback-probe/snapshot-src && pwd)"
guide="$(cd ../loopback-probe/snapshot-guide && pwd)"
export SNAPSHOT_GUIDE_CAPTURE="$guide/docs/using-snapshot/sglang/capture"
export GOWORK=off CGO_ENABLED=0 GOTOOLCHAIN=local
dest="$src/agent/internal/controller"
echo "c7d16cc04fc463eb3afbb978f2eec2da9278cdc926d4d1f9f4bd8cf1d970b254  $dest/checkpoint_readiness.go" | shasum -a 256 -c -
echo "99b1b71f2da77a8221afc623782fc005804c0d33f6577b3989f50b4606f97e53  $SNAPSHOT_GUIDE_CAPTURE/qwen3-0.6b-snapshotjob.yaml" | shasum -a 256 -c -
cp guide_gate_test.go guide_gate_link_test.go "$dest/"
cd "$dest"
# First time only, populate the dependency cache with network access.
go test -mod=readonly -run '^$' checkpoint_readiness.go guide_gate_test.go guide_gate_link_test.go
# Set GOPROXY=off for offline runs after populating the module cache.
go test -mod=readonly -count=1 -v -run '^TestLoopbackGuideGate$' checkpoint_readiness.go guide_gate_test.go guide_gate_link_test.go
```

Recorded on darwin/arm64. The full agent depends on Linux mount and CRIU facilities. In the named-file command Go includes the explicitly named link file even with its build constraint. That file supplies only the unused getCheckpointGate Kubernetes event and status symbols. Either side effect would panic. The probe and gate have no replacements. A full Linux controller package build can instead copy only guide_gate_test.go and run `go test -mod=readonly -count=1 -v -run '^TestLoopbackGuideGate$' .` with its normal dependencies. The recorded run used the named files.

## Reading gate-tests.txt

Seven cases make 30 gate calls and 22 HTTP GETs. Every step checks the server request count, HTTP response, success streak, grant and next scheduled time. The ms and next_ms fields are logical times, measured from the fixture origin. A value of -1 means no timer. A zero status with GET=0 means no request was due.

- Both one and two consecutive 200 responses carrying a preparing body grant capture at their respective thresholds. Increasing the threshold delays this persistent false signal by one logical second. An application must expose capture readiness through its HTTP status for this policy to distinguish these states.
- 503 and 500 each reset the streak. Probes skip early reconciliations. A late check sets the following deadline from its actual invocation time.
- A new container ID discards the prior streak and uses its own start time. Without an initial delay it may be checked before the old timer. A non-running container waits for a status event.

The injected body is a counterexample for HTTP semantics. It does not establish that any production application returns that response. The test ends at the first grant and makes no claims about a later state change, live queue scheduling, capture, restore, GPU readiness or service latency.

## Optional live loopback observation

From the same upstream controller directory, with the environment above, point at a test service that accepts GET requests. The path defaults to /health. By default the schedule is a single check at 0 ms and the guide threshold is one.

```sh
SNAPSHOT_GATE_PORT=8000 SNAPSHOT_GATE_PATH=/health SNAPSHOT_GATE_THRESHOLD=2 \
SNAPSHOT_GATE_TIMES_MS=0,999,1000,2000,3000 \
go test -mod=readonly -count=1 -v -run '^TestLoopbackGuideLive$' checkpoint_readiness.go guide_gate_test.go guide_gate_link_test.go
```

The live mode advances logical time without sleeping. The HTTP exchange and its timeout use wall time. A test pass means the observations succeeded. Read the logged ready field to determine whether the gate opened. There is no attempt to change the live service's internal state.
