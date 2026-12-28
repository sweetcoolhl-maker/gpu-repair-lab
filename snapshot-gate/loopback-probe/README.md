# Snapshot loopback probe

This small Go client imports the agent's actual HTTP hooks. It runs a single check or notification against 127.0.0.1. The client reads a SnapshotJob YAML with the upstream API type. It resolves named ports before remapping to a test port, then calls Check followed by Probe or Notify. A transport wrapper records status while the upstream handler decides success.

## Pinned inputs

The implementation comes from [Snapshot c0ab5c18](https://github.com/ai-dynamo/snapshot/tree/c0ab5c184d20cd37842c26a5b8424e5478bd2e30). The manifests come from [the proposed #1436 guide at 58d2a46a](https://github.com/ai-dynamo/snapshot/tree/58d2a46a0ed2e856c0059dcee4884aed5838de46/docs/using-snapshot/sglang/capture). The main snapshot of the Qwen example uses an app.py wrapper without checkpointReadinessProbe. It does not configure the proposed /health action. The agent's lifecyclehooks package, checkpoint_readiness.go and API container_config_types.go match across both source revisions.

## Build and verify

From this directory with Go 1.27.5 on PATH, build inside the upstream agent module. The package is internal to that module. This command only compiles the HTTP hook dependency tree and the driver. The complete agent daemon requires Linux.

```sh
set -eu
here="$PWD"
mkdir -p snapshot-src snapshot-guide
curl -fsSL https://codeload.github.com/ai-dynamo/snapshot/tar.gz/c0ab5c184d20cd37842c26a5b8424e5478bd2e30 -o snapshot-src.tgz
curl -fsSL https://codeload.github.com/ai-dynamo/snapshot/tar.gz/58d2a46a0ed2e856c0059dcee4884aed5838de46 -o snapshot-guide.tgz
echo "5d3944df8f0a7090bdbb721fdf9c7f45e011bfd6216fd79cd9ccc7aa9518ddf5  snapshot-src.tgz" | shasum -a 256 -c -
echo "a7e8bce722eaacc7d040839b412abc824bbb454de9b8be30f326828e489631b8  snapshot-guide.tgz" | shasum -a 256 -c -
tar -xzf snapshot-src.tgz -C snapshot-src --strip-components=1
tar -xzf snapshot-guide.tgz -C snapshot-guide --strip-components=1
diff -r snapshot-src/agent/internal/lifecyclehooks snapshot-guide/agent/internal/lifecyclehooks
diff snapshot-src/agent/internal/controller/checkpoint_readiness.go snapshot-guide/agent/internal/controller/checkpoint_readiness.go
diff snapshot-src/api/v1alpha1/container_config_types.go snapshot-guide/api/v1alpha1/container_config_types.go
export SNAPSHOT_GUIDE_CAPTURE="$here/snapshot-guide/docs/using-snapshot/sglang/capture"
mkdir -p snapshot-src/agent/cmd/loopback-probe
cp main.go main_test.go snapshot-src/agent/cmd/loopback-probe/
export GOWORK=off CGO_ENABLED=0 GOTOOLCHAIN=local
(
  cd snapshot-src/agent
  go test -mod=readonly -count=1 -v ./internal/lifecyclehooks ./cmd/loopback-probe
  go build -mod=readonly -trimpath -o "$here/probe" ./cmd/loopback-probe
)
```

The recorded Go tests exercise three recipe files with 15 GET and 12 POST observations. The loopback fixtures test redirects, timeout, success, service errors and a deliberately misleading 200 response carrying a preparing state. No real model or cluster is launched by these tests.

## Run against a test service

Use only local services prepared for this experiment. The last command triggers an actual POST to the configured resume path.

```sh
job="$SNAPSHOT_GUIDE_CAPTURE/qwen3-0.6b-snapshotjob.yaml"
./probe --manifest "$job" --port 8000
./probe --manifest "$job" --port 8000 --path /ready
./probe --manifest "$job" --port 8001 --notify
```

A valid invocation prints one JSON object even when the check fails. Status 0 indicates that no HTTP response was observed. The ready field means the upstream hook returned nil for this single attempt. A successful POST alone cannot establish that the restored service is ready. Exit code 2 signals invalid input. The override flag intentionally changes the requested path. No arbitrary destination host or authentication header is supported.

The [agent's HTTP implementation](https://github.com/ai-dynamo/snapshot/blob/c0ab5c184d20cd37842c26a5b8424e5478bd2e30/agent/internal/lifecyclehooks/http.go#L108-L143) ignores the body, does not follow redirects and accepts only 2xx. The [checkpoint gate](https://github.com/ai-dynamo/snapshot/blob/c0ab5c184d20cd37842c26a5b8424e5478bd2e30/agent/internal/controller/checkpoint_readiness.go#L88-L151) also checks that the container is running, counts consecutive successes, observes delays and resets on container replacement. This driver models a local pod IP and the manifest's API defaults. It does not execute the gate, agent reconciliation, restore retries, CRIU or GPU capture. The restore hook uses a numeric port in all three manifests. The driver uses the source template for its fixture and does not reconstruct a destination pod.
