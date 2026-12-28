# Review draft for Snapshot #1436

[Proposed guide](https://github.com/ai-dynamo/snapshot/blob/58d2a46a0ed2e856c0059dcee4884aed5838de46/docs/using-snapshot/supported-frameworks/sglang.md#L19-L35) · [Suggested wording and manual check](guide.patch)

Could we narrow the statement about when `/health` returns 200? It can succeed while preparation is still in progress. On the pinned SGLang revision, startup checks the HTTP code of prepare. Its body can still say preparing. With generation checks disabled, health can then succeed without checking the release.

I replayed the three SnapshotJob manifests against SGLang's Python HTTP app, using the upstream scheduler test fixture. All three idle cases passed. When I held one rank busy and then injected a release failure, I observed 200 on health and 500 on checkpoint status. The Go gate also admitted the failed state after two successive health successes. This is a deterministic CPU counterexample to the stated guarantee. It does not establish a production failure in the supplied layouts.

I would document the synchronous preparation assumption, keep the pipeline limitation explicit, and recommend checking authenticated status inside the source container before a manual PodSnapshot. A direct change to the status path returned 401 with the current probe. The authenticated GET use case fits the existing [#1540](https://github.com/ai-dynamo/snapshot/issues/1540) discussion. The manual check cannot protect an automatically triggered SnapshotJob.

The [review thread](https://github.com/ai-dynamo/snapshot/pull/1436#pullrequestreview-6352920343) raised the nightly image pin. [SGLang v1.0.1](https://github.com/sgl-project/sglang/releases/tag/v1.0.1) now includes the routes. The same CPU test produced the same result there. The image and GPU path still need validation before updating the pin.

[Code, recorded traces and reproduction](https://github.com/sweetcoolhl-maker/gpu-repair-lab/tree/main/snapshot-gate)
