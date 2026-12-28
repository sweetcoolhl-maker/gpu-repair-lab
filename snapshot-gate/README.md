# Snapshot 何时能捕获 SGLang，恢复补丁能补救吗？

[复跑](REPRODUCE.md) · [逐案数据](evidence/handoff.csv) · [配对结果](evidence/pairs.csv) · [公开 GPU 记录](evidence/public-ci.json) · [给 #1436 的评审草稿](REVIEW.md) · [文档补丁](guide.patch)

**要防止过早捕获，应在调用方确认准备已完成。要修复被拒绝的恢复请求改变其他副本状态，应改 SGLang。** 这两个修复处于不同时间点。结论基于 2026-12-28 UTC 的公开源码和评审快照。

| 优先级 | 建议 | 证据 |
|---|---|---|
| 立即反馈 | 给仍开放的 [Snapshot #1436](https://github.com/ai-dynamo/snapshot/pull/1436) 提交评审意见，修正对 `/health` 的承诺，给手动捕获补充实查步骤。这里仅提供草稿。 | [指南原文](https://github.com/ai-dynamo/snapshot/blob/58d2a46a0ed2e856c0059dcee4884aed5838de46/docs/using-snapshot/supported-frameworks/sglang.md#L19-L35) 明确认为健康检查成功意味着释放已完成。我们验证了 HTTP 200 可以与 preparing 或 failed 同时出现。 |
| 首个独立代码 PR | 仍选 [SGLang 拒绝恢复的修复](../sglang-restore/PR_BODY.md)，范围限定于拒绝时不应改变已准备副本。 | Python 主线能稳定重现。两项回归、10 行生产改动，不改变正常调用方式。**它没有减少提前放行、重试次数或最终未就绪数。** |
| 需要更多证据 | 将只读确认方案作为 [Snapshot #1540](https://github.com/ai-dynamo/snapshot/issues/1540) 的 GET 用例，先不新增默认代理、API 字段或修改全局健康检查。 | 自动化需要可信的状态来源。真实增量取决于首次探测、释放完成与进程冻结的顺序。 |

## 从真实调用链看，问题发生在哪里？

[Snapshot 当前主线](https://github.com/ai-dynamo/snapshot/blob/c0ab5c184d20cd37842c26a5b8424e5478bd2e30/docs/using-snapshot/sglang/app.py#L165-L192) 仍在自定义程序中完成 KV 释放后写就绪文件。下述 HTTP 路径属于 [#1436 的候选示例](https://github.com/ai-dynamo/snapshot/blob/58d2a46a0ed2e856c0059dcee4884aed5838de46/docs/using-snapshot/sglang/capture/qwen3-0.6b-snapshotjob.yaml#L10-L25)。不能把候选指南的问题报告成已发布的 Snapshot 控制器缺陷。

1. **启动。** [SGLang](https://github.com/sgl-project/sglang/blob/89bc68f1ddce134674d312a5d317efc56d91774e/python/sglang/srt/entrypoints/http_server.py#L2851-L2883) 在预热后发起 prepare。HTTP 200 表示请求已接受，仍可能在排空。进入 Up 之后，[关闭生成检查的 health](https://github.com/sgl-project/sglang/blob/89bc68f1ddce134674d312a5d317efc56d91774e/python/sglang/srt/entrypoints/http_server.py#L821-L839) 可以直接返回 200。[status](https://github.com/sgl-project/sglang/blob/89bc68f1ddce134674d312a5d317efc56d91774e/python/sglang/srt/entrypoints/http_server.py#L1918-L1959) 才区分准备中、准备完成和失败。
2. **捕获准入。** [Snapshot Go 控制器](https://github.com/ai-dynamo/snapshot/blob/c0ab5c184d20cd37842c26a5b8424e5478bd2e30/agent/internal/controller/checkpoint_readiness.go#L88-L151) 按周期检查连续成功次数。[HTTP 探针](https://github.com/ai-dynamo/snapshot/blob/c0ab5c184d20cd37842c26a5b8424e5478bd2e30/agent/internal/lifecyclehooks/http.go#L108-L143) 只认 2xx。它正确执行了调用方选定的条件。即使通过，[绑定检查等步骤](https://github.com/ai-dynamo/snapshot/blob/c0ab5c184d20cd37842c26a5b8424e5478bd2e30/agent/internal/controller/podsnapshotcontent.go#L233-L260) 仍先于冻结。
3. **恢复。** 原生 [HTTPPostRestore](https://github.com/ai-dynamo/snapshot/blob/c0ab5c184d20cd37842c26a5b8424e5478bd2e30/agent/internal/lifecyclehooks/postrestore.go#L72-L106) 通知 [候选示例的 resume 容器](https://github.com/ai-dynamo/snapshot/blob/58d2a46a0ed2e856c0059dcee4884aed5838de46/docs/using-snapshot/sglang/restore/8-gpu.yaml#L75-L107)，再请求 SGLang restore。此时无法改变之前的捕获时点。[作者说明](https://github.com/ai-dynamo/snapshot/pull/1436#discussion_r4868583488) 非成功回包会触发重试。服务恢复后才应以 [ready](https://github.com/sgl-project/sglang/blob/89bc68f1ddce134674d312a5d317efc56d91774e/python/sglang/srt/entrypoints/http_server.py#L804-L809) 判断能否接流量。

[Snapshot 工作负载合约](https://github.com/ai-dynamo/snapshot/blob/c0ab5c184d20cd37842c26a5b8424e5478bd2e30/docs/reference/workload-contract.md#L81-L93) 强制要求停止在途生成，建议把显存放到适合捕获的状态。本实验用更明确的 SGLang 条件 **status 为 200 prepared** 判断准备完成。违反这个条件不等同于违反所有 Snapshot 硬性要求，也不能推断快照已经损坏。

## 一个真实 GPU 数据点，为什么不足以判定事故率？

核对了 [#1436 引用的 GitHub Actions 作业](https://github.com/ai-dynamo/snapshot/actions/runs/49109036532/job/151070382074)、[原始结果包](https://github.com/ai-dynamo/snapshot/actions/runs/49109036532/artifacts/16676963696) 和 [当次 E2E 代码](https://github.com/ai-dynamo/snapshot/blob/bccd2dcc5797552d572c18f2ac99ba96facc6d53/e2e/tests/test_frameworks.py#L173-L211)。Qwen3-0.6B 在单卡 A100-SXM4-80GB 上通过了恢复后推理验证。该次测试使用同一个固定镜像，走的是 PodSnapshot。

| 事件间隔 | 实测 |
|---|---:|
| 源 Pod 被测例记为就绪 → 测例发起捕获 | 4.461385 秒 |
| 请求捕获 → 快照就绪 | 52.751437 秒 |
| 请求恢复 → 可接流量 | 54.293480 秒 |

第一段包含测试准备工作，后两段覆盖整个操作。三者都无法给出最后一个副本释放 KV、首次探针和实际冻结的相对时间。自动 SnapshotJob 没有理由继承这 4.46 秒。另有作者的 [A10G 结果](https://github.com/ai-dynamo/snapshot/pull/1436) 和 [八卡 B200 结果](https://github.com/ai-dynamo/snapshot/pull/1436#discussion_r4876014927)，未报告这种失败。公开样本不能支持“经常发生”或“从未发生”的判断。

## 同一套场景，四种策略

每个策略都从新夹具开始。三个原配方按清单映射到 TP=1 或 TP=8，均设为空闲。其余六个是定向反例，包含单 rank 延迟和异步失败、DP 快慢副本、PP 在首次探针前完成、PP 延迟、PP 后级失败。它们验证可达的状态组合，未验证模型实际产生这些状态的频率。特别是 [PP 会在后续调度步骤完成释放](https://github.com/sgl-project/sglang/blob/89bc68f1ddce134674d312a5d317efc56d91774e/python/sglang/srt/managers/scheduler_components/checkpoint_manager.py#L120-L153)，[作者明确未推荐 PP](https://github.com/ai-dynamo/snapshot/pull/1436#discussion_r4868583676)。

| SGLang | 捕获条件 | 放行时尚未准备好或已失败 | 被拒绝的恢复通知 | 拒绝后部分恢复的场景 | 最后 ready |
|---|---|---:|---:|---:|---:|
| 原版 | health | 5 | 12 | 1 | 7/9 |
| 恢复补丁 | health | 5 | 12 | 0 | 7/9 |
| 原版 | health 加认证 status | 0 | 0 | 0 | 7/9 |
| 恢复补丁 | health 加认证 status | 0 | 0 | 0 | 7/9 |

- **三个原配方的空闲对照都是 3/3。** 未观察到额外成功。两种单 rank 反例需要额外注入未排空或异步失败。改变布局的四例不能算作三份示例的生产样本。
- **拒绝通知减少的实质是把等待移到捕获前。** 三个延迟案例各少两次拒绝，同时都多等两轮才放行。两种失败场景在三轮内各少三次无效通知，因为根本没有获得许可。最终仍有两个不可用。真实世界中冻结、恢复可能相隔很久，12 次只适用于本次立即交接的压力对照。
- **恢复补丁单独有效的点** 只出现在 DP 快慢副本。第一次 400 后，健康副本的恢复回调从一次降到零。[完整配对记录](evidence/restore-patch.csv) 只有这一行与原版不同。
- **资源代价。** 确认方案每次健康成功后还要一次认证查询，触发 scheduler 状态汇总。实验中的[只读中转](relay.py)还有本地 HTTP 开销。永久失败应告警并受作业时限约束，持续拒绝仍可能占用 GPU。这里没有测 GPU 时间或端到端加速。

## 为什么三个简单改法都有问题？

**直接把路径改为 status。** 三份清单设置了管理员访问控制。[当前 GET 配置](https://github.com/ai-dynamo/snapshot/blob/c0ab5c184d20cd37842c26a5b8424e5478bd2e30/api/v1alpha1/container_config_types.go#L148-L170) 只有路径和端口，[SGLang](https://github.com/sgl-project/sglang/blob/89bc68f1ddce134674d312a5d317efc56d91774e/python/sglang/srt/utils/auth.py#L194-L209) 会要求认证。[27 次观测](evidence/observations.csv) 全部返回 401。源服务暂停时 ready 也是 503。手动 PodSnapshot 可在容器内先查状态，自动 SnapshotJob 仍需单独解决认证。

**连续两次 health 成功。** [实际控制器在固定状态下的记录](evidence/controller.csv) 表明，999 ms 未到下一次探测，1000 ms 时即使状态为 failed，第二次 200 也会放行。另做[时序敏感性计算](evidence/sensitivity.csv)，假设每秒一次探测，首次偏移遍历 0 至 999 ms，准备最终成功。若健康通过后仍需 250 ms 才完成释放，而放行到冻结有 100 ms，则 1,000 个相位中有 150 个冻结过早。若该延迟为 500 ms，则为零。这是条件计算，不能当作生产概率。

**在 SGLang 启动线程中强制等待。** [实测交错](evidence/race.csv) 在 prepare 响应后暂缓启动线程，外部调用者先看到 prepared 并完成原地恢复。此时内部首次查询只看到 503 running。只等 prepared 的实现可能错过整个窗口。我们没有实际执行进程终止，也没有证明正常部署会发生该竞争。除非明确定义控制权和重投语义，不建议默认增加这层等待。

## 还缺什么才能改变推荐？

在同一批自动 SnapshotJob 上，按布局保留每轮 prepare 回包、最后一次释放完成、首次 health 成功、实际冻结、恢复结果、缓存大小与额外 GPU 占用时间。以同一时钟或已对齐的时间轴计算先后关系。如果放行靠前但冻结总在准备完成后，收益仅限于错误状态隔离。只有支持的配置出现过早冻结、无效恢复或显著资源代价，才有理由推动默认策略变化。现有 [#1540](https://github.com/ai-dynamo/snapshot/issues/1540) 已讨论认证扩展，避免另开重复 API 提案。

[复跑日志](evidence/verification.txt) 覆盖镜像标签对应源码、[v1.0.1](https://github.com/sgl-project/sglang/releases/tag/v1.0.1) 和固定主线。主线复核到 [a5da78f9](https://github.com/sgl-project/sglang/commit/a5da78f91a7e203bc2b2e98232d8f9c131557511) 时，路由、tokenizer 控制、状态合并、checkpoint manager 和测试夹具五个文件的 Git 内容哈希均未变。完整结果固定在 [89bc68f1](https://github.com/sgl-project/sglang/commit/89bc68f1ddce134674d312a5d317efc56d91774e)。
