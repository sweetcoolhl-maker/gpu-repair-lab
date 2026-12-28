# SGLang 拒绝恢复后，为什么不能继续拍快照？

[后续交叉验证](../snapshot-gate/README.md) 接入 Snapshot 的真实 Go 探针、恢复通知和示例中的中转程序。捕获时机与拒绝恢复的副作用分别统计。

[候选补丁](restore.patch) · [英文 PR 草稿](PR_BODY.md) · [原生测试日志](evidence/README.md) · [原版 HTTP 记录](evidence/http-main.csv) · [补丁 HTTP 记录](evidence/http-patched.csv) · [查重范围](evidence/search.json)

**建议提交一项小型正确性修复。** 正常轮询的调用方没有额外收益。问题发生在一次恢复被拒绝后。原版已经恢复了部分副本的 KV 缓存，导致仍在等待拍快照的控制器即使等到其余副本排空，也等不到全组准备好。补丁只在已有状态查询明确显示正在准备或已经失败时拦住恢复命令。对外尚未提交 PR。

## 最小反例

在同一个 tokenizer 后面放两个数据并行副本。A 已空闲，B 暂时还有工作。采用上游测试本来就有的 [一快一慢场景](https://github.com/sgl-project/sglang/blob/77f0a90153afcded1083401b527b97b79da478ff/test/registered/unit/managers/test_scheduler_checkpoint_manager.py#L174-L189)。下表来自对 SGLang 原生路由的进程内请求，时间顺序固定，不依赖随机睡眠。

| 调用或事件 | 原版 | 补丁 |
|---|---|---|
| POST prepare，A 先排空 | 200 preparing | 相同 |
| GET status | 503 preparing | 相同 |
| 此时 POST restore | 400 preparing，A 执行了一次恢复回调，变成 running | 400 preparing，A 保持 prepared |
| 等 B 排空再 GET status | **503 restoring**，A 运行、B 准备好 | **200 prepared**，两边都准备好 |
| 再次明确要求 restore | 200 running，仅恢复 B | 200 running，恢复 A 和 B |
| 再重投一次 | 200，无重复回调 | 相同 |

这是可以通过再次恢复退出的混合状态。若目标仍是捕获当前快照，再发恢复会结束本轮，调用方还得开始新一轮准备。实验没有证明死锁、快照损坏或显存泄漏。

## 合规编排器为什么会提前请求？

[最初的 RFC](https://github.com/sgl-project/sglang/issues/44523) 要求编排器轮询到 prepared 后才捕获。[实际接口](https://github.com/sgl-project/sglang/blob/77f0a90153afcded1083401b527b97b79da478ff/python/sglang/srt/entrypoints/http_server.py#L1918-L1959) 的 prepare 在开始后就能返回 200，只有 status 的 200 才表示可捕获。正常单控制器严格遵守该顺序，本例不发生。HTTP 中的 400 沿用当前实现。

- **存在可调用路径。** [生命周期 PR](https://github.com/sgl-project/sglang/pull/45769) 明确支持原地恢复，不要求先加载外部快照。若调用方把 prepare 返回 200 当成已准备好，或在准备期间试图原地恢复，这个顺序就能到达接口。普通重试本身不足以推出提前恢复。
- **真实集成有差异。** [Dynamo Snapshot 的需求 #1435](https://github.com/ai-dynamo/snapshot/issues/1435) 要求 helper 等 status 200。[尚未合并的实现 #1436](https://github.com/ai-dynamo/snapshot/pull/1436) 则采用 [捕获时检查 health](https://github.com/ai-dynamo/snapshot/blob/58d2a46a0ed2e856c0059dcee4884aed5838de46/docs/using-snapshot/sglang/capture/glm-5.3-snapshotjob.yaml#L15-L25) 和 [恢复后直接发送 restore](https://github.com/ai-dynamo/snapshot/blob/58d2a46a0ed2e856c0059dcee4884aed5838de46/docs/using-snapshot/sglang/restore/8-gpu.yaml#L89-L107)。[启动逻辑](https://github.com/sgl-project/sglang/blob/77f0a90153afcded1083401b527b97b79da478ff/python/sglang/srt/entrypoints/http_server.py#L2852-L2883) 只检查 prepare 的 HTTP 状态，关闭生成式健康检查时 [health](https://github.com/sgl-project/sglang/blob/77f0a90153afcded1083401b527b97b79da478ff/python/sglang/srt/entrypoints/http_server.py#L821-L839) 可提前通过。即便保护了 restore，也无法让过早捕获变得安全。
- **证据上限。** 作者报告 A10G 和八卡 B200 恢复成功，特别指出流水线并行下的探针风险。[评审讨论](https://github.com/ai-dynamo/snapshot/pull/1436#discussion_r4868583488) 和 [控制器](https://github.com/ai-dynamo/snapshot/blob/b5da9efdd4a2a6d37ff9110b5d2e72347baf89a7/agent/internal/controller/post_restore.go#L150-L174) 支持非成功响应会被重试。流水线并行、多卡张量并行和多副本数据并行是三种不同拓扑。这些材料无法证明真实多副本部署发生过本例，也没有可计算发生率的样本。

## 如何修，哪里有代价？

[输出约定与合并逻辑](https://github.com/sgl-project/sglang/blob/77f0a90153afcded1083401b527b97b79da478ff/python/sglang/srt/managers/io_struct.py#L2253-L2275) 要求拒绝时不改变状态。[各 rank 的处理逻辑](https://github.com/sgl-project/sglang/blob/77f0a90153afcded1083401b527b97b79da478ff/python/sglang/srt/managers/scheduler_components/checkpoint_manager.py#L69-L119) 会分别选择拒绝和执行。[旧 tokenizer](https://github.com/sgl-project/sglang/blob/77f0a90153afcded1083401b527b97b79da478ff/python/sglang/srt/managers/tokenizer_control_mixin.py#L1030-L1054) 虽然在锁内拿到了全组状态，仍然广播恢复，汇总时副作用已经发生。

补丁在 tokenizer 加 10 行，复用这次读取。PREPARING 沿用拒绝消息，FAILED 直接返回现有查询结果。不能只判断查询成功与否，因为查询还会检查能否开始准备。也不能只允许 PREPARED，否则只完成了一半的合法恢复无法通过重投补齐。

| 对照，共 5 种时序 | 原版 | 补丁 |
|---|---|---|
| 按文档轮询 | 查询一次再广播一次，恢复成功 | 相同 |
| 提前请求 | 拒绝但恢复 A | 拒绝，未发恢复命令 |
| 最后一组刚好在预检后排空 | 当次恢复成功 | **本次拒绝，重试一次成功** |
| A 已恢复，向整个组重投 | 只补齐 B | 相同 |
| 非首个张量并行 rank 报错 | 拒绝但仍恢复健康 rank | 保留该次错误，不恢复健康 rank |

两边各 25 个 HTTP 响应，均为固定顺序的观察值。跨控制器互斥、跨轮次迟到的恢复、广播后才发生的故障以及恢复后继续生成前被取消，都不由此补丁解决。无法据此估算线上延迟、节省 GPU 时长或推理吞吐提升。

## 查重与社区评审

2026-12-28 UTC 在 GitHub 对 SGLang 的开放及已关闭记录做了 [8 组有界检索](evidence/search.json)，返回 85 个不同编号。按标题筛选，再核对相关正文、代码或评审。两项宽泛检索达到每项 30 条的上限。未发现同一拒绝路径的重复修复，不能排除其他表述或尚未收录的工作。

| 记录 | 对补丁的影响 |
|---|---|
| [#45769 的 TP 错误讨论](https://github.com/sgl-project/sglang/pull/45769#discussion_r4357440304)、[DP 合并](https://github.com/sgl-project/sglang/pull/45769#discussion_r4357440481)、[轮询约定](https://github.com/sgl-project/sglang/pull/45769#discussion_r4357440710) | 保留原有合并与客户端轮询，覆盖不直接回包的 TP rank，未加入等待或新超时。 |
| [#56332](https://github.com/sgl-project/sglang/pull/56332) | 已合并，阻止 KV 释放时的迟到业务请求。控制请求仍能到达本例。 |
| [#59239](https://github.com/sgl-project/sglang/pull/59239)、[#58195](https://github.com/sgl-project/sglang/pull/58195) | 前者验证启动捕获后并发重投并推迟 NIXL 初始化，后者的 Rust 入口限定单 DP。补丁只处理 Python 多 rank 的已知冲突，保留重投。 |
| [#58765](https://github.com/sgl-project/sglang/issues/58765)、[#42694](https://github.com/sgl-project/sglang/pull/42694)、[#58807](https://github.com/sgl-project/sglang/pull/58807) | 取消后迟到的回复可能污染下一次调用。本复现没有取消或错配回复。 |
| [Snapshot #1437](https://github.com/ai-dynamo/snapshot/pull/1437)、[#1438](https://github.com/ai-dynamo/snapshot/pull/1438) | 基准仍保留自定义应用，不能将其通过记录当成本接口多副本回归的证据。 |

## 复跑

1. [原生三组对照](evidence/README.md) 从固定源码 eefd3368 解包，分别验证原样、只加测试、完整补丁。预期 10/10、10/12、12/12。两个失败都必须命中指定用例。
2. [额外验证](evidence/README.md#additional-checks) 包含反向对照和完整 HTTP 记录。特意把 RESTORING 也拦住时，只有恢复重投用例失败。这说明该测试能识别过度修复。
3. 候选补丁基线为 [77f0a901](https://github.com/sgl-project/sglang/commit/77f0a90153afcded1083401b527b97b79da478ff)。两个改动文件及相关路由、请求结构、调度端处理代码与固定基线一致。[本地复测记录](evidence/recheck.txt) 包含候选提交号、文件树和检查结果。在更新的 [34b66b97](https://github.com/sgl-project/sglang/commit/34b66b97824235f180cb9fc7fb9b436d7f63b747) 又原样应用补丁，12 项测试全部通过。只需把 [restore.patch](restore.patch) 应用到独立 SGLang 检出目录，其他材料都留在研究仓库。

```sh
# From a fresh SGLang checkout with the CPU test dependencies installed
git switch --detach 77f0a90153afcded1083401b527b97b79da478ff
git apply --check "$PATCH"
git apply --index "$PATCH"
git diff --cached --check
test "$(git write-tree)" = 61ab190d23208b6de5bdf5713f5624cdc89b27d8
PYTHONPATH="$PWD/python" SGLANG_USE_CPU_ENGINE=1 python -m pytest -q test/registered/unit/managers/test_scheduler_checkpoint_manager.py
pre-commit run --files python/sglang/srt/managers/tokenizer_control_mixin.py test/registered/unit/managers/test_scheduler_checkpoint_manager.py
```

上面 `PATCH` 指向下载的补丁绝对路径。树校验需要标准 Git 检出。独立脚本使用上游的真实控制路径和测试中提供的线程、回调，不启动模型或外部服务。历史的 [44 例扩展实验](../HANDBACK.md) 使用较早基线和不同夹具，不能和本次接口记录相加。
