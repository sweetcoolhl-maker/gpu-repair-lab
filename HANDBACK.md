# 推理排空之后，训练什么时候真的能用这组卡？

**后续复核**　[新候选补丁、上游评审与原生 HTTP 复现](sglang-restore/README.md) 已独立整理。本文保留早期实验和当时的补丁，提交前请以新候选版本为准。

[源代码补丁](handback/sglang.patch) · [研究设计](HANDBACK_PROTOCOL.md) · [方法与复现](HANDBACK_METHODS.md) · [控制面逐例记录](handback/results/cases.csv) · [训练试验](handback/training/README.md)

**不建议在 Dynamo 前端再加一轮全员确认。建议让现有资源持有者和训练进程分别确认自己的操作。** 推理 worker 可以证明停止接收普通业务、当前没有未完成的请求。只有训练进程实际获得所需资源，并且组内所有成员完成了同一轮有效更新，才能证明训练已经恢复。调度器应区分可尝试接手、已接手、首步成功这三个时间点。

本轮有一项可以独立交给社区评审的修复。SGLang 多数据并行副本的进程检查点接口会在拒绝一次恢复请求时，先恢复部分副本的 KV。我们在上游源码上复现并修复了这一条路径。它与 Dynamo 的 drained 状态是两个不同接口。下文分别报告控制正确性、端到端 CPU 功能验证和训练性能。

## 一、先看同一轮的真实记录

检索三个训练项目里同时出现 release_memory_occupation 和 wake_up 的公开 Issue 正文，从两份可对应时钟的 [slime #1136](https://github.com/THUDM/slime/issues/1136) 和 [#1497](https://github.com/THUDM/slime/issues/1497) 提取最少字段。取 HTTP 200 为零点，秒级日志只给近似间隔。详见[提取结果](handback/results/public.csv)。

| 观察项 | #1136 | #1497 |
|---|---:|---:|
| 已见 cache flushed 的 TP rank 数 | 8 | 8 |
| wake_up 计时器 | 8.2 s | 8.0 s |
| 两条可见的各 rank 唤醒后报告 | +6、+10 s | +7、+10 s |
| train 开始 | +11 s | +10 s |
| actor_train 开始 | +68 s | +79 s |
| 下一条可见训练步指标 | +150 s，step 11 | 未见 |
| 仍有风险 | 该 Issue 后续仍报告问题 | 出现显存不足文本，+155 s 记录分布式错误 |

两份日志都只有部分 rank 的报告。不能把最早、最晚两条当作全组极差，也不能把后续 OOM 归因于释放不完整。#1136 还做了参考模型和策略的 log-prob 计算，150 秒里有大量正常工作。控制面回执、训练函数开始、训练步产生指标有不同的含义。样本来自故障报告，无法推断集群故障率。

在 [vLLM #59055](https://github.com/vllm-project/vllm/issues/59055) 的 DeepSeek-V4.1-Flash、GB300、DP4EP4 对照中，作者报告普通 level-1 休眠每卡仍占 **8.7–8.8 GiB**，启用 CUDA checkpoint 的一组为 **113–129 MiB**。[原始数字](handback/results/residual.csv) 和 [#64186](https://github.com/vllm-project/vllm/pull/64186) 说明休眠方式显著改变剩余容量。该表没有训练分配结果，不能将它与 slime 的日志拼成一条时序。

## 二、现有方案已经覆盖了什么

- [Dynamo #19705](https://github.com/ai-dynamo/dynamo/issues/19705#issuecomment-7287045981) 的社区回复本来就把释放显存放在排空之后。[WorkerDrain.status](https://github.com/ai-dynamo/dynamo/blob/d904f5439aa9f7607710e1a4eda6577629945376/components/src/dynamo/sglang/drain.py#L103-L141) 看准入、运行时在途数和引擎待处理数。[后端文档](https://github.com/ai-dynamo/dynamo/blob/d904f5439aa9f7607710e1a4eda6577629945376/docs/fern/pages/developer-guide/knowledge-base/modular-components/backends/sglang/reference-guide.md#L172-L194) 明确提醒，没有开启 memory saver 也可能返回释放成功。权重是否丢弃、是否要重载取决于配置。[#19136](https://github.com/ai-dynamo/dynamo/pull/19136) 的 PD 试验还观察到错误响应后存在未清理的 KV。上一轮的[双前端实验](WITHDRAWAL.md)只覆盖准入和排空。
- [SGLang #51398](https://github.com/sgl-project/sglang/pull/51398) 处理重复释放和按标签重试。[#45769](https://github.com/sgl-project/sglang/pull/45769) 已经提供进程检查点准备、查询与恢复，释放 KV，**权重仍驻留**。[#56332](https://github.com/sgl-project/sglang/pull/56332) 给调度器加了 KV 门禁。[#59239](https://github.com/sgl-project/sglang/pull/59239) 和 [#58195](https://github.com/sgl-project/sglang/pull/58195) 分别讨论 NIXL 启动和 Rust 服务。后两项仍在评审。Dynamo 1.8.0 [发行说明](https://github.com/ai-dynamo/dynamo/blob/d904f5439aa9f7607710e1a4eda6577629945376/docs/fern/pages/reference/general/releases/dynamo-v1-8-0.mdx#L174) 的 SGLang 版本与本轮单独测试的 SGLang main 有差异。
- [slime #2015](https://github.com/THUDM/slime/pull/2015) 已提议跨引擎分阶段暂停、清缓存、释放。[Miles #4127](https://github.com/radixark/miles/pull/4127) 的 LoRA 方案将训练侧休眠加唤醒从 54.3 秒降到 1.3 秒，同时改变常驻策略和其他执行路径。对可行的常驻方案，应先算是否需要切换。
- [TIDE 表 3](https://arxiv.org/pdf/2611.17924v1#page=10) 已按可工作的组复用回收的卡。在 4×H100 FSDP 的消融中，复用后为 1,025.5 秒/步，直接增加迁移为 1,052.4 秒，增加 KV 容量约束为 1,002.9 秒。[Clasp 图 18](https://arxiv.org/pdf/2612.14743v1#page=11) 在独立通信消融中通过合并和映射优化将 8.84 秒降为 2.28、0.76 秒。通信器、映射开销和组内同步均可能决定收益。不能把按卡提前准备、投票或预取本身宣称为首次提出。

## 三、可以单独提交的 SGLang 修复

**最小反例**来自 [SGLang 原有双副本测试](https://github.com/sgl-project/sglang/blob/8998452f67ffba3496d4330f5c2ab532122fd005/test/registered/unit/managers/test_scheduler_checkpoint_manager.py#L174-L189)。在副本 A 已准备好、B 正排空时插入一次提前到达的 restore。原有测试没有这一步。

1. 两副本状态为 PREPARED / PREPARING。A 的 KV 已释放，门禁关闭。
2. [Tokenizer 已经查询组状态](https://github.com/sgl-project/sglang/blob/8998452f67ffba3496d4330f5c2ab532122fd005/python/sglang/srt/managers/tokenizer_control_mixin.py#L1030-L1054)，仍向两边发送 RESTORE。[A 恢复 KV，B 拒绝](https://github.com/sgl-project/sglang/blob/8998452f67ffba3496d4330f5c2ab532122fd005/python/sglang/srt/managers/scheduler_components/checkpoint_manager.py#L69-L119)。
3. [响应聚合](https://github.com/sgl-project/sglang/blob/8998452f67ffba3496d4330f5c2ab532122fd005/python/sglang/srt/managers/io_struct.py#L2253-L2275) 得到拒绝，[HTTP 处理函数](https://github.com/sgl-project/sglang/blob/8998452f67ffba3496d4330f5c2ab532122fd005/python/sglang/srt/entrypoints/http_server.py#L1926-L1959) 返回 400。A 的 KV 释放标记已清除。B 后来排空时，全组变成 RUNNING / PREPARED，查询得到 RESTORING 和 503。此时没有自动恢复整个组，另一次有意的 restore 可以完成恢复。

[十行逻辑改动及三个回归用例](handback/sglang.patch) 复用已有状态。发现 PREPARING 或 FAILED 就在广播前返回，真正处于 RESTORING 的重试仍允许完成。保留 RUNNING 的幂等行为，无新增正常路径通信。具体边界来自 [RFC #44523](https://github.com/sgl-project/sglang/issues/44523) 和上游消息里“拒绝时没有变更”的约定。调用者若一直遵守先查询到 PREPARED 再恢复的顺序，通常不会发出这种早到请求。

| 调度状态组合 | 上游原版 | 客户端先查状态 | 服务端补丁 |
|---|---:|---:|---:|
| 部分已准备，拒绝仍引发局部 KV 恢复 | 44/44 | 0/44，调用方跳过 | **0/44** |
| 有一个 rank 释放失败，仍执行其他恢复回调 | 27/27 | 0/27 | **0/27** |
| 客户端查询后进入下一轮，部分已准备 | 6/6 | 6/6 | **0/6** |
| 全部准备好时正常恢复成功 | 6/6 | 6/6 | 6/6 |
| 已有部分恢复进度，重投后成功 | 6/6 | 6/6 | 6/6 |

[357 条运行记录](handback/results/cases.csv) · [分组统计](handback/results/groups.csv) · [上游及新增用例](handback/results/checks.csv)。44 种是 DP 取 2、3、4 且 TP 取 1、2 的所有非空真子集，属于状态覆盖，不是生产发生率。使用上游原始方法、消息结构、线程集合通信测试夹具和 KV 门禁，设备操作为替身。没有启动 SGLang GPU server。

**代价与反例。** 查询到仍在准备、但下一刻刚好准备完成时，原版在 6 个控制例中都能直接恢复，补丁要求再请求一次。若旧指令到达时新一轮已经全部 PREPARED，三种方案都无法识别它。调用方仍要按轮次串行化。一次额外客户端查询也可以避免常规早发，但会增加一次控制消息扇出，并且存在查询后状态已改变的窗口。补丁在服务端复用了已存在的查询，不能保证任意独立写入者之间的原子性。

截至 2026-12-28，检查了相关 Issue、PR、讨论和 main，未找到直接处理上述 Python 多 DP 拒绝副作用的同一修复。这是可复核的局部贡献候选，不能证明全球首次发现，也没有上游接受结论。

## 四、从同一次 drain 跟到训练首步

[同轮验证程序](handback/training/BRIDGE.md) 在同一台主机上联通了原始 Dynamo Python WorkerDrain、受控请求、模拟 KV、两个或四个训练进程。推理和训练访问同一块 4 MiB 文件映射，用实际跨进程锁控制独占。训练执行 PyTorch DDP、Gloo 梯度同步、SGD 和更新后的全组屏障，文件内容还与独立单进程计算结果逐字节核对。

| 每行 30 组 | 全部已排空 | 凭证齐且属于本轮 | 所有资源取得 | 完成 backward | 完成全组首步 |
|---|---:|---:|---:|---:|---:|
| 正常恢复 | 30 | 30 | 30 | 30 | 30 |
| 最后一个进程清理额外耗时 40 ms | 30 | 30 | 30 | 30 | 30 |
| 持有者仍占用却报告成功 | 30 | 30 | 0 | 0 | 0 |
| 资源已释放，报告丢失 | 30 | 0 | 0 | 0 | 0 |
| 上一轮的报告迟到 | 30 | 0 | 0 | 0 | 0 |
| 反向传播后有一个进程否决 | 30 | 30 | 30 | 30 | 0 |

[同轮原始数据](handback/training/bridge.jsonl) · [逐阶段计数](handback/results/milestones.csv)。都是人为构造的等量用例。清理延迟组最后一个 rank 从 drained 到实际解锁中位数 41.304 ms，其中 40 ms 是设定值。这里强调不同阶段可以分开观测，不能将这段时长用于 GPU 容量规划。

哪一步真正增加了保障？在这组试验里，只核对代次不能发现 30 次当轮误报，真实申请成功才知道能否独占。相反，丢报告时已实际解锁，严格等报告的协议也放弃了 30 次机会。若持有者有权威的可查询状态，应先按轮次重查并尝试原子接管。无法核实时保守退出。训练进入反向传播后仍可整体取消一次尚未提交的更新。这里没有证明优化器执行中进程崩溃可以原子回滚。

## 五、要不要先拿到一张就用一张

[独立训练对照](handback/training/README.md) 分两轮运行 2,352 组，使用 2/4 个进程、8 种条件、每格 21 个随机交错区组。1,176 组成功更新，均匹配参考参数。1,176 组注入故障，优化器调用为零，全部资源可重新获取。上述 180 组端到端试验单独统计。

- **先把可验证的检查点读到主机内存。** 同时释放、需重装参数时，预取相对拿到资源才读，四进程首步配对中位数在两轮分别提前 3.70 和 3.41 ms。每进程多用 4 MiB 主存，读取与校验前移到计时窗口之外。用每轮最长读取时间[补计未被提前量覆盖的工作](handback/results/lead.csv)后，零提前量时对应差值为慢 0.04 和 0.17 ms。这是敏感性计算。没有提前通知就不应承诺收益。
- **提前独占的收益依赖慢成员。** 在四进程、一个晚释放 40 ms、需要装载参数时，对照组也预取，每个 rank 等本地报告后先进行一次全组投票，再并行获取资源。抢先占位组在 21 对中快 16 对，首步配对中位数提前 **4.196 ms**，从最后一次实际释放算提前 **3.806 ms**。代价是额外 **134.23 rank-ms** 的已就绪等待，所有成员独占时间合计多 **132.53 rank-ms**。两类时间有重叠，不能相加。两个进程的差值区间跨零，状态常驻、同时归还时也没有可重复优势。[复验配对结果](handback/training/repeat/paired.csv)
- **中途拒绝或漏报时，提前独占只有成本。** 四进程额外持有分别为 165.53、384.99 rank-ms，未完成训练步。这里的 rank-ms 是每个进程占用毫秒数之和。要换算业务损失，必须知道这些资源在此时还能做什么。

## 六、建议落地的最小交还流程

| 谁确认 | 最小证据 | 失败处理 |
|---|---|---|
| 控制器 | 固定本轮设备、worker 启动身份、训练组和操作代次，停止竞争写入 | 换卡、成员变化或重启后重新核实 |
| 推理进程 | 关闭普通业务准入，完成旧流，确认引擎与 KV 传输、清理队列静止 | 缺证据时不释放，约束仍可能触发设备工作的探针 |
| 资源持有者 | 成功执行所需的释放操作，确认范围、代次及剩余占用 | 超时后重查原操作，禁止直接做相反操作 |
| 每个训练进程 | 实际取得所需资源，装入或验证本轮状态 | 任一失败时归还已占位置，不提交半组更新 |
| 训练组 | 全员准备就绪，完成梯度同步、更新与首步确认 | 首步失败单独记账。已提交一部分的崩溃须用训练框架的恢复机制处理 |

**默认选择提前预取、等齐后并行取得资源。** 保留两份指标，分别记录整组最晚取得资源的时间和整组首步完成时间。仅当业务确实可以用少量首步提前换取更多设备占用时，再启用本地提前独占。对外最有价值的交付是可直接审查的 SGLang 修复和失败回归用例。对于 GPU 性能，仍缺同一轮 CUDA/NCCL/KV 回收、按卡分配、首步完成及重试成本的配对记录。
