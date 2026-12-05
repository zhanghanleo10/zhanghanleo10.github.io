---
published: false
layout: post
title: "vLLM 源码学习（101）：PP Deadline Budget——NCCL、Gloo、RPC 与 Launcher 如何排序"
description: "从当前 main 的 ParallelConfig、ProcessGroup、MultiprocExecutor 与 FT Sentinel 出发，建立跨节点 PP 故障链的分层超时所有权与预算不变量。"
date: 2026-11-30 09:00:00 +0800
categories: ["vLLM 源码"]
tags: [vLLM, Pipeline Parallel, NCCL, Gloo, Timeout, Fault Tolerance]
reading_time: 24
mermaid: true
---

> 源码基线：[6d779a4f](https://github.com/vllm-project/vllm/commit/6d779a4ff1f8d1e5dd4c7990bb8c314f40b9cba5)，即写作时默认分支最新提交。相对上一篇的 [e5515106](https://github.com/vllm-project/vllm/commit/e5515106efc2cbdd51c84a5428062c6b5db90566) 前进了 [34 个提交](https://github.com/vllm-project/vllm/compare/e5515106efc2cbdd51c84a5428062c6b5db90566...6d779a4ff1f8d1e5dd4c7990bb8c314f40b9cba5)。区间内 `ParallelConfig` 有 4 行变更、`tests/test_config.py` 有新增测试；本文已按最新文件逐项复核 timeout、executor、FT 与 forward benchmark 语义，而不是沿用旧基线结论。

## 本篇在课程路线中的位置

第 100 章已经把一次 PP attempt 的失败拆到 calibration、P2P、CUDA Graph replay、gather 与 terminal publish 五个所有权边界。本篇只回答一个紧接着的问题：**rank 卡在某个边界后，究竟应由 NCCL/Gloo、executor RPC、recovery 还是 launcher 先宣告超时？**

课程位置是：`fault injection point → inner failure detection → RPC propagation → recovery decision → outer containment`。这里不再扩展故障类型，而是给既有故障链建立时间上的偏序。

## 前置知识回顾

上一章确认了三件事：timeout 只证明“观察者没有按时得到完成”，不证明 device work 已停止；failed attempt 不能输出 latency；rank-local terminal 要经 failure-independent sideband 才能收敛为 `AttemptFinal`。因此 deadline 不是一个孤立整数，它必须给更内层 owner 留出报错、发布证据和清理的时间。

## 本篇要回答的核心问题

1. 当前 `main` 中 device ProcessGroup、CPU/Gloo group、multiprocess RPC、FT recovery 与测试 launcher 各自约束什么等待？
2. 为什么正确关系不是“所有 timeout 都设成同一个值”，而是内层先到期、外层保留传播与 containment 余量？

## 组件在全局架构中的位置

`ParallelConfig` 把 CLI 秒数变成 group 级 timeout；device group 承载 NCCL 等 accelerator collective，CPU group 承载 Gloo 控制面；`MultiprocExecutor.collective_rpc` 等待 worker response queue；`EngineCoreSentinel` 在故障后等待 recovery instruction；测试或部署 launcher 是最后的进程级保险丝。

```mermaid
flowchart TB
    A["Device collective / kernel"] --> B["CPU Gloo detection"]
    B --> C["MultiprocExecutor RPC"]
    C --> D["EngineCoreSentinel recovery"]
    D --> E["Launcher / orchestrator containment"]
    A -. "first cause evidence" .-> F["RankTerminal sideband"]
    B -. "observer evidence" .-> F
    C -. "propagation failure" .-> F
    F --> D
```

箭头表达的是**因果与预算顺序**，不是当前代码已经实现了一条统一 deadline。图中的 `RankTerminal sideband` 延续前两章的建议协议，并非已合入 API。

## 完整调用链

以 `--cpu-distributed-timeout-seconds 30` 为例，真实配置链是：

1. [EngineArgs](https://github.com/vllm-project/vllm/blob/6d779a4ff1f8d1e5dd4c7990bb8c314f40b9cba5/vllm/engine/arg_utils.py) 注册 `--distributed-timeout-seconds` 与 `--cpu-distributed-timeout-seconds`，再构造 `ParallelConfig`。
2. [ParallelConfig](https://github.com/vllm-project/vllm/blob/6d779a4ff1f8d1e5dd4c7990bb8c314f40b9cba5/vllm/config/parallel.py) 保存秒数并暴露 `distributed_timeout`、`cpu_distributed_timeout`。未配置时，字段文档说明 device/NCCL 采用 PyTorch 默认 600 秒，Gloo 采用默认 1800 秒。
3. [GPUWorker.init_device](https://github.com/vllm-project/vllm/blob/6d779a4ff1f8d1e5dd4c7990bb8c314f40b9cba5/vllm/v1/worker/gpu_worker.py) 把 device timeout 传入 `init_distributed_environment`；[init_process_group](https://github.com/vllm-project/vllm/blob/6d779a4ff1f8d1e5dd4c7990bb8c314f40b9cba5/vllm/distributed/parallel_state.py) 因而真正得到这个 deadline。这个传播是历史合入 [PR #45159](https://github.com/vllm-project/vllm/pull/45159) 修复后的当前事实。
4. `GroupCoordinator` 为同一 membership 建 `device_group` 与 `cpu_group`，分别接收 device timeout 和 CPU timeout。P2P/collective 卡住时，由对应 backend 的 wait 先产生异常。
5. EngineCore 通过 [MultiprocExecutor.execute_model](https://github.com/vllm-project/vllm/blob/6d779a4ff1f8d1e5dd4c7990bb8c314f40b9cba5/vllm/v1/executor/multiproc_executor.py) 广播调用，并用 `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` 的默认 300 秒等待响应；入口计算一次 `time.monotonic()` absolute deadline，逐 queue dequeue 时只传剩余时间，而不是每个 queue 重获 300 秒。
6. 启用 FT 时，[EngineCoreSentinel.on_fault](https://github.com/vllm-project/vllm/blob/6d779a4ff1f8d1e5dd4c7990bb8c314f40b9cba5/vllm/v1/fault_tolerance/engine_core_sentinel.py) 清理受污染 KV、上报状态并等待指令；[FaultToleranceConfig.engine_recovery_timeout_sec](https://github.com/vllm-project/vllm/blob/6d779a4ff1f8d1e5dd4c7990bb8c314f40b9cba5/vllm/config/fault_tolerance.py) 默认 120 秒。
7. 最外层 launcher 另有 deadline。例如 forward PP 测试的 `subprocess.run(..., timeout=600)` 限制整条命令；它不是 backend timeout，也不是 per-case terminal owner。

## 关键类型、字段和状态生命周期

本篇追踪的真实对象是 `ParallelConfig` 中的两个 timeout 字段。

| 字段/边界 | 输入与单位 | 持有者、消费者 | 到期后的语义 |
| --- | --- | --- | --- |
| `distributed_timeout_seconds` | `int \| None`，host 秒数 | `ParallelConfig` → default/device ProcessGroup | backend collective/P2P 未完成；不等于 GPU 已停止 |
| `cpu_distributed_timeout_seconds` | `int \| None`，host 秒数 | `ParallelConfig` → Gloo group / `cpu_all_reduce_` | CPU control-plane wait 失败 |
| `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` | env `int`，默认 300 | `MultiprocExecutor` | response queue 未在共同 absolute deadline 前齐备 |
| `engine_recovery_timeout_sec` | `int`，默认 120 | `EngineCoreSentinel` | 未及时收到/完成恢复，重新抛出原始错误 |
| launcher timeout | harness/deployment policy | parent process/orchestrator | 强制 containment；可能丢掉更内层证据 |

FT 启动阶段还有一个容易漏掉的状态变化：`effective_cpu_distributed_timeout` 在 steady state 前返回 `None`，避免不同 rank 启动速度不一致时误触发；进入 steady state 后，`EngineCoreSentinel.activate_cpu_group_timeouts` 与 worker sentinel 用 `set_gloo_backend_timeout` 更新已有 Gloo backend，并同步更新 `GroupCoordinator.cpu_timeout`。所以对象生命周期是：`configured → startup deferred → steady-state activated → group recovery/rebuild 后重新应用`。

前置条件是所有参与 rank 对 membership、group 创建顺序和 timeout 配置达成一致。后置条件仅是 wait 成功或抛错；异常发生后旧 ProcessGroup 可能已不可继续使用，FT worker 代码也明确在 fault 后重建 timed-out TP CPU group。

把这个生命周期再展开，会看到“配置值”和“当下有效值”并不是同一件事。非 FT 场景中，`get_cpu_distributed_timeout_or_none()` 从当前 `VllmConfig` 取 `effective_cpu_distributed_timeout`，创建 Gloo group 时直接使用；FT 场景启动时，即使用户配置了 30 秒，有效值也先是 `None`。等 EngineCore 和 workers 都完成初始化，sentinel 才调用 `enter_steady_state()`，修改已存在 backend 的 timeout。这样做牺牲了启动阶段的快速故障检测，换来不把模型加载、编译或 rank arrival 的长尾误判为通信故障。进入 steady state 后若 scale-down 重建 DP store，代码重新取显式 CPU timeout；未配置时才查询 PyTorch 的 Gloo 默认值。

所有权也要分清：`ParallelConfig` 只拥有策略值，不拥有进行中的通信；`GroupCoordinator` 持有 ProcessGroup 句柄；`Work.wait` 或 backend watchdog 才观察具体操作；executor 只看到 worker 是否返回。因而 RPC timeout 不能证明“是 NCCL 超时”，更不能把一个尚未浮出水面的异步 CUDA error 改写为根因。正确 terminal 至少要分别保存 `first_observed_boundary`、backend/operation、group generation、rank membership、elapsed/remaining budget 以及派生的 RPC/launcher 错误。

## 逐函数源码解读

`cpu_all_reduce_` 对 contiguous CPU tensor 做 ring 式 P2P all-reduce。它给**每一次** `send_work.wait(timeout)` / `recv_work.wait(timeout)` 传同一个 timeout；这和 executor RPC 的“整次调用共享一个 absolute deadline”不同。world size 或 chunk 数变大时，多次 wait 的总墙钟时间可能超过一个 timeout 值。非 contiguous tensor 走 `dist.all_reduce` fallback，也不使用这条显式 per-wait timeout 路径。

`MultiprocExecutor.collective_rpc` 的做法更接近嵌套预算：入口计算 `deadline = monotonic() + timeout`，等待第 N 个 response 时使用 `deadline - monotonic()`。前一个 worker 消耗的时间不会在后一个 worker 处刷新。但这只是 executor 内部一致性；它没有自动把剩余时间传给 NCCL、Gloo、FT 或 launcher。

`EngineCoreSentinel._query_mask` 又用 `engine_recovery_timeout_sec` 调一次 `collective_rpc`；recovery round 另有固定 10 秒 check-in timeout。它们是不同 owner 的等待，不应被误读为一个全局 deadline。

这里还有一个容易混淆的失败方式：上述 execute-model env timeout 只属于解析到 `MultiprocExecutor` 的部署；它既可能来自 TP，也可能出现在 DP>1、TP=1 的组合。external launcher、Ray 或跨节点默认 ProcessGroup 并不会因此自动获得同一个值。worker 进程直接死亡时 monitor 可通过 process sentinel 立刻触发 failure callback，不必等待 300 秒；worker 仍存活但卡在 native collective 时，response queue 没有可读消息，才由 RPC deadline 把 EngineCore 从无限等待中解脱。两条路径到达相似的上层异常，却拥有不同的首因证据。

## 具体示例与 shape/状态演算

取测试中真实出现的 FT 拓扑：DP=2、EP enabled、`bfloat16`、`max_model_len=2048`、`max_num_seqs=128`，两台 engine 中一台 worker 被 kill。E2E 测试显式设置 CPU/Gloo timeout 为 30 秒；NIXL EP buffer 的默认故障屏蔽等待也是 30 秒。测试注释因此给 fault detection 75 秒：`30 + 30 + 15 margin`；scale-down 本身期望 20 秒内完成，而 busy-loop recovery guard 是 120 秒。

```mermaid
sequenceDiagram
    participant K as Device or EP kernel
    participant G as Gloo DP sync
    participant R as Engine RPC
    participant S as FT Sentinel
    participant L as Test launcher
    K->>K: peer failure, 最多约 30s 观察
    G->>G: dead peer, 最多 30s wait
    G-->>R: failure or missing response
    R-->>S: RuntimeError 或 RPC timeout
    S->>S: diagnose and recovery, guard 120s
    L->>L: 75s detection assertion or outer fuse
```

这张图暴露两个事实。第一，E2E 测试的 75 秒是对“两段 30 秒串行等待加余量”的**测试事实**，不是通用生产公式。第二，若沿用当前独立默认值，可能出现 recovery 120 秒小于 RPC 300 秒、又小于 NCCL 600 秒或 Gloo 1800 秒；上层可能在下层尚未产出根因前先放弃。当前 `main` 没有统一校验这种反序。开放中的 [PR #67293](https://github.com/vllm-project/vllm/pull/67293) 正在讨论 warning 与 `kernel/CPU group < RPC < recovery` 的关系，但它尚未合入，不能当作当前行为或已接受方案。

把状态按时间演算如下。假设 `t=0` 时 rank 1 被 kill：存活 rank 的 NIXL kernel 可能先等待约 30 秒，随后一次 CPU DP 同步再等待最多 30 秒；`t≈60s` 才有机会把异常送到 EngineCore。测试把观察 deadline 设为 75 秒，于是保留约 15 秒给 Python 调度、HTTP 轮询与机器抖动。若状态已变为 `UNHEALTHY`，orchestrator 再发送同一 `request_id` 的 scale-down，测试要求这段恢复在 20 秒内完成；120 秒 recovery guard 则是更外层的失败上限。若 75 秒先到而内层仍未返回，测试只能报告“检测未收敛”，不能声称是哪一个 kernel 或 collective 发生了根因错误。

| 时段 | 真实状态 | 可安全下的结论 | 不能下的结论 |
| --- | --- | --- | --- |
| 0～30s | device/EP 可能仍在等待 peer | peer 已由外部 kill | GPU work 已终止 |
| 30～60s | Gloo 控制面可能等待 dead rank | rank-local completion unknown | Gloo 一定是首因 |
| 60～75s | 异常传播、状态轮询 | deadline 内尚未观察到收敛 | recovery 已失败 |
| recovery 期 | group/store/experts 重建 | 同一 round 的参与者可投票 | 旧 group 可继续复用 |

更一般的预算不变量是：

\[
T_{inner\ detect}+T_{publish}+T_{reconcile}+T_{cleanup\ reserve}<T_{outer}
\]

若沿完整 FT 链表达，则需要有余量的严格偏序：`kernel/collective < RPC < recovery < launcher`。具体数值必须由目标拓扑的冷启动、steady-state P99/P99.9、网络抖动与 cleanup 测量决定；不能从一条 2-rank 测试硬编码到所有集群。

## 为什么这样设计及替代方案

**单一统一 timeout** 最简单，却混淆了启动、device data plane、CPU control plane、response propagation 与进程 containment。启动时 JIT、模型加载和 rank arrival 本来就比 steady state 慢；当前 FT 代码延迟激活 Gloo timeout，正是这一差异的代码证据。

**各层独立可配但不校验** 是当前主线：灵活、兼容 PyTorch backend，却容易形成反序和竞态。两个边界同时到期时，launcher 可能只得到 `TimeoutExpired`，而 backend 正在生成更有价值的 rank/collective 错误。

**absolute deadline + remaining budget** 更稳健：父 owner 建立单调时钟 deadline，子调用只接收 remaining time，并为 terminal publish、reconciliation 与 kill/reap 预留尾部预算。维护成本在于 PyTorch ProcessGroup timeout 多为 group 级静态配置，不是每次调用都能传 absolute deadline；因此仍需区分 startup/steady state，必要时重建或更新 group，而不能只改一个函数参数。

落地时还要避免另一个看似合理的替代方案：把 outer deadline 简单设成所有 inner timeout 之和。如果 inner 操作并行，求和会过度保守；如果某个函数会顺序执行多个 per-wait timeout，单看最大值又会过度乐观。更可靠的做法是先画出真实 critical path，再为路径上的串行边累加、并行分支取最大值，最后加入经过测量的 publish/reconcile/cleanup reserve。配置检查可以先做 warning，但运行时仍应记录每层实际消耗，才能在拓扑、backend 或 PyTorch 默认值变化后重新校准。

## 性能、并发、正确性与边界条件

timeout 在成功快路径通常不增加 GPU FLOPs 或显存，但会改变 liveness。过短会把慢 rank、JIT、网络抖动误判为故障；过长会拖慢故障检测、占住 KV/activation/worker 资源，并让 outer owner 先超时。严格偏序也不能保证正确性：backend timeout 后仍要 fence stale device work、隔离旧 response queue，并把 first cause 与 cleanup error 分开保存。

并发上，多个 worker response 必须共享同一个 RPC deadline，避免 `N × timeout`；多个 recovery engine 还要以同一 `request_id` 在 round check-in 内会合。进程假设上，launcher 能 kill 进程但不能证明 CUDA/NCCL 资源已干净释放；跨节点时还需 orchestrator 对所有 expected ranks 做 terminal reconciliation。

对 graphability 而言，这些 host-side deadline 不应进入 CUDA Graph key，也不改变成功路径 tensor shape/dtype/device；它们影响的是 replay 外围的等待和失败控制流。对吞吐而言，过短 timeout 会造成昂贵的误恢复与模型重载，过长则延长坏 rank 占用资源的时间。对维护性而言，字段名最好显式带 owner 与 phase，而不是再增加一个含义模糊的 `timeout`；否则后续开发者很难判断它应该覆盖一次 wait、一次 RPC、一次 recovery round，还是整个 deployment attempt。

## 测试证据与未覆盖风险

当前有三组直接证据：

阅读这些测试时必须区分“被测 deadline”和“pytest 自身的防挂死上限”。前者参与组件语义，失败时应产生能够定位 owner 的异常；后者只保证 CI 最终返回，通常无法证明内部状态是否一致。一个合格的跨层测试还应断言：inner error 先于 outer fuse、first cause 没被 cleanup error 覆盖、未齐 terminal 被合成为 `MISSING`、late response 不进入下一 attempt，并且失败路径不生成 latency 行。

- [test_cpu_all_reduce_timeout](https://github.com/vllm-project/vllm/blob/6d779a4ff1f8d1e5dd4c7990bb8c314f40b9cba5/tests/distributed/test_cpu_all_reduce.py) 让 rank 1 睡 5 秒不参加，rank 0 以 1 秒 P2P wait 调用 `cpu_all_reduce_`，要求抛出 `Timed out` 且墙钟小于 3 秒。它验证单次 P2P wait，不验证多 hop 总预算。
- [test_model_rpc_uses_execute_model_timeout](https://github.com/vllm-project/vllm/blob/6d779a4ff1f8d1e5dd4c7990bb8c314f40b9cba5/tests/v1/executor/test_multiproc_executor.py) 把 env 设为 7 秒，验证 `execute_dummy_batch` / `take_draft_token_ids` 的 dequeue 收到剩余 timeout，stalled queue 抛方法名明确的 `TimeoutError`。
- [test_fault_tolerance_e2e.py](https://github.com/vllm-project/vllm/blob/6d779a4ff1f8d1e5dd4c7990bb8c314f40b9cba5/tests/v1/fault_tolerance/test_fault_tolerance_e2e.py) 在 NIXL EP 硬件门控下使用 30 秒 Gloo、75 秒检测 deadline、20 秒 scale-down deadline 和 120 秒 recovery guard，验证真实 kill 后状态收敛。它提供预算演算，但只覆盖特定 DP/EP 拓扑。

另有配置单测确认 `cpu_distributed_timeout_seconds=30` 即使脱离 current-config context 仍传给 stateless DP group。尚未覆盖：NCCL/Gloo/RPC/launcher 同时临界到期的 race；PP raw ordinal 与 FT 联合；启动到 steady-state 切换失败；late response/stale device work；跨节点 clock skew 下的日志相关；所有 timeout 反序的配置级校验。开放 PR #67293 声称新增 warning 测试，那是 PR 事实，不是当前 `main` 测试事实。

## 与前后章节的连接

本篇给第 99 章 mailbox 的 deadline synthesis 和第 100 章五点 fault matrix 补上时间偏序：sideband 必须在 outer containment 前获得发布窗口，cleanup 必须有保留预算。下一章将把这一偏序具体化为可传播的 `absolute deadline + remaining budget + cleanup reserve`，并讨论 group 级 timeout 无法逐调用收紧时如何桥接。

## 本篇结论、知识债、三个理解检查问题和下一章

结论是：timeout 的正确性来自**owner 顺序**，不来自某个“足够大”的秒数。当前代码已经区分 device 与 CPU group，并在 FT 启动期延迟 Gloo timeout；executor RPC 也已使用 monotonic absolute deadline。但跨 NCCL/Gloo、RPC、recovery 与 launcher 仍是独立预算，当前 `main` 没有统一偏序校验或 deadline propagation。

知识债：group timeout 与 per-call deadline 的桥接；sideband publish/reconcile 实测开销；cleanup reserve；NCCL async error 后的 device fence；PP+TP+DP/EP 联合故障；跨节点 P99.9 校准；反序配置的 fail-fast 或 warning 策略。

理解检查：

1. 为什么 `subprocess timeout=600` 不能替代 `distributed_timeout_seconds=60`？
2. `cpu_all_reduce_` 的 per-wait timeout 与 `collective_rpc` 的 shared absolute deadline，在 world size 增长时有什么不同？
3. 为什么 FT 模式要到 steady state 才激活配置的 Gloo timeout？

下一章：**PP Deadline Propagation——Absolute Deadline、Remaining Budget 与 Cleanup Reserve。**

## 课程账本增量

- 第 101 章补齐 `device/CPU group → executor RPC → recovery → launcher` 的 deadline owner 链。
- 确认 `ParallelConfig` timeout 从 CLI 到 ProcessGroup、FT steady-state 激活与 group rebuild 的真实生命周期。
- 把 E2E 测试的 `30 + 30 + 15 = 75s` 限定为特定 NIXL DP/EP 测试事实，并明确不能外推为通用生产值。
- 新不变量：内层 detection、terminal publish、reconcile 与 cleanup reserve 之和必须严格小于外层 containment deadline。
- 新知识债：统一 monotonic deadline 的跨层传播、group 级 backend timeout 的适配，以及临界到期竞态测试。

