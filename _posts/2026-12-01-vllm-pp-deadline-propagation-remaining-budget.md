---
published: false
layout: post
title: "vLLM 源码学习（102）：PP Deadline Propagation，如何跨层传递剩余预算"
description: "从 MultiprocExecutor 的 monotonic deadline 出发，追踪预算在哪里生效、在哪里重置，以及如何给故障证据和清理留出时间。"
date: 2026-12-01 09:00:00 +0800
categories: ["vLLM 源码"]
tags: [vLLM, Pipeline Parallel, Timeout, RPC, Fault Tolerance]
reading_time: 15
mermaid: true
---

> 源码基线：[vLLM `08c86d27`](https://github.com/vllm-project/vllm/commit/08c86d27333cce0d8ac73c587e562394bf1ae0be)，研究时默认分支最新提交。下面将当前实现、测试证据和建议方案分别标明。

## 本篇在课程路线中的位置

[第 101 章]({{ '/articles/vllm-pp-deadline-budget-nccl-gloo-rpc-launcher/' | relative_url }})讨论了 NCCL、Gloo、RPC 和 launcher 谁该先超时。本章只追一个问题：**一次 PP 步骤消耗掉的时间，如何从下一层的等待预算扣掉？** 实现里已有一个好范例：同一次 RPC 的多个 response queue 共用 deadline。最值得理解的是它的边界：它不是一个端到端 deadline，也不负责取消 GPU 工作。

## 前置知识回顾

[第 31 章]({{ '/articles/vllm-cross-layer-remaining-budget-contract/' | relative_url }})已经建立了 shutdown 路径的剩余预算契约；这里换到正常执行与 PP 故障收敛，用具体的 RPC 队列边界验证同一原则何时成立。下面不重述 shutdown 的进程回收流程。

`timeout=10` 是从某个起点起算的时长；`deadline=t0+10` 是这个时钟域里的到期点。若排队已花掉 3 秒，限期仍是原来那个点，下一层最多只能再用 7 秒。如果每次跨层都重新传 10 秒，外层看到的墙钟时间就不受这 10 秒约束。上一篇的 first cause 和故障证据也依赖这一点：外层越早失去控制，内层越没有机会留下可归因的结果。

## 调用链：从 EngineCore 到 response queue

以 V1 的多进程 executor 为例，[EngineCore.step](https://github.com/vllm-project/vllm/blob/08c86d27333cce0d8ac73c587e562394bf1ae0be/vllm/v1/engine/core.py#L710-L754) 先通过 scheduler 拿到 `SchedulerOutput`，再启动 `execute_model(..., non_block=True)`。等待期间 EngineCore 可以处理输入。模型执行未直接返回需要的输出时，`step` 还会单独发 `sample_tokens`。后者是新 RPC，不继承前一个 RPC 的到期点。PP 批队列入口是同文件的 `step_with_batch_queue`；这里用 `step` 说明共用的 executor 边界，不把它当成所有 PP 步骤唯一的入口。

```mermaid
flowchart LR
    A["EngineCore.step"] --> B["MultiprocExecutor.execute_model"]
    B --> C["MultiprocExecutor.collective_rpc"]
    C --> D["MessageQueue.enqueue"]
    C --> E["FutureWrapper"]
    A --> F["EngineCore._wait_for_output"]
    F --> G["FutureWrapper.result"]
    E --> G
    G --> H["get_response"]
    H --> I["MessageQueue.dequeue"]
```

这条链上的预算对象只是一个 `float | None`：相对于 leader 进程 `time.monotonic()` 的秒数，不是 epoch 时间、张量，也不是 worker 共享状态。输入是 scheduler 构建的结构体，不存在一个通用 GPU shape 或 dtype；本章关心的是这个结构体在广播队列里的传输，以及 leader 如何等回 `ModelRunnerOutput` 或超时。设备上的 kernel 与通信依赖不由这个 Python 对象拥有。

## 逐函数看剩余预算的生命周期

1. **创建。** [`execute_model` 和 `sample_tokens`](https://github.com/vllm-project/vllm/blob/08c86d27333cce0d8ac73c587e562394bf1ae0be/vllm/v1/executor/multiproc_executor.py#L431-L534) 各自传入 `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`。在 `collective_rpc` 入口检查 executor 状态后，`deadline = monotonic() + timeout`。即使 API 返回 Future 后才消费结果，已经过掉的时间也不会补回来。
2. **传输边界。** 广播消息包含方法、参数、关键字参数和目标回复 rank，**不含**这个 deadline。调用 `enqueue` 时也没有传剩余预算。序列化、等待写槽、socket 发送不是由这个 deadline 强制中断的；若它们迟返回，已经过掉的时间会体现在下一次读取的 remaining 上，两件事不能混为一谈。
3. **持有与传播。** deadline 被 `get_response` 闭包捕获，[FutureWrapper](https://github.com/vllm-project/vllm/blob/08c86d27333cce0d8ac73c587e562394bf1ae0be/vllm/v1/executor/multiproc_executor.py#L93-L147) 持有这个回调并在队列里排队。`result()` 先处理较早的 Future；它不接收可用的 `timeout=` 覆盖。每次 `dequeue` 前计算 `max(0, deadline - monotonic())`。若指定单个回复 rank 就只读该队列；有聚合器时可能读多个。rank 是否要执行与 leader 等多少份回复是不同维度。
4. **消费和退出。** [MessageQueue.dequeue](https://github.com/vllm-project/vllm/blob/08c86d27333cce0d8ac73c587e562394bf1ae0be/vllm/distributed/device_communicators/shm_broadcast.py#L1018-L1057) 把时长用于本地 `acquire_read` 或远端 socket poll。本地 overflow 路径会在读完共享内存标记后把**同一个相对时长**再传给 socket 接收，未重新计算 remaining。反序列化与结果聚合也没有独立预算检查。到期后的 `dequeue(0)` 仍可能读取已经就绪的数据；这是给阻塞等待的上界，不是严格拒绝所有晚到结果的验收闸门。若队列抛 `TimeoutError`，RPC 添加方法名，Future 保存异常；这一步不等于 worker 取消或资源可重用。

## 一次 PP 步骤的具体演算

假设 PP=2、TP=1，聚合路径要读两份结果。以 leader 的单调时钟为原点，步骤从 0 秒开始，RPC 配 10 秒。序列化和发送耗时 2 秒，所以第一次 `dequeue` 最多等 8 秒。rank 0 的回复在第 7 秒可用，rank 1 此时还没回复，第二次读取只剩 3 秒。不采用共享 deadline 而对每份回复重开 10 秒，第二次等待就能拖到第 17 秒。若 rank 1 标记在 9 秒出现，而 overflow payload 仍不可用，当前本地路径可能把最初传入的 3 秒再次用给 payload，越过 10 秒。这是从控制流推出来的边界，**不是实测墙钟**。

再加入外层围栏：假设 launcher 在第 14 秒强制收容，给发布首因与收敛留 2 秒，给清理留 2 秒，则正常等待最晚到第 10 秒；如果后续允许真正消耗 3 秒的恢复尝试，正常等待必须缩到 7 秒，或者改动外层预算。恢复不能在第 10 秒拿到新的 10 秒后还声称满足原来的 14 秒。数值是演算，不是线上推荐值。

## 为什么 CPU、设备与恢复不能直接沿用这个数

[`GroupCoordinator.cpu_all_reduce_`](https://github.com/vllm-project/vllm/blob/08c86d27333cce0d8ac73c587e562394bf1ae0be/vllm/distributed/parallel_state.py#L1400-L1418) 把 coordinator 的 `cpu_timeout` 传给 [`cpu_all_reduce_`](https://github.com/vllm-project/vllm/blob/08c86d27333cce0d8ac73c587e562394bf1ae0be/vllm/distributed/utils.py#L75-L140)。快路径只针对 contiguous CPU tensor，就地 SUM，返回同一对象。以 4 个 rank 的 `int64[1]` 输入 `[1,2,3,4]` 为例，第一轮按 `rank xor 1` 交换，得到 `[3,3,7,7]`；第二轮按 `rank xor 2`，各自变成 10。当前每轮 recv 和 send 的 `wait` 都拿到同一个**时长**，并未共同消费一次 reduce 的 deadline。1 秒 per-wait 不能推出整个两轮在 1 秒内完成；CPU 非连续路径则回退到 `torch.distributed.all_reduce`，没有这层显式 per-wait 参数。中间轮已写回的 tensor 在失败后也不能当作正确 SUM 继续消费。

设备 ProcessGroup 的 timeout 是后端负责的检测机制；它既不是每个步骤的 remaining，也不证明超时后 DMA、kernel 或 collective 已经停止。FT 的 [`_query_mask`](https://github.com/vllm-project/vllm/blob/08c86d27333cce0d8ac73c587e562394bf1ae0be/vllm/v1/fault_tolerance/engine_core_sentinel.py#L296-L307) 另以 `engine_recovery_timeout_sec` 启动新的 RPC。这些分别是现有配置和调用，当前没有一个统一的 PP deadline 从 step 一路流到 FT、设备和 launcher。

跨主机还有一个硬约束：**不要把 leader 的 monotonic 到期数直接放进消息，让另一台机器拿自己的 monotonic 值相减**。它们没有共同的数值原点。若只给远端 `remaining`，远端从接收时重新起算，网络和排队时间可能被隐去。最小可行设计是让 leader 始终拥有最终裁决，远端相对预算只作为本地限时建议；若产品要求远端也在同一个绝对时刻停止，需要显式有界的时钟转换误差与传输余量，并仍需验证停止本身。

## 设计取舍：先在一个所有权边界内贯通

建议先只收紧 leader 的队列边界：创建一次 host deadline，把同一个到期点贯穿可控的写槽、读槽和 overflow payload；每个阻塞点前重算 remaining。上层若本来就有到期点，取它与 RPC cap 导出的到期点较早者，不加一层会重置预算的配置。对不能观察或中断的区间，保留独立外层 watchdog 并写明其职责，而不是把它标成受同一个 deadline 严格限制。

建议把结果分成三步：等待完成、按期接受、确认收容。等到输出不必等于输出可接受；超时也不等于可以释放仍被设备触碰的 buffer。只有恢复协议确认旧 attempt 不再拥有这些资源，或将其隔离在旧 generation，才让新 attempt 复用资源。若仅测 PP benchmark，最简约束可以写成：

```text
work_deadline = hard_deadline - evidence_budget - cleanup_budget
remaining = max(0, min(work_deadline - monotonic_now, local_cap))
```

这是**建议**，不是现有 API。比起每层简单共用一个“大 timeout”，它把异常隔离和收尾时间写进契约；代价是需要跨 API 审计等待点，错误处理也必须区分 deadline 与 late result。每次在 CPU 读时钟的成本应以队列热路径基准测量，先不在 CUDA Graph 中插 host check，也不靠频繁重建 ProcessGroup 改 timeout。为应对偶发阻塞，不应未经验证就每个 step 多加一个 thread 或跨 rank 同步，它们还会改变排队和吞吐。

## 测试证据与未覆盖风险

- [Executor timeout 测试](https://github.com/vllm-project/vllm/blob/08c86d27333cce0d8ac73c587e562394bf1ae0be/tests/v1/executor/test_multiproc_executor.py#L73-L104) 将 env 设成 7 秒，对 `execute_dummy_batch` 和 `take_draft_token_ids` 使用单个响应替身，断言 `0 < timeout <= 7`，并检查 stall 时的异常方法名。它没有验证多响应总预算、写队列阻塞、overflow 或跨主机时钟。
- [CPU all-reduce timeout 测试](https://github.com/vllm-project/vllm/blob/08c86d27333cce0d8ac73c587e562394bf1ae0be/tests/distributed/test_cpu_all_reduce.py#L90-L107) 让两 rank 中一个睡 5 秒，另一个用 1 秒 wait 并在 3 秒内报错。证明一个失联 peer 的 Gloo 路径能提前失败，未验证 4 rank 多轮共享 deadline 或失败后 tensor 能否复用。
- [Forward CLI 测试](https://github.com/vllm-project/vllm/blob/08c86d27333cce0d8ac73c587e562394bf1ae0be/tests/benchmarks/test_forward_cli.py#L104-L123) 的 600 秒约束 subprocess；它不能证明 PP rank 都按时发布终态或 device work 都已停止。本文未跑 GPU 故障测试。
- 我会先加确定性时钟的三条用例：第一个响应消耗 7/10 秒后第二个最多 3 秒；overflow 标记耗掉 2/3 秒后 socket 只剩 1 秒；晚到 reply 可读取但被旧 attempt 拒绝，不污染下一步。最后再用双节点实测证据发布和清理的高分位时间，确认 reserve 是否够用。

## 与前后章节的连接

第 101 章讲到期顺序，本章讲如何让后续调用继承已消耗时间。下一章接着问：**NCCL/设备操作已经超时但还没证实停下，如何用 generation fence 保证旧结果和旧写入不会进入新 attempt？**

### 三个理解检查

1. deadline 在 enqueue 之前算，为什么仍不能推出 enqueue 在该时刻会返回？
2. 两个 rank 的队列共享一个 deadline，为何本地 overflow 仍可能超出该预算？
3. launcher 已超时，哪些证据仍不能由此推出？何时才允许新 attempt 复用设备 buffer？

## 课程账本增量

第 102 章确认了 Python RPC 的 deadline 所有者、Future 生命周期、多队列 budget 扣减和实际阻塞边界。新增知识债：贯通本地队列分段 deadline、late result 验收、跨节点独立时钟、真实 cleanup reserve 与设备 generation fence。
