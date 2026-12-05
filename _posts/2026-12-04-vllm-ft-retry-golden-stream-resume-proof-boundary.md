---
published: false
layout: post
title: "vLLM 源码学习（104）：FT Retry Golden——100-token Stream Resume 证明了什么"
description: "沿 NIXL EP 真机 E2E 追踪一次流式请求从故障、KV 失效、preempt、device synchronize 到恢复续跑，严格划定现有 Golden 对 late reply、stale KV 与 quarantine 的证明边界。"
date: 2026-12-04 09:00:00 +0800
categories: ["vLLM 源码"]
tags: ["vLLM", "Fault Tolerance", "Streaming", "KV Cache", "Testing"]
reading_time: 20
mermaid: true
---

> 源码基线：[`c74eab17`](https://github.com/vllm-project/vllm/commit/c74eab17f1fdf681ee4e02c640779a677470b200)，即研究时 `vllm-project/vllm` 默认分支最新提交。它比第 103 章基线前进 [183 个提交](https://github.com/vllm-project/vllm/compare/24e6c762001615ae2f48512cdaf56869c166aab7...c74eab17f1fdf681ee4e02c640779a677470b200)。本文直接研究的 E2E、恢复状态机、Worker fence、KV 驱逐及三组相关单测，相对中间复核点 [`93434eb7`](https://github.com/vllm-project/vllm/commit/93434eb7a1df334d49706c63524f63e1dd3ccfd0) 均保持 byte-identical；因此以下结论以当前提交重新核对，而不是沿用旧快照。

## 本篇在课程路线中的位置

[第 103 章]({{ '/articles/vllm-pp-device-generation-fence/' | relative_url }})建立了恢复安全边界：Engine 先停止 admission，驱逐可能污染的 KV hash，Worker 以 `torch.accelerator.synchronize()` 取得设备静止见证，最后所有存活 Engine 以一票失败即失败的 vote 共同恢复。今天不再扩展机制，而是审计它最重要的真机 Golden：[`test_injected_fault_retry_recovers_all_ranks`](https://github.com/vllm-project/vllm/blob/c74eab17f1fdf681ee4e02c640779a677470b200/tests/v1/fault_tolerance/test_fault_tolerance_e2e.py)。

课程位置是：`generation fence 设计 → 可执行故障注入 → stream resume oracle → 证明边界 → generation-tagged late reply（下一章）`。

## 前置知识回顾

`request_failure_policy="recompute"` 不是把故障 step 接着算完，而是保留已经接受的 token 历史、丢弃不可信的 in-flight 结果、释放请求 KV，再从稳定前缀重算。该策略由已合入的 [PR #50265](https://github.com/vllm-project/vllm/pull/50265) 引入；默认仍是 `"fail"`。配置还明确返回空 `compile_factors`，所以它改变的是运行时状态恢复，不改变编译图。

上一章留下四个待验证对象：late reply、stale KV、stream resume、quarantine release。本篇的结论先说在前面：现有 E2E 对 **stream resume 有强证据**，对 stale KV 只有间接证据，对真正迟到的 RPC reply 与同步失败后的 quarantine release 没有直接证据。

## 本篇要回答的核心问题

1. 两个 DP/EP Engine 中一个 rank 在生成中故障时，同一个 OpenAI stream 如何跨越 `UNHEALTHY → retry → HEALTHY` 而不被 abort？
2. “恰好收到 100 个 content chunk”究竟证明了哪些不变量，又为什么不能推出“没有 late reply、没有重复 token、没有 stale device write”？

## 组件在全局架构中的位置

上游是 OpenAI `/v1/completions` 流与测试注入器；中间是 `EngineCoreSentinel`、`Scheduler`、`KVCacheManager` 和 `WorkerSentinel`；下游是 GPU 上的 KV、NIXL EP buffer 与重建后的通信组。测试既观察用户可见的 stream，也观察控制面状态，但看不到单个 KV block 的内容或普通 RPC reply 的 generation 身份。

```mermaid
flowchart TD
    A["OpenAI stream: 已有输出"] --> B["rank 1: DP sync 后抛错"]
    B --> C["EngineCoreSentinel.on_fault"]
    C --> D["驱逐 dirty KV + preempt"]
    D --> E["POST retry: 同一 round_id"]
    E --> F["Worker device sync + cleanup"]
    F --> G["全体 recovery vote"]
    G --> H["重算稳定前缀并补满 100 chunks"]
```

## 完整调用链

测试以 `Qwen/Qwen3-30B-A3B`、2 GPU、`bfloat16`、eager、DP+EP 和 `nixl_ep` 启动两个 Engine；CPU 分布式 timeout 为 30 秒，故障检测 deadline 为 75 秒。它生成 `sitecustomize.py`，包装 `vllm.v1.worker.gpu.dp_utils.sync_cudagraph_and_dp_padding`：先执行原函数，再在 rank 1 被 arm 后一次性抛出 `RuntimeError`。因此注入点是“Python 调用边界上的 post-sync exception”，不是正在执行的 CUDA kernel 被强行打断。

公开调用链如下：

1. 客户端用 `prompt="Hello, my name is"`、`max_tokens=100`、`temperature=0`、`ignore_eos=true` 打开 stream；消费线程收到第一个非空文本后才 arm 故障。
2. rank 1 抛错，rank 0 在 DP all-reduce 上超时；busy-loop wrapper 进入 [`EngineCoreSentinel.on_fault`](https://github.com/vllm-project/vllm/blob/c74eab17f1fdf681ee4e02c640779a677470b200/vllm/v1/fault_tolerance/engine_core_sentinel.py)。`resumed.clear()` 关闭继续执行，随后清污染 KV 并 preempt 所有 running request。
3. 测试确认两个 Engine 都是 `unhealthy`，而消费线程仍存活且没有 stream exception。
4. orchestrator 对两个服务分别调用 [`POST /v1/fault_tolerance/apply`](https://github.com/vllm-project/vllm/blob/c74eab17f1fdf681ee4e02c640779a677470b200/vllm/entrypoints/serve/fault_tolerance/api_router.py)，使用同一个新 `round_id` 和 `{"abort": false}`。HTTP 202 只表示已接受；真正完成由轮询 `/status` 观察。
5. `handle_fault → EngineCoreSentinel.handle_command → retry → _recover_and_vote` 重建组并广播 Worker 命令。[`WorkerSentinel.retry`](https://github.com/vllm-project/vllm/blob/c74eab17f1fdf681ee4e02c640779a677470b200/vllm/v1/worker/sentinel/gpu_worker_sentinel.py) 首先执行 `torch.accelerator.synchronize()`，成功后才清 request state、NIXL/EP buffer 与通信状态。
6. 所有 Engine 以 `ReduceOp.MIN` 对本地成功位投票。只有全票成功，`_mark_healthy` 才设置 `resumed`；Scheduler 从保留的 token 历史重算 KV，原 stream 继续。

## 关键类型、字段和状态生命周期

核心对象仍是同一个 `Request`，而不是“新建一个用户请求”。故障前它在 `scheduler.running`，`output_token_ids` 保存已接受输出；`num_computed_tokens` 可能包含已调度但尚未可靠提交的 token，`num_in_flight_tokens` 则标出这段不可信尾部。

关键接口的契约需要分开看：

| 接口 | 输入/输出与 shape | 所有权和进程假设 | 成功后的保证 | 失败方式 |
| --- | --- | --- | --- | --- |
| `EngineCoreSentinel.on_fault(exc)` | 输入 Python exception；无 tensor 输出 | EngineCore 进程独占 Scheduler 状态 | `resumed` 清除；dirty KV hash 失效；请求 preempt 或 abort | executor 已失败则转 `DEAD`；mask 查询失败只影响诊断信息 |
| `WorkerSentinel.retry(ft_request)` | 输入带 recovery rank/store 的控制对象；无模型 tensor 返回 | 每个 Worker 进程独立执行，DEVICE buffer 与通信组归 Worker | device synchronize 成功后才清 request/NIXL/EP 状态并重建 group | synchronize、store 或 group rebuild 任一步可抛错；不能承诺旧 writer 已停 |
| `_recover_and_vote` | 每个 Engine 贡献 shape `[1]`、`int32` 的 CPU success tensor | 新建 DP group 上执行 collective | `MIN==1` 才允许 `_mark_healthy` 与 `resumed.set()` | 本地异常或 collective 异常均得到失败票 |
| OpenAI stream consumer | 输入 SSE chunk；输出 Python chunk list | API 线程与消费线程并发，测试持有列表 | 线程终止、无 exception、100 个非空 text chunk、唯一 `length` | stall、stream exception、少发/多发或错误终态 |

这里最容易混淆的是最后一行：一个非空 text chunk 在该测试中被当作一个“streamed token”，但断言没有读取 token ID，也没有把故障运行与无故障运行的 token 序列逐项比较。因此它是服务协议层的 chunk-count oracle，不是模型 token identity 的 exactly-once oracle。

```mermaid
stateDiagram-v2
    [*] --> RUNNING
    RUNNING --> FENCED: busy loop fault
    FENCED --> PREEMPTED: evict dirty KV / free blocks
    PREEMPTED --> RECOMPUTING: retry vote succeeds
    RECOMPUTING --> RUNNING: stable prefix rebuilt
    RUNNING --> FINISHED: 100 chunks / length
    FENCED --> ABORTED: fail policy or abort=true
```

`Scheduler._preempt_request` 释放请求块和 encoder state，将状态改为 `PREEMPTED`，把 `num_computed_tokens` 置零并送回 waiting queue。通常 preempt 会把异步 in-flight 输出标为 stale；FT sentinel 随后把所有请求的 `num_in_flight_tokens` 和 `num_stale_output_tokens` 都清零，因为失败 step 的输出整体被放弃。已经交付给客户端的 `output_token_ids` 不删，所以重算输入是“prompt + 已接受输出”。恢复完成后请求重新进入 running；到 100 个 content chunk 且唯一 `finish_reason="length"` 时生命周期结束。

## 逐函数源码解读

### 1. `_clear_contaminated_blocks`：先取消可命中性

对每个 running request，代码计算：

```text
start = max(num_computed_tokens - num_in_flight_tokens, 0)
end   = num_computed_tokens - 1
dirty block range = [start // block_size, end // block_size]
```

然后 [`KVCacheManager.evict_blocks`](https://github.com/vllm-project/vllm/blob/c74eab17f1fdf681ee4e02c640779a677470b200/vllm/v1/core/kv_cache_manager.py) 转交 [`BlockPool.evict_blocks`](https://github.com/vllm-project/vllm/blob/c74eab17f1fdf681ee4e02c640779a677470b200/vllm/v1/core/block_pool.py)。后者只移除 prefix-cache hash；`ref_cnt > 0` 的块不会立即回 free queue。接下来的 preempt 才释放请求引用。这一顺序避免污染块被 prefix lookup 命中，也避免仍被请求持有的块过早复用。

### 2. `on_fault`：把“续跑”转换成“稳定前缀重算”

`recompute` 分支逐个 pop `scheduler.running` 并调用 `_preempt_request`。这牺牲故障前已算出的 KV，换取简单的不变量：恢复后所有 KV 都从已接受 token 历史重建。相反，`fail` 分支直接以 `FINISHED_ABORTED` 终止；单次 retry 的 `params.abort=true` 也可以覆盖 recompute 策略。

### 3. `_recover_and_vote`：202 不是提交点，vote 才是

每个 Engine 先重建 group，再执行 `collective_rpc("handle_ft_command")`，drain 旧 batch queue，最后投本地成功位。任何 rank 的初始化、Worker cleanup 或 drain 失败都会把全局 MIN 变成 0。只有 vote 成功后才 `resumed.set()`；这正是“控制面接受命令”和“数据面可继续调度”的提交点分离。

## 具体示例与 shape/状态演算

下面是与代码公式一致的最小演算，不冒充测试内部恰好出现的计数。设 prompt 24 token，已向客户端接受 12 个输出，因此稳定历史共 36 token；某一步又乐观调度 8 token，于是：

| 状态 | `num_computed_tokens` | `num_in_flight_tokens` | 可信范围 |
| --- | ---: | ---: | --- |
| 故障前 | 44 | 8 | token 0–35 |
| dirty 区间 | — | — | token 36–43 |
| preempt 后 | 0 | 0 | 逻辑历史仍为 prompt 24 + output 12 |
| 恢复重算后 | 36 | 0 | token 0–35 的新 KV |

若 `block_size=16`，dirty token 36–43 全落在 block index 2（覆盖 32–47）。该 block 的 hash 先被驱逐；preempt 再释放本请求全部 KV。设备同步与全体 vote 成功后，Scheduler 从 36-token 历史重算，而那 8 个 in-flight token 不得交付。随后继续采样直到用户可见输出总数为 100。

测试不直接断言 shape tensor；模型相关 Q/K/V shape 由模型与并行配置决定。它验证的是请求级 token 计数、控制状态和服务精度，而不是某层 KV tensor 的逐元素值。

## 为什么这样设计及替代方案

当前 Golden 选择“固定长度 stream + 故障前后精度探针”，成本低、对真实服务路径侵入小，能同时抓住 stream 被 abort、恢复永不完成、输出少发/多发、终态错误和服务整体精度崩坏。

但它的 oracle 只比较数量，不比较 token identity。即使某个旧 reply 导致一个 token 被替换、或发生“一次重复 + 一次遗漏”，只要仍有 100 个非空 chunk，计数也可能通过。`temperature=0` 有利于构造更强 oracle，却还没有用“无故障 token-id trace == 恢复 token-id trace”作断言。

替代方案有三类：

- **确定性 trace 对比**：先跑无故障 reference，恢复用例逐 token 比较 ID/digest。正确性强，代价是要控制 batching、kernel 与浮点非确定性。
- **KV poison canary**：在失败 step 的指定 block 写入测试标记，恢复后证明它从未被读取。能直接覆盖 stale KV，但侵入设备实现且硬件相关。
- **generation-tagged reply/resource lease**：让每个 response 与可复用资源携带 `(generation, rpc_seq)`，测试迟到旧 generation 只能进入诊断路径。协议证据最强，但会增加热路径字段与状态管理。

## 性能、并发、正确性与边界条件

`recompute` 的显存安全来自保守释放和重建，代价是恢复延迟与重复 FLOPs；稳定历史越长，重算越贵。它避免尝试判断“哪些 layer/block 确实完成”，降低维护复杂度。`torch.accelerator.synchronize()` 又把 cleanup 变成全设备 fence：成功时正确性边界清晰，挂起或报错时却不能安全宣称旧 writer 已停止，此时必须 fail、quarantine 或销毁 context，不能复用 buffer。

并发上，HTTP 202 让 orchestrator 能把同一 `round_id` 发给所有 Engine，而不被第一个跨 rank collective 阻塞。代价是调用方必须轮询最终状态，且不同 `request_id` 或缺失参与者会使恢复失败。当前 E2E 覆盖 2-rank DP+EP、eager、NIXL；不能外推到 PP、TP、async scheduling、CUDA Graph、多节点或 NPU。

## 测试证据与未覆盖风险

**真机测试事实。** E2E 在 stream 已开始后 arm rank 1；两个 Engine 必须进入 `unhealthy`，消费线程此时仍活着且无异常；retry 后两个 Engine 恢复 serving，stream 恰有 100 个非空 chunk，finish reason 仅为 `length`。它还在故障前后各跑 256 道、5-shot、`temperature=0`、seed 42 的 GSM8K，绝对 accuracy 至少 0.8，恢复后允许比 baseline 低 0.08。

**单测事实。** [`test_ft_rpc_failure_keeps_next_rpc_responses_aligned`](https://github.com/vllm-project/vllm/blob/c74eab17f1fdf681ee4e02c640779a677470b200/tests/v1/executor/test_executor.py) 验证失败轮的每 rank response 都被消费后，下一次 `handle_ft_command` 取到 fresh reply；[`test_engine_core_sentinel.py`](https://github.com/vllm-project/vllm/blob/c74eab17f1fdf681ee4e02c640779a677470b200/tests/v1/fault_tolerance/test_engine_core_sentinel.py) 验证 drain 只保留有效 `KVConnectorOutput`，失败 future、`None` 与空输出不会推进 Scheduler。

**没有被直接证明的风险。**

- 注入器在原 DP sync 返回后才抛 Python exception，没有制造“host 已超时、旧 CUDA/NCCL writer 仍在运行”。
- executor 单测预装了旧、 新两轮 response，证明 FIFO 消费后的对齐，不是“旧 reply 在下一 RPC 已开始后才到达”。
- 100 chunk 是数量 oracle，不是 token-id exactly-once oracle；PR 文本中的“no duplicate tokens”是测试结果描述，当前自动断言并未比较 token identity。
- GSM8K 是恢复后的新请求，证明服务总体可用与精度，没有验证故障中的那条 stream 与无故障 reference 完全相同。
- 没有强迫 `torch.accelerator.synchronize()` 失败/挂起，因此未观察 quarantine 建立、context teardown 与 release witness。
- CI 的 H100 FT job 是 optional；ROCm 镜像目前不跑此 E2E，配置中的 TODO 说明 backend 尚不能屏蔽 timed-out rank。

据此可把四个不变量分级：全 rank 同轮恢复与 stream liveness 有直接证据；accepted history 不丢失有“数量级”证据；旧 generation reply 不提交、资源只在 device quiescence 后复用，仍主要依赖代码结构推理，缺少针对性故障注入。

| 安全/活性命题 | 当前 failpoint | 当前 oracle | 证据等级 |
| --- | --- | --- | --- |
| 故障后 stream 不被 abort | 首个文本后，rank 1 在 DP sync 返回后抛错 | faulted 时 consumer 仍存活、无异常 | 直接 |
| retry 后能继续并正常终止 | 两个 Engine 同轮 retry | 恰好 100 个 content chunk；唯一 `length` | 直接 |
| 已接受输出不丢 | 同上 | 总 chunk 数达到 100 | 部分：只看数量 |
| token exactly-once | 同上 | 没有 token-id/reference trace | 未证明 |
| dirty KV 不再被读 | Python exception；代码驱逐 dirty hash | 没有 block poison 或逐块读取审计 | 间接 |
| 旧 RPC reply 不能命中新 Future | 旧 response 被预置并顺序消费 | 下一调用返回 fresh response | 仅覆盖 FIFO 完整消费 |
| device 静止后才释放资源 | retry 调用 synchronize | 成功路径继续，无失败注入 | 代码事实；失败边界未测 |
| quarantine 只在 teardown 后释放 | 无 | 无 quarantine 状态断言 | 未覆盖 |

这里要区分“实现中存在一道 fence”和“测试观测到了 fence 的反事实必要性”。当前成功路径确实先 synchronize 再 cleanup；但测试没有让 synchronize 失败，也没有尝试在 fence 缺失时复用同一 buffer。因此，它证明恢复路径能工作，却没有用对照实验独立证明资源复用绝不会越过旧 writer。

## 与前后章节的连接

第 103 章回答“恢复协议为什么可能安全”；本篇回答“现有测试实际证明到哪里”。这也修正账本原先过大的下一章：不能用一个 Golden 同时声称覆盖四种不同故障身份问题。下一章应先补最靠近 host 协议边界、也最可确定性验证的一项：为普通 RPC reply 建立 `(generation, rpc_seq)` 身份，并构造真正跨轮迟到的 response。

## 本篇结论、知识债、三个理解检查问题和下一章

结论只有一句：现有 FT E2E 是一个扎实的 **stream-resume liveness + length + service-accuracy Golden**，但不是 late reply、stale KV 或 quarantine release 的完整 safety Golden。

知识债：精确 token trace oracle；跨轮 late reply failpoint；KV poison/canary；synchronize failure 与 context quarantine；PP/TP/async/CUDA Graph/多节点覆盖。

理解检查：

1. 为什么 `len(content)==100` 仍不能证明 token exactly-once？
2. 为什么 dirty block 要先移除 hash，而 `ref_cnt>0` 时不能立即回 free queue？
3. HTTP 202、Worker device synchronize、全体 recovery vote 三者分别证明了什么，谁才是恢复提交点？

下一章：**Generation-tagged RPC Reply——`(generation, rpc_seq)` 如何让 Late Reply 不能对齐到新 Future。**

## 课程账本增量

- 新闭合链路：`stream 首 chunk → post-DP-sync fault → on_fault → dirty KV eviction → request preempt → retry round → device synchronize → all-rank vote → stable-prefix recompute → 100-chunk completion`。
- 新确认：当前 Golden 对 stream liveness、固定输出长度、单一终态与恢复后服务精度有直接断言；对 token identity、late device write、late RPC reply、quarantine release没有直接断言。
- 新风险分层：测试通过不等于四个安全不变量全部被观测；今后每个 Golden 必须标出 failpoint、oracle 和不可见状态。
- 下一章依赖：复用第 102 章的 deadline 与第 103 章的 generation fence，给普通 executor response 加可验证身份模型。
