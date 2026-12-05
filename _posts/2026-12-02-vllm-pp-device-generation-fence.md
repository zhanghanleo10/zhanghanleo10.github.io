---
published: false
layout: post
title: "vLLM 源码学习（103）：PP Device Generation Fence——超时后如何隔离旧结果与设备写入"
description: "沿 vLLM fault-tolerance retry 路径追踪 Engine 停步、KV 污染清理、Worker 端 device synchronize 与恢复投票，解释现有 device quiescence 边界，并推导 late reply 需要的 generation identity。"
date: 2026-12-02 09:00:00 +0800
categories: ["vLLM 源码"]
tags: [vLLM, Pipeline Parallel, Fault Tolerance, Device Fence, KV Cache]
reading_time: 18
mermaid: true
---

> 本文基于 vLLM `main` 的 [`24e6c7620016`](https://github.com/vllm-project/vllm/commit/24e6c762001615ae2f48512cdaf56869c166aab7)。相对第 102 章的 [`08c86d27333c`](https://github.com/vllm-project/vllm/commit/08c86d27333cce0d8ac73c587e562394bf1ae0be) 前进 [23 个提交](https://github.com/vllm-project/vllm/compare/08c86d27333cce0d8ac73c587e562394bf1ae0be...24e6c762001615ae2f48512cdaf56869c166aab7)；本文直接研究的 executor、FT sentinel、KV block pool 与相关测试在该区间没有语义变化。文中把**当前代码事实**、**测试事实**与**建议协议**明确分开。

## 本篇在课程路线中的位置

这是第 103 章，仍处于“测试、性能与故障诊断”。第 102 章已经把 PP 超时拆成一个绝对 deadline，证明 leader 不能在每层重新获得完整预算。但“host 已经超时”不等于“device 已经停写”：旧 kernel、collective 或异步输出若仍在运行，随后复用 KV block、workspace 或 response slot，就可能把上一代计算写进新一代请求。

本篇只研究一个边界：**vLLM 的 retry 怎样证明旧一代设备工作已经静止；当前没有显式 generation 的 RPC，又留下什么 late reply 风险？**

## 前置知识回顾

第 100～102 章确认了三个事实：PP RPC 通过每 rank FIFO `MessageQueue` 收发；失败 RPC 必须把各 rank 的终态消费齐，才能保持下一次 RPC 对齐；deadline 到期后只能停止等待，不能反向证明 worker 已停。

因此需要区分两类完成：host future 完成只说明“控制面得到一个结果”；device quiescence 则要求“旧工作不再可能修改将被复用的设备资源”。后者才是本章的 fence。

## 本篇要回答的核心问题

1. 从公开 FT API 到 `torch.accelerator.synchronize()` 的真实调用链是什么？
2. 请求的 KV block、Worker request state 与 response queue 在 retry 前后如何失效或复用？
3. 当前 FIFO 何时足够，何时必须引入 `(generation, rpc_seq)` 才能拒绝迟到结果？

## 组件在全局架构中的位置

```mermaid
flowchart TD
    A["POST /v1/fault_tolerance/apply"] --> B["MPClient.handle_fault"]
    B --> C["EngineCoreSentinel.handle_command"]
    C --> D["停止调度并清理污染 KV"]
    D --> E["MultiprocExecutor: handle_ft_command"]
    E --> F["WorkerSentinel.retry"]
    F --> G["device synchronize"]
    G --> H["清理 Worker 状态并重建通信组"]
    H --> I["全体 recovery vote 后 resumed.set"]
```

入口在 [`api_router.py`](https://github.com/vllm-project/vllm/blob/24e6c762001615ae2f48512cdaf56869c166aab7/vllm/entrypoints/serve/fault_tolerance/api_router.py)，控制面穿过 `AsyncLLM`、`MPClient` 和 EngineCore utility wire；恢复编排位于 [`engine_core_sentinel.py`](https://github.com/vllm-project/vllm/blob/24e6c762001615ae2f48512cdaf56869c166aab7/vllm/v1/fault_tolerance/engine_core_sentinel.py)，真正的设备 fence 位于 [`gpu_worker_sentinel.py`](https://github.com/vllm-project/vllm/blob/24e6c762001615ae2f48512cdaf56869c166aab7/vllm/v1/worker/sentinel/gpu_worker_sentinel.py)。上游输入是同一恢复轮共享的 `request_id`；下游消费者是重新开放的 scheduler、KV cache 与 worker 通信组。

## 完整调用链

`POST /v1/fault_tolerance/apply` 校验 `instruction/params/request_id`，以 `202` 启动后台恢复。`AsyncLLM.handle_fault` 转给 `MPClient.handle_fault`；后者拒绝重叠恢复，并把 `FT_UTILITY_METHOD` 放入 EngineCore utility 通道。EngineCore 输入线程调用 `EngineCoreSentinel.handle_command`。

发生故障时，`on_fault` 先 `resumed.clear()`。`request_failure_policy="recompute"` 下，它定位本轮 in-flight token 覆盖的 KV blocks，调用 `KVCacheManager.evict_blocks` 去掉 prefix-cache hash，再 preempt running requests，并清零 `num_in_flight_tokens` 与 `num_stale_output_tokens`。随后 Engine 停在等待 `resumed` 的循环里，不能继续发起新 model step。

`retry` 用相同 `request_id` 建立 `recovery_round`，重建 engine-side group，再经 [`MultiprocExecutor.collective_rpc`](https://github.com/vllm-project/vllm/blob/24e6c762001615ae2f48512cdaf56869c166aab7/vllm/v1/executor/multiproc_executor.py) 广播 `handle_ft_command`。每个 GPU Worker 的 `WorkerSentinel.retry` 第一项关键动作就是 `torch.accelerator.synchronize()`；只有成功返回，才清空 `model_runner.execute_model_state`、移除 request state、清理 buffer 并重建 Gloo/TP CPU group。Engine 还会 drain 旧 batch future，最后所有存活 engine 对恢复成功投票；全票通过才 `resumed.set()`。

## 关键类型、字段和状态生命周期

以请求 `R` 为主线：Scheduler 持有逻辑 request 与 KV block 引用；Worker 持有 device KV、model-runner request state 和可能尚未完成的 stream 工作。故障后，Engine 先关闭 admission，再将可能部分写入的 block 从 prefix cache 中驱逐。注意 [`BlockPool.evict_blocks`](https://github.com/vllm-project/vllm/blob/24e6c762001615ae2f48512cdaf56869c166aab7/vllm/v1/core/block_pool.py) 对 `ref_cnt > 0` 的 block 只移除 hash，不立即放回 free queue；preempt/free 才完成引用释放。

这形成“逻辑失效在前、物理复用在后”的顺序。不过其安全性并非来自 block 自带 generation，而来自 Engine 已停步，以及 Worker cleanup 之前的全设备同步。同步成功是当前代码用来判断旧 device writes 已经结束的见证；若同步报错或永不返回，本轮恢复就不能把这些资源当作可安全复用。

另一个对象是 response slot。`collective_rpc` 发送的 payload 仍是 `(method, args, kwargs, output_rank)`；Worker 回包仍是 `(ResponseStatus, output)`。`FutureWrapper` 通过 deque 强制按 FIFO 消费，但请求和响应都没有 `rpc_id` 或 `generation`。`recovery_round` 只命名 rendezvous/store key，并没有进入热路径回包。

关键接口的契约可以压缩为下表：

| 接口 | 输入与所有权 | 成功后的后置条件 | 并发假设与失败方式 |
| --- | --- | --- | --- |
| `MPClient.handle_fault` | `FaultToleranceRequest` 由 client 控制面持有；`request_id` 是字符串，不是 tensor | 一次恢复任务进入 EngineCore utility 通道 | 同一 client 只允许一个 active recovery；重复或重叠请求被拒绝 |
| `EngineCoreSentinel.on_fault` | Scheduler request、逻辑 KV block 引用由 EngineCore 持有 | admission 关闭；污染 hash 失效；running request 进入 preempt/abort 路径 | 假定 EngineCore 事件循环不再发新 step；executor 死亡则进入 `DEAD` |
| `collective_rpc("handle_ft_command")` | host 侧 Python args，经每 rank shared-memory queue 复制；返回值由 response future 持有 | 每个目标 rank 的一个 response 被消费，或调用失败 | 依赖每 rank FIFO；deadline 只限制等待，不能取消已出队 RPC |
| `WorkerSentinel.retry` | Worker 独占其 device context、model-runner state 与通信组 | 同步返回后旧 device work 静止；状态和 group 可重建 | device/collective 必须能完成同步；错误或挂起时不得宣称资源已释放 |

这里没有统一的固定 tensor shape：FT 请求与 RPC metadata 都是 host 对象；真正受保护的是上一 model step 的 device tensor 与 KV 写入。它们的 dtype/device 继承模型配置，例子中的 `bf16[8,H]` 只是具体演算，不是接口硬编码。这个区分很重要，否则容易把“给控制消息加 generation”误解成“给所有模型 tensor 改 shape”。

```mermaid
stateDiagram-v2
    [*] --> Active7: generation 7
    Active7 --> Closed7: fault / resumed.clear
    Closed7 --> Quiescing7: evict + preempt
    Quiescing7 --> Released7: device synchronize succeeds
    Quiescing7 --> Quarantined7: sync fails or worker dies
    Released7 --> Active8: cleanup + unanimous vote
    Quarantined7 --> Recreated8: destroy and recreate context
    Recreated8 --> Active8
    Active8 --> Active8: reject late generation 7 reply
```

图中 generation 7/8 的标记与“拒绝旧 reply”是**建议协议**；`resumed.clear`、KV 驱逐、device synchronize、cleanup 与 vote 是**当前实现**。

## 逐函数源码解读

`EngineCoreSentinel.on_fault` 是 admission fence：它把故障期间的 scheduler 状态转成可重算状态，并阻止新 step。`_clear_contaminated_blocks` 以 `num_in_flight_tokens` 覆盖区间求出可能被部分写入的 block IDs；这不是判断哪些字节真的写过，而是保守扩大污染集合。

`EngineCoreSentinel._recover_and_vote` 是 control-plane commit：先恢复 worker，再 drain 旧 future，最后投票。`_drain_batch_queue` 只保留 KV connector output 等清理所需信息，失败或空 model output 不会被当成新一代推理结果。

`WorkerSentinel.retry` 是 device fence。这里选择全设备同步，而非猜测某一条 stream 或某一个 event 是否覆盖全部写者。它简单、故障路径上可接受，也避免把 generation 检查塞进正常 model graph；代价是等待设备上所有既有工作，且依赖后端在故障后仍能让同步返回。

同步与 cleanup 的顺序不能交换。若先删除 Python request state 或把 workspace 放回池，再等待 device，旧 kernel 仍可能握有这些 buffer 的地址；新请求取得同一地址后，两代 writer 就会并发。当前实现把 `torch.accelerator.synchronize()` 放在 `_clean_worker_state()` 之前，正是先消灭潜在 writer，再撤销 host 对象。这里“消灭”是同步成功所代表的 API 语义；公开代码没有证明某一款设备或通信后端在所有故障模式下都必然可达，因此后端异常时只能保守失败。

`MultiprocExecutor.collective_rpc` 则只有 FIFO alignment fence。故障分支会从所有 response queue 各消费一个终态，再抛异常，所以“每 rank 都已经产生一个可消费 reply”时，下一 RPC 不会错位。若 leader 仅因 deadline 放弃，而某旧 reply 尚未进入 queue，之后同一 queue 上发新 RPC，迟到旧 reply 就缺乏身份字段可供拒绝。因此当前代码把这类 executor 失败视为致命/上抛，而不是证明同一队列可无条件续跑。

## 具体示例与 shape/状态演算

设 PP/DP 恢复场景有两个 rank，block size 为 16。请求 `R` 已确认 token `0..31`，generation 7 的下一 step 调度 token `32..39`，共 8 个 token。`input_ids` 可视作 CPU `int64[8]`，模型 hidden activation 是 device `bf16[8, H]`；KV 的精确物理 layout 由模型和 attention backend 决定，本篇只追踪逻辑 block 2 的 8 个 slot。

1. rank 1 在计算后半段抛错；block 2 可能只写了一部分，不能加入 prefix hit。
2. `on_fault` 关闭 admission，驱逐 block 2 的 cache hash，preempt `R`；Scheduler 不再提交新的 device work。
3. 两个 worker 收到同一 `request_id=round-8` 的 retry。每个 worker 先执行 device synchronize；成功意味着该 worker 上 generation 7 已提交的设备工作不再继续写。
4. Worker request state 和通信组被清理/重建；所有 engine 投票成功后恢复调度，`R` 从最后可信边界重算 token `32..39`。
5. 若 generation 7 的旧 RPC reply 此时才进入 FIFO，而 generation 8 已发送新请求，现有回包无法自证身份。建议把回包扩为 `(generation, rpc_seq, status, payload)`；消费者只接受 `(8, expected_seq)`，旧回包仅用于诊断。

这里不应把 `round-8` 误读为现有 device-buffer generation：它目前只协调恢复轮次。显式 resource lease 仍是知识债。

访存上，重算 8 个 token 会重新读取相应层权重并重写这 8 个 token 的 K/V；这是用额外计算换取“不读取可能污染的 prefix”。若冒险保留 block 2，正常路径少一次重算，却必须证明部分写入的精确边界以及所有 layer、head、rank 的提交原子性，证明成本远高于 8-token 重算。并行度上，恢复期间两个 rank 都暂时停止接受新 step；这是有意牺牲瞬时吞吐来换跨 rank 一致性。只有全体 vote 后一起开放，才能避免某 rank 已进入 generation 8、另一个仍停在 generation 7。

## 为什么这样设计及替代方案

当前“暂停 + 全设备同步 + 清状态”保留已加载权重和大部分进程热状态，恢复成本低于完整重启；同步只出现在故障路径，不污染 steady-state latency，也不增加 CUDA Graph 中的分支。

替代方案一是杀死并重建 Worker/context。它隔离最强，连无法确认停止的 stream 与 communicator 都随 context 销毁，但会重新初始化进程、权重、通信组和 graph，恢复延迟最高。若 device synchronize 失败或超时，这是更可靠的 fallback，而不是带病复用。

替代方案二是每 stream/event 精细等待，再给每个 KV block、workspace 和 RPC 绑定 generation。理论上可缩短停顿，但必须证明所有写者——attention、collective、async output、connector 和 graph replay——都被纳入同一依赖图；漏掉一个 stream 就是假安全。最小可行改动应先给 host RPC 与 resource lease 增加 identity，不必让每个 kernel 都携带 generation tensor。

一个可实施的最小 generation fence 分三步。首先，在发送 RPC 时由 executor 分配单调 `rpc_seq`，并携带当前 `generation`；response 必须原样回显二者，consumer 在反序列化后、交给 future 之前校验。其次，KV block 等可复用资源记录“最后 writer generation”，只有收到该 generation 的 quiescence witness 才能转入 free pool。最后，恢复提交把 current generation 原子推进；旧回包可以进入隔离的诊断计数器，但绝不能推进 current future。这个设计把身份判断留在 host 控制面，不给正常模型图增加分支。

## 性能、并发、正确性与边界条件

全设备同步的性能成本与未完成 work 成正比，却只发生在 recovery；其核心收益是把复杂的并发 writer 集合压缩成一个明确的 quiescence 点。它也会暴露坏 communicator：同步若卡死，不能在同一 deadline 之后悄悄宣布成功。

正确性至少需要三道门：Engine admission 已关闭；所有待复用资源获得 quiescence witness，或所属 context 被销毁；恢复投票提交新一代之前，旧一代回包不能被识别为当前结果。当前代码具备前两道的主体机制，第三道主要依赖“旧 RPC 的每 rank reply 已完整消费”的 FIFO 前提。

并发上，`MPClient.handle_fault` 拒绝重叠恢复；所有 engine 必须使用同一 `request_id`，避免不同 recovery group 互相加入。但这仍不等同于 per-RPC identity。executor 进程死亡时状态进入 `DEAD`，当前路径不会把一个已经失去 worker 的 engine 当作原地 retry 成功。

## 测试证据与未覆盖风险

[`test_ft_rpc_failure_keeps_next_rpc_responses_aligned`](https://github.com/vllm-project/vllm/blob/24e6c762001615ae2f48512cdaf56869c166aab7/tests/v1/executor/test_executor.py) 构造每 rank 两轮 response：第一轮失败也从全部队列消费，第二轮 `handle_ft_command` 必须分别得到 `recovered0/recovered1`。它验证的是“完整失败轮后的 FIFO 对齐”，没有模拟“某 rank 首轮暂时无 reply，第二轮发送后旧 reply 才到”。

[`test_injected_fault_retry_recovers_all_ranks`](https://github.com/vllm-project/vllm/blob/24e6c762001615ae2f48512cdaf56869c166aab7/tests/v1/fault_tolerance/test_fault_tolerance_e2e.py) 在 rank 1 的 `sync_cudagraph_and_dp_padding` 完成原函数后单次抛错；rank 0 由 DP allreduce timeout 进入 `UNHEALTHY`。测试要求流恢复后恰好产生 100 个 content chunks、无异常、唯一 `finish_reason="length"`，并要求恢复后 GSM8K accuracy 不低于基线减容差。这是流连续性与结果质量的强证据。

仍未覆盖：device kernel 或 NCCL work 在 host timeout 后继续写；`torch.accelerator.synchronize()` 本身挂死/报错时的 quarantine；向 response queue 注入带旧世代的 late reply；KV block、graph workspace 和 connector buffer 的 generation lease。`test_engine_core_sentinel.py` 主要验证 drain batch queue 与 connector 清理，不是 device fence golden。

## 与前后章节的连接

第 102 章规定“何时停止等”；本章规定“停止等之后，何时允许复用”。两者合在一起才是完整超时协议：deadline 终止等待，quiescence witness 终止旧 writer 的资源所有权。

下一章将把这个边界变成故障注入 Golden：分别制造 late reply、stale KV、stream resume 与 quarantine release，验证旧世代结果不能污染新世代。

## 本篇结论、知识债、三个理解检查问题和下一章

结论：vLLM 当前 retry 的安全核心不是 `request_id` 本身，而是 `resumed.clear` 关闭 admission、污染 KV 保守失效、Worker 在 cleanup 前执行全设备同步、最终由全体 vote 提交恢复。`recovery_round` 已隔离 rendezvous 名字，但普通 RPC 回包和 device resource 仍无显式 generation；FIFO 只有在旧轮每 rank 终态均已消费时才足够。

知识债是：定义 `(generation, rpc_seq)` 回包身份；给 KV/workspace/connector buffer 建立 release witness；规定同步失败后必须 quarantine 或 context teardown；补真机 late-write/late-reply 注入测试。

理解检查：

1. 为什么 host future timeout 不能证明 KV block 已可复用？
2. `evict_blocks` 先移除 hash、再等 preempt/free 与 device synchronize，各自解决哪一种风险？
3. 为什么 recovery `request_id` 已存在，普通 response queue 仍可能需要 `generation + rpc_seq`？

下一章：**PP Generation Fence 的真机故障 Golden——Late Reply、Stale KV、Stream Resume 与 Quarantine Release**。

## 课程账本增量

- 章节：第 103 章；阶段：测试、性能与故障诊断。
- 源码基线：`24e6c762001615ae2f48512cdaf56869c166aab7`。
- 新确认不变量：retry 清理 Worker 状态前先执行 device synchronize；恢复全票提交前 Engine 保持停步；污染 KV hash 不得作为 prefix hit；FIFO 对齐依赖旧 RPC 的每 rank response 已被消费。
- 事实边界：现有 `recovery_round` 不等于 RPC/device resource generation；generation-tagged response 与 resource lease 是本文建议，不是已合入实现。
- 新知识债：同步失败的 quarantine、late reply 身份拒绝、KV/workspace generation lease、真机故障 Golden。
- 下一章：PP Generation Fence 的真机故障 Golden。
