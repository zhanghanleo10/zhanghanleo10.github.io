---
published: false
layout: post
title: "PTO 全栈课程（116）：Physical Device Binding 的下界——logical rank、private ownership 与 peer-unmap receipt"
description: "沿 simpler 的 device_memory、canonical Buffer identity 与 Global CommDomain teardown，解释 logical child ownership 能阻止哪些错卡访问，以及为何它仍不是跨 reset/hotplug 的物理设备身份证明。"
date: 2026-12-04 09:15:00 +0800
categories: ["PTO 全栈课程"]
tags: [PTO, simpler, Runtime, Device-Memory, Ownership, NPU]
reading_time: 27
mermaid: true
---

> 研究基线：`hw-native-sys/simpler` 默认分支 [`50987371`](https://github.com/hw-native-sys/simpler/commit/5098737128a1832eea9d525df137e6704189cb85)。相对课程 115 的 [`1302d371`](https://github.com/hw-native-sys/simpler/commit/1302d371d25c6f856231b26e85e10e88c1f9a657)，默认分支前进了 [23 个提交](https://github.com/hw-native-sys/simpler/compare/1302d371d25c6f856231b26e85e10e88c1f9a657...5098737128a1832eea9d525df137e6704189cb85)。本文重点复核已合入的 [PR #3443](https://github.com/hw-native-sys/simpler/pull/3443)（按 chip 与 ownership 选择 Worker device memory）和 [PR #3429](https://github.com/hw-native-sys/simpler/pull/3429)（Direct MPI L2 的 A3 Fabric domain 与 peer-unmap acknowledgment）。

## 本篇在 PTO 课程路线中的位置

这是课程 116，仍在第二阶段的 runtime/device 执行边界。课程 114–115 已经回答：合法 artifact 如何变成 target-local callable，以及 `callable_id + residency_generation + run_epoch` 如何拒绝旧 slot/旧 launch。遗留问题是：当 Worker 说“在 device 0 上分配、执行、释放”时，`0` 究竟证明了什么？

本章只研究一条 ownership 主线：**allocation 时把 Buffer 绑定到 logical child，release 时等所有映射者确认 unmap**。它是 Physical Device Binding Receipt 的必要下界，却不是完整答案。

## 前置知识

- `Buffer` 的 canonical identity 是 `owner_instance_id + buffer_id + generation`；地址不是跨进程身份。
- `Tensor` 是 Buffer 上的 typed view，携带 shape、dtype、stride 与 byte offset，但不复制 device bytes。
- 课程 115 的 generation 只在 execution domain 内防 ABA；它不跨 Worker 重建、设备 reset 或 hotplug 提供持久身份。

## 今日 1–2 个核心问题

1. `Worker(level=3, device_ids=[3, 1])` 中，为什么 `device_memory(worker_id=0)` 选择的是 logical child 0，而不是 physical device id 0？这个选择如何贯穿 malloc、copy、dispatch 与 free？
2. 当一块全局通信 window 被多个 rank 映射时，为什么 owner 必须收到所有 peer 的 unmap acknowledgment 后才能释放 backing？

## PTO 全栈中的位置

上游是 pypto/应用生成的 `Tensor` 与 `TaskArgs`，中间是 simpler Worker 的 Buffer registry、chip dispatch 和 CommDomain， downstream 才是 native allocator、device pointer 与 kernel。这里解决的不是 ISA 指令语义，而是 ISA payload 落到某个 chip 之后的**空间所有权与释放时序**。

```mermaid
flowchart TD
    A["device_ids = [3, 1]"] --> B["logical child rank 0"]
    B --> C["DynamicDeviceMemory.malloc"]
    C --> D["canonical identity + owner_worker_id=0"]
    D --> E["private frozen snapshot"]
    E --> F{"copy / dispatch / free"}
    F -->|"owner 与 bounds 匹配"| G["chip 0 lane → physical device 3"]
    F -->|"rank、descriptor 或 lifetime 不匹配"| H["fail closed"]
```

注意最后一条映射只在当前 Worker 初始化拓扑内成立。图中没有 device UUID、boot epoch 或 driver/runtime identity，因此不能把它外推为跨重启的物理设备证明。

## 概念和精确语义

[`DynamicDeviceMemory`](https://github.com/hw-native-sys/simpler/blob/5098737128a1832eea9d525df137e6704189cb85/python/simpler/device_memory.py) 是一个 frozen selector，内部只有 `_worker` 与 `_worker_id`。`malloc(nbytes)` 先把 Python 参数规范化为非负整数，再调用 `_malloc_device_buffer(worker_id, ...)`；`free(handle)` 也把同一个 selected rank 传回 Worker。相反，`FixedDeviceMemory` 只借用 Worker 初始化时建立的 window，调用者不能 free backing。

[`Worker.device_memory`](https://github.com/hw-native-sys/simpler/blob/5098737128a1832eea9d525df137e6704189cb85/python/simpler/worker.py) 的契约是：L2 只有 rank 0；L3 必须显式给出 logical child rank。文档也明确写出：`device_ids=[3,1]` 时 rank 0 选择 Device 3。把 physical id `3` 当成 `worker_id` 会越过长度为 2 的 child 表并被拒绝。

关键字段的作用域如下：

| 字段 | 证明什么 | 不证明什么 |
| --- | --- | --- |
| `worker_id=0` | 当前 Worker 拓扑中的第 0 个 child | 系统中的 physical device 0 |
| `device_ids[0]=3` | 当前初始化把 child 0 放在 device 3 | reset 后 device 3 仍是同一块卡 |
| canonical identity | 当前 owner incarnation 中这次 backing 分配 | backing 位于哪块永久物理设备 |
| `owner_worker_id=0` | copy/dispatch/free 必须走 child 0 | driver、runtime、firmware 未漂移 |
| CommDomain `generation` | 当前 domain incarnation | 所有 participant 的硬件身份未变化 |

非法组合包括：L3 未给 `worker_id`；rank 越界；在 rank 1 上 free rank 0 的 handle；free fixed/borrowed backing；有 accepted 或 abandoned run 仍引用 allocation；descriptor 被调用者篡改；copy 的 `offset + nbytes` 越界；domain 尚未 quiescent 就 unmap。

## 真实文件、类型、API 或指令逐段解读

### 1. selector 不持有 allocation，Worker 才持有真相

`DynamicDeviceMemory` 只是能力对象。真正的 allocation path 在 [`Worker._malloc_device_buffer`](https://github.com/hw-native-sys/simpler/blob/5098737128a1832eea9d525df137e6704189cb85/python/simpler/worker.py)：

1. 取得 operation lease，并通过 device-control admission；
2. 校验 logical rank，进入该 child 的锁；
3. `_burn_buffer_identity()` 产生新的 `(owner_instance_id, buffer_id, generation)`；
4. 调 native child allocator，得到 device address；
5. `wrap_device_malloc(..., owner_worker_id=worker_id)` 组装 public Buffer；
6. `_record_device_alloc` 复制 descriptor、`freeze_descriptor()`，写入私有 `_DeviceAllocations`。

第 6 步是安全边界。调用者随后即使修改 public handle 的 `owner_worker_id`、base 或长度，也不能改写 Worker 的 private snapshot。copy、dispatch 与 free 都回到 canonical identity 查私有记录，而不是相信可变 Python 对象。

### 2. release 先撤销能力，再释放 native backing

`_free_device_buffer` 先确认 selected rank 等于 private owner，检查 in-flight/abandoned run、export lease 与 descriptor，然后**先从 provenance registry 撤销 identity，再调用 native free**。顺序刻意偏向 fail-closed：若 native free 中断，最多残留一块不可再 dispatch 的内存；若反过来先 free，异常窗口可能让旧 handle 继续解析到已复用地址。

这个设计也解释了为什么不能只比较 raw pointer。设备地址会复用，而且在另一进程、另一 chip 上没有同一含义；identity 管 lifetime，`owner_worker_id` 管 endpoint，descriptor 管 bounds，三者缺一不可。

### 3. 多 rank window 的最后一步是 peer-unmap receipt

[`remote L3 protocol`](https://github.com/hw-native-sys/simpler/blob/5098737128a1832eea9d525df137e6704189cb85/docs/remote-l3-worker-design/protocol.md) 明确区分 task completion、cancel 与 Fabric reclamation：completion 只证明某次命令结束，不证明远端映射已撤销；global domain owner 只有在每个 participant 确认 unmap 后才能释放 window。

```mermaid
sequenceDiagram
    participant C as L4/L3 coordinator
    participant O as window owner
    participant P0 as participant 0
    participant P1 as participant 1
    C->>P0: UNMAP_DOMAIN(id, generation)
    C->>P1: UNMAP_DOMAIN(id, generation)
    P0-->>C: CONTROL_REPLY: unmapped
    P1-->>C: CONTROL_REPLY: unmapped
    C->>O: RELEASE_DOMAIN
    Note over C,O: 任一 reply timeout/failure，owner backing 不得按成功路径释放
```

在 local node release 中，public view 还会在 destructive fan-out 前先变为不可见；部分 child release 失败时 state 进入 `ABORT`，borrowed view 被标记 released，避免上层继续把半拆除 domain 当成 committed。

## 对象 / Tile / Buffer / IR 生命周期

以动态 device Buffer 为例：

1. **创建**：selector 选 logical rank；Worker 烧制 identity；native allocator 返回 address。
2. **登记**：public Buffer 返回调用者；Worker 私有保存 frozen descriptor 与 `owner_worker_id`。
3. **派生**：`buffer.tensor(shapes, dtype)` 创建 typed view；多个 Tensor 可共享一个 identity。
4. **消费**：`copy_to/from` 做 bounds 检查；submit 检查 device endpoint 与 owner；accepted run 把 identity 纳入使用集合。
5. **阻塞释放**：accepted、in-flight 或 abandoned consumer 未退休时，free 不成立。
6. **失效**：正确 rank 发起 free；registry 先撤销 identity，再释放 native allocation。旧 Tensor 由此失去可解析 backing。
7. **复用**：未来地址可以相同，但新的 buffer id/generation 使旧 descriptor 不能冒充新 allocation。

## 端到端调用链或指令链

真实调用链是：

`Worker.device_memory(worker_id=0)` → `DynamicDeviceMemory.malloc` → `Worker._malloc_device_buffer` → child native `malloc(0, nbytes)` → `wrap_device_malloc` → `_record_device_alloc/freeze_descriptor` → `Buffer.tensor` → `Orchestrator.submit_next_level(..., worker=0)` → dispatch ownership check → chip kernel → run retirement → `DynamicDeviceMemory.free` → `_free_device_buffer` → provenance revoke → native free。

仓库中的 [`child_memory` example](https://github.com/hw-native-sys/simpler/tree/5098737128a1832eea9d525df137e6704189cb85/examples/workers/l3/child_memory) 走通了这条链：一个 `float32[16384]` weight（65536 bytes）只上传一次，在两个 submission 中复用，两个输出都对齐 torch golden 且 byte-for-byte 相等，最后在 `worker.run` 返回后释放。

## 具体 shape、Tile 和状态演算

先用最小 tensor：L3 Worker 配置 `device_ids=[3,1]`，申请 `float32[3]`，因此 `nbytes=3×4=12`。

| 时刻 | 状态 | 结果 |
| --- | --- | --- |
| T0 | `device_memory(worker_id=0)` | logical child 0，当前映射到 physical device 3 |
| T1 | `malloc(12)` | identity `I=(owner_instance, id, gen)`；private owner=0 |
| T2 | `tensor((3,), FLOAT32)` | shape `[3]`、dtype 4 bytes、DEVICE location，共享 `I` |
| T3 | submit to `worker=0` | owner 匹配，允许 dispatch |
| T4 | submit/free via `worker=1` | private owner 不匹配，拒绝 |
| T5 | run retirement 后 rank 0 free | 先撤销 `I`，再释放 device 3 上的 allocation |

直接单测使用更刁钻的 13-byte allocation：在 offset 9 写入 4 bytes 恰好到 byte 12，合法；offset 10 写 4 bytes 需要访问到 byte 13，因 `10+4>13` 被拒绝。它同时验证 rank 0 committed bytes 增长、rank 1 不变，错误 rank 和另一个 Worker 都不能 free，正确 free 后 committed bytes 回落。

这里没有新增 PTO ISA Tile 指令；Tile/Fragment 在 kernel 内消费 Tensor，本章约束的是 kernel 之前和之后 backing 的 owner 与 lifetime。

## 为什么这样设计及替代方案

第一性约束只有三个：地址会复用；多 chip 地址空间不互换；free 必须晚于最后一个潜在读写者。由此得到最小充分设计：canonical identity 管“哪次分配”，private owner 管“哪个 endpoint”，bounds 管“哪段字节”，unmap ack 管“远端还能否触达”。

替代方案一是只携带 `device_id + pointer`。它元数据更少，但 caller mutation、address reuse、跨进程解释和 device index remap 都会把安全性建立在不成立的假设上。替代方案二是每次操作都绑定硬件 UUID、boot/reset epoch、driver/runtime/firmware digest 和 target-signed nonce。它能接近 durable physical receipt，却增加平台依赖、握手延迟、持久化和密钥/升级维护成本。当前 private snapshot 是热路径上的合理下界；完整 receipt 应放在 Worker/session admission 与 reset recovery 边界，而不是给每次 H2D copy 重做硬件证明。

## 访存、计算、流水、并行和硬件约束

- **访存**：selector 不搬数据；真正 H2D/D2H 仍按 Buffer bounds。复用 weight 避免每次 submission 重传 65536 bytes。
- **并行**：allocation/free 使用 per-child lock，不必让 chip 0 的 allocator 串行化 chip 1；dispatch 以 private owner 做 endpoint gate。
- **流水**：run 未退休时禁止 free，避免 DMA/kernel 与 allocator reuse 形成 use-after-free。Global domain 的全 peer ack 会增加 teardown tail latency，但换来可证明的 remote quiescence。
- **资源**：private snapshot、identity 与 active-use bookkeeping 占用少量 host metadata；保守失败会残留/quarantine backing，而不是冒险复用。
- **硬件映射推断**：`device_ids` 到物理卡的具体 runtime context 由 backend 建立；公开代码证明 logical-to-configured-device mapping，却未公开可跨 reset 验证的 serial/PCIe BDF/UUID 契约。因此本文不声称 device 3 是稳定硬件身份。

## 测试证据与未覆盖风险

**测试事实。** [`test_committed_memory_sim.py`](https://github.com/hw-native-sys/simpler/blob/5098737128a1832eea9d525df137e6704189cb85/tests/ut/py/test_worker/test_committed_memory_sim.py) 的 `test_l3_memory_is_bound_to_its_child_rank` 用 `device_ids=[3,1]` 验证 logical rank、wrong-rank free、cross-Worker free、13-byte bounds 与 committed-byte 回收；`test_rises_on_malloc_and_falls_on_free` 还覆盖 0 byte、负数、bool、超大整数与 Worker close 后拒绝分配。

[`test_global_comm_domain.py`](https://github.com/hw-native-sys/simpler/blob/5098737128a1832eea9d525df137e6704189cb85/tests/ut/py/test_global_comm_domain.py) 验证 remote node 的 `UNMAP_DOMAIN` timeout 会使 reclaim 失败；L2 存在 abandoned run 时拒绝 unmap；partial fan-out release 先使 committed view 失效；public buffer 改写 owner 不会污染 private registered owner。`test_mpi_direct.py` 还验证两台 host 即使都使用 local device id 4，也获得不同的 dense global fabric rank。

**代码/规范事实。** Buffer ABI 文档把 identity、descriptor、view 分开；protocol 要求全 participant unmap 后 owner 才释放；PR #3443/#3429 已合入当前默认分支。

**基于证据的推断。** private ownership + all-peer unmap 是 physical binding receipt 的必要组成，因为任何完整 receipt 都必须回答“谁能访问”和“何时失效”。它们不是充分条件。

**仍未覆盖。** 现有测试主要是 simulator/fake endpoint；没有真实 NPU 的 device index 重排、reset 中断、hot-unplug/replug、driver/runtime/firmware 升级；没有稳定 hardware UUID/boot epoch；没有 target 对 `{artifact, callable generation, allocation identity, physical device identity, nonce}` 的认证 acknowledgment；也没有 crash 后持久化 tombstone 的恢复测试。

## 与前后章节的连接

向前，课程 115 的 callable residency generation 保证“旧程序 slot 不能执行”；本章的 Buffer ownership 保证“新程序也不能拿错 chip 的 backing”，peer-unmap 保证“释放前远端访问者已经退场”。向后，真正的 Physical Device Receipt 还要把 logical child 解析到 stable hardware identity，并在 reset/hotplug 后使旧 receipt 失效。

## 本篇结论、知识债、三个理解检查问题和下一章

结论：simpler 当前已经有一条严密的 **logical device ownership receipt**：selector 绑定 child rank，canonical identity 区分 allocation incarnation，private frozen snapshot 抵抗 public handle 篡改，active-use 与 peer-unmap acknowledgment 约束 release。它能阻止 wrong-chip dispatch/free 和 remote use-after-free，却不能证明跨 reset/hotplug 仍在同一块物理 NPU 上运行。

知识债：stable device UUID/topology fingerprint、boot/reset epoch、driver/runtime/firmware identity、target nonce acknowledgment、hotplug invalidation、真实多 NPU teardown timeout 与 crash recovery。

理解检查：

1. 为什么 `device_ids=[3,1]` 时 `worker_id=0` 不能被解释为 physical device 0？
2. 为什么 free 必须“先撤销 provenance，后 native free”，即便这会在异常时保守泄漏内存？
3. task completion 已返回时，global domain owner 为什么仍不能跳过 peer-unmap acknowledgment？

下一章：**Reset-Epoch Receipt Golden——device index remap、hotplug 与 target nonce 如何让旧 physical binding fail closed**。

## 课程账本增量

- 课程 116；主仓只选 `simpler`，基线 `5098737128a1832eea9d525df137e6704189cb85`。
- 新覆盖：`DynamicDeviceMemory/FixedDeviceMemory`、`Worker.device_memory`、`_malloc_device_buffer`、`_DeviceAllocations`、`_free_device_buffer`、Global CommDomain unmap/release。
- 新不变量：logical rank 不等于 physical device id；private owner 不能由 public handle mutation 改写；provenance revoke 先于 native free；owner window release 必须晚于所有 peer unmap acknowledgment。
- 新边界：当前实现证明 session/Worker-local ownership，不证明 stable physical hardware、software stack 或 reset epoch。
- ISA 地图：无新 ISA 指令；补齐 Tensor/Buffer backing 从 chip allocation、dispatch 到 distributed teardown 的 runtime 生命周期。
- 下一章按真实 reset/remap/hotplug 故障模型定义 physical receipt schema 与 golden。
