---
published: false
layout: post
title: "PTO 全栈课程（117）：Reset-Epoch Receipt——DeviceLocation 能挡住 stale binding，却认不出换卡"
description: "沿 simpler 的 ExecutionEnvironment、BufferLocation 与 quarantine 路径，解释进程内 native incarnation 如何拒绝旧 device pointer，以及 external reset、device remap 与 hotplug 仍缺少哪些物理证据。"
date: 2026-12-05 09:20:00 +0800
categories: ["PTO 全栈课程"]
tags: [PTO, simpler, Runtime, Buffer, Device-Reset, Ownership, NPU]
reading_time: 25
mermaid: true
---

> 研究基线：`hw-native-sys/simpler` 默认分支 [`eadca995`](https://github.com/hw-native-sys/simpler/commit/eadca995063e8db456228c518120e06879d2b0d9)。相对课程 116 的 [`50987371`](https://github.com/hw-native-sys/simpler/commit/5098737128a1832eea9d525df137e6704189cb85)，默认分支前进了 [15 个提交](https://github.com/hw-native-sys/simpler/compare/5098737128a1832eea9d525df137e6704189cb85...eadca995063e8db456228c518120e06879d2b0d9)。本文复核当前源码，并回溯已合入的 [PR #2587](https://github.com/hw-native-sys/simpler/pull/2587) 与 [PR #2695](https://github.com/hw-native-sys/simpler/pull/2695)；结论以当前 `main` 为准，PR 描述只作为设计意图和历史验证证据。

## 本篇在 PTO 课程路线中的位置

这是课程 117，仍在第二阶段的 runtime/device 执行边界。课程 116 已确认：logical child rank、canonical Buffer identity、private owner snapshot 与 all-peer unmap acknowledgment，能在**当前 Worker/session** 中阻止 wrong-chip access 和 remote use-after-free；但 `device_ids[rank]` 只是设备序号，不是跨 reset/hotplug 的物理身份证。

本章只追问一个问题：**一个 caller-owned device pointer 被 `Buffer.wrap` 后，什么变化会让旧 binding 失效？** 当前答案是 `ExecutionEnvironment` 五元组；它足以挡住 Worker/native context 换代，却不足以观测外部设备 reset 或同序号换卡。第二个紧邻问题是：证明不足时为什么必须 quarantine，而不能“reset 过了就继续用”。

## 前置知识

- `Buffer` 的 canonical identity 是 `(owner_instance_id, buffer_id, generation)`；它区分 backing incarnation，不等于物理设备身份。
- `Tensor` 是 Buffer 上的 typed view；shape、dtype、stride 与 byte offset 决定访问区间，但不重新验证 pointer 属于哪块物理卡。
- 课程 116 的 logical rank 只在 Worker 初始化的 `device_ids` 拓扑内有意义。序号重排后，同一个整数可能指向不同设备。

## 今日 1–2 个核心问题

1. `Worker.init → worker.device_location → Buffer.wrap → submit` 如何把外部 pointer 绑定到一个 native environment incarnation，并在 environment 改变时于任何 identity mint、materialization 或 native call 之前 fail closed？
2. 为什么这个软件 binding 仍无法证明 external reset、device index remap 或 hotplug 后“device 0 还是原设备”，以及未知完成时 quarantine 的必要性？

## PTO 全栈中的位置

上游是 PyTorch/框架持有的 NPU allocation；simpler 不拥有这块 allocation，只借用它的地址。中间层把地址包装成 `Buffer`/`Tensor` 并提交给 direct L2 Worker；下游 native runner 才会在 adopted RTS context 中解释这个地址。这里的核心不是某条 ISA，而是**在 ISA payload 可以解引用 pointer 之前建立可撤销的环境能力**。

```mermaid
flowchart TD
    A["Worker.init 创建 E0"] --> B["device_location 捕获 E0"]
    B --> C["Buffer.wrap 注册 pointer"]
    C --> D["submit 再比较当前 environment"]
    D -->|"仍为 E0"| E["materialize → native run"]
    D -->|"None 或 E1"| F["拒绝：不 mint、不映射、不提交"]
    E --> G["completion 后 release source use"]
```

`E0` 不是单个 device id，而是 `(process_id, incarnation, context_generation, device_id, borrowed)`。它把“谁、哪一代 native binding、哪一代外部 context、哪个 ordinal、谁负责 teardown”放在同一个比较对象里。

## 概念和精确语义

[`ChipWorker::ExecutionEnvironment`](https://github.com/hw-native-sys/simpler/blob/eadca995063e8db456228c518120e06879d2b0d9/src/common/worker/chip_worker.h) 有五个字段：

| 字段 | 当前代码证明 | 明确不证明 |
| --- | --- | --- |
| `process_id` | binding 未被 fork 后的子进程冒用 | 进程外设备状态未变化 |
| `incarnation` | 本进程内每次 native environment 初始化不同 | 系统重启后的全局唯一性 |
| `context_generation` | owned 路径跟随 incarnation；borrowed 路径使用 caller 提供的非零 generation | external owner 真的在 reset 后递增了它 |
| `device_id` | 当前 binding 采用哪个 ACL ordinal | ordinal 背后的卡、PCIe 槽或 serial 未变化 |
| `borrowed` | teardown/reset 责任属于 Worker 还是外部 caller | 外部 owner 已正确完成 recovery |

[`next_environment_incarnation()`](https://github.com/hw-native-sys/simpler/blob/eadca995063e8db456228c518120e06879d2b0d9/src/common/worker/chip_worker.cpp) 用进程内原子递增的 `uint64_t` 产生 incarnation，溢出时拒绝继续。`ChipWorker::init` 对 owned context 令 `context_generation = incarnation`；borrowed context 则使用 `borrowed_context_generation`。成功 teardown 才清空 environment；失败 cleanup 保留旧 environment，以便重试仍针对原 binding。

这个设计包含两个重要不变量：

1. **失败不等于换代。** 如果 finalize 失败就清空 identity，新的 Worker 可能在旧资源仍活着时抢占同一 device；所以失败必须保留 binding 与 cleanup debt。
2. **ordinal 不是 capability。** `BufferLocation` 文档明确说 device ordinal alone is not a location；能力来自 opaque source object 对所捕获 environment 的持续相等检查。

还要区分代码里三个都叫 generation、却不能互相替代的时钟。`ExecutionEnvironment.context_generation` 属于 device context；canonical identity 的 `generation` 属于 buffer-id slot；native run 的 epoch 属于一次 launch/observation。设三者分别为 `Gctx`、`Gbuf`、`Grun`：重建 context 必须推进 `Gctx`，复用 buffer-id 必须推进 `Gbuf`，复用 execution slot 必须推进 `Grun`。只推进 `Grun` 无法让旧 pointer 失效，只推进 `Gbuf` 无法证明新 allocation 仍位于同一 device context，只推进 `Gctx` 也不能区分一个 context 内先后占用同一地址的两块 backing。安全接纳需要三条证据分别通过，不能拿“较大的 epoch”笼统覆盖。

borrowed 路径尤其容易误读：`77` 不是 simpler 从硬件测得的 reset counter，而是 caller 声明的逻辑 context generation。代码只验证它非零并把它纳入 environment equality；若外部 owner reset 后仍传 77，simpler 没有独立观测可以纠正 caller。因此当前契约是“能消费正确更新的 generation”，不是“能强制外部 owner 正确更新”。

非法组合包括：level 非 2 请求 `device_location`；Worker 未 READY、source context 已失败或 native environment 为 `None`；fork 后使用父进程 location；外部 pointer 地址/长度不是非空 `uint64` 区间；与已有 source Buffer 区间重叠；descriptor 被篡改；提交时五元组任一字段变化；backing 仍有 accepted use 就 close。

## 真实文件、类型、API 或指令逐段解读

### 1. `ChipWorker::init`：先铸环境身份，再允许资源被命名

在 [`chip_worker.cpp`](https://github.com/hw-native-sys/simpler/blob/eadca995063e8db456228c518120e06879d2b0d9/src/common/worker/chip_worker.cpp) 中，pipeline grant 确定后才生成 incarnation，并构造 `ExecutionEnvironment`。随后创建 device context、配置 runtime 与 per-run storage。早期初始化失败会销毁已创建 context；只有 teardown 确认成功，environment 才能 reset。

这与 Buffer generation 是两条独立轴：environment generation 回答“当前 native context 是哪一代”，Buffer generation 回答“这个 buffer-id slot 是哪一次分配”。只检查后者，旧 pointer 仍可能在新 context 中被错误解释；只检查前者，也无法发现同一 context 内 buffer-id ABA。

### 2. `Worker.device_location`：闭包捕获整个五元组

[`Worker.device_location`](https://github.com/hw-native-sys/simpler/blob/eadca995063e8db456228c518120e06879d2b0d9/python/simpler/worker.py) 取得当前 environment，并创建 `_DeviceBufferSource`。其 `alive` 闭包要求：Worker 仍是 READY、source context 未失败、native Worker 仍存在，而且当前 `_execution_environment == captured_environment`。因此即使 Python facade 还显示 READY，只要 native binding 已成功退休或替换，旧 location 也失效。

`device_location` 本身特意不做 current RTS context validation，因为读取 source descriptor 不触发设备操作；真正提交前，native execution 仍单独验证 adopted RTS context。把 metadata query 和 device entry 分开，避免每次包装地址都引入无意义 runtime 调用，同时不削弱执行边界。

### 3. `_DeviceBufferSource`：先检查进程，再拿锁

[`buffer.py`](https://github.com/hw-native-sys/simpler/blob/eadca995063e8db456228c518120e06879d2b0d9/python/simpler/buffer.py) 中 `_DeviceBufferSource._check_process` 在获取互斥锁前比较 PID；这是必要的，因为 fork 可能继承一个已锁住、永远不会在子进程解锁的 mutex。`wrap` 再检查 context、拒绝重叠区间、burn canonical identity、冻结 descriptor snapshot，最后才把 source registration 发布到 `_records`。

`to_descriptor()` 不是无条件序列化 public fields：若 Buffer 来自 source registration，它会回到 source 验证 identity、完整 descriptor 与 environment liveness。这样旧 handle 无法绕过 source，仅凭缓存字段继续提交。

### 4. submit：先 reserve source use，再 materialize

`Worker._attach_source_buffers_locked` 在 child/provenance locks 下取得 source snapshots、记录 accepted uses，之后才 `_record_device_alloc` 与 materialize。异常路径反向撤销新 attachment 并 release use。这个顺序保证 environment mismatch 不会留下半发布 identity、import table 或 native call。

这里还有一个并发细节：environment equality 是在捕获闭包中检查的，但 attachment、source use 和 child allocation registry 又由各自锁保护。前者防“换代后继续用”，后者防“同一代里 close 与 submit 交错”。如果只做 equality 而没有 accepted-use 计数，另一个线程仍可能在检查通过后关闭 registration；如果只做 use 计数而不检查 environment，旧 source 又可能在新 native context 上增加一次合法-looking use。两层保护分别约束时间换代和同代并发。

## 对象 / Tile / Buffer / IR 生命周期

以 borrowed context 为例，生命周期如下：

1. 外部框架使 RTS context 当前，调用 `worker.init(borrowed_context_generation=77)`；native Worker 生成本地 incarnation，形成 `E0=(pid, i0, 77, 0, true)`。
2. `worker.device_location` 返回携带 `_DeviceBufferSource(E0)` 的 `BufferLocation`，没有分配或映射任何内存。
3. `Buffer.wrap(address, nbytes, location)` mint canonical identity，保存 frozen descriptor；pointer 仍由框架拥有。
4. `Tensor(Buffer, ...)` 只建立 view；submit 为 source 增加 use，并把 address materialize 成 L2 参数。
5. completion/finalize 释放本次 use；`Buffer.close()` 只撤销 source registration，不 free 外部 pointer。
6. native environment 成功 teardown 后变成 `None`，或新 init 形成 `E1`；旧 `BufferLocation`、descriptor 与 submit 全部拒绝。
7. teardown 失败时保留 E0 与资源，不能把它伪装成已安全退休。

## 端到端调用链或指令链

```text
Worker.init(borrowed_context_generation=77)
  → _initialize_chip_runtime
  → ChipWorker::init
  → ExecutionEnvironment E0
  → Worker.device_location
  → BufferLocation(_DeviceBufferSource(E0))
  → Buffer.wrap(ptr, nbytes)
  → _DeviceBufferSource.wrap / frozen descriptor
  → Tensor(buffer, shape, dtype)
  → Worker.submit
  → _attach_source_buffers_locked
  → source.acquire + environment equality
  → _materialize_l2_args
  → native prepare / launch
  → terminal observation
  → _release_source_uses
```

公开入口、对象身份、并发锁、native boundary 和释放点都在这条链上；没有“仅凭 `device_id` 直接把 pointer 塞进 kernel”的旁路。

## 具体 shape、Tile 和状态演算

取测试使用的 64 B backing，假设地址为 `0x8000`，解释成 `FLOAT32[4,4]`：16 个元素、每元素 4 B、连续 strides `(4,1)`。这里没有 ISA Tile 分块；它是 L2 kernel 输入 view。

初始环境（数值仅用于演算）是 `E0=(pid=1200, incarnation=41, context_generation=77, device_id=0, borrowed=true)`：

1. `Buffer.wrap(0x8000, 64, location(E0))` 检查 `[0x8000,0x8040)` 非空且不与 live source 重叠，mint `B0=(owner, buffer_id=9, generation=1)`。
2. `Tensor(B0, shape=(4,4), dtype=FLOAT32)` 的访问 envelope 恰为 64 B；submit 时再次检查当前 environment 等于 E0。
3. 正常执行：materialized base=`0x8000`，kernel 可访问 16 个元素；完成后 source use 从 1 回到 0。
4. Worker/native context 重建为 `E1=(1200,42,78,0,true)`：旧 location 的闭包比较 E1≠E0。`Buffer.wrap`、`B0.to_descriptor()` 与旧 args submit 都在 identity mint、mapping/materialization、native call 前失败。
5. 反例：外部系统 reset 了 device，却没有重建 Worker，也没有更新 caller-supplied generation；五元组仍是 E0。若 ordinal 0 此时映射到另一块卡，当前软件比较看不见变化。这正是本章不能越过的证据边界。

## 为什么这样设计及替代方案

| 方案 | 延迟 / 并发 | 正确性 | 资源与维护成本 |
| --- | --- | --- | --- |
| 只存 `device_id` | 最低 | ordinal 重排、跨 Worker、fork 都可能误接纳 | 代码简单但不安全 |
| 当前五元组 environment | 纯 host metadata compare，无 device sync；锁只保护 source registry | 能拒绝进程/Worker/context 换代；不能观测 external reset | 成本低，已实现并有负向测试 |
| 每次 submit 查询物理设备 | 热路径增加 runtime 调用与潜在同步 | 若查询接口有 stable identity/epoch 才有意义 | 吞吐与 graphability 风险大 |
| init/reset 边界建立 physical receipt | 热路径只比较缓存 receipt；reset 时握手 | 可覆盖 remap/hotplug，但依赖 stable device identity 与 fresh ACK | 协议、兼容与恢复测试成本最高 |
| 无证明即永久 quarantine | 无误复用 | 最保守 | 容量逐渐损失，最终需拒绝 admission |

最小充分扩展不是“每个 Tensor 做一次设备查询”，而是在 environment 建立或 recovery 时生成可验证 receipt：`(host environment, stable device identity, boot/reset epoch, runtime/driver/firmware identity, fresh target nonce ACK)`，submit 只消费已验证的 receipt。这里是**基于现有缺口提出的设计推断**，不是当前 simpler API。

receipt 的接纳规则可以写成一张故障矩阵：

| 观测 | 含义 | 动作 |
| --- | --- | --- |
| environment、stable identity、reset epoch 都相同，fresh ACK 成立 | 仍是已验证 target generation | 允许建立或续用 binding |
| environment 改变 | Worker/native context 已换代 | 立即拒绝旧 source |
| environment 未变但 stable identity 改变 | ordinal 被 remap 或设备被替换 | 撤销旧 receipt，禁止 pointer materialize |
| identity 未变但 reset epoch 改变 | 同一物理设备经历 reset | 旧 VA、stream、event 与 registration 全部视为失效 |
| metadata 看似相同但 fresh ACK 缺失 | target quiescence 未证明 | quarantine，不得回收或重新准入 |

stable identity 也不能随便等同于某个 API 返回的临时序号。候选可以是平台提供的不可变 serial、硬件 UUID，或由 topology path 与设备证书组成的 canonical key；选择哪一种必须通过“reset 后保持、hotplug 替换后改变、容器 ordinal 重排不变”三项测试。若平台根本不给这种身份，协议就不能假装已经解决，只能把 recovery 权限留给能看到物理拓扑的外部 owner。

epoch commit 还必须单调且唯一。多个 recovery 线程不能各自看到 reset 成功后分别发布不同的新 generation；否则同一 physical reset 会出现两个同时可接受的逻辑世界。最小实现需要一个 owner-serialized compare-and-swap 或 durable WAL：先写 PREPARED 并冻结 admission，执行 reset 与验证，再原子发布 COMMITTED epoch；crash 发生在中间时，重启只能从账本恢复或继续 quarantine，不能根据当前 ordinal 猜测成功。

`simpler` 已在 AICore retirement 中使用 fresh `retired_epoch` 或当前 `COND nonce`，但该 nonce 证明的是目标 Core 在本次 retirement 窗口完成了先前访问；它不自动证明整块设备的稳定身份。不能把局部 quiescence ACK 偷换成 hotplug receipt。

## 访存、计算、流水、并行和硬件约束

当前 environment check 不搬运 device bytes、不占 AICore 算力，也不插入 device barrier；代价是 Python/C++ 元数据比较与 source registry 锁。它适合放在 prepare/attach 边界，不破坏 kernel graph 的静态地址与流水。

真正危险的是错误接纳：旧 pointer 可能指向被 reset 回收的 VA、另一 allocation，甚至 ordinal 重映射后的另一设备。此时访存量再小也不安全。另一方面，过度保守的 quarantine 会永久保留 code、table、workspace 与 backing，减少可用显存；因此 admission 必须把 quarantined generation 算入容量，而不能把它当作“已 free 但暂时不可见”。

从流水角度，receipt 的验证点也决定性能：若每个 Tensor 都向 runtime 查询 device identity，batch 内 N 个参数会重复做同一件事，并可能把 host-device 同步塞进 prepare 热路径；若只在 Worker init、external recovery 或 owner epoch 变化时验证一次，再把不可变 receipt 随 environment 缓存，日常 submit 只做定长比较。后者保持并发 run 的 graph address 与 launch 路径稳定，但要求 reset owner 能原子发布新 epoch，并让所有旧 receipt 先失效。这个原子发布正是下一章 WAL 要解决的提交点。

[`aicore-retirement-recovery.md`](https://github.com/hw-native-sys/simpler/blob/eadca995063e8db456228c518120e06879d2b0d9/docs/troubleshooting/aicore-retirement-recovery.md) 明确区分 owned 与 borrowed：owned fatal finalize 可以尝试 device recovery；borrowed runner 不执行 device drain/reset，失败时保留资源到进程生命周期，由外部 owner 恢复，而且当前 context 没有在 external reset 后回收 quarantined generation 的 API。这是正确的 fail-closed 下界，不是完整 recovery 方案。

## 测试证据与未覆盖风险

最直接的测试是 [`test_source_environment_change_refuses_before_identity_or_attachment`](https://github.com/hw-native-sys/simpler/blob/eadca995063e8db456228c518120e06879d2b0d9/tests/ut/py/test_worker/test_l2_argument_binding.py)：它依次改变五元组字段 0–4，另测 environment 为 `None`；旧 location 的 wrap、descriptor 与 submit 都必须抛错。测试还断言 identity 没有 burn、materialization 没发生、native call 为空、source attachment/use 为空；恢复原 environment 后同一 args 才能成功解析到原 base。它验证的是“拒绝足够早”，不只是“最后报了错”。

[`TestChipWorkerExecutionEnvironment`](https://github.com/hw-native-sys/simpler/blob/eadca995063e8db456228c518120e06879d2b0d9/tests/ut/py/test_chip_worker.py) 覆盖 owned/borrowed 两路：environment 彼此唯一；borrowed generation 为 77；context validation refusal 不清除 identity；成功 finalize 才清除。`test_failed_close_keeps_borrowed_binding_until_retry` 又验证第一次 teardown 失败后 environment 保持不变，第二次成功才退休。

[PR #2587](https://github.com/hw-native-sys/simpler/pull/2587) 报告的回归、模拟与硬件数字属于当时 revision 的历史测试事实，不能替代今天对 `main` 的现场执行；本文没有 NPU runner，未运行 onboard 测试。[PR #2695](https://github.com/hw-native-sys/simpler/pull/2695) 的测试覆盖 drain 失败、后续 admission 拒绝与 late ACK，但同样不是 hotplug 仿真。

仍未覆盖的关键风险：真实 device reset 后 context generation 是否由外部 owner可靠递增；ACL ordinal 在容器可见设备重排后的行为；stable device UUID/serial 是否可获取且在 reset 后语义稳定；旧 VA 被新 allocation 重用的 poison test；跨 driver/runtime/firmware 变更的 receipt 兼容；quarantine 经外部恢复后的受控回收。

最小故障注入应至少构造四个反例：同 PID/同 ordinal 但 `Gctx` 改变；同 `Gctx` 但 stable device identity 改变；identity 未变但 boot/reset epoch 改变；前三者都未变却拿不到 fresh target ACK。前一个现有单元测试已覆盖，后三个当前公开代码没有可注入的证据源。测试通过条件也不能只是抛异常，还应确认旧地址未 materialize、没有 device read/write、旧 generation 继续 quarantine、capacity ledger 不被虚假归还。

此外必须把“拒绝”与“完成”严格分开记账：environment mismatch 发生在提交前，只能证明本次调用没有进入设备；它不能反向证明更早的 run 已结束。相反，late ACK 即使后来到达，也不能自动替先前超时的 recovery owner 完成 close、drain 与 release。两种事件都必须保持原有 cleanup debt，直到拥有正确设备身份与时序证据的一方显式退休它。

## 与前后章节的连接

上一篇[课程 116]({% post_url 2026-12-04-pto-device-binding-logical-rank-ownership-peer-unmap-receipt %})建立了空间 ownership：哪个 logical child 拥有 backing、谁必须确认 unmap。本章补上时间轴中的 native environment incarnation：同一 ordinal 下，旧 context 的 source capability 不能跨换代复用。

下一章将继续同一条主线，研究 **Reset Receipt 的 durable owner 与恢复提交点**：external owner 如何在 reset 前冻结 admission、持久记录 quarantined generations，在 stable device identity 与 fresh target ACK 成立后一次性推进 epoch，并防止 crash 发生在“设备已 reset、账本未提交”之间造成双重解释。

## 本篇结论、知识债、三个理解检查问题和下一章

结论：当前 `ExecutionEnvironment + BufferLocation` 是一个设计得很好的严格进程内 fail-closed fence。它把 PID、native incarnation、logical context generation、device ordinal 与 teardown ownership 绑定起来，任何字段变化都在副作用前拒绝旧 source；失败 cleanup 又保留 identity，避免假装资源已退休。但它**明确不是 external reset detector**，更不是 stable physical device receipt。没有 stable identity、boot/reset epoch 与 fresh target acknowledgment 时，正确策略只能是 quarantine 或拒绝 admission。

知识债：把 caller-supplied `borrowed_context_generation` 接到可验证的 external owner reset 事务；选择真正稳定的设备 identity；定义 receipt 的签发、持久化、失效与 crash recovery；补 hotplug/remap/VA-reuse 的故障注入；为 quarantined generation 建立预算和可审计回收。

理解检查：

1. 为什么 `device_id=0` 与 `context_generation=77` 都相同，仍可能不是同一个可安全解引用的物理 binding？
2. 为什么 environment mismatch 测试必须断言“没有 burn identity、没有 materialize、没有 native call”，而不能只断言 submit 最终失败？
3. 为什么 AICore 的 matching nonce ACK 能证明局部 retirement，却不能单独充当整设备 hotplug receipt？

下一章：**Reset Receipt WAL——external owner 如何把 quarantine、physical reset、stable identity 验证与 epoch commit 组成 crash-safe 事务。**

## 课程账本增量

- 课程位置：117；第二阶段，simpler runtime/device physical binding 与 recovery。
- 主仓库：`hw-native-sys/simpler@eadca995063e8db456228c518120e06879d2b0d9`。
- 新覆盖文件/符号：`ChipWorker::ExecutionEnvironment`、`next_environment_incarnation`、`Worker.device_location`、`BufferLocation`、`_DeviceBufferSource`、`_attach_source_buffers_locked`。
- 已确认不变量：environment 五元组任一变化都会使旧 source fail closed；成功 teardown 才清空 identity；失败 teardown 保留 binding 与 cleanup debt；borrowed runner 不自行 reset 外部设备。
- 待验证推断：physical receipt 至少需要 stable device identity、boot/reset epoch 与 fresh target ACK；最好只在 init/recovery 边界验证并在 submit 热路径消费缓存证明。
- 新知识债：external reset/hotplug 故障注入、receipt WAL、quarantine budget/reclaim、driver/runtime/firmware compatibility。
- 下一章：Reset Receipt WAL 与 crash-safe external recovery commit。
