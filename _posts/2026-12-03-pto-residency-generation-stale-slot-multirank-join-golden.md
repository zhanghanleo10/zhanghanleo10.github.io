---
published: false
layout: post
title: "PTO 全栈课程（115）：Residency Generation Golden——旧 callable slot 为什么不能冒充新载荷"
description: "沿 simpler 的 hashid、callable_id、residency_generation 与 run_epoch，验证 slot 复用的 ABA 防护，并解释多端点注册为何必须 prepare/commit/abort 后才可见。"
date: 2026-12-03 09:15:00 +0800
categories: ["PTO 全栈课程"]
tags: [PTO, simpler, Runtime, NPU, Fault-Injection, Callable]
reading_time: 25
mermaid: true
---

> 研究基线：`hw-native-sys/simpler` 默认分支 [`1302d371`](https://github.com/hw-native-sys/simpler/commit/1302d371d25c6f856231b26e85e10e88c1f9a657)。相对课程 114 使用的 [`459ce7c2`](https://github.com/hw-native-sys/simpler/commit/459ce7c2f1951d654367ebdd613dd4a19c8b6dce)，当前分支前进了 [10 个提交](https://github.com/hw-native-sys/simpler/compare/459ce7c2f1951d654367ebdd613dd4a19c8b6dce...1302d371d25c6f856231b26e85e10e88c1f9a657)。近期合入的 [PR #3369](https://github.com/hw-native-sys/simpler/pull/3369) 调整了 A3 HBG launch image 的最终绑定与完成时生命周期；本文直接验证的 identity packet、generation admission 与相应单测在这段差异中未改动，但所有链接与结论均以当前提交为准。

## 本篇在 PTO 课程路线中的位置

课程 114 已把边界推进到 `Worker.register → device staging → AICPU prewarm → stream sync → host commit`，并指出 host 侧 `aicpu_dlopen_count` 不是 target-authenticated receipt。本篇是课程 115，仍处于第二阶段的 runtime/device admission，不回到已经完成的 ISA 指令枚举，也不提前进入 serving。

今天只补两块紧密相连的证据：第一，目标内的整数 `callable_id` 被复用时，旧 invocation 为什么不能命中新 occupant；第二，一份 logical callable 要在多个 endpoint 上可见时，为什么“某个 Rank 注册成功”不能直接发布 public handle。两者都在回答同一个问题：**可复用的短标识，怎样被版本和事务边界约束，才不会把旧状态误认成新状态。**

## 前置知识

课程 113 的 `ArtifactKey` 与课程 114 的 `hashid` 固定的是逻辑内容；它们适合跨进程比较，却不适合在每次 kernel launch 的热路径上传输和查表。simpler 因而还使用 target-private 的整数 slot。问题在于 slot 数量有限、会被回收：若仅携带 `callable_id=3`，旧 packet 与后来占据 slot 3 的另一份 SO 在数值上完全相同，这就是典型 ABA。

还要区分“注册”和“运行”。注册建立 slot occupant；每次运行又有自己的 runtime descriptor 和 `run_epoch`。即使 occupant 未变，一条迟到的第 18 次运行也不能冒充第 19 次运行。

## 今日 1–2 个核心问题

1. `hashid → callable_id → residency_generation → run_epoch` 四层身份各自证明什么？generation、descriptor envelope 或 epoch 任一不匹配时，拒绝发生在写入输出之前吗？
2. 多 endpoint 注册怎样保证 handle 只在全体成员完成 commit 后可见；prepare、commit 或 cleanup 失败时，哪些状态必须进入 uncertain 而不能乐观重试？

## PTO 全栈中的位置

```mermaid
flowchart TD
    A["public hashid：逻辑 callable"] --> B["target-local callable_id：有限 slot"]
    B --> C["residency_generation：本次 occupant"]
    C --> D["KernelCallableIdentity：AICPU 表项"]
    D --> E["invocation：generation + run_epoch"]
    E --> F{"admit_kernel_launch_entry"}
    F -->|全部相等| G["消费 tensor descriptors / scalars"]
    F -->|任一不等| H["fail closed，不改输出"]
```

上游输入是已经通过 logical identity 与 host artifact 校验的 callable；下游消费者是 AICPU 的 SO 表、`KernelInvocation` packet 和最终 AICore launch admission。这里处理的是控制面的身份与可见性，不改变 PTO ISA 的 Tile 语义。packet 中的 tensor descriptor 指向 DEVICE 数据，真实 tensor bytes 仍由调用者持有。

## 概念和精确语义

四层身份不能互换：

| 层次 | 载体 | 作用域 | 证明的事实 | 不能证明 |
|---|---|---|---|---|
| logical identity | `sha256:<64 hex>` hashid | host、进程、endpoint 之间 | 描述与 artifact 的稳定逻辑身份 | 某台物理 NPU 已加载 |
| slot identity | `callable_id` | 单 target 私有 | 快速定位有限表项 | 表项仍是原 occupant |
| residency identity | `residency_generation != 0` | 单次 slot 占用 | 阻断 slot-reuse ABA | 本次 launch 的 descriptor 未过期 |
| run identity | `run_epoch != 0` + descriptor envelope | 单次运行 | packet 属于预期运行实例 | 多 Rank 已原子加入 cohort |

[`KernelCallableIdentity`](https://github.com/hw-native-sys/simpler/blob/1302d371d25c6f856231b26e85e10e88c1f9a657/src/common/tensormap_and_ringbuffer/kernel_invocation.h) 包含 `callable_id`、`generation`、`tensor_count`、`scalar_count`。合法条件包括：id 在表范围内、generation 非零、tensor/scalar 数不越界且总参数数满足上限。`EagerKernelBinding` 再绑定 `runtime_descriptor_offset`、`runtime_descriptor_bytes` 与 `run_epoch`。

因此 local admission 的实际比较键不是一个 id，而近似为：

`(callable_id, generation, tensor_count, scalar_count, descriptor_offset, descriptor_bytes, run_epoch)`。

非法组合包括 generation 为 0、id 越界、计数不符、wrong entry source、非 full cache maintenance、epoch 为 0或不等、descriptor envelope 不等，以及非空 tensor 使用非 DEVICE address space。任何一个失败都应返回错误，不能“修正后继续”。

把接口契约展开后，可以看出它并非普通的序列化函数：

| 接口 | 输入与所有权 | 前置条件 | 后置条件 | 主要失败方式 |
|---|---|---|---|---|
| `record_device_orch_callable` | host 持有 SO/image；state 记录 device address | id 空闲，SO/chip hash/address 有效，generation counter 非零 | 建立一份未完成 AICPU admission 的 occupant state | 重复 id、空映像、计数回绕 |
| `register_callable_on_device` | 借用 state，向 stream 提交控制参数 | state 完整且执行态未 poisoned | 同步成功后允许 host commit | enqueue 失败；同步 timeout/error；后两者必须保留可能被 target 读取的资源 |
| `encode_kernel_invocation` | 读取 host args；复制 descriptor/scalar，不复制 DEVICE payload | identity、binding、tensor 几何合法 | 产生自包含控制 packet | buffer 太小、shape/stride/address 非法 |
| `consume_kernel_invocation` | 只读 packet；输出由调用者持有 | expected identity/binding 已知 | 全部检查成功后一次性填充输出 | header、generation、epoch、长度、geometry 任一不符 |

前置与后置条件的关键分界是“是否已经把任务交给异步执行域”。enqueue 前失败，host 可以证明 target 不持有引用；enqueue 后 timeout，host 只知道“没有及时观察到完成”，不知道 AICPU 是否已经开始读取。故障处理若把 timeout 等价为 not-started，就会在控制面释放 SO staging，而 target 仍可能解引用它。代码选择 poison 并保留 ownership，是把不可判定状态显式化。

## 真实文件、类型、API 或指令逐段解读

### `DeviceRunnerBase`：generation 在 occupant 建立时产生

[`CallableState`](https://github.com/hw-native-sys/simpler/blob/1302d371d25c6f856231b26e85e10e88c1f9a657/src/common/platform/onboard/host/device_runner_base.h) 保存 SO build-id/hash、device address、AICore image hash、符号、signature 和 `residency_generation`；runner 还持有从 1 开始的 `next_callable_generation_`。[`record_device_orch_callable`](https://github.com/hw-native-sys/simpler/blob/1302d371d25c6f856231b26e85e10e88c1f9a657/src/common/platform/onboard/host/device_runner_base.cpp) 先验证 slot、SO bytes、chip hash/address 与“该 id 尚未存在”，再取单调 generation。计数器若回绕到 0，状态非法而不是重新从 1 猜测安全。

`register_callable_on_device` 将 id、device SO address/size、generation、参数计数和函数名组成 `RegisterCallableArgs`，提交 AICPU 注册并同步 stream。提交前失败时任务尚不存在，可以释放 staging；一旦 enqueue 成功，超时并不等于 target 未读取，runner 会 poison execution state 并保留相关 ownership。成功后的 `commit_device_register` 只更新 host 侧 seen-set 与 telemetry，不能被解释成设备签名回执。

### AICPU 表项：把 generation 写到执行端

[`simpler_aicpu_register_callable`](https://github.com/hw-native-sys/simpler/blob/1302d371d25c6f856231b26e85e10e88c1f9a657/src/a5/runtime/tensormap_and_ringbuffer/aicpu/aicpu_executor.cpp) 完成 SO load 后，将 `{callable_id, residency_generation, tensor_count, scalar_count}` 写入 `orch_so_table_` 的 `kernel_identity`。这一步很关键：generation 不是 host 自说自话的旁路元数据，而是随后 launch admission 所比较的 target-side registered identity。

### invocation packet：先完整验证，再改变输出

[`encode_kernel_invocation`](https://github.com/hw-native-sys/simpler/blob/1302d371d25c6f856231b26e85e10e88c1f9a657/src/common/tensormap_and_ringbuffer/kernel_invocation.h) 生成 40-byte header，再顺序写 `EagerKernelBinding`、tensor descriptors 与 scalar bits。descriptor 是快照；tensor payload 不复制，仍借用调用者的 DEVICE storage。

[`consume_kernel_invocation`](https://github.com/hw-native-sys/simpler/blob/1302d371d25c6f856231b26e85e10e88c1f9a657/src/common/tensormap_and_ringbuffer/kernel_invocation.h) 先验证 magic/mode、id、generation、payload bytes、参数计数、reserved field、descriptor envelope、epoch 和每个 tensor 的 address/shape/stride，全部通过后才把规范化参数写入输出。[`admit_kernel_launch_entry`](https://github.com/hw-native-sys/simpler/blob/1302d371d25c6f856231b26e85e10e88c1f9a657/src/common/tensormap_and_ringbuffer/kernel_launch_admission.h) 又在外层要求正确 entry source、full cache maintenance、非零 epoch、active id 与 registered/runtime identity 一致。于是 malformed packet 不会留下“验证了一半”的输出。

## 对象/Tile/Buffer/IR 生命周期

本篇跟踪的对象是 slot occupant 与 invocation packet：

1. `Worker.register` 接收 logical callable，用稳定 hashid 对外表示；整数 slot 只在 target 内分配。
2. `DeviceRunnerBase` staging SO/image，建立 `CallableState`，为本次 occupant 分配新的 generation。
3. AICPU load SO 并在 `orch_so_table_[callable_id]` 持有 `KernelCallableIdentity`。
4. 每次运行由 host 编码 packet；packet 拥有 descriptor/scalar 快照，tensor data 仍是 borrowed DEVICE memory。
5. admission 用当前表项、descriptor envelope 和 epoch消费 packet；完成报告也必须对应预期 epoch。
6. unregister/reset 后 slot 可复用，但新 occupant 获得新 generation；旧 packet 因 generation 不等失效。若设备任务是否仍读取 staging 无法确认，ownership 不能提前释放。

这里没有 PTO Tile 的重新分配：Tile/shape 已被降成 runtime tensor descriptor。descriptor 的生命周期短于真实 tensor storage；调用者必须保证被借用的 DEVICE buffer 覆盖实际执行期。

状态失效也分两种。正常 unregister/确认 reset 可以退休表项与相关 generation；未知完成状态只能进入 poisoned/uncertain，不能把 slot 立即交给下一 occupant。前者是“已知不再可达”，后者只是“host 没有看到成功”。这一区分把资源回收安全性与业务成功分开：一次注册可以在业务上失败，却仍要求继续持有设备可能访问的内存。

## 端到端调用链或指令链

单 endpoint 路径是：

`Worker.register → ChipWorker.register_callable → DeviceRunnerBase::record_device_orch_callable → register_callable_on_device → simpler_aicpu_register_callable → orch_so_table_[id].kernel_identity → encode_kernel_invocation → admit_kernel_launch_entry → consume_kernel_invocation → AICore launch/completion epoch check`。

多 endpoint 则增加一个可见性事务：

```mermaid
sequenceDiagram
    participant P as Parent Worker
    participant R0 as Rank 0 endpoint
    participant R1 as Rank 1 endpoint
    participant H as Handle registry
    P->>R0: PREPARE_REGISTER_CALLABLE(hashid)
    P->>R1: PREPARE_REGISTER_CALLABLE(hashid)
    R0-->>P: prepared
    R1-->>P: prepared
    P->>R0: COMMIT_REGISTER_CALLABLE
    P->>R1: COMMIT_REGISTER_CALLABLE
    R0-->>P: committed
    R1-->>P: committed
    P->>H: publish handle
    Note over P,R1: 任一步失败：abort prepared；清理不确定则标记 cleanup-uncertain
```

[`remote L3 protocol`](https://github.com/hw-native-sys/simpler/blob/1302d371d25c6f856231b26e85e10e88c1f9a657/docs/remote-l3-worker-design/protocol.md) 明确：prepare 只验证和 staging，不能让 TASK 看见；只有全员 prepare 成功才 commit，只有全员 commit 成功才发布 handle。commit timeout 不能假设 endpoint 可见或不可见。已 commit 的成员要 unregister，未 commit 的 prepared 成员要 abort；cleanup 失败时 `(worker, hashid)` 进入 uncertain，并阻断同 pair 的重新注册/dispatch，直至 cleanup 被证明或 endpoint 被判失效。

## 具体 shape、Tile 和状态演算

采用仓库单测中的真实小例子。注册身份为 `(callable_id=3, generation=7, tensor_count=1, scalar_count=1)`；binding 为 `(descriptor_offset=512, descriptor_bytes=192, run_epoch=19)`。一个 FLOAT32 DEVICE tensor 使用 buffer `{addr=0x10000, size=256}`，`ndim=1`、shape `[8]`、stride `[2]`、`start_offset=3`，另有 scalar `73`。

编码后 packet 含 40-byte header、binding、一份 tensor descriptor 和 scalar bits。此时把原 host 参数改成 address `0x30000`、scalar `91`，解码结果仍是 address `0x10000`、offset 3、stride 2、scalar 73：证明 packet 固定的是 descriptor/scalar 快照，而不是继续引用可变 host 参数；256-byte DEVICE payload 本身没有复制。

接着 slot 3 被回收，新 occupant 得到 generation 8：

| registered state | packet | 结果 | 原因 |
|---|---|---|---|
| `(3, 7), epoch 19` | `(3, 7), epoch 19` | 接纳 | occupant 与 run 都相同 |
| `(3, 8), epoch 19` | `(3, 7), epoch 19` | 拒绝 | id 相同但 occupant 已换，阻断 ABA |
| `(3, 7), epoch 20` | `(3, 7), epoch 19` | 拒绝 | stale run instance |
| `(3, 7), epoch 19` | descriptor offset 513 | 拒绝 | packet 不属于预期 runtime envelope |
| `(3, 7), epoch 0` | 任意 | 拒绝 | 0 保留为 invalid sentinel |

若 Rank 0 commit 成功、Rank 1 commit 报错，public handle 仍不可见；coordinator 对 Rank 0 发 unregister，对 Rank 1 发 abort。若任一清理响应丢失，hashid 进入 uncertain，不能把“可能残留”当作“肯定干净”。

再看 duplicate/conflict。相同 hashid 的重复请求可以通过已有状态做幂等判断，但相同 target-private slot 配上不同 generation 必须视为不同 occupant；反过来，同一 hashid 在两个 endpoint 上也不要求得到相同整数 slot。cohort join 比较的是 logical hashid、选择的 endpoint set 与各 endpoint 的事务状态，而不是把所有 Rank 的 `callable_id` 强行对齐。否则一个只在本地有意义的实现细节会泄漏成分布式 ABI，任一 Rank 的 slot 碎片都可能阻塞整个 cohort。

## 为什么这样设计及替代方案

直接在每次 launch 中携带 32-byte SHA-256 hashid，语义最直观，也能跨 endpoint 比较；代价是热路径 packet 更大、执行端需要 hash table，并且 device resource 的复用仍需版本。当前方案在冷路径用 hashid，在热路径用整数 id + 64-bit generation，只做固定字段比较，延迟与 graphability 更友好。

“永不复用 slot”看似可去掉 generation，但 slot 有上限，长生命周期服务最终耗尽；进程或设备重启后，迟到消息仍需要 epoch 区分。用 raw pointer/device address 更危险：相同地址可被 allocator 重用，而且跨 reset/remap 没有稳定含义。

多 endpoint 也可选择“逐个注册，最后尽力清理”。它减少协议状态，却会产生可观察的半注册 handle：TASK 可能在 Rank 0 成功、Rank 1 尚未注册时进入。prepare/commit/abort 增加控制面往返和 uncertain bookkeeping，换来明确的不变量：**发布即表示所选 cohort 已共同 commit；无法确认清理时宁可阻断，也不猜测。**

还可以给每次 register 分配全局递增 epoch，省去两阶段提交吗？不能。epoch 能判断消息新旧，却不能让多个 endpoint 在同一原子瞬间完成；coordinator 仍需记录谁 prepared、谁 committed、谁需要补偿。2PC 在这里不是为了把设备写入变成数据库事务，而是把 public-handle publication 延迟到 complete-set join 之后，并为失败成员定义可恢复的补偿集合。

## 访存、计算、流水、并行和硬件约束

热路径新增的是一个 `uint64_t generation` 与固定 header 比较，不执行 SHA-256；40-byte header 相对 tensor payload 很小。descriptor/scalar 被复制可避免 host 参数竞争，tensor bytes 借用 DEVICE memory可避免额外搬运，但要求 buffer 所有权覆盖异步执行期。

注册的 SO load、符号解析和 stream sync 在冷路径支付，随后 run 复用 AICPU 表项。并行注册多个 endpoint 能缩短 cohort 建立时间，但 commit/abort 必须按 endpoint 独立追踪；不能用一个全局布尔值压扁中间态。generation 是 runner-local 单调计数，0 非法；counter wrap、device reset 后 generation 的持久性和跨进程唯一性没有由公开代码证明。

**代码事实**是 host→AICPU 控制参数与 AICPU table 都携带 generation。**基于证据的推断**是这足以抵御同一执行域内的 slot ABA。公开材料没有说明 driver/firmware 对 hot reset、device index remap 和迟到 DMA 的全部保证，因此不能把 local generation 推断成 physical-device receipt。

## 测试证据与未覆盖风险

[`test_kernel_invocation.cpp`](https://github.com/hw-native-sys/simpler/blob/1302d371d25c6f856231b26e85e10e88c1f9a657/tests/ut/cpp/common/tensormap_and_ringbuffer/test_kernel_invocation.cpp) 使用上面的 `[8]` FLOAT32 tensor、generation 7、epoch 19：验证快照不受源参数后续修改影响；generation 8、epoch 20/0、descriptor offset/bytes 不符均失败；逐字段破坏 header 后，先前输出保持不变。它验证“先验全包、后写输出”，但未覆盖真实 AICPU 并发读写。

[`test_launch_entry_args_tmr.cpp`](https://github.com/hw-native-sys/simpler/blob/1302d371d25c6f856231b26e85e10e88c1f9a657/tests/ut/cpp/common/platform/test_launch_entry_args_tmr.cpp) 再从 launch envelope 验证 registered identity、next occupant generation、run epoch 和 completion report epoch：report 18 对 expected 19 被拒绝，精确 19 才接纳。

[`test_callable_identity.py`](https://github.com/hw-native-sys/simpler/blob/1302d371d25c6f856231b26e85e10e88c1f9a657/tests/ut/py/test_callable_identity.py) 的 fault injection 覆盖 prepare transport error、commit error、只清理已 commit worker、只 abort 未 commit worker，以及 cleanup-uncertain 阻断 live handle resolution。这是协议/单元测试事实，不是多台真实 NPU 的 durable receipt 实验。

这些测试分别钉住三条不能合并的不变量。packet 单测证明“旧控制数据不能穿过本地 admission”；launch-entry 单测证明“接纳过的参数也不能用旧 completion 结束新运行”；identity 单测证明“一个 endpoint 的成功不能代表 cohort 成功”。若只保留最终输出数值对比，stale packet 可能恰好使用同一输入而不显错；若只测 Python 异常，底层已经消费错误 generation 也可能被补偿逻辑掩盖。故障注入必须落在身份比较、状态转移和清理三个位置，而不是只在最外层期待一个 exception。

反过来，现有断言也有明确边界：它们证明 reject path 的返回值和内存输出不变，却未证明所有并发 interleaving 都线性化；证明 coordinator 会发送补偿请求，却未证明对端持久执行了补偿；证明 telemetry 计数变化，却未证明计数来自具备稳定设备身份的可信执行端。这些缺口决定下一章要引入 receipt，而不是继续增加同类 mock。

[`test_prepared_callable.py`](https://github.com/hw-native-sys/simpler/blob/1302d371d25c6f856231b26e85e10e88c1f9a657/tests/st/a5/tensormap_and_ringbuffer/prepared_callable/test_prepared_callable.py) 在 A5 路径验证 prepared callable 可复用及 AICPU dlopen telemetry，并明确迟到通知可能存在、只有确认 reset 才能退休 device generation。仍缺：physical device UUID、driver/runtime/firmware identity、reset/hotplug、device index remap、真实多 Rank partial commit，以及 target 对 `(artifact key, image hashes, generation, nonce)` 的不可伪造 acknowledgment。

还缺三类交叉测试。第一，在 `record` 成功、AICPU enqueue 后注入 stream timeout，同时尝试复用相同 slot，证明 poisoned state 确实阻止 generation 交叉；第二，在两个真实 endpoint 上制造“commit 已执行但响应丢失”，重启 coordinator 后验证 uncertain/tombstone 能恢复，而不是内存状态丢失后重新发布；第三，设备 index 从 0 映射到另一张物理卡时，即使 local generation 恰好相同，也必须由 stable device identity 或 receipt nonce 拒绝。这三类分别覆盖异步所有权、crash consistency 和 physical remap，不能被当前 unit tests 互相替代。

## 与前后章节的连接

向前，本篇把课程 114 的“device admission 不是 host receipt”细化成三个可验证层次：hashid 管逻辑内容、generation 管 resident occupant、epoch 管一次运行。向后，下一篇不再重复 stale packet，而要给 receipt 加上 stable physical-device binding，并通过 device index remap、reset/hotplug 与 acknowledgment mismatch 做故障注入。

## 本篇结论、知识债、三个理解检查问题和下一章

结论：`callable_id` 从来不是独立身份。simpler 用非零、单调的 `residency_generation` 把有限 slot 版本化，用 descriptor envelope 与 `run_epoch` 把一次 launch 版本化；所有字段在输出变更前完成验证。多 endpoint 层再用 prepare/commit/abort 将“各 endpoint 的本地注册”提升为“cohort 的原子可见性”，cleanup 未知则 fail closed。

知识债：local generation 尚未绑定稳定物理设备身份；host commit/telemetry 不是 target-authenticated receipt；counter wrap 与 reset 后重建语义仍需验证；现有 multi-endpoint fault injection 主要是 fake/unit 级，没有真实多 NPU durable join。

理解检查：

1. 为什么 hashid 已经固定内容后，热路径仍必须携带 residency generation？
2. generation 相等而 `run_epoch` 不等时，可能发生哪一种“旧状态冒充新状态”？
3. Rank 0 commit 成功、Rank 1 commit timeout 后，为什么既不能发布 handle，也不能直接断言 Rank 1 未注册？

下一章：**课程 116：Physical Device Binding Receipt——device index remap、reset/hotplug 与 target acknowledgment**。目标是把今天的 local admission 证据绑定到稳定设备身份，并明确什么条件下旧 generation 可以安全退休。

## 课程账本增量

- 课程：115
- 研究仓库：`hw-native-sys/simpler@1302d371d25c6f856231b26e85e10e88c1f9a657`
- 新覆盖符号：`CallableState::residency_generation`、`record_device_orch_callable`、`RegisterCallableArgs`、`KernelCallableIdentity`、`encode_kernel_invocation`、`consume_kernel_invocation`、`admit_kernel_launch_entry`
- 新确认不变量：slot identity 必须与非零 generation 联合；run 必须与 descriptor envelope/epoch 联合；验证失败不修改输出；多 endpoint handle 只在全员 commit 后发布；cleanup-uncertain 阻断复用
- 新测试证据：stale generation、stale/zero epoch、descriptor mismatch、completion epoch、prepare/commit/cleanup fault injection
- 待验证推断：generation 对同一 runner execution domain 内的 ABA 防护充分，但不是跨 reset/remap 的 physical-device receipt
- 下一章：stable device identity 与 target acknowledgment 的故障注入 golden
