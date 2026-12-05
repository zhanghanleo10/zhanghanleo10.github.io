---
published: false
layout: post
title: "PTO 全栈课程（114）：NPU Load Receipt——从 ChipCallable 到多 Rank 设备准入"
description: "沿 pypto ArtifactRuntime 到 simpler Worker.register、设备 staging 与 AICPU prewarm，界定当前 load admission 能证明什么，并从不变量推导可审计的多 Rank NPU Load Receipt。"
date: 2026-12-02 09:15:00 +0800
categories: ["PTO 全栈课程"]
tags: [PTO, PyPTO, simpler, Artifact, NPU, Runtime]
reading_time: 27
mermaid: true
---

> 研究基线：主仓 `hw-native-sys/pypto` 默认分支 [`e21d403a`](https://github.com/hw-native-sys/pypto/commit/e21d403a19bd9b62eca0747b5724fe7a55cfe06c)，关联仓 `hw-native-sys/simpler` 默认分支 [`459ce7c2`](https://github.com/hw-native-sys/simpler/commit/459ce7c2f1951d654367ebdd613dd4a19c8b6dce)。pypto 相对课程 113 的 `cdafbc17` 前进 [8 个提交](https://github.com/hw-native-sys/pypto/compare/cdafbc1778eb1c0fa4bc7f84228471b31c4cbe58...e21d403a19bd9b62eca0747b5724fe7a55cfe06c)；本文直接追踪的 runtime load 路径未被这些提交改动。

## 本篇在 PTO 课程路线中的位置

课程 113 已证明：`ToolchainIdentity → ArtifactKey → BINARY_READY → outer/chip manifest → load_prebuilt` 可以把编译输入钉到一组经过 host 校验的 binary bytes。但“host 校验通过”不等于“目标设备已经接纳了同一份 bytes”。两者之间还有 `ChipCallable` 注册、设备内存 staging、AICPU `dlopen`/符号解析、控制流同步，以及多 Rank 是否全部进入相同 cohort。

课程 114 只研究这个窄边界：**load admission 到底在何处完成，现有证据能证明到哪一步；若要跨设备、跨 Rank 审计，还缺少怎样的 receipt。** 这仍属于第二阶段的 runtime/device 落地，不扩展到 serving。

## 前置知识

上一章的三个结论直接作为前置不变量：

1. `ArtifactKey` 由编译输入和 toolchain identity 决定；成功发布的 artifact 必须处于 `BINARY_READY`。
2. outer manifest 约束所有 chip 子产物；`read_prebuilt` 在构造任何 callable 前校验全部记录与 binary。
3. `load_prebuilt` 返回的是可复用 `ChipCallable`，不执行 kernel，也没有声明“设备已经加载”。

本章再增加一个术语约定：**receipt 是目标准入的证据对象，不是普通日志，也不是 Python 侧“函数返回成功”的同义词。**

## 今日 1–2 个核心问题

1. `ArtifactRuntime.load()` 返回后，到 `simpler` 把 callable 预热为可执行状态，真实调用链和状态边界是什么？
2. 为什么当前的 `hashid + device staging + stream sync + host commit` 仍不足以成为跨重启、跨物理设备、多 Rank 可验证的 NPU Load Receipt？

## PTO 全栈中的位置

上游是 pypto 的 immutable artifact，核心对象是 `ChipCallable`；下游消费者是 simpler 的 `Worker`、`DeviceRunnerBase` 与 AICPU 私有注册入口。执行时张量仍由正常 runtime 路径传递，receipt 只描述“哪份可执行映像被哪个目标接纳”，不包含输入 tensor 内容。

```mermaid
flowchart TD
    A["pypto ArtifactRuntime.load"] --> B["read_prebuilt: validate all bytes"]
    B --> C["ChipCallable"]
    C --> D["simpler Worker.register"]
    D --> E["upload_and_collect_child_addrs"]
    E --> F["record_device_orch_callable"]
    F --> G["AICPU register + stream sync"]
    G --> H["commit_device_register"]
```

## 概念和精确语义

先把三种 identity 分开。

| 层次 | 当前字段 | 精确含义 | 不能证明什么 |
|---|---|---|---|
| pypto artifact | `ArtifactKey`、manifest digest | host 选择并校验了哪套编译产物 | 设备是否接纳 |
| simpler logical callable | `hashid = SHA-256(canonical descriptor)` | 同一 `platform/runtime` 语境下 callable descriptor 的稳定身份 | 物理设备、driver/firmware 身份 |
| C++ residency/diagnostic | `chip_buffer_hash`、`aicore_image_hash`、orchestration ELF build id、`residency_generation` | 本次 Worker/runner 内 staged image 与本地 residency 代次 | 可跨进程认证的 target acknowledgment |

[`callable-identity-registration.md`](https://github.com/hw-native-sys/simpler/blob/459ce7c2f1951d654367ebdd613dd4a19c8b6dce/docs/callable-identity-registration.md) 规定 canonical descriptor 至少含 schema、kind、target arch、platform、runtime、exact callable blob SHA-256 和 signature schema hash。`hashid` 是跨 parent/child worker 稳定的逻辑身份；整数 slot 只是目标内私有句柄。

而 [`ChipCallableLayout`](https://github.com/hw-native-sys/simpler/blob/459ce7c2f1951d654367ebdd613dd4a19c8b6dce/src/common/task_interface/chip_callable_layout.h) 的两个 FNV-1a64 值用于本地运行期核对与诊断：`content_hash` 覆盖整个 contiguous image；`aicore_image_hash` 只覆盖 child count、`func_id`、binary size 与 AICore bytes，故意忽略 orchestration bytes。它们很有用，但 64-bit 非密码学 hash 不适合充当跨机器的唯一审计凭据。

把关键接口的 contract 展开，边界会更清楚：

| 接口 | 输入与位置 | 输出与所有权 | 前置/后置条件 | 并发、进程与失败 |
|---|---|---|---|---|
| `ArtifactRuntime.load()` | host 文件系统中的 manifest 和 ELF bytes；无 tensor shape/dtype/device | Python 持有的 `dict[chip_id, ChipCallable]`，runtime 缓存并复用 | 前置为 artifact 可验证；后置为所有 chip bytes 一致且 callable 可组装 | 单个 host 进程内缓存；校验或 promotion 失败即不返回半成品 |
| `Worker.register(chip)` | host CPU 上的 contiguous callable image，内含 orchestration SO、signature 与多个 child AICore ELF | opaque handle；Python registry 持有 descriptor、引用计数和 private slot | platform/runtime 必须匹配 Worker；成功后 handle 可用于 dispatch | 同 digest 幂等增加引用；native 失败回滚 handle，不能留下“看似已注册”的 Python 状态 |
| `upload_and_collect_child_addrs` | immutable host bytes；child offset/size 必须在 image 内且满足布局约束 | device buffer、每个 `func_id` 的 device address、两个运行期 hash | 上传完成后 host bytes 不变；device scratch 中地址可解析 | caller 仍拥有原始 image；非法布局或上传失败时不得发布 device mapping |
| `register_callable_on_device` | SO device address/size、symbol names、slot、signature、generation | 无 tensor 输出；成功后 runner table 拥有可 dispatch residency | `record` 必须先完成；后置为控制 stream 已同步并 commit | AICPU task 与 host 异步；enqueue 前失败可释放，enqueue 后 timeout 必须 poison 并保留 ownership |
| `Worker.run(handle, args, cfg)` | handle 解析为 private slot；tensor 的 shape/dtype/device 必须满足 callable signature | kernel 输出 tensor/状态，由具体 callable 语义定义 | 只能消费 admitted slot；receipt 不携带 tensor 内容 | 可多次复用同一 residency；unregister/close 后 handle 失效 |

这里没有把 `Worker.register` 的成功扩大解释成全局事实。simpler 的规范要求它对当前 Worker namespace 内的所有 active child endpoint 同步完成，但 namespace 是 Worker-local：另一个进程、另一个 Worker 或另一个 Rank 没有因此自动获得相同 mapping。多 Rank barrier/receipt join 必须由更上层显式建立。

## 真实文件、类型、API 或指令逐段解读

### pypto：校验完成，不代表 device admission

[`ArtifactRuntime.load`](https://github.com/hw-native-sys/pypto/blob/e21d403a19bd9b62eca0747b5724fe7a55cfe06c/python/pypto/runtime/_artifact_runtime.py) 先校验 outer manifest，必要时把 `GENERATED` 提升为 `BINARY_READY`，再复验 promoted manifest，最后调用 [`load_prebuilt`](https://github.com/hw-native-sys/pypto/blob/e21d403a19bd9b62eca0747b5724fe7a55cfe06c/python/pypto/runtime/_prebuilt.py)。`read_prebuilt` 必须在组装 callable 前验证所有 child 记录和 binary；之后才以 kernel `func_id/signature/binary` 创建 `CoreCallable`，再以 orchestration signature/function/binary 和 children 创建 `ChipCallable`。

[`register_callable_identity`](https://github.com/hw-native-sys/pypto/blob/e21d403a19bd9b62eca0747b5724fe7a55cfe06c/python/pypto/runtime/_callable_identity.py) 只把 orchestration ELF build id 映射为当前进程内的显示名称，便于 trace；它不是设备注册，也不能当 receipt。

### pypto → simpler：执行入口才跨过设备边界

[`device_runner._execute_on_device`](https://github.com/hw-native-sys/pypto/blob/e21d403a19bd9b62eca0747b5724fe7a55cfe06c/python/pypto/runtime/device_runner.py) 在没有 active `ChipWorker` 时创建 `simpler.Worker(level=2, device_id, platform, runtime)`，依次执行：

```text
worker.init(prewarm_config)
cid = worker.register(chip_callable)
worker.run(cid, wire_args, cfg)
worker.close()
```

因此 `ArtifactRuntime.load()` 的后置条件是“可注册 callable 已在 host 内存中”；`Worker.register()` 的后置条件才是“目标 namespace 内存在可 dispatch 的映射”。

### simpler：staging、prewarm 与 commit

Python [`Worker.register_callable`](https://github.com/hw-native-sys/simpler/blob/459ce7c2f1951d654367ebdd613dd4a19c8b6dce/python/simpler/task_interface.py) 校验 `ChipCallable`，用 Worker 配置的 platform/runtime 构造 descriptor 并计算 digest。相同 digest 可增加引用计数；新 digest 分配私有 slot。若 Worker 已初始化，则调用 native `register_callable(slot_id, callable)`；异常时回滚 Python handle。

C++ [`upload_and_collect_child_addrs`](https://github.com/hw-native-sys/simpler/blob/459ce7c2f1951d654367ebdd613dd4a19c8b6dce/src/common/task_interface/prepare_callable_common.h) 上传完整 immutable image，并在设备 scratch 中解析 child 地址，不修改调用者的 host buffer。随后 [`c_api_shared.cpp`](https://github.com/hw-native-sys/simpler/blob/459ce7c2f1951d654367ebdd613dd4a19c8b6dce/src/common/platform/onboard/host/c_api_shared.cpp) 把 signature、kernel addresses、SO device address/size 与 hashes 组织为 `CallableArtifacts`。

[`DeviceRunnerBase::record_device_orch_callable`](https://github.com/hw-native-sys/simpler/blob/459ce7c2f1951d654367ebdd613dd4a19c8b6dce/src/common/platform/onboard/host/device_runner_base.cpp) 记录 device index、orchestration build id、两个 image hash、设备地址和单调递增的 `residency_generation`。`register_callable_on_device` 再提交 AICPU 私有注册任务并同步控制 stream：提交前失败可以释放；提交后 timeout/error 会 poison execution state，并保留 image 所有权，因为 AICPU 可能仍在读取。只有同步成功才执行 `commit_device_register`。

这个“提交后不贸然释放”是关键正确性不变量：不确定状态必须隔离，不能把 device address 提前复用给另一个 callable。

## 对象/Tile/Buffer/IR 生命周期

本章追踪的对象是一个 `ChipCallable` image，而不是输入 tensor：

```mermaid
stateDiagram-v2
    [*] --> HostValidated
    HostValidated --> Staged: upload image
    Staged --> Prewarming: enqueue AICPU register
    Prewarming --> Admitted: stream sync + commit
    Prewarming --> Quarantined: timeout or error
    Admitted --> Released: unregister / Worker close
    Quarantined --> Released: context teardown
```

`HostValidated` 阶段 bytes 由 pypto 持有；`Staged` 后 simpler 同时持有 host-side artifact state 与 device buffer ownership；`Admitted` 后 slot/hashid 映射可被 `run` 消费；`unregister` 或 `Worker.close` 才释放。若 prewarm 状态不确定，ownership 延长到安全 teardown，而不是进入空闲池。

## 端到端调用链或指令链

完整链路可以写成如下伪代码；每个箭头都对应真实 API，而非概念目录：

```python
# pypto
chips = ArtifactRuntime(...).load()      # validate manifests and all files
chip = chips[chip_id]                    # exact ChipCallable bytes

# pypto device_runner -> simpler
worker = Worker(level=2, device_id=0, platform=P, runtime=R)
worker.init(prewarm_config)
handle = worker.register(chip)            # SHA-256 descriptor -> private slot

# simpler native
device_image = upload(chip.bytes)         # immutable host image, device scratch
record(slot, hashes, device_image, generation)
enqueue_aicpu_register(slot, so_addr, symbols, generation)
sync_control_stream()
commit_device_register(slot)

worker.run(handle, args, config)
```

公开材料能确认 AICPU 私有入口接收 callable id、orchestration SO 的 device address/size、symbols 和 generation，并建立可执行表项；**无法从这些材料确认 driver 内部 relocation、firmware 实际版本绑定或硬件 cache 行为**，这些只能标为待验证推断。

## 具体 shape、Tile 和状态演算

用一个两 Rank 的 fp16 GEMM：`A[128,128] × B[128,128] → C[128,128]`，Tile 为 `[64,64]`。A、B 各 `128×128×2 = 32768` bytes，若 C 以 fp32 累加/输出则为 `65536` bytes；这些是运行数据，不进入 receipt。

parent artifact 记录两个 rank child：`rank0 → binary B0`，`rank1 → binary B1`。假设：

| Rank | logical device | physical identity | expected callable | local generation |
|---|---:|---|---|---:|
| 0 | 0 | `U0` | `H0` | 41 |
| 1 | 1 | `U1` | `H1` | 17 |

Rank 0 校验 parent/child manifest，构造 `ChipCallable(H0)`，上传后在 `U0` 同步 commit；Rank 1 对 `H1/U1` 做同样操作。`generation=41` 与 `17` 是各自 runner 的局部代次，不要求相等；cohort join 要求的是同一 `artifact_key + admission_nonce`、完整 `{0,1}` rank 集合，以及每个 rank 的 callable digest 与 parent child map 匹配。

三个失败例：Rank 1 回报 `H0` 而 parent 期望 `H1`，拒绝；只收到 Rank 0 receipt，拒绝；logical device 1 在进程恢复后映射到 `U2`，旧 `U1` receipt 不可复用。这里“拒绝”是从完整性不变量推导出的设计要求，不是当前代码已经实现的行为。

## 为什么这样设计及替代方案

当前分层是合理的：pypto 负责内容寻址与 artifact 完整性，simpler 负责目标 namespace、资源 lifetime 和执行前 prewarm。把 device admission 塞回 manifest 校验会混淆静态内容与动态 residency，也让离线校验必须依赖设备。

但 receipt 需要比日志更强。可比较四种方案：

| 方案 | 延迟/成本 | 能证明的范围 | 主要缺口 |
|---|---|---|---|
| 路径、版本字符串和成功日志 | 最低 | host 走过某条路径 | symlink、容器、重映射均可能误导 |
| 当前 host hash + stream sync | 低，且已有 | 本 Worker 的 bytes 已 staging，控制流已同步提交 | 无物理设备/stack 身份；ack 非 target-authenticated |
| 执行 probe kernel | 一次额外 dispatch | 至少有代码能运行 | 若 probe 不绑定 digest/nonce，仍不能证明目标 binary |
| target 生成 nonce-bound receipt | 需要 runtime/AICPU 协议 | 精确 target、bytes、代次和 admission 结果 | 实现、兼容和密钥/可信根维护成本最高 |

最小 `LoadReceiptV1` 应包含：parent `ArtifactKey` 与 manifest digests、callable SHA-256、orchestration/AICore component SHA-256、target arch/platform/runtime ABI、rank/world size、logical device 与稳定 physical device identity、driver/runtime/firmware identity、`residency_generation`、coordinator nonce、target status 和 target 侧 acknowledgment digest。物理标识可脱敏，但必须稳定且能区分 remap。

## 访存、计算、流水、并行和硬件约束

receipt 不应进入每次 dispatch 的热路径。canonical SHA-256 可在 artifact/load 时计算并缓存；多 Rank 只 all-gather 数百 bytes 元数据，不复制 binary。driver/firmware query 可按 device context 缓存，但 context reset、热插拔或 runtime 重建必须失效。

当前 C++ FNV hashes 很适合低成本日志关联；若直接升级为安全边界，会承受碰撞风险。更稳妥的是保留 FNV 做热路径诊断，同时在 load/admission 冷路径写入 SHA-256。AICPU prewarm 与后续 AICore dispatch 分离，减少首个真实请求的抖动；代价是注册时必须承担一次同步，并妥善处理 timeout 后“设备可能仍在读”的悬置 ownership。

多 Rank 不能简单要求所有 callable digest 相同：tensor parallel 或 rank-specialized build 可能产生不同 child binary。正确约束是“每个 rank 的 digest 匹配 parent manifest 中对应的 child”，并保证 rank 集合无缺失、无重复冲突。

## 测试证据与未覆盖风险

直接测试给出了三类证据：

- [`test_chip_callable_upload_immutable.cpp`](https://github.com/hw-native-sys/simpler/blob/459ce7c2f1951d654367ebdd613dd4a19c8b6dce/tests/ut/cpp/common/task_interface/test_chip_callable_upload_immutable.cpp) 验证 upload-side patch 不改变 caller buffer；改 orchestration bytes 会改变 whole-image hash、不会改变 `aicore_image_hash`；改 child bytes 或 `func_id` 会改变 AICore hash。这钉住了两个 hash 的覆盖边界。
- [`test_callable_diagnostics.cpp`](https://github.com/hw-native-sys/simpler/blob/459ce7c2f1951d654367ebdd613dd4a19c8b6dce/tests/ut/cpp/common/platform/test_callable_diagnostics.cpp) 验证 timing log 带 device、chip hash、child `func_id`/code range/FNV；同地址 bytes 改变会改变 fingerprint。但日志可由阈值关闭，所以不能当强制 receipt。
- [`test_prepared_callable.py`](https://github.com/hw-native-sys/simpler/blob/459ce7c2f1951d654367ebdd613dd4a19c8b6dce/tests/st/a2a3/tensormap_and_ringbuffer/prepared_callable/test_prepared_callable.py) 验证同一 slot prewarm 一次后连续运行五次不会增加 `aicpu_dlopen_count`；两个 slot 各增加一次；缺失 orchestration entry 时 register 失败、计数不变且 run 继续失败。

这里必须区分测试事实与证明强度：文档明确指出 `aicpu_dlopen_count` 是 host telemetry，不是 AICPU 已完成 `dlopen` 的独立证明。现有测试仍未覆盖 physical device remap、driver/firmware drift、伪造或 stale receipt、AICPU target-side acknowledgment、两 Rank child-map join，以及 AICPU 完成与 durable receipt 之间的崩溃窗口。

相关演进可追溯到 pypto immutable artifact load [PR #2699](https://github.com/hw-native-sys/pypto/pull/2699)、simpler AICPU prewarm [PR #1089](https://github.com/hw-native-sys/simpler/pull/1089)，以及 callable/dispatch 故障关联 [PR #2536](https://github.com/hw-native-sys/simpler/pull/2536)。最终语义仍以本文基线 commit 的已合入代码为准。

## 与前后章节的连接

向前看，课程 113 证明“从 toolchain 到 host-visible bytes”的身份闭包；本章把闭包延伸到 `Worker.register` 与 device-side residency。向后看，还没有 golden/fault-injection 证明 receipt 在 device remap、stale generation 和部分 Rank 失败时 fail closed；下一章专门补这组可执行验证。

## 本篇结论、知识债、三个理解检查问题和下一章

结论只有三条：

1. `ArtifactRuntime.load()` 完成的是 host artifact validation；真实 device admission 从 `Worker.register` 的 native staging/prewarm 才开始。
2. 当前 `hashid + image hashes + residency_generation + stream sync/commit` 已建立可靠的 Worker-local fail-closed 边界，但不是跨进程、跨物理设备的认证 receipt。
3. 多 Rank admission 的核心不变量不是“所有 binary 相同”，而是“同一 parent/nonce、rank 集合完整、每个 rank 匹配其 child digest、设备/stack 身份未漂移”。

知识债：physical device 的稳定标识来源、driver/runtime/firmware 的可验证版本接口、AICPU acknowledgment 的可信根与持久化格式、以及 receipt 对 reset/hotplug 的失效规则都尚未从公开代码确认。

理解检查：

1. 为什么 `load_prebuilt` 返回成功不能推出 AICPU 已完成 `dlopen`？
2. 为什么 `aicore_image_hash` 忽略 orchestration bytes，而 audit receipt 又必须覆盖 orchestration component？
3. 两 Rank 使用不同 child binary 时，cohort join 应比较哪些相同字段，哪些字段允许不同？

下一章：**课程 115——NPU Load Receipt Golden：Device Remap、Stale Generation 与 Multi-rank Join 的故障注入。**

## 课程账本增量

- 当前阶段：第二阶段，runtime/device artifact admission。
- 新覆盖仓库：pypto `e21d403a`；simpler `459ce7c2`。
- 新覆盖符号：`ArtifactRuntime.load`、`load_prebuilt`、`Worker.register_callable`、`upload_and_collect_child_addrs`、`record_device_orch_callable`、`register_callable_on_device`、`commit_device_register`。
- 新确认不变量：register-before-dispatch；whole-scope 同步注册；提交后 timeout 必须 quarantine/retain ownership；logical slot 与 stable hashid 分离；多 Rank 必须按 parent child map join。
- 待验证推断：physical device/driver/firmware identity 与 target-authenticated acknowledgment 尚未出现在现有 receipt surface。
- 下一章：receipt fault-injection golden 与 stale/remap/missing-rank 判定。
