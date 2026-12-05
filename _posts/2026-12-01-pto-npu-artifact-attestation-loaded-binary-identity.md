---
published: false
layout: post
title: "PTO 全栈课程（113）：NPU Artifact Attestation——Toolchain Identity 如何钉住 Loaded Binary"
description: "沿 pypto 的 ToolchainIdentity、ArtifactKey、BINARY_READY 与 load_prebuilt，追踪编译输入如何收敛为可验证设备字节，并指出 pypto-lib runtime_dir 重放尚未写入性能证据的 identity 缺口。"
date: 2026-12-01 09:15:00 +0800
categories: ["PTO 全栈课程"]
tags: [PTO, PyPTO, pypto-lib, Artifact, JIT Cache, NPU]
reading_time: 25
mermaid: true
---

> 研究基线：主仓 `hw-native-sys/pypto` 默认分支 [`cdafbc17`](https://github.com/hw-native-sys/pypto/commit/cdafbc1778eb1c0fa4bc7f84228471b31c4cbe58)，关联仓 `hw-native-sys/pypto-lib` 默认分支 [`6d3a8d3e`](https://github.com/hw-native-sys/pypto-lib/commit/6d3a8d3e88bae30a2ed02dcf0e262b7d13b17dd5)。pypto-lib 相对课程 112 的 `395d61ce` 前进 [9 个提交](https://github.com/hw-native-sys/pypto-lib/compare/395d61ce8b2e55811d2a995877c17a3a155735a8...6d3a8d3e88bae30a2ed02dcf0e262b7d13b17dd5)，均为模型实现变化，未改本文研究的 `golden/runner.py` 与 CI publication 路径。

## 本篇在 PTO 课程路线中的位置

课程 110–112 已把一次 NPU 性能实验推进到 canonical manifest、pair seal 与 crash-safe publication；但 seal 若只写“pypto commit、PTOAS version、runtime_dir 路径”，仍回答不了一个更基础的问题：**设备实际收到的 binary 是否就是 manifest 声称的那份编译产物？**

本章只研究：`toolchain inputs → artifact key → final binary bytes → validated callable → replay evidence`。这是第二阶段“Python/kernel 表达 → runtime/device 执行”的 artifact 边界，不新增 ISA 指令，也不进入 serving。

## 前置知识

Tile 语义由 shape、dtype、layout、location 与有效区共同决定；相同 Python 源码若经过不同 PTOAS、PTO-ISA、runtime 或 CANN/Bisheng，不能默认得到同一设备字节。反过来，只记最终 `.bin` 的 SHA-256，又无法解释它由哪些输入产生。

所以需要两种相连的 identity：build identity 回答“哪些编译输入允许共享 artifact”；payload attestation 回答“重放时读取的每个字节是否仍与发布时一致”。

## 今日 1–2 个核心问题

1. `pypto` 如何把 PyPTO、runtime、PTO-ISA、PTOAS、device toolchain 五类输入收敛成 `ArtifactKey`，并在证据不完整时 fail closed？
2. `BINARY_READY` 如何验证 orchestration/core binary 的 size/digest、平台、runtime 配置和 ABI 后才构造 callable；为什么 pypto-lib 当前性能重放仍缺一张可随 `PairSeal` 发布的 attestation receipt？

## PTO 全栈中的位置

```mermaid
flowchart TB
    A["Python kernel + RunConfig"] --> B["ToolchainIdentity + ArtifactKey"]
    B --> C["GENERATED source artifact"]
    C --> D["BINARY_READY manifests"]
    D --> E["ArtifactRuntime.validate"]
    E --> F["CoreCallable / ChipCallable"]
    F --> G["runtime / device execution"]
    G --> H["Golden + raw timing + PairSeal"]
```

上游输入是 kernel source、specialization、execution contract 与完整 toolchain；下游消费者是 `ArtifactRuntime` 和 native callable 构造器。artifact 层不理解 matmul 数学，却负责把“将被加载的 opaque bytes”绑定到指定输入、平台和 ABI。

## 概念和精确语义

[`python/pypto/_identity.py`](https://github.com/hw-native-sys/pypto/blob/cdafbc1778eb1c0fa4bc7f84228471b31c4cbe58/python/pypto/_identity.py) 定义 `ToolchainInputs` 的五个必需分量：`pypto`、`runtime`、`pto_isa`、`ptoas`、`device_toolchain`。每个 `ComponentInputs` 默认带 `unavailable_reason`；适配器确认清单完整后才允许形成 digest。`ToolchainIdentity.digest` 也只有五项全部可用时才返回值，缺一项不是弱 key，而是禁止持久复用。

`ArtifactKey` 再组合 `environment`、`source_digest`、`specialization_digest` 和 execution `contract`。`ArtifactSpec` 另行描述阶段（`GENERATED`/`BINARY_READY`）、single/distributed build、必需文件与执行能力。同一请求的“输入是谁”和“已完成到哪一阶段”因此不会混成可变 key。

内容 identity 不是版本字符串。ELF 保留 headers、symbol/segment 等语义字节，只跳过经过验证且不被 program header 引用的 debug payload；artifact manifest 则完整哈文件。读取前后 inode/size/mtime/ctime 变化会被当作 race 拒绝。

非法组合包括：空 inventory、缺 CANN build evidence、未知 PTOAS launcher、dirty runtime checkout、路径逃逸、symlink/special file、bool 冒充 integer size、manifest 缺 child 或不同 child 使用不一致 runtime。它们都不能降级成“尽量复用”。

把关键接口摊开看，会发现每一层证明的问题不同：

| 接口 | 输入 | 输出/所有权 | 前置条件 | 失败后的保证 |
| --- | --- | --- | --- | --- |
| `InstallationIdentityCache.capture` | 五个 `ComponentInputs` | 不可变 `ToolchainIdentity`，由调用进程持有 | 适配器已枚举每个组件的完整证据 | 任一组件不可识别则 `usable=False`，不会生成可复用 key |
| `ArtifactKey` | environment、source、specialization、contract | 完整 SHA-256 key | environment schema 当前且可用，三个 digest 合法 | 构造即失败，不会产生弱 slot |
| `ArtifactStore.lookup` | exact key + exact spec | validated `ArtifactHandle` | slot 在受信 cache root 内 | MISS/INVALID/STORAGE_ERROR 分开，不把损坏当命中 |
| `prepare_prebuilt` | GENERATED directory、platform、build kind | 完整 READY private tree | 每个 chip 可编译，配置和 source 完整 | 任一 child 失败则不发布 READY |
| `load_prebuilt` | READY directory、platform、build kind | `dict[chip, callable/runtime/config]` | outer/inner manifest 与所有 bytes 一致 | 全量验证完成前不构造任何 callable |

这里没有 tensor shape/dtype/device 参数，因为 identity 层处理 host metadata 和字节；shape、dtype、layout 进入 source/specialization 与 persisted ABI metadata。真正的 tensor 所有权仍在上层 runner/runtime，artifact store 不分配 GM/UB，也不负责释放 device buffer。

## 真实文件、类型、API 或指令逐段解读

### `capture_toolchain`：证明“由谁编译”

[`_build_identity.py`](https://github.com/hw-native-sys/pypto/blob/cdafbc1778eb1c0fa4bc7f84228471b31c4cbe58/python/pypto/jit/_build_identity.py) 解析 native Build-ID；没有 Build-ID 时哈完整文件。它还记录 runtime native module、source revision、PTOAS wheel 的 `METADATA/WHEEL/RECORD`、实际解释器及 NumPy wheel、编译器实际执行文件与 CANN build version。适配器不认识 wrapper 时返回 unavailable，而不是猜它最终执行了谁。

### `ArtifactStore`：证明“发布的是完整阶段”

[`artifact_cache.py`](https://github.com/hw-native-sys/pypto/blob/cdafbc1778eb1c0fa4bc7f84228471b31c4cbe58/python/pypto/jit/artifact_cache.py) 的 slot 由 `environment.digest/key.digest/spec.digest/state` 分层。builder 先在 private directory 完成；发布时复制到同父目录 staging，重算 manifest，写 completion marker，执行 no-replace rename，再 `fsync` parent directory。命中时会重新验证 exact key、spec 与全部 payload。

[`_artifact_manifest.py`](https://github.com/hw-native-sys/pypto/blob/cdafbc1778eb1c0fa4bc7f84228471b31c4cbe58/python/pypto/jit/_artifact_manifest.py) 遍历每个 regular file，记录 relative path、size、SHA-256 和 executable bit，并拒绝 link/special file。manifest 同时包含 key components、state、build kind、execution modes 与 required files。

### `prepare_prebuilt/load_prebuilt`：证明“加载的是这些字节”

[`runtime/_prebuilt.py`](https://github.com/hw-native-sys/pypto/blob/cdafbc1778eb1c0fa4bc7f84228471b31c4cbe58/python/pypto/runtime/_prebuilt.py) 的 `write_chip_binaries` 为 orchestration 和 kernel 写 `{path,size,sha256}`；相同 kernel bytes 在一个 chip 内只存一次，但各 `func_id/signature` 注册仍保留。`prepare_prebuilt` 编译全部 chip、清除 mutable 中间缓存，distributed build 再写 parent child-list，最后主动 `read_prebuilt` 验证完整性，才允许发布 READY。

加载时 `_binary` 检查路径范围、regular file、正整数 size、实际长度与 digest。若 outer manifest 已验证该文件，它复用 inventory digest，避免重复哈大 binary。`read_prebuilt` 先验证全部 child 及 runtime 一致性；全部成功后，`load_prebuilt` 才调用 `CoreCallable.build` 和 `ChipCallable.build`。

## 对象/Tile/Buffer/IR 生命周期

```mermaid
stateDiagram-v2
    [*] --> Inputs: capture five components
    Inputs --> Keyed: identity usable
    Inputs --> Bypass: evidence unavailable
    Keyed --> Generated: source and metadata
    Generated --> Ready: all children verified
    Ready --> Attached: exact key/spec validated
    Attached --> Loaded: native callables built
    Loaded --> Reused: immutable process lifetime
    Bypass --> PrivateBuild
```

关键对象是 `ArtifactHandle(key,spec,directory)`，不是易变 path。`ArtifactRuntime` 首次 attachment 读取 outer manifest 并恢复 metadata；若仍是 `GENERATED`，就构造 READY spec、coalesce build、切换到新 handle。随后 bytes 进入 callable，`_chips` 在进程内复用；private fallback 只在对象生命周期内保留，不冒充持久命中。

这个生命周期有三个容易混淆的“完成”：

1. `GENERATED` 完成只说明 source、kernel config 和编排 metadata 齐全，还不能执行；
2. `BINARY_READY` 完成说明所有 child 的最终 bytes 与 loader metadata 已作为一个 immutable stage 发布；
3. `Loaded` 说明当前进程已用这些经过验证的 bytes 构造 native callable，但尚不等于某次 device launch 已完成。

因此 READY 可跨进程复用，callable 只能在进程内复用，device output 又只属于具体 dispatch。把三者写成同一个“artifact ready”布尔值，会让 crash replay 无法判断该重建 callable、重做 launch，还是直接重建 report。

Tile 生命周期仍在 binary 内。下面用 GEMM 演算：`A/B/C` 位于 GM，shape 均为 `128×128`、A/B 为 fp16；每次取 `64×64` tile，A/B 经 L1 与 L0A/L0B 角色布局进入 matmul，L0C 用 fp32 累加，再转换并写回 C 的 GM valid region。artifact 系统不验证这段数值语义；它保证表达这条 Tile 生命周期的 bytes 未被换包，Golden 再验证结果。

## 端到端调用链或指令链

强 attestation 链是：

`capture_toolchain → ToolchainIdentity → ArtifactKey → ArtifactStore.get_or_build(GENERATED) → ArtifactRuntime.load → prepare_prebuilt → write_chip_binaries → get_or_build(BINARY_READY) → read_manifest → read_prebuilt → CoreCallable/ChipCallable → execute`。

pypto-lib 当前性能链则是：

`ci_perf.freeze → golden.run(compile_only=True) → _compile_and_assemble(build_output) → _setup_runtime_dir → CompiledProgram.from_dir → dispatch → raw-result.json`。

[`ci_perf.py`](https://github.com/hw-native-sys/pypto-lib/blob/6d3a8d3e88bae30a2ed02dcf0e262b7d13b17dd5/.github/scripts/ci_perf.py) 的 `prepared.json` 只写 `case_id/function/runtime_dir`；device job 转发 `PYPTO_SRC/PTO_ISA_COMMIT/PTOAS_ROOT`，setup action把版本打印进日志，但 `raw-result.json` 没有 `ArtifactKey`、outer manifest digest 或 loaded binary digests。代码能重放，证据却不能离线证明重放了哪份 bytes。

这里要区分“日志可追查”和“证据可验证”。日志中的五个版本值能帮助人工复现，但日志不参与 pair 的 canonical digest，也不能阻止同一路径在 prepare 与 device allocation 之间被替换。可验证 receipt 应在 prepare 结束时从已验证的 READY handle 生成，至少包含 schema、artifact key/spec、outer manifest digest、按 rank/chip 排序的 inner manifest digest、platform、runtime name/config；device worker 接收后重新验证，并把相同 receipt digest写入 terminal。coordinator 只接受 A/B 两侧以及所有 rank receipt 完全一致的 pair。

receipt 自己不复制 binary，也不重新定义真相源。它只引用 immutable manifest；manifest 缺失时 fail closed，report/index 丢失时可由 seal 和 manifest 重建。这样课程 112 的 `PairSeal` 仍是实验终态，artifact store 仍是 bytes 的权威来源，不会再出现第三份“看起来也像 manifest”的自定义 JSON。

## 具体 shape、Tile 和状态演算

对上述 `128×128 fp16` GEMM，source digest 固定 Python/IR；specialization 固定 `M=N=K=128`、tile `64×64`、layout 与 platform；toolchain digest 固定五组件，三者形成 `ArtifactKey=K`。

single-chip build 产生 orchestration bytes `O` 与去重后的 core bytes `B0/B1`：inner `binary_manifest.json` 保存三者的 SHA-256、size、`func_id/signature`、platform 与 runtime config；outer manifest 再哈所有 payload，并绑定 `K` 与 READY spec。

若 `B1` 只改 1 byte，outer manifest 先失败；即使没有 outer inventory，inner `_binary` 也会失败。若 bytes 未变但请求改为 `K=256`，specialization digest 和 slot 均改变，旧 artifact 不命中。若 shape 未变但 runtime/CANN 被同版本本地 patch，可识别的 content/build identity 会改变；证据无法完整识别则 persistent reuse bypass。

把状态逐步列出来更直观：

| 时刻 | 真实状态 | 可安全宣称的事实 | 不能宣称的事实 |
| --- | --- | --- | --- |
| T0 | 收集五组件，`runtime` checkout dirty | identity unavailable | “与上次 toolchain 相同” |
| T1 | clean toolchain 得到 key `K` | 这组输入有唯一 cache admission key | 已有可执行 binary |
| T2 | 生成 source/config，spec=`GENERATED` | 编译输入可重建 | 任一 NPU kernel 已完成编译 |
| T3 | `O/B0/B1` 写入 private tree，inner manifests 完整 | final bytes 在 private tree 内自洽 | crash 后一定可跨进程发现 |
| T4 | staging 校验、completion marker、rename、目录同步 | READY slot 是可恢复发布事实 | device 已加载或执行 |
| T5 | outer manifest、所有 child 和 inner digest 验证完 | callable 可以由这些 bytes 构造 | driver 没有转换/拒绝 binary |
| T6 | device dispatch + Golden + raw timing 成功 | 该 attempt 的正确性与性能 evidence 可进入 pair join | 另一个 rank/另一次 attempt 使用相同 bytes |

假设 8 rank 分布式运行，每个 rank 都有一个 child manifest。parent 的 `chips` 列表必须精确覆盖 8 个 child；7 个成功、1 个缺失不是“部分可用”，而是整个 distributed artifact 不可加载。性能实验也应把 `rank → child manifest digest` 放入 attempt terminal，coordinator 才能检查 A/B 两侧的 rank 集合和 binary 集合完全相等。

pair evidence 至少应引用 `artifact_key_digest`、`ready_spec_digest`、outer manifest digest、每个 chip 的 inner manifest digest和 `runtime_name/config`。raw binary 列表可由 manifest 重建，不必塞进 seal。

## 为什么这样设计及替代方案

只记 git SHA 与版本号很便宜，却抓不到 dirty tree、republished wheel、wrapper 或同版本 patch；只哈最终 binary 能做完整性检查，却不能安全决定 cache admission，也解释不了来源。当前“两层 identity”把来源和 payload 分开，是最小可辩护设计。

三种方案的边界如下：

| 方案 | admission 正确性 | 重放完整性 | 首次成本 | 适用场景 |
| --- | --- | --- | --- | --- |
| 版本/路径标签 | 弱：同名内容可变 | 弱：路径可被覆盖 | 最低 | 临时本地调试 |
| 只哈 final binary | 不能判断不同输入能否共享 | 强：可发现字节变化 | 中 | 外部已签名 binary 的消费端 |
| toolchain key + outer/inner manifest | 强：输入、阶段和 payload 分离 | 强：可定位到 chip/function/ABI | 最高，但可缓存 | 跨进程 JIT cache、CI gate、长期证据 |

“把所有源码和 sysroot 每次全哈一遍”也不是唯一实现。当前 build identity优先使用可靠 Build-ID、revision、wheel record 与被证明完整的内容清单；只有证据能覆盖真实选择路径时才走快路。速度优化必须保持一个原则：减少重复读取可以，省略会改变输出的输入不可以。

代价是首次 identity capture 和 payload hashing；收益是跨进程安全命中、compiler-free READY restore，以及损坏在构造 callable 前失败。进程内复用 verified inventory、同 bytes 去重和并发 build flight 都在压缩成本。一次性 build+run 用 `runtime_dir` 维护成本更低；若结果要成为可重放证据，就必须导出 receipt，不能要求审计者相信路径以后仍指向同一文件。

## 访存、计算、流水、并行和硬件约束

artifact hashing 是 host 文件 I/O，不进入 NPU pipeline，也不改变 Tile 的 GM 流量、Cube/Vector 并行度或 graphability。READY 复用减少的是重复编译与 host preparation，不是 kernel FLOP。

并发方面，`ArtifactStore.get_or_build` 先按 key/spec 做进程内 flight coalescing，再在 store 中以 key lock 复查；一个 writer 发布，其他调用者拿命中。发布失败不会删掉已完成 private tree，因此当前调用仍可执行，但它必须在 terminal 中标成 private/non-replayable，不能伪装成 durable READY。并发删除或 mutation 明确不受支持，故 GC 只能在没有 reader lease 的后续协议中进行；这与前面课程讨论的 reader frontier 一致。

资源占用也分三部分：identity capture 读取 toolchain；private build 暂时同时持有 source、中间物和 final bytes；publication staging 再短暂复制一份 payload。READY 后 `_prune_build_outputs` 删除 lock、cache 和 `.o/.so` sidecar，仅保留执行所需 source/config 与最终 binary；同一 chip 内相同 bytes 只保存一次。若磁盘不足导致 publication 失败，继续使用 private output 能保住本次正确性，却不能提供跨进程复现保证。

同步边界同样清楚：文件锁、rename 和 directory `fsync` 只保护 host artifact publication；它们不等待 device stream。`CoreCallable.build` 是“bytes 被 runtime 接受为 callable”的边界，kernel completion 则由具体 dispatch/runtime 同步承担。二者若混为一个 `loaded=true`，就可能在 device 仍运行时回收 binary 对应的 runtime 资源，或在 callable 构造失败后错误地产生性能样本。

当前代码事实止于“validated bytes 被传给 native callable 构造器”。这些 bytes 怎样进入 device text、driver 是否重写、firmware/driver 是否与 cohort manifest 一致，公开证据不足；声称“设备必然执行完全相同物理指令”属于推断。生产 attestation 仍需 driver/runtime build、device UUID/firmware 与 load result 等可验证 receipt。

从硬件映射角度只能作有限推断：orchestration binary 由 `ChipCallable` 消费，core binaries 按 `func_id` 构造成 `CoreCallable` children，因而 runtime 很可能以编排入口调度各 AIC/AIV kernel；但公开接口没有暴露 driver 分配地址、设备侧 code hash 或加载后重定位结果。文章因此把“manifest bytes 相同”与“设备物理映像相同”保持为两个命题，后者留给下一章通过 runtime/driver 证据验证。

## 测试证据与未覆盖风险

[`test_prebuilt_artifact.py`](https://github.com/hw-native-sys/pypto/blob/cdafbc1778eb1c0fa4bc7f84228471b31c4cbe58/tests/ut/runtime/test_prebuilt_artifact.py) 给出直接证据：`test_promote_all_children_and_restore_readonly` 在禁止 compiler/source 访问后仍能恢复 READY；`test_invalid_prebuilt_fails_before_any_callable` 篡改/删除 binary、伪造 bool size、路径逃逸和 symlink，并断言 callable 未构造；distributed 缺 child 会失败，并发 load 对每个 child 只编译一次，device failure 不会偷偷回退重编译。

[`test_build_identity.py`](https://github.com/hw-native-sys/pypto/blob/cdafbc1778eb1c0fa4bc7f84228471b31c4cbe58/tests/ut/jit/test_build_identity.py) 验证 selected tool、policy/epoch、loader path 与 PTOAS wheel metadata 变化会改变 identity；未知 launcher、dirty source、缺 CANN version 会失去 usable identity。相关实现由 [PR #2699](https://github.com/hw-native-sys/pypto/pull/2699)（[`eff7c7aa`](https://github.com/hw-native-sys/pypto/commit/eff7c7aa39d6dec27d24b8d0542c9dc29f10ef03)）和 [PR #2988](https://github.com/hw-native-sys/pypto/pull/2988)（[`c1771deb`](https://github.com/hw-native-sys/pypto/commit/c1771deb2b9903894428c0d5b4a3f4040e4b974f)）合入。

关联仓 [`tests/golden/test_runner.py`](https://github.com/hw-native-sys/pypto-lib/blob/6d3a8d3e88bae30a2ed02dcf0e262b7d13b17dd5/tests/golden/test_runner.py) 证明 `runtime_dir` 跳过 `ir.compile`，ABI shape/dtype/order mismatch 会在创建输入和 dispatch 前失败；但这些是 mock/CPU 边界测试，没有证明 CI 发布物携带 loaded-byte receipt。仍缺真机跨主机 copy digest、driver load receipt、多 rank 每 chip identity、runtime/firmware drift 和 crash replay 后 seal 重建测试。

建议的最小故障矩阵不是重新测试所有 kernel，而是固定一个小 binary：P0 原样跨进程 READY hit；P1 改一个 kernel byte；P2 删除一个 distributed child；P3 保持 binary 不变但改 specialization；P4 保持版本字符串不变但替换编译器或 runtime native module；P5 compile host 到 device host 复制后篡改；P6 callable 构造成功但 device admission 失败。P1–P5 必须在 launch 前 fail closed，P6 必须产生明确 load terminal，不能回退重编译后继续计时。

现有单元测试还没有覆盖三个组合不变量。第一，outer manifest 验证成功后到 callable 构造前若文件系统发生并发 mutation，代码依赖 published tree immutable；需要用受控 adversarial test 证明部署权限阻止写入。第二，多 rank receipt 必须按逻辑 rank canonical 排序，不能因 worker 完成顺序不同产生不同 pair digest。第三，cache key 命中、inner manifest 通过、Golden 正确三者必须同时成立；任何一个失败都不能留下 timing。只有把这三项放进同一真机 harness，artifact attestation 才真正进入性能 gate，而不是停留在 cache 自测。

还应增加一次完整 replay 验收：prepare 进程在主机甲编译并关闭，复制 READY tree 和 sealed receipt 到主机乙；主机乙以只读权限启动，不允许导入 compiler、不允许创建中间文件，先验证 toolchain compatibility 与全部 manifest，再构造 callable、完成一次 Golden 和若干 timing round。随后故意删除原始 Python source 与 build directory，确认重放只依赖声明的 READY payload；再分别替换 CANN runtime、改变 device allocation 和损坏一个 child，确认三种失败会落入不同 terminal。这个用例才能同时证明“内容可搬运”“依赖可解释”“错误可诊断”，也能防止测试只在同一进程的 page cache 和可写工作区里偶然通过。

## 与前后章节的连接

上一章的 `PairSeal` 解决“结果怎样成为 crash-safe 权威事实”；本章补上其 artifact parent：seal 应引用可验证 READY manifest，而不是易变 path。下一章继续向 device 侧推进，区分 host byte attestation 与实际 device admission。

## 本篇结论、知识债、三个理解检查问题和下一章

结论：`pypto` 已具备严格 build identity、双层 payload manifest 与 pre-callable 全量验证；缺口主要是 `pypto-lib` 性能证据链没有把这套 identity 输出到 pair seal，而不是“没有 binary cache”。

换成工程判据就是：只有当编译输入可识别、READY payload 可完整验证、实际消费 receipt 可随 terminal 发布时，这次性能数据才具备重放资格。任何一层只能提供路径、版本标签或人工日志，都应把结果降级为诊断数据，而不是进入自动回归门禁。

这也给下一章留下清晰的验证边界：本章证明 host 侧“准备并消费了哪些字节”，下一章再证明 device 侧“哪个设备、借助哪套 runtime/driver 接纳了这些字节”。

知识债：CI receipt schema、outer/inner manifest 的 canonical 引用、prepared bundle 跨主机校验、actual loaded device receipt、firmware/driver identity、multi-rank child coverage、READY 与 pair seal 联合 replay。

理解检查：

1. 为什么 `git SHA + PTOAS version` 不能替代 `ToolchainIdentity`？
2. outer manifest 已哈 binary，为什么 inner manifest 仍需 `func_id/signature/runtime_config`？
3. `runtime_dir` 的 ABI 校验通过后，为什么仍不能证明设备加载的是某个 digest 的 binary？

下一章：**NPU Load Receipt——Driver/Runtime/Firmware、Device UUID 与 Multi-rank Binary Admission**。

## 课程账本增量

- 新覆盖：`ToolchainInputs/ToolchainIdentity`、`ArtifactKey/ArtifactSpec`、`GENERATED → BINARY_READY`、outer inventory、inner binary manifest、`ArtifactRuntime.load/load_prebuilt`。
- 新确认不变量：五组件 identity 缺一则持久复用不可用；全部 child 先验证再构造 callable；版本证据不能替代内容；host byte attestation 不等于 device admission。
- 新发现缺口：pypto-lib `prepared.json/raw-result.json` 未发布 artifact key 与 loaded-binary receipt。
- 源码基线：pypto [`cdafbc17`](https://github.com/hw-native-sys/pypto/commit/cdafbc1778eb1c0fa4bc7f84228471b31c4cbe58)，pypto-lib [`6d3a8d3e`](https://github.com/hw-native-sys/pypto-lib/commit/6d3a8d3e88bae30a2ed02dcf0e262b7d13b17dd5)。
