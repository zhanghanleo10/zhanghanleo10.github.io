---
published: false
layout: post
title: "PTO 全栈课程（111）：NPU Cohort Seal——Manifest Join、Missing Telemetry 与 Pair-level Fail-closed"
description: "沿 pypto-lib 的 request.pt、outputs.pt、raw-result.json 与 CI 发布链，推导 AB/BA NPU benchmark 的 canonical manifest join、缺证据处理与 pair-level seal。"
date: 2026-11-29 09:15:00 +0800
categories: ["PTO 全栈课程"]
tags: [PTO, pypto-lib, NPU, Benchmark, Manifest, Fault Diagnosis]
reading_time: 25
mermaid: true
---

> 研究基线：`hw-native-sys/pypto-lib` 默认分支 [`1b3a89b3`](https://github.com/hw-native-sys/pypto-lib/commit/1b3a89b3b6073e783585edaf36af2243e2c3dd28)。相对课程 110 的 [`dcfa6d60`](https://github.com/hw-native-sys/pypto-lib/commit/dcfa6d601d91b1e4f0cb21b0183a8ea8462f0621) 前进 [9 个提交](https://github.com/hw-native-sys/pypto-lib/compare/dcfa6d601d91b1e4f0cb21b0183a8ea8462f0621...1b3a89b3b6073e783585edaf36af2243e2c3dd28)；新增内容主要是 DSpark proposal-first decode 与 Qwen kernel smoke，本文直接研究的 `run_device_tests.py`、`ci_device.py`、`ci_perf.py`、Golden runner 没有相关语义变化。

## 本篇在 PTO 课程路线中的位置

课程 109 已说明为什么 NPU 性能比较要用相邻 AB/BA pair；课程 110 又把 artifact、input/Golden、logical→physical rank map 与 before/after health 收进 canonical manifest。今天只闭合下一步：**两个单边 attempt 何时能 join 成一个可用于回归判断的 pair，证据缺失或进程中断时如何得到唯一、可重放的 seal。**

课程位置是：

`Golden correctness → raw rank grid → NpuCohortManifestV1 → AB/BA attempt → manifest join → pair-level seal → paired effect/CI`

本篇不新增 ISA 指令，也不提前进入 serving；它是在已经建立的 Tile/kernel 语义之上补齐真实设备性能证据的最终提交边界。

换句话说，本章研究的不是怎样让某个算子更快，而是怎样证明观察到的更快确实来自候选实现；没有这层证明，微秒级差值无法升级为可合入的工程结论。

## 前置知识

我们已经确认：ABI 相同不等于 loaded binary 相同；`TASK_DEVICE` 的临时物理编号不等于 stable device identity；warmup 不等于 clock/temperature/ECC/reset health 控制；raw `[round][rank][dispatch]` grid 才是可重算源证据。若这些身份或健康条件在 A/B 两侧不一致，差值可能来自 cohort 漂移，而不是 kernel 改动。

## 今日 1–2 个核心问题

1. A 与 B 的 manifest 应按哪些字段 join，哪些字段允许差异，哪些必须完全相等？
2. worker crash、after telemetry 缺失、partial raw grid 或重复提交时，pair 如何 fail-closed 并保持 crash replay 幂等？

二者是一条因果链：先定义 join identity，才能判断缺少的是哪一份证据，也才能发布唯一 seal。

## PTO 全栈中的位置

上游是 Python kernel/model entry、编译产物、TensorSpec、input/Golden 与 task-submit allocation；下游消费者是 Daily CI reducer、回归 gate 和人工性能诊断。seal 不执行 Tile 指令，它证明“这些 Tile/kernel 运行结果是否来自同一可比 cohort”。

```mermaid
flowchart TB
    A["Host prepare: compile + Golden"] --> B["request.pt"]
    B --> C["Allocated worker: load + dispatch"]
    C --> D["outputs.pt / raw-result.json"]
    D --> E["Attempt manifest + before/after health"]
    E --> F{"A/B canonical join"}
    F -->|"complete + compatible"| G["SEALED pair"]
    F -->|"missing/conflict"| H["INVALID pair"]
    G --> I["paired effect + CI"]
```

当前代码已实现 A→D 与部分 correctness/timing gate；E→I 是本文基于现有边界提出的协议，不是已合入类型。

## 概念和精确语义

定义单边 attempt：

\[
Attempt=(Identity,\ Evidence,\ Terminal)
\]

`Identity` 至少包含 schema/policy version、case/argv、candidate role、source commit、toolchain/runtime/backend、ABI digest、loaded artifact digest、input/Golden/comparator digest、sampling/metric/aggregation、rank→stable-device map 与 allocation ID。A/B 允许差异的字段只能由 experiment spec 白名单声明，例如 candidate artifact/source；其余字段必须 canonical-equal。

`Evidence` 包含 before/after health snapshot、correctness verdict、raw rank grid、日志引用与各文件 digest。`Terminal` 只能是 `COMPLETE`、`FAILED` 或由 coordinator 在 deadline 后合成的 `MISSING`。进程退出码、task-submit timeout 是 observer evidence，不能替 worker 编造 `COMPLETE`。

pair join 的前置条件：

- experiment/case/pair/block 与 position identity 一致；
- role 恰好是一 A 一 B，AB/BA position 不重复；
- 非白名单 identity 字段完全相等；
- 两侧均有完整 before/after snapshot、correctness PASS 和完整 raw grid；
- health policy 对两侧都给 VALID；
- 每侧 terminal、manifest 与 evidence digest 自洽。

后置条件只有两种：`SEALED` 才产生 paired effect；其他情况统一 `INVALID`，不输出性能改善/回退数字。非法组合包括：A 与 B 位于不同 allocation 且没有 stable device identity、任一 after snapshot 缺失、rank map 置换、artifact digest 未封存、重复 role、raw rank/round/dispatch 缺失、同 identity 不同 digest。

## 真实文件、类型、API 或指令逐段解读

### 1. `run_device_tests.py`：已有 case 终态，但不是 cohort seal

[`run_case`](https://github.com/hw-native-sys/pypto-lib/blob/1b3a89b3b6073e783585edaf36af2243e2c3dd28/.github/scripts/run_device_tests.py) 为每个 entry 创建私有 `PYPTO_PROG_BUILD_DIR`，整条 host prepare、排队和 device execution 由 `timeout -k 10s 4500s` 包住。`main` 先把所有 case 写成 `missing`，future 完成后改成 `pass/fail`；`write_results` 使用临时文件再 `replace` 更新 `results.tsv`。

这已经具备两个重要原语：expected case set 在开始前固定；snapshot 原子可见。但 `missing/pass/fail` 只表达 entry 结果，不绑定 artifact、device、health 或 raw evidence digest，也没有 baseline/candidate pair identity。进程在更新后、日志复制前崩溃时，`pass` 不能证明 pair 所需证据已经 durable。

### 2. `ci_device.py`：request/output 生命周期有边界，但 output 未封存

[`submit_dispatch`](https://github.com/hw-native-sys/pypto-lib/blob/1b3a89b3b6073e783585edaf36af2243e2c3dd28/.github/scripts/ci_device.py) 把 `work_dir`、TensorSpec 派生的 name/shape/dtype/resident、initial tensor、run options、distributed config 与窗口源写进 `request.pt`；随后 task-submit 获取 allocation。

allocated worker 的 [`execute`](https://github.com/hw-native-sys/pypto-lib/blob/1b3a89b3b6073e783585edaf36af2243e2c3dd28/.github/scripts/ci_device.py) 校验 device 数量、唯一性和非负性，把 logical rank 映射到 `TASK_DEVICE` physical ID，reload compiled directory，再用 `_validate_compiled_spec_abi` 检查 name/order/kind/shape/dtype/direction。dispatch 完成后把 output tensors 写成 `outputs.pt`，host 侧必须成功 load 并 copy 回原 entry，Golden 才能最终验证。

关键限制：`torch.save(outputs.pt)` 不是 pair seal；临时目录退出后文件消失，且当前 payload 没有 stable device identity、before/after health、loaded-file census 或 canonical digest。ABI 校验保证“调用形状合法”，不证明 worker 加载的 bytes 与 manifest 相同。

### 3. `ci_perf.py`：raw evidence 会 fail-closed，但发布仍是单 case

[`make_capture`](https://github.com/hw-native-sys/pypto-lib/blob/1b3a89b3b6073e783585edaf36af2243e2c3dd28/.github/scripts/ci_perf.py) 验证实际 device list 等于 allocation，运行 Golden；只有 correctness PASS 才把 `BenchmarkStats` 序列化为 `raw-result.json`。`benchmark_payload` 保留 rounds、warmup、flattened/unstable/all-zero 标记，以及 Effective/AICore wall/device wall 三组 `[round][rank][dispatch]` samples。

`checked_benchmark` 与 `rank_median` 已经拒绝 rounds/warmup 不符、flattened、unstable、all-zero、缺 rank、缺 dispatch、非 finite/非正 timing。这是 timing evidence 的 fail-closed 实现。可是 [`run_ci`](https://github.com/hw-native-sys/pypto-lib/blob/1b3a89b3b6073e783585edaf36af2243e2c3dd28/.github/scripts/ci_perf.py) 仍逐 case 读取 raw result，立刻计算单侧 median，再复制日志和 JSON；没有 A/B join、health join、canonical manifest 或 atomic pair publication。

相关合入 [PR #1992](https://github.com/hw-native-sys/pypto-lib/pull/1992) 的目标是把 host compile/Golden 与 allocation 解耦并验证真实 device outputs。它提供了本章需要的生命周期边界，但 PR 没有声称实现 cohort seal。

## 对象/Tile/Buffer/IR 生命周期

本篇追踪一个实际 object chain：

1. host 创建 compiled work dir、TensorSpec 与 tensors；
2. `request.pt` 冻结 dispatch 输入；
3. worker reload artifact，把 logical rank 映射 physical device；
4. TensorSpec 重建 device/host buffers，ABI 校验后执行；
5. output buffer readback 为 `outputs.pt`；
6. host copy 回原 tensors，Golden comparator 消费；
7. benchmark 产生 `BenchmarkStats`；
8. `raw-result.json` 被 CI reducer 消费并复制到 artifact；
9. 临时 request/output 与 allocation 生命周期结束。

当前第 8 步只发布单 case evidence。建议在第 2、4、6、8 步各计算不可变 digest，after health 完成后生成 `AttemptTerminal`；pair coordinator 只消费 terminal 引用，不重新解释临时文件。Tile 与 device buffer 在 worker 退出时失效，seal 保存的是 identity/evidence digest，不保存可复用 device address。

## 端到端调用链或指令链

```mermaid
stateDiagram-v2
    [*] --> EXPECTED
    EXPECTED --> RUNNING: request accepted
    RUNNING --> COMPLETE: output + Golden + raw + after health
    RUNNING --> FAILED: explicit error
    RUNNING --> MISSING: deadline, no terminal
    COMPLETE --> JOINED: compatible peer complete
    COMPLETE --> INVALID: peer missing or identity conflict
    FAILED --> INVALID
    MISSING --> INVALID
    JOINED --> SEALED: atomic canonical publish
    SEALED --> [*]
```

状态必须单向。deadline 后收到的 late `COMPLETE` 只能作为诊断 evidence；不能把已发布的 `INVALID` 原地翻成 `SEALED`。重试必须新建 attempt ID。相同 identity + 相同 digest 是幂等 duplicate；相同 identity + 不同 digest 是 conflict，必须 quarantine，而不是 last-writer-wins。

### Canonical join 的逐字段算法

coordinator 不能直接比较两个 JSON 文件的全文，因为 A/B 的 role、source commit 和 candidate artifact 本来就可能不同。更安全的做法是把 schema 拆成三个 projection：

1. `join_key`：experiment、case、pair/block、position policy、platform、sampling 与 comparator policy，用来找到“应该互为 peer”的两侧；
2. `cohort_key`：allocation、stable device map、firmware/runtime/toolchain、input/Golden、shape/dtype/layout、metric/aggregation 与 health policy，要求 canonical-equal；
3. `variant_key`：role、source commit、loaded artifact digest，只允许按 experiment spec 声明的字段不同。

join 时先验证 schema/version，再按 `join_key` 取 expected roles；然后将两侧 `cohort_key` 做 canonical serialization，拒绝缺字段、额外未知字段、NaN/Infinity、重复 map key 与非规范 number encoding。接着验证 `variant_key` 的差异集合恰好是 allowlist 的子集：allowlist 允许 candidate binary 不同，不代表任何 binary 都可接受；两侧仍必须分别与 experiment spec 中预先登记的 expected digest 一致。最后才验证 evidence digest、terminal 与 health verdict。

这一顺序很重要。若先读取 raw samples 再校验 identity，reducer 可能已经把不可比较数据带入统计缓存；即使随后报错，也很难证明中间结果没有泄漏到 report。推荐接口是纯函数 `join(left_terminal, right_terminal, experiment_spec) -> PairVerdict`：输入只含 immutable terminal 与 content-addressed refs，输出是 canonical `SEALED/INVALID`，不访问 device、不重新打开临时 build tree，也不修改单边 attempt。

### Terminal 的所有权与 first cause

worker 只对自己完成的事实负责：artifact 已加载、before health 已取、Golden/benchmark 已完成、after health 已取且 evidence 已落盘后，才能发布 `COMPLETE`。显式 Python/runtime/device error 发布 `FAILED`，同时保存 first cause 与最后一个完成阶段。worker 被 SIGKILL、task-submit 失联或 coordinator 自己重启时，worker没有机会发布 terminal；只有持有 expected set 和 deadline 的 coordinator 能合成 `MISSING`。

cleanup error 不能覆盖 first cause。例如 kernel correctness 已失败，随后 after telemetry 查询也失败，terminal 应记录 primary=`CORRECTNESS_FAILED`、secondary=`AFTER_HEALTH_UNAVAILABLE`，pair 仍为 `INVALID`。反过来，kernel correctness 与 raw grid 都成功、唯独 after health 查询超时，也不能把它写成 `COMPLETE with warning`：health 是课程 110 定义的 mandatory evidence，缺失本身就是不可比。

## 具体 shape、Tile 和状态演算

沿课程 109/110 的真实 case `dsv4.1-flash-decode-moe-ep8-b64-eplb`：

- platform A5，8 cards，384 active tokens；
- EP=8，96 experts，12 experts/rank；
- router score 的有效 shape 是 `[384,96]`，Tile envelope 为 `[384,128]`；
- baseline A 与 candidate B 各运行一个 position，raw evidence 为 `round × 8 ranks × dispatches`。

假设 AB block：

| attempt | loaded artifact | rank map | before/after health | raw grid | terminal |
| --- | --- | --- | --- | --- | --- |
| A0 | digest `a7…` | 0→4,…,7→3 | complete/complete | 100×8，完整 | COMPLETE |
| B0 | digest `b2…` | 0→4,…,7→3 | complete/**missing rank 6** | 100×8，完整 | COMPLETE |
| A1 | digest `a7…` | 同 allocation | complete/complete | 100×8，完整 | COMPLETE |
| B1 | digest `b2…` | 同 allocation | complete/complete | 99×8 | FAILED |

B0 即使 output 与 timing 完整，也因 after health 缺 rank 6 而不能判断设备是否 reset、ECC counter 是否变化；B1 缺一 round。两个 pair 都必须 `INVALID`，不能拿 A0-B0 或 A1-B1 计算 effect，更不能把 B0 的 health 与 B1 的 raw grid 拼接。下一次 retry 使用 A2/B2 新 identity，从头取得同一 allocation/cohort 的完整证据。

如果 A0 terminal 已 durable、B0 worker 被 SIGKILL，coordinator 等到 deadline 后给 B0 合成 `MISSING`，pair seal 记录 expected/observed roles、exit observer evidence、missing evidence keys 与无 effect。这样 CI 能稳定解释失败，而不是留下没有上下文的“raw-result.json not found”。

### Crash point 演算

设单边 attempt 的发布序列为：写 evidence blobs → fsync blobs → 写 canonical terminal temp → fsync temp → atomic rename → fsync parent directory。pair coordinator 在两个 terminal 都可见后执行同样的 seal 发布。不同 crash point 的恢复语义如下：

| crash point | 重启后可见状态 | 正确动作 |
| --- | --- | --- |
| request 已写、worker 未启动 | 无 terminal | deadline 后合成 MISSING |
| raw/health blob 部分写入 | orphan evidence | 不参与 join，按 retention policy 回收 |
| terminal temp 已 fsync、未 rename | 无已提交 terminal | 丢弃/校验 temp，attempt 不算 COMPLETE |
| terminal rename 后、pair seal 前 | 单边 COMPLETE 可重放 | coordinator 重新 join，不重跑已封存侧 |
| pair seal rename 后、report 前 | SEALED/INVALID 已确定 | 只重建 derived report，不重跑 NPU |

atomic rename 只保证可见性切换，不自动保证断电 durability，所以 temp 与 parent directory 都要按目标文件系统语义处理。当前 `results.tsv` 已采用 temp+replace，但没有 fsync、digest 或 per-attempt immutable record；它适合 CI 进度快照，不足以承担 cohort seal。

重复提交也必须在发布层解决。若 coordinator 首次收到 B0 terminal 后崩溃，重启又收到同一 terminal：identity 与 digest 相同则返回原 ACK；若相同 identity 对应不同 digest，说明 worker 重用了 attempt ID 或 evidence 被改写，必须生成 `CONFLICT` 并隔离整个 pair。不能按 mtime、到达顺序或“最后一次更完整”覆盖。

## 为什么这样设计及替代方案

**只看退出码和 median** 成本最低，但无法发现 artifact/device/health 身份漂移，容易把环境变化误判成性能收益。

**缺什么就丢什么** 会产生选择偏差：慢、热、发生 reset 的 attempt 更容易缺 telemetry；只保留完整单边样本会系统性美化结果。pair 是最小统计单位，任一侧无效必须整 pair 无效。

**允许跨 attempt 拼证据** 看似节省 NPU 时间，却破坏因果同一性。input、artifact、allocation、clock/temperature 与 raw grid 必须来自同一次 attempt；digest 只能证明内容相同，不能证明运行时 cohort 相同。

推荐的 canonical seal 将 identity、evidence refs、verdict 三层分离。它增加 hash、schema 与存储维护成本，但 hash/telemetry 均在 timed region 外，不污染 kernel latency；raw evidence仍保留，可在聚合策略变化后重算。

与“把所有内容塞进一个巨大JSON”相比，content-addressed refs还有两个维护优势。第一，A/B共享的input、Golden、policy与toolchain对象只存一次，seal只引用digest，避免每个pair复制大tensor元数据；第二，审计者可独立验证某个blob，不必信任reducer生成的摘要。代价是垃圾回收必须以immutable seals为根做reachability，不能按临时目录mtime直接删除。任何被terminal引用但尚未被pair seal引用的blob，都要至少保留到attempt deadline、late-terminal窗口和重试决策结束。

pair verdict也不应只用布尔值。建议区分`SEALED`、`INVALID_MISSING`、`INVALID_FAILED`、`INVALID_HEALTH`、`INVALID_IDENTITY`与`CONFLICT`，但所有非`SEALED`状态都共享一个统计不变量：effect、置信区间与pass/regression结论字段必须缺省。细分reason是为了诊断和重试策略，不是为了允许某些失败继续进入性能汇总。比如telemetry adapter暂不支持某字段，应在experiment开始前由policy显式降级mandatory set；运行中突然unsupported则仍是identity/policy冲突。

最后，seal的消费者也必须校验schema和digest，不能因为文件名位于`published/`就默认可信。`report.md`只是derived view：丢失可重建，内容与seal冲突时以seal为准。CI gate应遍历预先声明的expected pair set；未出现的pair由coordinator生成`MISSING`记录，而不是简单从表格中消失。这样“没有结果”成为可查询状态，不会被误读为“没有回退”。

## 访存、计算、流水、并行和硬件约束

seal 不改变 kernel 的 GM→片上 buffer→compute→GM 数据流，也不改变 `[384,128]` Tile envelope、EP 并行度或 dispatch 数。额外成本来自 host hashing、telemetry 查询与 durable publish，必须置于 timed rounds 外。

并行 CI 中 host compile、Golden、inflight tensors 与 allocation 各有限流 slot；attempt identity 必须在并发开始前固定，不能用完成顺序编号。multi-card health snapshot 必须覆盖同一 rank map，任一 rank timeout 都使 snapshot incomplete。硬件阈值必须由 platform/firmware policy 校准；公开代码未提供通用温度/频率/ECC 阈值，本文不臆造。

对访存量而言，直接 hash 数 GB resident weights 会引入额外 host I/O，不能在每个 timed round 重扫。可在 build/prepare 阶段生成 content-addressed manifest：逐文件流式 hash，worker reload 后只对实际 loaded-file census 与预登记 digest 做核对。input/Golden tensor 同理，digest 还要绑定 shape、dtype、stride 与 endian；仅 hash contiguous bytes 会把不同 view 误认为同一语义对象。

对多卡并行而言，raw grid 的 rank key必须与 stable device map一起封存。`rank 3` 只是 distributed role；allocation 重排后它可能落到另一张卡。若没有 stable serial/topology API，只能把结论限定为“同一 allocation 内有效”，不能把 A/B 分配到两个独立 allocation 再声称硬件 cohort相同。若一张卡在 B 后发生 reset，哪怕计时更快，pair也应无效，因为 reset可能改变频率、cache/TLB状态和runtime context。

对流水而言，before snapshot 必须发生在 warmup 前，after snapshot发生在最后一次 measured dispatch 与必要 device synchronize 之后；两者都在 timed region 外。snapshot 查询本身也需 deadline和per-rank status，否则一个 telemetry hang 会让整个 CI 无限等待。查询失败不应降级为零值：零 ECC counter与“无法读取 ECC counter”具有完全不同的证据含义。

## 测试证据与未覆盖风险

当前直接测试证据集中在 [`tests/golden/test_runner.py`](https://github.com/hw-native-sys/pypto-lib/blob/1b3a89b3b6073e783585edaf36af2243e2c3dd28/tests/golden/test_runner.py)：

- runtime-dir/ABI tests 验证 mismatch 在 input/dispatch 前失败；
- `TestBenchReports` 用两 rank、两 round 的 fake stats 验证 raw samples 按 rank 完整输出；
- rank 10 每轮两个 dispatch 的 AICore wall 总和为 40/46，rank 11 为 80/90；headline median=85，rank10 median=43，证明 raw 结构与聚合语义不同；
- tests 还覆盖 resident benchmark、persistent windows 与 output readback。

当前 code search 未发现 `run_device_tests.py`、`ci_device.py`、`ci_perf.py` 的直接 unit tests。更没有 manifest join、after telemetry partial failure、worker crash before/after terminal、duplicate/conflict、atomic publish crash points、late completion、pair retry 或 stable device replacement 测试。这些是本章最重要的覆盖缺口。

应补最小测试矩阵：canonical key order/NaN拒绝；允许字段白名单；A/B role重复；health缺一rank；raw缺一round/dispatch；worker exit无terminal→MISSING；相同 digest duplicate；不同 digest conflict；seal publish前后 crash replay。真实 NPU tier再覆盖 telemetry权限不足、查询超时、device reset与rank permutation。

这些测试应分三层，避免把协议错误都推给昂贵的真机任务。第一层是纯 CPU property/unit tests：随机打乱 JSON key 顺序仍得到同一 digest；改变任一 cohort 字段必然拒绝 join；只改变 allowlist 内的 candidate artifact仍需匹配 expected digest；任意 mandatory evidence删除都不能得到 `SEALED`。第二层是 filesystem crash tests：在 blob、terminal temp、rename、directory fsync、pair seal与report各点注入进程退出，重启 scanner 必须得到唯一 verdict，且 derived report 可由 seals 完全重建。第三层才是真机 fault injection：kill allocated worker、让单 rank telemetry timeout、在 measured rounds 中断 device、模拟 rank map permutation与 reset counter 增量。

对现有测试的输入与不变量也应精确理解。`TestBenchReports` 的 fake stats 不是性能基准，而是在 CPU-only job 中模拟 runtime trace：两轮里 rank 10 有两个 dispatch，rank 11 有一个 dispatch，验证 reporter先在 rank/round 内合并 dispatch，再生成 headline与raw lines。它证明“raw结构足以重算聚合量”，不证明 `raw-result.json` 已持久化、allocation身份正确或worker crash可恢复。runtime-dir/ABI tests 则证明 mismatch在dispatch前失败，但没有改变 binary bytes来验证loaded artifact digest。

建议的 protocol fixture 可以固定一个极小 case：2 ranks、2 rounds、每 rank 1 dispatch，A samples为 `[10,11]`/`[12,13]`，B samples为 `[9,10]`/`[11,12]`。完整 evidence下 seal给出 paired effect；删除B的rank1 after snapshot后必须变为 `INVALID_MISSING_EVIDENCE`且 effect字段缺省；把B terminal重放一次保持同seal digest；再以相同attempt ID提交不同raw digest则变为 conflict。这样同时验证identity、evidence与terminal三层，而不依赖真实NPU波动。

仍未覆盖的风险包括：远端object store只有eventual consistency时，terminal可见早于blob；大文件streaming hash中途失败留下错误census；toolchain生成非确定性binary但语义等价；telemetry counter在进程级而非device级；firmware升级改变字段单位；coordinator时钟跳变导致deadline错误。协议应使用monotonic clock计算等待、wall clock仅作审计，并把telemetry schema/unit/scope写入policy version。

## 与前后章节的连接

课程 110 定义 manifest 的内容，本篇定义 manifest 的事务边界：什么时候两侧 evidence 能 join、什么时候必须拒绝。它也把课程 109 的 AB/BA 从统计公式推进到 crash-safe evidence protocol。下一章将把 seal 落到 **NPU Cohort Replay**：atomic attempt/pair publication、WAL/manifest index 与 coordinator crash 后的幂等恢复。

## 本篇结论、知识债、三个理解检查问题和下一章

结论：

1. 当前 `pypto-lib` 已有 request/output、Golden、raw grid 与单 case fail-closed，但没有 pair-level canonical seal。
2. A/B join 必须是字段级 allowlist：candidate artifact 可按实验定义变化，其余 identity 默认完全相等。
3. missing telemetry、worker crash、partial grid 或 identity conflict 都会使整 pair 无效；失败 pair 不产生 effect。
4. terminal 与 seal 不可原地改写；retry 新建 attempt，duplicate 幂等、conflict 隔离。

知识债：telemetry adapter 与平台校准 policy；loaded-file census；stable device identity；canonical JSON/digest；attempt/pair atomic writer；coordinator deadline；late terminal store；WAL/index 与真机 crash injection。

理解检查：

1. 为什么 B 侧 timing 完整但 after health 缺一 rank 时，不能只丢 health 字段继续比较？
2. ABI digest 相同而 loaded artifact digest 不同，pair 是否可 join？为什么？
3. A0 的 health 能否与同 artifact 的 A1 raw grid 拼成一个 attempt？缺失的因果前提是什么？

下一章：**NPU Cohort Replay——Atomic Pair Publication、WAL 与 Coordinator Crash Recovery。**

## 课程账本增量

- 课程 111 补齐 `request.pt → outputs.pt → Golden → BenchmarkStats → raw-result.json → pair seal` 的对象生命周期。
- 新确认 pair-level fail-closed、deadline 合成 MISSING、duplicate/conflict 与 immutable seal 不变量。
- 当前事实限定为单 case 发布链；`NpuAttemptTerminal/NpuCohortSeal` 是建议协议，不是已合入 API。
- 所选仓库仅 `hw-native-sys/pypto-lib`；其余仓库无能闭合本章 join/terminal 因果链的直接实现。

