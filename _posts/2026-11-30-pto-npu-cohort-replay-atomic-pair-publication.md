---
published: false
layout: post
title: "PTO 全栈课程（112）：NPU Cohort Replay——Atomic Pair Publication、WAL 与 Crash Recovery"
description: "沿 pypto-lib 的 results.tsv、raw-result.json 与 atomic JSON helper，拆解 pair seal 的线性化点、WAL 所有权、可重建索引及 coordinator 崩溃恢复。"
date: 2026-11-30 09:15:00 +0800
categories: ["PTO 全栈课程"]
tags: [PTO, pypto-lib, NPU, Benchmark, WAL, Crash Recovery]
reading_time: 26
mermaid: true
---

> 研究基线：`hw-native-sys/pypto-lib` 默认分支 [`395d61ce`](https://github.com/hw-native-sys/pypto-lib/commit/395d61ce8b2e55811d2a995877c17a3a155735a8)。相对课程 111 的 [`1b3a89b3`](https://github.com/hw-native-sys/pypto-lib/commit/1b3a89b3b6073e783585edaf36af2243e2c3dd28) 前进 [3 个提交](https://github.com/hw-native-sys/pypto-lib/compare/1b3a89b3b6073e783585edaf36af2243e2c3dd28...395d61ce8b2e55811d2a995877c17a3a155735a8)。这三次合入调整 V4.1 Engram、Flash/SwiGLU/SWA 与 projection/prefill scratch；直接研究的 CI 发布脚本未变，`golden/runner.py` 与测试则按最新版本重新核对。

## 本篇在 PTO 课程路线中的位置

课程 110 固定了 artifact、input/Golden、device map 与 health 的 canonical manifest；课程 111 又规定 A/B join、worker terminal、coordinator `MISSING` 和 pair-level fail-closed。今天只闭合一个问题：**证据已经齐全时，怎样把唯一 `PairSeal` 变成可恢复的事实；coordinator 在任一写入边界崩溃后，怎样判断重算、重发还是隔离。**

课程位置是：

`canonical manifest → attempt intent → immutable terminals → pair seal → derived index → crash replay`

本篇不新增 ISA 指令。它把 Tile/kernel 的输出、Golden 和 raw timing 变成可审计的运行事实，是从 ISA/模型实现走向可靠 CI gate 的最后一段证据生命周期。

## 前置知识

上一章确认 pair 才是最小统计单位：A 或 B 任一侧缺 health、correctness、raw rank grid 或合法 terminal，整 pair 都不能产生 effect/CI。attempt 间也不能拼接证据；相同 identity+相同 digest 是幂等 duplicate，相同 identity+不同 digest 是 conflict。

因此 crash recovery 不能以“文件看起来存在”为充分条件。它必须回答三件事：expected set 是否在运行前已持久化；哪些 terminal 已达到线性化点；pair seal 是否已经原子且持久地发布。

## 今日 1–2 个核心问题

1. 当前 `results.tsv`、`raw-result.json`、`report.md` 分别提供了哪一级原子性，为什么它们都不是 pair transaction？
2. 最小可辩护的恢复协议是什么：哪些记录必须进入 WAL，seal 的线性化点在哪里，index 为什么只能是 derived view？

第二问依赖第一问；只有准确识别当前写入边界，才能避免把“rename 原子可见”误写成“整 pair crash durable”。

## PTO 全栈中的位置

上游是 `TensorSpec → compile/runtime artifact → request.pt → device dispatch → outputs.pt/Golden → raw rank grid → NpuAttemptTerminal`；下游是 Daily CI report、回归 gate 与人工诊断。replay 层不改变 shape、dtype、layout 或 kernel 执行，只决定哪些证据可升级为可比较结论。

```mermaid
flowchart TB
    A["run_case: compile + dispatch + Golden"] --> B["raw-result.json / case terminal"]
    B --> C["published case artifacts"]
    C --> D["A/B terminal join"]
    D --> E["immutable PairSeal"]
    E --> F["derived report / index"]
    B -. "current scripts publish files separately" .-> F
```

实线 D→F 是本文建议的可靠层次；当前代码实现了 A→C 和单 case report，但没有 `NpuAttemptTerminal`、`PairSeal`、WAL 或 replay coordinator。

## 概念和精确语义

先区分三个性质：

- **atomic visibility**：读者只看见旧文件或新文件，不看见半个文件；same-filesystem `replace` 通常解决这一点。
- **durability**：进程或机器崩溃后，新内容与目录项仍可恢复；通常需要 file `fsync`，发布后还要 parent-directory `fsync`。
- **transactional completeness**：A terminal、B terminal、health、raw evidence 与 pair verdict属于同一 identity，缺一项不能发布成功结论；单文件 rename 本身不能跨多个文件提供它。

建议的权威对象只有三种：

1. `AttemptIntent`：运行前固定 pair/attempt identity、expected roles/ranks、manifest digest、deadline 与 policy version。它必须先 durable，coordinator 重启后才知道应该等待谁、何时合成 `MISSING`。
2. `AttemptTerminal`：A/B worker 或 coordinator 生成的不可变终态，内容引用 evidence digests；同 key 同 digest 幂等，不同 digest 进入 quarantine。
3. `PairSeal`：对 intent、两个 terminal、join verdict、paired statistic policy 与所有 evidence digests 的 canonical 引用。它是 pair 结论的唯一权威。

`report.md`、`results.tsv` 和 `index.json` 都只是由 seals 重建的 view。删掉 view 不应改变任何 verdict。

把接口收紧后，`PairSeal` 至少应包含下表字段。这里列的是语义要求，不是当前仓库已经存在的 Python 类型：

| 字段 | 输入/所有权 | 前置条件 | 后置条件或失败方式 |
| --- | --- | --- | --- |
| `pair_id/attempt_id` | experiment coordinator | canonical、不可复用 | 同 key 不同 digest 必须 conflict |
| `expected_terminal_keys` | durable intent | dispatch 前冻结 | replay 可精确合成 `MISSING` |
| `manifest_digest` | host prepare | 覆盖 allowlist 后的完整 identity | A/B 非白名单字段不同则 INVALID |
| `terminal_refs` | worker/coordinator | role、rank、attempt 全部匹配 | 引用缺失、越界或重复 role 时拒绝 seal |
| `evidence_refs` | terminal 间接引用 | digest、size、schema、shape 完整 | 文件存在但 digest 不符仍是 corruption |
| `verdict/statistic` | pair coordinator | 仅两侧 COMPLETE+VALID 才可计算 effect | INVALID seal 必须省略 effect/CI |
| `seal_digest` | canonical serializer | 禁止 NaN、非确定 map 顺序和本地绝对路径 | 同一证据在任意 coordinator 上得到同 bytes |

canonical serialization 是这里的隐性硬约束。JSON object 必须固定 key order、数值表示和 UTF-8 编码；时间戳、临时目录、进程号不能进入 identity digest。浮点 raw samples 可以作为 evidence blob 原样哈希，但统计值应注明算法与版本，避免 Python/NumPy 升级后“相同样本、不同 seal”。device ID 也要分层：allocation 内临时 physical ID 属于运行证据，stable serial/topology identity 才能用于跨 allocation cohort 比较。

合法性同样需要负面定义。A/B role 相同、expected rank set 不同、round 数不足、after health 早于最后 synchronize、terminal 引用另一个 attempt、或者 seal 中出现未被 comparator policy接受的 dtype/layout变化，都不是“尽量比较”的场景，而是直接 INVALID。PairSeal 的任务不是提高通过率，而是把不能比较的事实稳定保存下来。

## 真实文件、类型、API 或指令逐段解读

[`run_device_tests.py::main`](https://github.com/hw-native-sys/pypto-lib/blob/395d61ce8b2e55811d2a995877c17a3a155735a8/.github/scripts/run_device_tests.py) 先把每个 `FILES` 条目标为 `missing`，立即写 `results.tsv`；并行 future 每完成一个，再将该 case 改成 `pass/fail` 并重写全表。`write_results` 使用固定 `results.tmp`，`write_text` 后 `replace(results.tsv)`。因为所有调用都在 main thread，当前单进程内没有 writer race；它也保留 manifest 的原始 case 顺序，这是 [PR #1992](https://github.com/hw-native-sys/pypto-lib/pull/1992) 的明确目标。

但它没有 file `fsync`、directory `fsync`、schema/digest 或启动 replay。coordinator 重启会重新初始化全体为 `missing`，而不是恢复已完成 terminal。固定 `.tmp` 在多个同目录 job 并发时也没有 identity 隔离。因此它是**进度快照**，不是 WAL。

[`ci_perf.py::make_capture/run_ci`](https://github.com/hw-native-sys/pypto-lib/blob/395d61ce8b2e55811d2a995877c17a3a155735a8/.github/scripts/ci_perf.py) 的链更长：`golden.run` 成功后用 `write_json` 直接写 `raw-result.json`；coordinator 校验 correctness、rounds/warmup、rank grid 和 timing，再逐个 `copyfile` 到 `published/<case>`，最后直接重写 `report.md`。这个顺序保证“先校验，再进入 headline”，也保留了 [PR #1715](https://github.com/hw-native-sys/pypto-lib/pull/1715) 的 incomplete-rank fail-closed；[PR #1982](https://github.com/hw-native-sys/pypto-lib/pull/1982) 又保留 raw Device/AICore wall evidence。但 crash 可发生在 raw JSON 半写、复制到一半或 report 已更新而证据未齐的任一点。

仓内已有更强的局部原语：[`test_paged_attention_pypto.py::_write_json_atomic`](https://github.com/hw-native-sys/pypto-lib/blob/395d61ce8b2e55811d2a995877c17a3a155735a8/models/qwen3_14b/test_paged_attention_pypto.py) 在目标目录创建唯一临时文件，`json.dump(sort_keys=True) → flush → fsync → replace`。它比两个 CI writer 强：内容可 canonicalize、临时名不冲突、文件内容已落盘。但它仍未 `fsync` parent directory，也只原子发布一个 JSON，不能自行组成 A/B pair transaction。

## 对象/Tile/Buffer/IR 生命周期

本章追踪的是 `PairSeal` 的建议生命周期，但每一步都锚定现有对象：

1. host 从 manifest、TensorSpec、compiled ABI、input/Golden 与 device allocation 生成 `AttemptIntent`；**在任何设备 dispatch 前** durable publish。
2. A/B 分别经历 request 重建、device buffers 创建、kernel dispatch、output readback、Golden 与 raw grid 校验；worker只发布自己的 terminal。
3. coordinator 持有 expected set 和 deadline。进程退出但无 terminal时，它依据 durable intent合成 `MISSING`；没有 intent则无权猜 expected set。
4. join 成功或 fail-closed 后，coordinator canonical serialize `PairSeal`，写 same-dir temp、file fsync、atomic replace、directory fsync。到这一步 seal 才可作为 crash-durable 事实。
5. report/index 读取 seal 更新；若崩溃，重扫 immutable seal 即可重建。terminal 和 seal 不原地修改，retry 使用新的 attempt identity。

Tile、GM/UB buffer 与 runtime handle 在 worker 结束时失效；seal只持有 content digests 和 durable evidence URI，绝不能持有进程内 tensor pointer、临时 build path 或 physical device handle。

## 端到端调用链或指令链

最小协议不是“给每次写文件都加 fsync”，而是先固定 commit owner：

```mermaid
stateDiagram-v2
    [*] --> INTENT_DURABLE
    INTENT_DURABLE --> COLLECTING: dispatch A/B
    COLLECTING --> TERMINALS_READY: complete/failed/missing
    TERMINALS_READY --> SEAL_PREPARED: canonical join
    SEAL_PREPARED --> SEALED: rename + dir fsync
    SEALED --> INDEXED: rebuildable view
    COLLECTING --> INVALID: deadline/conflict
    INVALID --> SEAL_PREPARED: fail-closed seal
```

WAL 的最小职责是保存 `INTENT` 和 terminal acceptance/observer events，使 coordinator crash 后仍能恢复 expected set、deadline 与 first cause。WAL frame 至少需要 version、length、payload digest/CRC 与 monotonically increasing sequence；恢复只接受最后一个完整 frame，截断尾帧被丢弃。

一个可执行的frame顺序可以是：`INTENT(pair, expected, deadline)` → `TERMINAL_ACCEPTED(key, digest)` → `OBSERVER_EXIT(rank, code)` → `SEAL_PUBLISHED(pair, digest)`。每个frame先构造完整bytes，再单次append并fsync；replay按sequence扫描，重复frame以 `(event_type, identity, digest)` 去重。`OBSERVER_EXIT` 只能帮助诊断或在deadline后触发coordinator生成`MISSING`，不能直接替换worker terminal。若发现同一个terminal key对应两个digest，扫描必须立即标记conflict，停止生成统计，而不是采用“最后一条”。

还要区分**logical commit**和**physical cleanup**。seal发布后，旧temp、重复evidence和过期WAL segment可以延迟GC；GC失败不撤销seal。相反，seal发布前删除terminal或evidence会破坏可恢复性，必须禁止。安全的GC条件是：seal已durable、所有引用可解析、index至少可由seal重建，并且retention policy明确允许删除未引用对象。这样清理路径再慢，也不会进入NPU timing critical path。

但 WAL 不应成为 seal 的第二个真相源。`PairSeal` 一旦完成原子 durable publish，就是权威终态；`PAIR_SEALED` WAL frame和 index只是加速定位。若规模很小，甚至可以只保留 durable intent+immutable terminals+atomic seal，并用目录扫描代替 WAL index。只有当扫描成本、observer event 保留或跨进程并发确实需要时，WAL 的复杂度才有价值。

## 具体 shape、Tile 和状态演算

沿用上一章的 A5 例子：8 cards、384 tokens、EP8、96 experts，逻辑上每 rank 负责 12 experts；router有效矩阵 `[384,96]` 放在 `[384,128]` Tile envelope 中，额外32列无效区不得进入 Golden 或统计。pair `P42/attempt0` 计划 A/B 两侧各100 measured rounds、8 ranks、固定 dispatch slots。

设四个 crash 点：

| crash 点 | durable 已有对象 | replay 结论 |
| --- | --- | --- |
| C0：intent 前 | 无 authoritative expected set | 不得合成 missing；本次启动不构成 attempt |
| C1：A terminal 后、B 前 | intent + A terminal | deadline 后 B=`MISSING`，发布 INVALID seal；不能把 A 拼到 attempt1 |
| C2：A/B terminal 后、seal rename 前 | intent + 两 terminal | 重新 canonical join；同 digest 生成同 seal，幂等重发 |
| C3：seal durable、index 更新前 | immutable seal | 不重跑 kernel；扫描 seal 重建 index/report |

假设 B rank6 after-health 缺失，即使 A/B 的 `[100][8][dispatch]` raw grid完整，B terminal也必须是 `FAILED` 或由 coordinator在deadline后合成为 `MISSING`，pair seal=`INVALID`，不含effect/CI。若coordinator在C2崩溃，恢复时不能因为raw文件都在就改成`COMPLETE`；terminal和health policy才决定 verdict。

进一步算资源：若每个rank、每round、每dispatch记录一个`float64`时间值，单一metric且每round两个dispatch时，raw grid最少为 `100×8×2×8 = 12,800 bytes`，尚未计JSON键、health、log和多metric。seal没有理由复制这些样本；它只需保存blob digest、字节数与维度`[100,8,2]`。这样pair verdict通常是KB级，而raw evidence可以独立压缩、分片或迁移到artifact store。若把全部raw JSON嵌入可变index，每次新增case都要重写越来越大的文件，放大crash窗口和I/O，并使小型headline更新与大对象durability绑死。

这一计算也解释为什么content-addressed evidence值得保留：A/B若意外引用同一raw blob，digest层能够发现身份复用；若只看文件名`raw-result.json`，两个case目录里的名字相同却无法证明内容、shape和采样policy相同。

## 为什么这样设计及替代方案

**只保留一个可变 `results.tsv`** 最简单，适合人读进度；代价是重启后无法区分“未运行”和“已运行但快照丢失”，也不能绑定evidence digest。

**每个文件都 temp+replace** 可避免半文件，却没有跨文件原子性。若先发布report、后复制raw evidence，读者仍可能看到无证据headline；若先复制证据、后report，crash后又需要知道这些文件是否已被终态接受。

**数据库事务** 可统一WAL、唯一键与索引，但引入服务、迁移、可用性和运维成本。当前CI是本地文件/Actions artifact模型，最小充分设计是immutable content-addressed objects + one-file PairSeal commit + rebuildable index。只有跨机器多writer、seal数量或查询SLA证明目录方案不足时，才升级数据库。

## 访存、计算、流水、并行和硬件约束

这些hash/fsync/rename必须位于timed region外：不能污染device wall、AICore wall或host dispatch样本。evidence大文件不应重复拷贝进seal；seal只记录digest、size、shape/dtype/stride、rank/round/dispatch dimensions与URI。这样额外I/O与evidence大小近似线性，而seal本身保持小而固定。

并行worker可以独立发布terminal，但只有coordinator拥有pair join和`MISSING`合成权。多coordinator恢复时需要identity级exclusive create/CAS；否则两个writer可能对同一identity发布不同digest。NPU的logical→physical map、allocation ID和before/after health必须留在terminal引用中，不能由index事后补写。

硬件映射方面，本章不声称rename或fsync对应任何Ascend指令；它们是host文件系统语义。设备侧唯一相关约束是after health必须发生在最后一次measured dispatch及device synchronize之后，否则“terminal已写”不能证明本轮设备工作已完成。

## 测试证据与未覆盖风险

当前直接测试证据集中在上游数据而非publication：[`tests/golden/test_runner.py::TestBenchReports`](https://github.com/hw-native-sys/pypto-lib/blob/395d61ce8b2e55811d2a995877c17a3a155735a8/tests/golden/test_runner.py) 构造两rank、两round以及多dispatch样本，验证AICore wall跨dispatch求和、per-rank raw顺序和CI headline只匹配一次；同文件还验证benchmark runtime error会向上传播。这证明raw evidence可重算、失败不会伪装成正常headline。

代码搜索没有发现 `run_device_tests.write_results`、`ci_perf.write_json/copyfile/report.md` 或 `_write_json_atomic` 的crash/durability单测。尚未覆盖：write中kill、rename前后kill、parent-dir fsync、截断WAL尾帧、stale temp、duplicate/conflict CAS、两个coordinator竞态、seal后index丢失重建、artifact store上传半途失败，以及目标CI文件系统/对象存储的实际durability语义。

现有 `TestBenchReports` 的输入很具体：rank10与rank11各有两round，multi-dispatch路径把同一rank的两个slot先按round求和，再产生per-rank与headline；raw行仍保留每次dispatch顺序。它验证的核心不变量是“聚合结果可以由raw evidence重算，CI正则只选中一个headline”。它没有创建真实文件，也没有验证writer在异常时留下什么，因此不能拿来证明publication原子性。

新增测试应把文件系统动作抽成可注入接口，并记录`write_temp/fsync_file/replace/fsync_dir/append_wal/update_index`调用序列。每个动作后注入一次进程级退出，重新实例化coordinator而不是继续使用内存对象；只有这样才能验证replay确实来自durable bytes，而不是pytest fixture残留。对于目录fsync不支持或artifact store只有object PUT的环境，应建立平台适配测试并明确替代线性化点，不能静默假设POSIX语义。

应增加的最小故障注入不是模拟NPU kernel，而是在 C0～C3 每个边界 `os._exit`，restart同一coordinator并断言：最终只有一个seal digest；INVALID不生成effect；seal后崩溃不重跑device；同identity不同digest永远进入quarantine。

## 与前后章节的连接

课程111定义“什么证据可以seal”；本章定义“seal何时成为不可逆事实”。它也把前期ISA课程的shape/layout/location约束带到证据层：digest必须覆盖有效shape、capacity envelope、dtype、layout和memory/rank identity，否则replay只能证明文件相同，不能证明语义相同。

下一章将从sealed evidence回到真实性边界：研究loaded binary/toolchain/runtime如何形成可复核的attestation，避免manifest只记录“声称加载”的路径。

## 本篇结论、知识债、三个理解检查问题和下一章

结论：当前`results.tsv`是单进程进度快照，`ci_perf`是逐文件发布链，paged-attention helper提供file-fsync+replace的单文件原语；三者都不是pair transaction。最小可靠方案是**dispatch前durable intent、不可变terminal、单文件canonical PairSeal作为线性化点、derived index可重建**。WAL服务于expected set与恢复效率，不应与seal争夺真相源。

知识债：parent-directory durability；WAL frame/schema/CRC；terminal与seal CAS；stable evidence URI与GC；跨机器artifact upload完成证据；target filesystem验证；late terminal store；coordinator lease/takeover；真机kill injection。

理解检查：

1. 为什么 `tmp.replace(results.tsv)` 能避免半个TSV，却不能恢复已完成case？
2. 为什么 PairSeal durable以后，即使 `index.json` 丢失也不应重跑NPU？
3. 在C1只有A terminal时，为什么不能把A与attempt1的B拼成一个pair？

下一章：**NPU Artifact Attestation——Loaded Binary、Toolchain/Runtime Identity 与 Replayable Evidence。**

## 课程账本增量

- 课程112补齐 `AttemptIntent → AttemptTerminal → PairSeal → derived index` 的crash-replay链。
- 明确当前`results.tsv`仅为快照、`ci_perf`为逐文件发布、`_write_json_atomic`仅为单文件原子原语。
- 新不变量：PairSeal的canonical bytes完成file fsync、atomic replace与parent-dir fsync后才是权威终态；index/report始终可重建。
- 新设计判断：WAL必须保存expected set/observer events才有价值；sealed verdict仍以immutable PairSeal为唯一真相源。
- 新知识债：crash-point tests、WAL framing/CAS、artifact-store completion、GC与跨coordinator takeover。

### 七篇知识图谱回顾（课程 106–112）

这七篇完成了一次证据层级提升：课程106先把四象限cell变成不可变attempt和完整pair join；107在重复轮内计算main effect/interaction并封存StatisticalSeal；108把SIM结论提升到Golden-gated真机cohort；109用AB/BA和raw rank grid对抗时间漂移；110把artifact、input、allocation、health与sampling固化为canonical manifest；111定义missing/conflict与pair-level fail-closed；本章再把pair seal变成可crash replay的权威事实。后续路线不再继续增加统计层协议，而转向验证manifest中最薄弱的loaded binary/toolchain/runtime attestation，再回到真实kernel的端到端性能结论。

### ISA 知识地图增量

| 连接 | 本章已确认 | 尚未闭合 |
| --- | --- | --- |
| Tile semantic identity → evidence digest | valid shape/capacity/dtype/layout/location必须进入manifest/evidence身份 | canonical tensor/layout schema与streaming digest |
| device completion → terminal | after health应在最后measured dispatch和device synchronize之后 | device completion witness与runtime adapter |
| terminal set → PairSeal | expected roles来自dispatch前durable intent；missing由coordinator合成 | terminal wire、deadline与CAS |
| PairSeal → CI view | seal是权威，report/index可重建 | atomic writer、WAL replay与artifact-store durability |

### 仓库覆盖矩阵增量

| 仓库 | 本章增量 | 当前覆盖状态 |
| --- | --- | --- |
| hw-native-sys/pto-isa | 无新增指令；把Tile identity约束接入replay digest | ISA核心地图保持完整 |
| hw-native-sys/PTOAS | 无新增；toolchain/object identity作为下章attestation输入 | lowering与产物证据待闭合 |
| hw-native-sys/pypto | 无新增 | compile/runtime identity待跨仓验证 |
| hw-native-sys/simpler | 无新增 | device completion/health adapter仍待确认 |
| hw-native-sys/pypto-lib | results快照、raw/report发布、atomic JSON helper与建议replay协议 | 本章唯一主仓；PairSeal/WAL尚未实现 |
| hw-native-sys/pypto-serving | 无新增 | serving/request/KV不提前扩展 |

