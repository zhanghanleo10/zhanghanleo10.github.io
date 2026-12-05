---
layout: page
title: "PTO 全栈课程账本"
permalink: /learning/pto-curriculum/
---

# PTO 全栈课程账本

最后更新：2026-12-05。

## 总体路线

1. PTO ISA 基础：Tile 类型系统、GlobalTensor、valid region、layout 与 memory location
2. 数据搬运与计算指令：load/store/move、elementwise、reduce、matmul
3. Event、pipeline、double buffering、TPipe/RingBuffer 与 Tile 生命周期
4. Python DSL 捕获与 Tensor/Tile IR
5. Block/Execution Graph、SPMD 与 task DAG
6. PTOAS verifier、Pass、EmitC/设备产物
7. simpler Host/AICPU/AICore runtime、TensorMap/RingBuffer
8. pypto-lib kernel/模型、Golden、性能与 serving 集成

当前阶段：课程 117 沿 simpler 的 `Worker.init → ExecutionEnvironment → BufferLocation → source attach → native submit/quarantine`，确认五元组 environment 能在副作用前拒绝旧 native binding，但它明确不是 external RTS reset detector，也不能证明 ordinal 背后的物理设备未被 remap/hotplug。下一步课程 118 研究 external owner 的 Reset Receipt WAL：如何冻结 admission、持久记录 quarantine，并在 stable device identity 与 fresh target ACK 成立后 crash-safe 地提交新 epoch。

## 已完成章节

| 日期 | 章节 | 核心中间产物 | 文章 |
| --- | --- | --- | --- |
| 2026-08-10 | DeepSeek-V4 SWA page-run TLOAD | block IDs → block table → SWA indices → L1 Tile → TLOAD | [课程 01]({% post_url 2026-08-10-pto-deepseek-v4-swa-page-run-tload %}) |
| 2026-08-11 | Tile 容量、有效区、布局与位置 | capacity shape + valid region + ND/NZ/ZN + TileType | [课程 02]({% post_url 2026-08-11-pto-isa-tile-capacity-valid-layout %}) |
| 2026-08-12 | Event 与 load-compute-store 流水 | MTE2 → Event → PIPE_V → Event → MTE3 | [课程 03]({% post_url 2026-08-12-pto-isa-event-pipeline %}) |
| 2026-08-13 | 双向 TPipe 的 Ring ownership | PyPTO workspace → 双 GM ring → TPUSH/TPOP → ready/free credits | [课程 04]({% post_url 2026-08-13-pto-isa-bidirectional-tpipe-ring-ownership %}) |
| 2026-08-14 | GlobalTensor 五维地址映射 | pointer + 5D shape/stride/layout → ND/DN folding → DMA burst/gap → 2D Tile | [课程 05]({% post_url 2026-08-14-pto-isa-globaltensor-5d-address-mapping %}) |
| 2026-08-15 | 真实 GEMM 的 TMATMUL 与 K 分块累加 | GM ND/DN → L1 Mat → L0 Left/Right → fp32 Acc → FIX/TSTORE | [课程 06]({% post_url 2026-08-15-pto-isa-gemm-tmatmul-k-accumulation %}) |
| 2026-08-16 | TMOV：L1 Mat 到 L0A/L0B 的角色化重排 | L1 NZ/ZN → MTE1 → L0A ZZ/L0B ZN → TMATMUL | [课程 07]({% post_url 2026-08-16-pto-isa-tmov-l1-to-l0-fractal %}) |
| 2026-08-17 | 非整除 GEMM tail：Compact 搬运与 padding ownership | base Mat → aligned envelope → Compact Left/Right → `mad(m,k,n)` → valid output | [课程 08]({% post_url 2026-08-17-pto-isa-compact-tail-padding-ownership %}) |
| 2026-08-18 | partition_view 到 GlobalTensor/TLOAD | logical offsets/sizes → rank-5 view → `base+Σ(offset×stride)` → TLOAD | [课程 09]({% post_url 2026-08-18-pto-partition-view-globaltensor-tload-lowering %}) |
| 2026-08-19 | TPipe pending-credit 与连续 dispatch | TMATMUL → TPUSH → GM ring wrap → TPOP → batched free → destructor drain | [课程 10]({% post_url 2026-08-19-pto-isa-tpipe-credit-drain-continuous-dispatch %}) |
| 2026-08-20 | Row/Column Reduce 的语义与 scratch | valid `R×C` → `TROWSUM R×1` / `TCOLSUM 1×C` → binary/sequential → semantic store | [课程 11]({% post_url 2026-08-20-pto-isa-trowsum-tcolsum-valid-region-precision %}) |
| 2026-08-21 | 多 Tile Online Softmax | QK Tile → running max/sum → alpha 重标定 → P@V → running O / global sum | [课程 12]({% post_url 2026-08-21-pto-online-softmax-running-max-sum %}) |
| 2026-08-22 | 四阶段 FlashAttention Pipeline | Cube QK/PV ↔ 三条 GM FIFO ↔ Vector P/GU → preload/exp-ring reuse | [课程 13]({% post_url 2026-08-22-pto-flashattention-four-stage-pipeline-preload-exp-ring %}) |
| 2026-08-23 | `PIPE_V` Barrier 删除证明边界 | `InsertSync → generated C++ → gu/softmax matcher → fail-closed audit` | [课程 14]({% post_url 2026-08-23-pto-pipe-v-barrier-removal-proof-boundaries %}) |
| 2026-08-24 | InsertSync 同步对象生命周期 | `BaseMemInfo → RAW/WAR/WAW → SyncOperation → event ID → SyncCodegen` | [课程 15]({% post_url 2026-08-24-ptoas-insertsync-dependency-event-lifecycle %}) |
| 2026-08-25 | PlanMemory 物理复用与 async WAR | `BufferLife → physical addr reuse → cross-root alias → MTE3→V event` | [课程 16]({% post_url 2026-08-25-ptoas-planmemory-physical-reuse-async-war %}) |
| 2026-08-26 | Modern PlanMemory touching 与 A3 target hazard | `writer-defined birth → touching → load/split-TPOP facts → no-reuse gate → InsertSync boundary` | [课程 17]({% post_url 2026-08-26-ptoas-modern-memplan-touching-target-hazard %}) |
| 2026-08-27 | Modern PlanMemory phi family 与 loop back-edge | `valueToRoots closure → cross-branch pairs → loop-carried deny-set → pairwise reuse group → addr` | [课程 18]({% post_url 2026-08-27-ptoas-memplan-phi-family-loop-backedge %}) |
| 2026-08-28 | Modern PlanMemory largest-first 与 reuse cost | `RootInfo size/alignment → address-space order → legal groups/fresh → cost/capacity → packed offsets` | [课程 19]({% post_url 2026-08-28-ptoas-memplan-largest-first-reuse-cost-fragmentation %}) |
| 2026-08-30 | ReserveBuffer aligned hole-fit 与 Level 地址所有权 | `ReserveBufferOp → level validation → occupied merge/first-fit → base → i32 constant` | [课程 20]({% post_url 2026-08-30-ptoas-reserve-buffer-hole-fit-level-contract %}) |
| 2026-08-31 | Pipe peer identity、local base 与 16-ID flag ABI | `frontend id → PipePeerKey → two-function component → base/flag_base → TPipe<...>` | [课程 21]({% post_url 2026-08-31-ptoas-pipe-peer-buffer-flag-base-abi %}) |
| 2026-09-01 | TPipe entry 借用、split 与 TFREE verifier | `Declare entry → TALLOC/TPUSH → TPOP/last use/TFREE → slot reuse` | [课程 22]({% post_url 2026-09-01-ptoas-tpipe-entry-borrow-lifetime-tfree-verifier %}) |
| 2026-09-02 | TPipe 控制流余额与跨 dispatch credit drain | `scf.if/scf.for → dynamic transaction delta → pending free credit → destructor drain → FlagID baseline` | [课程 23]({% post_url 2026-09-02-ptoas-tpipe-control-flow-credit-balance %}) |
| 2026-09-03 | TPipe component 路径效应与 verifier 最小证明 | `PipePeerKey/component → endpoint SCF effect → branch/loop merge → peer equality → fail-closed` | [课程 24]({% post_url 2026-09-03-ptoas-tpipe-component-balance-verifier %}) |
| 2026-09-04 | CPU_SIM TPipe FIFO 状态机与 payload ownership | `allocate → payload copy → record → wait/pop → free → slot reuse` | [课程 25]({% post_url 2026-09-04-pto-isa-cpu-sim-tpipe-fifo-state-machine %}) |
| 2026-09-05 | CPU_SIM TPipe 故障注入与 FIFO census | `milestone → bounded wait → snapshot → cancel/join → quiescence` | [课程 26]({% post_url 2026-09-05-pto-isa-cpu-sim-tpipe-fault-injection-census %}) |
| 2026-09-06 | A2/A3/A5 TPipe 故障证据边界 | `publish → acquire → backend-specific release → reuse` | [课程 27]({% post_url 2026-09-06-pto-isa-tpipe-a2a3-a5-fault-evidence-boundary %}) |
| 2026-09-07 | DIR_BOTH early-exit 与跨 dispatch generation | `spatial identity + path balance + temporal quiescence → safe reuse` | [课程 28]({% post_url 2026-09-07-pto-isa-tpipe-dir-both-cross-dispatch-generation %}) |
| 2026-09-08 | TMOV 的 A2/A3 与 A5 代际合法矩阵 | `target + TileType + layout → semantic branch → physical representation` | [课程 29]({% post_url 2026-09-08-pto-isa-tmov-generation-layout-matrix %}) |
| 2026-09-09 | TRESHAPE/TTRANS/TMOV 的三重边界 | `logical coordinates + physical bytes + storage identity → correct operator` | [课程 30]({% post_url 2026-09-09-pto-isa-treshape-ttrans-tmov-boundary %}) |
| 2026-09-10 | Partial-valid layout 的 padding poison 与合法矩阵 | `valid set → physical read set → consumer-visible set` | [课程 31]({% post_url 2026-09-10-pto-isa-partial-valid-layout-poison-matrix %}) |
| 2026-09-11 | A5 ND→NZ/ZN 到 TMATMUL 的契约断层 | producer defined lanes + fill ownership → consumer read set | [课程 32]({% post_url 2026-09-11-pto-isa-a5-fractal-tail-tmatmul-contract %}) |
| 2026-09-12 | A5 fractal-tail 四层验证协议 | static reject → dynamic fail-closed → raw-bit poison → consumer E2E | [课程 33]({% post_url 2026-09-12-pto-isa-a5-fractal-tail-validation-protocol %}) |
| 2026-09-13 | VMI→VPTO load-safety 与 exact-store 边界 | semantic footprint → physical envelope → policy/exact coverage → residual audit | [课程 34]({% post_url 2026-09-13-ptoas-vmi-load-safety-write-footprint-boundary %}) |
| 2026-09-14 | MemoryAccessPlan 与 PTOAddressAnalysis 的证明边界 | semantic intent → backend candidate → typed address facts → ownership certificate | [课程 35]({% post_url 2026-09-14-ptoas-memory-access-plan-address-analysis-boundary %}) |
| 2026-09-15 | view/phi/loop 的 Allocation Provenance | owner candidates + dynamic range + physical envelope → allocation coverage certificate | [课程 36]({% post_url 2026-09-15-ptoas-allocation-provenance-view-phi-loop %}) |
| 2026-09-16 | VPTO/EmitC 的 shared MemoryAccessIntent 边界 | semantic intent + allocation certificate → backend candidate → direct/fallback/reject | [课程 37]({% post_url 2026-09-16-ptoas-memory-access-intent-backend-parity %}) |
| 2026-09-17 | 跨 Backend 的 MemoryAccessVerdict | candidate + guard → Proven/Disproven/Unknown → direct/fallback/reject | [课程 38]({% post_url 2026-09-17-ptoas-memory-access-verdict-cross-backend-golden %}) |
| 2026-09-18 | MemoryAccessVerdict 的失效边界 | dependency snapshot → mutation → invalidate → recompute | [课程 39]({% post_url 2026-09-18-ptoas-memory-access-verdict-invalidation %}) |
| 2026-09-19 | Unknown 的 runtime guard 与 exact fallback | Unknown → guard/policy → stateful fast path or exact fallback/reject → hoist | [课程 40]({% post_url 2026-09-19-ptoas-unknown-runtime-guard-exact-fallback-hoisting %}) |
| 2026-09-20 | Function ABI 与 AllocationCertificate | pointer/view/PlanMemory → owner/extent/alignment/generation → guard | [课程 41]({% post_url 2026-09-20-ptoas-function-abi-allocation-certificate %}) |
| 2026-09-21 | Owner Closure 与 Generation Lease | ABI certificate → call/cast/subview/phi closure → launch lease | [课程 42]({% post_url 2026-09-21-ptoas-allocation-certificate-owner-closure-lease %}) |
| 2026-09-22 | Async Lease、Cancel 与 Generation Fencing | session/event → completion unknown → quarantine → safe reuse | [课程 43]({% post_url 2026-09-22-ptoas-async-lease-cancel-quarantine-generation-fencing %}) |
| 2026-09-23 | Lease Registry、PlanMemory Epoch 与 Crash Recovery | static slot plan + Buffer identity + terminal evidence → safe reuse | [课程 44]({% post_url 2026-09-23-ptoas-lease-registry-planmemory-epoch-crash-recovery %}) |
| 2026-09-24 | AsyncLeaseToken、register-before-submit WAL 与 Crash Golden | owner-range-generation token → PREPARED → submit/event → durable completion → retire | [课程 45]({% post_url 2026-09-24-ptoas-async-lease-token-register-before-submit-wal %}) |
| 2026-09-25 | Backend Recovery Adapter、Session Reset 与 Late-write Canary | durable token → backend operation key → completion query/reset/quarantine → canary | [课程 46]({% post_url 2026-09-25-pto-async-backend-recovery-reset-canary %}) |
| 2026-09-26 | WorkspaceManager 整块隔离与预算准入 | completion facts → run reference → whole-block quarantine → hard-budget refusal | [课程 47]({% post_url 2026-09-26-simpler-workspace-quarantine-budget-admission %}) |
| 2026-09-27 | Structured Admission Verdict 与无丢失唤醒 | null refusal → reason/action → recovery priority → revision recheck | [课程 48]({% post_url 2026-09-27-simpler-structured-admission-recovery-priority-wakeup %}) |
| 2026-09-28 | Watermark、Cleanup Reserve 与 Hysteresis | partial census → measured reserve → pressure epoch → overload shedding | [课程 49]({% post_url 2026-09-28-simpler-workspace-watermark-cleanup-reserve-hysteresis %}) |
| 2026-09-29 | DIR_BOTH per-direction FIFO 与 pop ownership | Tile direction → independent ring → commit order → outstanding tuple → exact free | [课程 50]({% post_url 2026-09-29-pto-isa-dir-both-per-direction-fifo-pop-ownership %}) |
| 2026-09-30 | PipeEpoch、no-reset early-exit 与 graph replay | storage key → abnormal snapshot → cancel/join → quiescent witness → epoch+1 | [课程 51]({% post_url 2026-09-30-pto-isa-pipe-epoch-no-reset-graph-replay-golden %}) |
| 2026-10-01 | PipeEpoch 的跨 backend evidence adapter | common verdict → A2/A3 credit / A5 local FIFO / CPU concrete-slot evidence → reuse gate | [课程 52]({% post_url 2026-10-01-pto-isa-pipe-epoch-cross-backend-evidence-adapters %}) |
| 2026-10-02 | PipeEpoch 的 cooperative cancel 与 bounded join | freeze admission → cancel/wake → waiter/borrow census → join/reset → epoch handoff | [课程 53]({% post_url 2026-10-02-pto-isa-pipe-epoch-cancel-waiter-join-scoped-reset %}) |
| 2026-10-03 | PipeToken Immutable Snapshot 与 Replay Oracle | ownership failpoint → freeze/snapshot → backend evidence → deterministic verdict | [课程 54]({% post_url 2026-10-03-pto-isa-pipe-token-immutable-snapshot-replay-oracle %}) |
| 2026-10-04 | ResetIntent WAL、幂等 replay 与 torn checkpoint | immutable snapshot → durable intent → backend action/query → result → atomic epoch checkpoint | [课程 55]({% post_url 2026-10-04-pto-isa-reset-intent-wal-idempotent-replay %}) |
| 2026-10-05 | Checkpoint ownership、WAL compaction 与 quarantine atomicity | action/result WAL + quarantine closure → owner-fenced checkpoint → safe cutoff → sealed segment deletion | [课程 56]({% post_url 2026-10-05-pto-isa-wal-checkpoint-compaction-quarantine-atomicity %}) |
| 2026-10-06 | Recovery Debt、向量水位与 Fail-closed Admission | WAL/quarantine/evidence census → worst-case charge → recovery reserve → recovery-only drain | [课程 57]({% post_url 2026-10-06-pto-isa-recovery-debt-watermark-fail-closed-admission %}) |
| 2026-10-07 | Cleanup Queue、保护性 Reserve 与无饥饿 Drain | durable task → vector reserve CAS → head claim / dependency inheritance → owner-fenced debt closure | [课程 58]({% post_url 2026-10-07-pto-isa-cleanup-queue-reserved-capacity-starvation-free-drain %}) |
| 2026-10-08 | Durable Revision、无丢失唤醒与 NORMAL 交接 | durable result → revision watch → atomic mode/generation CAS → admission recheck | [课程 59]({% post_url 2026-10-08-pto-isa-durable-revision-no-lost-wake-recovery-normal-handoff %}) |
| 2026-10-09 | Stable Reason、Transition Audit 与 Crash-replay Trace | instruction trace / evidence → owner-fenced rule → atomic state+audit → replay oracle | [课程 60]({% post_url 2026-10-09-pto-isa-stable-reason-transition-audit-crash-replay-trace %}) |
| 2026-10-10 | Correlation ID、Causal Link 与 Evidence Join | native trace/flag/semaphore → stable identity → typed causal DAG → backend closure → audit | [课程 61]({% post_url 2026-10-10-pto-isa-correlation-id-causal-link-evidence-join %}) |
| 2026-10-11 | Partial Graph、Missing Witness 与 Fail-closed Reconciliation | frozen contract → deficit census → bounded reconciliation → complete/reset-covered/quarantine | [课程 62]({% post_url 2026-10-11-pto-isa-partial-graph-missing-witness-fail-closed-reconciliation %}) |
| 2026-10-12 | Owner Fence、Revision CAS 与 Late-witness Linearization | immutable evidence append → deterministic join → epoch/revision CAS → one terminal state | [课程 63]({% post_url 2026-10-12-pto-isa-owner-fence-revision-cas-late-witness-linearization %}) |
| 2026-10-13 | Idempotent Apply、Compensation Record 与 Capacity Ledger Repair | terminal CAS → durable apply outbox → native witness/compensation → exactly-once capacity repair | [课程 64]({% post_url 2026-10-13-pto-isa-idempotent-apply-compensation-capacity-ledger-repair %}) |
| 2026-10-14 | Bounded Quarantine、Orphan Action GC 与长期容量回收 | workspace abandon/completion record → bounded quarantine → orphan GC → evidence/reset-covered reclaim | [课程 65]({% post_url 2026-10-14-pto-isa-bounded-quarantine-orphan-action-gc-long-term-capacity-recovery %}) |
| 2026-10-15 | Epoch Tombstone、Reuse Fence 与 ABA 防护 | persistent postId/record → logical vs physical ABA → no-old-writer fence → retire-before-reuse | [课程 66]({% post_url 2026-10-15-pto-isa-epoch-tombstone-reuse-fence-aba-prevention %}) |
| 2026-10-16 | Completion Watermark、Reset Certificate 与 Safe Compaction | per-domain frontier / reset coverage → reader ack → manifest publish → segment GC | [课程 67]({% post_url 2026-10-16-pto-isa-completion-watermark-reset-certificate-safe-compaction %}) |\n| 2026-10-17 | Snapshot Manifest、Log Segment 与 Atomic Cutover | seal at R → immutable snapshot/manifest → atomic CURRENT → reader ack → idempotent GC | [课程 68]({% post_url 2026-10-17-pto-isa-snapshot-manifest-log-segment-atomic-cutover %}) |
| 2026-10-18 | Checkpoint Cadence、Write Amplification 与 Backpressure | WA/RTO/space feasible interval → debt watermarks → safety lane → admission backpressure | [课程 69]({% post_url 2026-10-18-pto-isa-checkpoint-cadence-write-amplification-backpressure %}) |
| 2026-10-19 | Catch-up Watermark、Debt Closure 与 Hysteresis Release | prefix catch-up + pending capacity → vector debt closure → pressure-epoch mode CAS → staged admission | [课程 70]({% post_url 2026-10-19-pto-isa-catch-up-watermark-debt-closure-hysteresis-release %}) |
| 2026-10-20 | Admission Token、Census Revision 与 Capacity Reservation | fresh census → revision CAS reserve → workspace allocation → completion/finalize → capacity release | [课程 71]({% post_url 2026-10-20-pto-isa-admission-token-census-revision-capacity-reservation %}) |
| 2026-10-21 | Resource Lease 的 Prefetch Handle/Lowering 边界 | local handle → Artifact requirement → runtime hidden binding → PTOAS/EmitC → completion | [课程 72]({% post_url 2026-10-21-pypto-resource-lease-prefetch-handle-lowering %}) |
| 2026-10-22 | SDMA Hidden Binding 与 Generation Fence | Artifact requirement → Worker capability → provider → GlobalContext → hidden pointer → dispatch | [课程 73]({% post_url 2026-10-22-pypto-sdma-hidden-binding-generation-fence %}) |
| 2026-10-23 | Capability Schema、Artifact Fingerprint 与 Provider Matrix | prefetch intent → ResourceRequirements → ArtifactSpec digest → provider satisfies → hidden binding | [课程 74]({% post_url 2026-10-23-pypto-capability-schema-artifact-fingerprint-provider-matrix %}) |
| 2026-10-24 | Artifact Schema Versioning 与 Legacy Migration | schema classify → unique migration/recompile → canonical digest → provider bind | [课程 75]({% post_url 2026-10-24-pypto-artifact-schema-versioning-canonical-digest-legacy-migration %}) |
| 2026-10-25 | Artifact Reader Lease、Build Promotion Fence 与 Generation-safe GC | old slot retire → reader/build fence → quarantine → idempotent GC | [课程 76]({% post_url 2026-10-25-pypto-artifact-reader-lease-build-promotion-generation-safe-gc %}) |
| 2026-10-26 | Rebuild Cost、Warm-set 与 Dependency-aware Eviction | eligible set → stage-aware cost → warm-set protection → victim selection | [课程 77]({% post_url 2026-10-26-pypto-artifact-cache-rebuild-cost-warmset-dependency-eviction %}) |
| 2026-10-27 | Artifact Admission Reservation 与 Quota Ledger | per-key leader → atomic reservation → private build → publish/commit → crash reconcile | [课程 78]({% post_url 2026-10-27-pypto-artifact-admission-reservation-quota-ledger %}) |
| 2026-10-28 | Artifact Reservation Fairness、Cancellation 与 Wakeup | same-key leader → ticket queue → bounded bypass/holdback → cancel fence → revision wakeup | [课程 79]({% post_url 2026-10-28-pypto-artifact-reservation-fairness-cancellation-wakeup %}) |
| 2026-10-29 | Admission Backpressure、Private Fallback 与 SLO Budget | same-key leader → dual-budget grant → WAIT/PRIVATE/REJECT → retained-byte release | [课程 80]({% post_url 2026-10-29-pypto-artifact-admission-backpressure-private-fallback-slo-budget %}) |
| 2026-10-30 | ArtifactRuntime Retention 与 Cleanup Handoff | private build → object cache/runtime adopt → Worker retire → lease receipt → delete | [课程 81]({% post_url 2026-10-30-pypto-artifact-runtime-private-retention-cleanup-handoff %}) |
| 2026-10-31 | 多 Runtime 共享 Private Artifact 的 Lease 与 Reaper | shared ArtifactBuild → member lease → owner epoch → native fence → crash-safe reaper | [课程 82]({% post_url 2026-10-31-pypto-private-artifact-lease-refcount-owner-epoch-reaper %}) |
| 2026-11-01 | Private Artifact Tombstone、幂等删除与容量对账 | terminal fence → tombstone rename → idempotent delete → charge reconcile | [课程 83]({% post_url 2026-11-01-pypto-private-artifact-tombstone-idempotent-delete-byte-reconcile %}) |
| 2026-11-02 | Quarantine Backoff、Dead-letter Garbage 与容量准入 | delete failure → backoff → dead-letter charged → physical reconcile → admission revision | [课程 84]({% post_url 2026-11-02-pypto-quarantine-backoff-dead-letter-capacity-admission %}) |
| 2026-11-03 | Reservation Token、Physical Census Revision 与 Admission CAS | per-key leader → revisioned capacity CAS → private/staging peak → charge handoff → reconcile | [课程 85]({% post_url 2026-11-03-pypto-reservation-token-physical-census-admission-cas %}) |
| 2026-11-04 | Reservation Owner Lease、Build Phase Journal 与 Orphan Reconcile | reservation CAS → owner epoch → phase journal → orphan census → charge/release CAS | [课程 86]({% post_url 2026-11-04-pypto-reservation-owner-lease-build-journal-orphan-reconcile %}) |
| 2026-11-05 | Build Phase Journal 双槽恢复 | torn record → A/B validation → deterministic replay → manifest forward evidence → ledger CAS | [课程 87]({% post_url 2026-11-05-pypto-build-journal-dual-slot-torn-record-deterministic-replay %}) |
| 2026-11-06 | Recovery Queue、No-lost-wake 与 Reaper Fairness | journal replay → READY/BLOCKED prerequisite → epoch claim → effect CAS → revision wakeup | [课程 88]({% post_url 2026-11-06-pypto-recovery-queue-no-lost-wake-reaper-fairness %}) |
| 2026-11-07 | Recovery Backlog、Incremental Scan 与 Journal Compaction | immutable segment → task materialize → cursor checkpoint → pressure mode → snapshot cutover | [课程 89]({% post_url 2026-11-07-pypto-recovery-backlog-watermark-incremental-scan-journal-compaction %}) |
| 2026-11-08 | Snapshot Reader Frontier、Claim Lease 与 Generation GC | snapshot cutover → old generation retire → reader/claim/effect frontier → whole-segment GC | [课程 90]({% post_url 2026-11-08-pypto-snapshot-reader-frontier-claim-lease-generation-gc %}) |
| 2026-11-09 | Stale Reader Diagnosis、Claim Terminal Certificate 与 Bounded Quarantine | timeout diagnose → incarnation certificate → quarantine evidence migration → admission-fenced GC | [课程 91]({% post_url 2026-11-09-pypto-stale-reader-terminal-certificate-bounded-quarantine %}) |
| 2026-11-10 | Process-group Terminal Certificate 与 Claim Migration CAS | device_ids rank set → run drain → process-group witness → exact-set aggregate → claim CAS | [课程 92]({% post_url 2026-11-10-pypto-process-group-terminal-certificate-claim-migration-cas %}) |
| 2026-11-11 | Terminal Receipt 的 Canonical Codec、Durable Log 与 Takeover Replay | handle/wire/process facts → canonical receipt → durable ACK → replay → ledger CAS | [课程 93]({% post_url 2026-11-11-pypto-terminal-receipt-canonical-codec-durable-log-takeover-replay %}) |
| 2026-11-12 | Receipt Log 的 Snapshot Cut、Rank Frontier 与 Crash-safe Segment Compaction | durable receipt → sealed segment → vector cut → snapshot/CURRENT → reader-safe GC | [课程 94]({% post_url 2026-11-12-pypto-receipt-log-snapshot-rank-frontier-crash-safe-compaction %}) |
| 2026-11-13 | Compactor Generation Lease、Reader Pin 与双 Supervisor 抢占 | per-key flock → generation CAS/fence → pin/revalidate → CURRENT → fenced GC | [课程 95]({% post_url 2026-11-13-pypto-compactor-generation-lease-reader-pin-supervisor-takeover %}) |
| 2026-11-14 | Delete Intent、Physical Census 与幂等 Reconcile | CURRENT → durable intent → tombstone rename → purge → census/ledger CAS | [课程 96]({% post_url 2026-11-14-pypto-delete-intent-physical-census-idempotent-reconcile %}) |
| 2026-11-15 | Grouped A5 VF helper 的入口归属与独立链接 | reg_scope → PTOCodegenBundle.entry_helpers → vpto_sources → PTOAS/Bisheng → AIV ELF | [课程 97]({% post_url 2026-11-15-pypto-grouped-a5-vf-helper-entry-ownership-link %}) |
| 2026-11-16 | Grouped A5 VF adapter ABI 与双层同步 | Tile effects + UB base/offset → caller InsertSync + helper membar | [课程 98]({% post_url 2026-11-16-pypto-grouped-a5-vf-adapter-abi-sync-contract %}) |
| 2026-11-17 | Grouped A5 VF hardware loop 的跨迭代状态与同步 | Reg/Mask iter_args + stable UB capture → footprint proof / loop-latch membar | [课程 99]({% post_url 2026-11-17-pto-grouped-a5-vf-hardware-loop-state-and-membar %}) |
| 2026-11-18 | Reg/Mask carry 的 layout fixed point 与 group-slot 物理化 | scf.for equality component → costed layout → 1:N VPTO carriers | [课程 100]({% post_url 2026-11-18-pto-vmi-loop-layout-fixed-point-group-slots %}) |
| 2026-11-19 | VPTO carrier live range、rematerialization 与 spill 边界 | SSA liveness → pressure sets → transactional remat → Bisheng allocation boundary | [课程 101]({% post_url 2026-11-19-pto-vpto-live-range-rematerialization-spill-boundary %}) |
| 2026-11-20 | VPTO carrier 到 Bisheng：LLVM/HiVM 发射与资源报告边界 | vreg/mask SSA → LLVM vector/HiVM → object → stack-only auto decision | [课程 102]({% post_url 2026-11-20-pto-vpto-llvm-hivm-bisheng-resource-report %}) |
| 2026-11-21 | PTOAS 机器级证据边界：ET_REL、Symbol Anchor 与 Spill/Reload Golden | object identity → symbol anchor → evidence grade → fail-closed spill verdict | [课程 103]({% post_url 2026-11-21-pto-machine-evidence-et-rel-spill-golden %}) |
| 2026-11-22 | PTOAS Rematerialization × Bisheng Scheduler 四象限归因 | fixed scheduler → R×B cells → strict SIM gate → paired stack/ticks | [课程 104]({% post_url 2026-11-22-pto-rematerialization-bisheng-four-quadrant %}) |
| 2026-11-23 | PTOAS 四象限 Artifact Manifest：Stale Fixture 与 Fail-closed Record | live fixture → exact object identity → strict SIM binding → sealed result | [课程 105]({% post_url 2026-11-23-pto-four-cell-artifact-manifest-fail-closed-record %}) |
| 2026-11-24 | Four-cell Join Transaction：完整对提交、partial retry 与冲突封存 | immutable CellAttempt → unique winner → PairJoin → atomic RepetitionJoin | [课程 106]({% post_url 2026-11-24-pto-four-cell-join-transaction-retry-conflict %}) |
| 2026-11-25 | PTOAS Repetition Statistical Seal：配对样本、Run-order Block 与停止规则 | RepetitionJoin → order block → paired effects/interaction → StatisticalSeal | [课程 107]({% post_url 2026-11-25-pto-repetition-statistical-seal-blocked-pairs %}) |
| 2026-11-26 | PTO 真实 Kernel 证据提升：从 SIM StatisticalSeal 到 Golden-gated NPU Cohort | KernelSpec → Golden gate → NPU raw rank samples → CI evidence gate → proposed NpuCohortSeal | [课程 108]({% post_url 2026-11-26-pto-real-kernel-evidence-promotion-npu-cohort %}) |
| 2026-11-27 | PTO NPU Cohort 配对：AB/BA 去漂移与多卡聚合语义 | raw rank grid → metric/aggregation → AB/BA pair → paired effect → health/artifact manifest | [课程 109]({% post_url 2026-11-27-pto-npu-cohort-pairing-drift-multicard-aggregation %}) |

| 2026-11-28 | PTO NPU Cohort Manifest：Artifact Digest 与 Health Snapshot 的 Canonical Seal | prepared artifact/data → allocation map → before/after health → raw grid → canonical seal | [课程 110]({% post_url 2026-11-28-pto-npu-cohort-manifest-artifact-health-seal %}) |
| 2026-11-29 | PTO NPU Cohort Seal：Manifest Join、Missing Telemetry 与 Pair-level Fail-closed | request/output → Golden/raw grid → attempt terminal → canonical join → immutable pair seal | [课程 111]({% post_url 2026-11-29-pto-npu-cohort-seal-manifest-join-fail-closed %}) |
| 2026-11-30 | PTO NPU Cohort Replay：Atomic Pair Publication、WAL 与 Crash Recovery | durable intent → immutable terminals → atomic PairSeal → rebuildable index → crash replay | [课程 112]({% post_url 2026-11-30-pto-npu-cohort-replay-atomic-pair-publication %}) |
| 2026-12-01 | NPU Artifact Attestation：Toolchain Identity 到 Loaded Binary | `ToolchainIdentity → ArtifactKey → BINARY_READY → manifests → callable` | [课程 113]({% post_url 2026-12-01-pto-npu-artifact-attestation-loaded-binary-identity %}) |
| 2026-12-02 | NPU Load Receipt：从 ChipCallable 到多 Rank 设备准入 | `ArtifactKey → ChipCallable hashid → device staging → AICPU prewarm → rank receipt join` | [课程 114]({% post_url 2026-12-02-pto-npu-load-receipt-device-identity-multirank-admission %}) |

| 2026-12-03 | Residency Generation Golden：旧 callable slot 与多端点注册 | hashid → local slot/generation → run_epoch → prepare/commit/abort | [课程 115]({% post_url 2026-12-03-pto-residency-generation-stale-slot-multirank-join-golden %}) |
| 2026-12-04 | Physical Device Binding 下界：logical owner 与 peer-unmap | logical rank → private owner → provenance revoke → peer-unmap ack | [课程 116]({% post_url 2026-12-04-pto-device-binding-logical-rank-ownership-peer-unmap-receipt %}) |
| 2026-12-05 | Reset-Epoch Receipt：DeviceLocation 与 quarantine | ExecutionEnvironment → BufferLocation → stale-source refusal → quarantine | [课程 117]({% post_url 2026-12-05-pto-reset-epoch-device-location-quarantine-receipt %}) |

## ISA 知识地图

| 主题 | 已确认结论 | 状态 |
| --- | --- | --- |
| Device context incarnation 与 reset receipt | `ExecutionEnvironment=(process, incarnation, context_generation, device_id, borrowed)`；`BufferLocation` 捕获完整 tuple，wrap/descriptor/submit 在 identity mint、materialization、native call 前拒绝 stale source；失败 teardown 保留 binding 与 cleanup debt | Worker/native-context 换代已 fail closed；external reset、stable device identity、boot epoch、fresh target ACK 与 crash-safe recovery WAL 待课程 118 |
| Logical device ownership 与 distributed teardown | L3 logical rank 选择当前拓扑 child；canonical identity + private frozen owner + bounds 约束 copy/dispatch/free；provenance 先于 native free 撤销；全 peer unmap ack 后 owner 才释放 global window | Worker/session-local ownership 已闭合；stable UUID、boot/reset epoch、software stack 与 target nonce ack 待课程 117 |
| Callable residency generation 与 multi-endpoint admission | public hashid 固定逻辑内容；target-local `(callable_id, generation)` 阻断 slot ABA；descriptor envelope + `run_epoch` 阻断 stale launch；prepare/commit/abort 使 handle 仅在 complete-set join 后可见，cleanup-uncertain 必须阻断复用 | simpler local golden 与 fake endpoint fault injection 已闭合；stable physical device receipt、reset/remap 与真实多 NPU durable join 待补 |
| NPU Cohort Manifest | compiled-spec ABI 只证明可调用，loaded artifact bytes digest 才证明执行身份；`TASK_DEVICE` 的 logical/physical map 不等于 stable device identity；before/after health 与 raw grid 必须在同 allocation 内闭环，hash/telemetry 位于 timed region 外；mandatory evidence 缺失使整个 pair invalid | 当前 main 有 build-root 隔离、ABI/map/raw-grid 锚点；canonical digest、telemetry adapter、policy 与 crash-safe seal 待实现 |
| NPU Cohort Replay | dispatch 前 durable intent 固定 expected set；terminal 不可变；`PairSeal` 完成 file `fsync`、atomic replace 与 parent-directory `fsync` 后成为权威终态；index/report 可由 seal 重建，WAL 不与 seal 竞争真相源 | 当前 main 只有 results 快照、逐文件 perf 发布与单文件 atomic helper；PairSeal/WAL/CAS/crash harness 待实现 |
| VMI loop layout 与 group-slot | `scf.for` init/iter_arg/yield/result 必须共享 layout；`group_slots<G,K,LS>` 只给映射 lane 语义，carrier 数为 `ceil(G/K)`；VMI 1:N physicalization 改变 VPTO value arity，不等于硬件寄存器编号分配 | PTOAS assignment→VPTO carrier 已闭合；Mask专项、partial packet、allocator/spill 待补 |
| VPTO carrier live range 与 register pressure | `VRegType`/`MaskType` 分别贡献 vector/predicate 1 单位；bitcast 共享 pressure representative；last use 与 live-through 决定静态峰值。高压 remat 只塑造 live range，提交需二次调度后全部 set 合法且 vector peak 下降；真实编号/spill 留给 Bisheng，stack bytes 不是 spill 证明 | PTOAS scheduler/remat 已闭合；VPTO emission、allocator mapping/spill dump 待补 |
| PTOAS machine evidence 与 spill Golden | `ET_REL/Machine 1029/symbol` 提供 object/function anchor；stack bytes、VReg/MaskReg total、spill instruction、dynamic traffic 与 ticks 是五个不同证据层。机器证据必须绑定 toolchain/argv/object SHA；不可用必须显式 fail closed | 公开 PTOAS 稳定到 object/resource/SIM；allocator dump、SSA→physical mapping、versioned disassembly 与 dynamic traffic 待补 |
| PTOAS Repetition Statistical Seal | 完整 `RepetitionJoin` 是最小统计单位；先在轮内计算四个 main-effect contrast 与 interaction，再跨轮汇总。run-order block 平衡执行位置；invalid evidence 整组隔离，valid extreme 保留；stop rule 先于观测固定 | 协议边界已闭合；schema、blocked analyzer、crash test 与 SIM/NPU parity 待实现 |
| Grouped A5 VF hardware loop | canonical `[0, stop)`、step=1、嵌套≤4；Reg/Mask 以 `iter_args/yield` carry，UB 以稳定 base/origin+access offset 定址；PTOAS 证明 loop-carried footprint disjoint 或在 latch 插 typed membar。`Require` 不是 final instruction certificate | PyPTO→PTOAS 主链已闭合；真机 dynamic/carry 与最终指令审计待补 |
| Tile static capacity | 编译期决定资源盒子、布局合法性和指令特化 | 已讲透基础 |
| Valid region | destination 通常定义语义域；是连续前缀，不是任意 mask；区外默认 unspecified | 已讲透基础 |
| TileType/location | Vec、Mat、Left、Right、Acc 等位置参与指令重载与校验 | 已讲基础 |
| Layout | BLayout 描述外层次序，SLayout/SFractalSize 描述盒化基块；逻辑 shape 相同不等于物理布局相同 | 已讲基础 |
| GlobalTensor descriptor | pointer 不拥有 GM；shape 定坐标域，element-stride 定物理距离，layout 定 2D↔5D 解释/特化 | 已讲透 ND/DN 基础 |
| ND/DN address folding | ND 折叠前四维为 row；DN 以 shape3 为 row、其余相关维折叠为 col；最终地址是 5D index 与 stride 的点积 | 已讲透基础 |
| GlobalTensor subview | C++ `TASSIGN` 重绑 pointer；IR `partition_view` 是纯逻辑 descriptor；TPipe `subOffset` 是 ring slot 内字节偏移 | 已建立边界 |
| partition_view lowering | PyPTO 以 valid_shape 生成 subview；PTOAS 将 rank N right-align 到 5D，以 signed 64-bit `Σ(offset×element_stride)` rebase pointer，并继承 source stride/layout | 已讲透跨仓基础 |
| 对齐 | 未盒化 row-major 行宽通常需要 32 B 对齐；尾块用固定 capacity + dynamic valid 表达 | 已讲基础 |
| TLOAD/TSTORE | 实际传输范围受 valid region 控制；跨布局、dtype、location 受代际约束 | 已讲 3 次 |
| A5 ND→NZ/ZN fractal tail | ND→NZ 有 predicate tail但不隐式 fill；ND→ZN 仅定义完整 K0×16 fractal。验证必须分离 static reject、dynamic fail-closed、raw physical bytes 与 TMATMUL consumer | 协议已闭合；assert/poison E2E 待实现 |
| A2/A3 ND/DN DMA | ND/DN 把语义映射为 nBurst/lenBurst/gmGap；shape、valid shape、32 B 对齐与 burst 上限是 backend contract | 已讲基础，gap 整除待验证 |
| TADD | 以 destination valid region 为迭代域；输入兼容性仍是调用方 contract | 已讲基础 |
| Event | 精确表达 producer/consumer pipeline 依赖，不是全局 barrier | 已讲透基础 |
| Pipe mapping | TLOAD→MTE2、TADD→V、Vec TSTORE→MTE3、TMATMUL→M | 已讲基础 |
| Event ID 生命周期 | Record 后必须有 Wait；ID 有限并按 pipe pair 管理 | 已讲基础 |
| AsyncEvent/aggregate SDMA recovery | SDMA handle 只编码 `postId+queueCount`；`DEFER` 可在 doorbell 前返回 future handle。恢复必须绑定 domain/session/workspace generation 与 owner-range，按 physical post 共同 retire；query 不可用时只能可信 reset 或 quarantine | 已讲透恢复边界；runtime adapter/canary 待实现 |
| Workspace reuse / ABA boundary | persistent `nextPostId` 与 58-bit fail-before-wrap 只保护 live workspace；fresh allocation 可从零状态开始。generation tombstone 拒绝旧 evidence，但同址 late write 必须由 drain/reset 的 `NoOldWriter` fence 消灭；安全顺序是 fence→tombstone→capacity release→g+1 register | 逻辑/物理 ABA 与顺序证明已讲透；registry、fence adapter、same-VA Golden 待实现 |
| Completion frontier / tombstone compaction | SDMA watermark 必须逐 queue 维护连续、同代、已持久化的 `postId` 前缀；URMA 必须逐 `(peer,jetty)` 维护 logical `targetCqe`，raw owner bit 不可取 max。tombstone 仅在 producer completion/reset 全覆盖、active reader 越过创建 revision、checkpoint 吸收 `retired_through` 后，按 manifest-first 顺序压缩 | safe cutoff 与 crash 顺序已讲透；schema、reset certificate、reader lease、segment GC 与真机 Golden 待实现 |\n| Snapshot/manifest atomic cutover | current `AsyncCompletionRecord` 是 borrowed runtime view，GM `nextPostId` 只保证 live workspace/session 连续性。建议在 revision R seal segment，先 durable immutable snapshot/manifest，再 CAS/rename `CURRENT`；R+1 起无 gap replay，reader fence 后幂等 GC | cutover/recovery 不变量已讲透；durable store、owner-fenced rotation、reader token、ENOSPC 与 crash harness 待实现 |
| Compactor generation lease / reader pin | per-key `flock` 仅串行同 artifact key，不能授权 generation compaction。takeover 要 CAS 推进 lease revision/owner epoch，所有 publish/unlink 携 fencing token；reader 先 Pin(G)、重读 `CURRENT`，最后一个 path/native user 终态后 release。TTL/心跳过期只产生 suspect | 所有权与 reader-safe deletion 不变量已讲透；lease/pin codec、CAS backend、多节点 adapter、late-token 与 fault matrix 待实现 |
| Compaction cadence / backpressure | cadence 必须落在 WA 下界与 replay RTO、durable-space 上界的交集；若 canonical 输入长期不低于 compactor 吸收能力，调周期不能收敛。backpressure 只能抑制新债务，已提交 operation 的完整 completion/reset evidence 必须走预留 safety lane | 稳定性与压力传播边界已讲透；真实 census、benchmark、emergency segment、admission controller 与 ENOSPC Golden 待实现 |
| TPipe/TPUSH/TPOP | A2/A3 跨 Cube/Vector Tile 传递包含 GM payload ring 与 ready/free credit | 已讲基础 |
| DIR_BOTH ownership | C2V/V2C 必须使用两条不重叠 ring；总 footprint=`2×SlotNum×SlotSize` | 已讲透核心缺陷 |
| Credit batching | 初始 SlotNum 个 entries 免等待；之后 consumer 每 SyncPeriod 个 pop 发一个 credit，producer 每 SyncPeriod 个 wrap 前消费一个 | 已讲透 depth=8/40 entries |
| TPipe drain | pending=`consumer notified - producer steady waited`；析构精确消费余额，使同一 FlagID 在下一 dispatch 前回到零 credit | 已讲透正常完成路径 |
| CPU_SIM TPipe fault census | 无限 `cv.wait` 是协议语义；负向测试需 snapshot-before-cancel、join-before-reset。quiescence 是 `occupied/busy/direction/borrow/commit/waiter` 集合，不要求 cursor、sequence 或旧 payload 清零 | 已讲透最小测试协议；实现待补 |
| A2/A3/A5 TPipe evidence boundary | 可移植不变量是 `publish/acquire/release/reuse`；A2/A3 TileData 在 `TPOP` 内释放 GM ring，A5 local/CPU_SIM 由显式 `TFREE` 结束借用；不可观测设备状态必须记为 `unknown` | 已讲透语义对齐；device trace 待补 |
| TPipe temporal identity | `DIR_BOTH` 的 C2V/V2C 使用四个 flag identity；跨 dispatch 复用要求两向同时 quiescent。当前 `SharedStateStorage` 只初始化一次，numeric hook key 不含 run identity，原地 reset 无法 fence 旧 waiter/object；generation 必须约束 wait、commit、free，unknown/early-exit 必须 cancel+join、quarantine 或重建 context | 已讲透 key/reset/replay 边界；generation/cancel 实现待补 |
| PipeEpoch backend evidence | 上层可统一 `QUIESCENT/BUSY/STALE_EPOCH/UNKNOWN`，但必须保留 native proof：A2/A3 pending credit 只证明正常 drain 算术，A5 local FIFO 还需 last-use/flag/core terminal，CPU_SIM concrete slot 仍需 epoch/waiter snapshot。任一方向 unknown 都禁止 `DIR_BOTH` 升代 | verdict/adapter 边界已讲透；query/cancel/reset/golden 待实现 |
| PipeToken snapshot/replay oracle | failpoint 必须位于 allocate/publish/borrow/release 线性化边界；snapshot 在 freeze 后同锁值复制，不能保留 mutable pointer；oracle 仅依赖 token、durable prefix、snapshot 与 backend-native evidence，并输出确定性 verdict | 协议已讲透；schema、adapter、Golden 待实现 |
| ResetIntent WAL / crash replay | destructive reset 前先持久化 intent；`PREPARED` 只证明 action 可能发生。幂等重放需 operation ID、expected epoch/revision、snapshot hash 与 scope；RESULT 已落盘而 checkpoint torn 时只重做 checkpoint，不能重做 reset | 协议已讲透；backend ledger、WAL/checkpoint schema 与 crash Golden 待实现 |
| WAL checkpoint / compaction | checkpoint 是删除证书而非仅为加速 replay：必须原子覆盖 canonical state、unresolved operation、quarantine set 与 witness；只有当前 owner epoch 可发布 manifest/cutoff，segment absence 不证明 debt absence | recovery closure 与 owner fence 已讲透；schema、fsync/CAS、reader lease、ENOSPC/partial-delete Golden 待实现 |
| Recovery debt / fail-closed admission | WAL bytes、quarantine backing、unresolved evidence 与 compaction lag 不可折成单一百分比；普通工作必须预付峰值与 failure expansion，checkpoint/reset/compaction 也必须从受保护 reserve 预占临时资源。`λ_d≥μ_d` 持续成立时 watermark 无法创造稳定性 | 向量 census、hard gate 与 recovery-only 边界已讲透；schema、atomic reserve、revision wake 与压力 Golden 待实现 |
| Cleanup queue / starvation-free drain | recovery task 也必须按多维 peak 原子预占；最老 runnable task 的保护性声明禁止年轻任务侵占其必需 reserve，被前置条件阻塞时由 prerequisite 继承 ticket。owner lease 失效只撤销 apply/free 权，不证明物理 action 已终止 | 调度不变量与 crash 边界已讲透；真实 schema、CAS、fairness/设备 Golden 待实现 |
| Durable revision / recovery handoff | revision 与 canonical recovery state 同事务推进；watch/notify 只触发 full reload。`RECOVERY_ONLY→NORMAL` 以 owner/revision 为 expected value，原子关闭 critical debt、归还 cleanup reserve并换 admission generation | 跨 crash no-lost-wake 与 handoff 不变量已讲透；store/watch/schema、audit 与 Golden 待实现 |
| Concurrent evidence reconciliation | immutable evidence 可由 adapter/late query 多写者幂等追加；canonical verdict、reset 与 allocator free 必须由当前 owner 以 `owner_epoch + expected_revision` CAS 单写。late witness 不跨 attempt/generation，也不重新打开 `Complete/ResetCovered` | owner fence、revision CAS 与线性化边界已讲透；store/schema、action idempotency 与 fault Golden 待实现 |
| Idempotent apply / capacity repair | `TFREE` 是 backend-specific FIFO credit release：A2/A3 TileData 随 `TPOP`，A5 可显式 signal，CPU_SIM 依 outstanding queue。terminal CAS、native receipt 与 ledger release 是三个线性化点；unknown action 必须 fence/reset/census 后修复，不能 blind retry | outbox/compensation/ledger contract 已闭合；durable schema、queryable receipt、fault injection 与真机 Golden 待实现 |
| Bounded quarantine / orphan GC | 当前统一 `Workspace` facade 将 backend destructor 与 clear-only `AbandonWorkspace` 分开；`CompletionKind` 定义 SDMA/URMA/RDMA predicate，但当前 `AsyncEvent::CompletionRecordCount/At` 可见分支只导出 SDMA 与条件编译的 URMA，RDMA 落入 error。multi-queue/multi-jetty 必须全称闭合；abandon、deadline 与 retry exhaustion 都不证明 reclaim | SDMA/URMA 原语已确认；RDMA export、durable orphan schema、GC、reset certificate、capacity CAS 与 fault Golden 待实现 |
| Double buffering | GEMM 的 L1 与 L0A/L0B 均以 ping-pong 运行；既需正向数据依赖，也需反向 slot 归还 | 已讲透一个真实实例 |
| TMATMUL | Left×Right→Acc；A2/A3 half/bf16→fp32、int8→int32；运行时 M/K/N∈[1,4095] | 已讲基础与真实 kernel |
| K-slice accumulation | 首 slice 用 TMATMUL 初始化 Acc，后续 slice 用 TMATMUL_ACC；Acc 跨全部 K-loop 常驻 | 已讲透基础 |
| Cube pipe chain | TLOAD/MTE2 → TMOV/MTE1 → TMATMUL/M → TSTORE/FIX，含反向复用 event 与末尾 drain | 已讲透一个真实实例 |
| TMOV Mat→Left/Right（A2/A3） | 保持有效域逻辑值，完成 L1→L0 role transfer；A 的 NZ→ZZ 改外层 block order，B 的 ZN→ZN 保布局搬运 | 已讲透核心路径 |
| TMOV 代际合法矩阵 | A5 显式支持 Vec ND→NZ/ZN，并扩展 Acc→Vec、Vec→Mat 与 ScaleLeft/ScaleRight；A2/A3 generic Vec→Vec 不能当 layout repack。`TileLeft` 在 A2/A3 为 ZZ、A5 为 NZ，`TileRight` 均为 ZN | 核心矩阵已闭合；tail/negative/perf 待补 |
| TRESHAPE/TTRANS/TMOV 职责矩阵 | `TRESHAPE` 只重绑同一 backing 并改变 type/shape view；`TTRANS` 写出 `dst[c,r]=src[r,c]` 的独立结果；`TMOV` 保持逻辑值但可改变 target-specific representation/location | 主语义已闭合；partial-valid/alias negative/perf 待补 |
| Partial-valid layout composition | `valid_numel` 相等不足以证明 reshape 安全；必须证明 consumer 读取的 destination offsets 映射到 source valid offsets 或规范化 fill。物理 burst 可触碰 padding，但 padding 未进入 consumer 前仍不可观察 | 已闭合 read-set 不变量；A5 fractal tail/E2E 待补 |
| TMOV compact/tail | `CompactMode::Normal` 从 valid 推导 fractal/C0 对齐的 MTE1 envelope；不缩小 allocation，也不保证 padding 为零 | 已讲透 A2/A3 核心路径 |
| Tail GEMM ownership | source capacity 覆盖 envelope；TEXTRACT 写 envelope；`mad(m,k,n)` 与 TSTORE 把语义重新收紧到 valid | 已讲透一个真实 int8 case |
| Row/Column Reduce | `TROWSUM` 只定义 `R×1`、`TCOLSUM` 只定义 `1×C`；valid prefix 控制数学域，A2/A3 scratch 与 A5 register path 资源需求不同，binary/sequential 改变依赖深度与浮点顺序 | 已讲透 sum 基础 |
| Online Row Softmax | 每行维护 `global_max/global_sum`；新 Tile 以 `alpha=exp((old_max-new_max)×scale)` 同时重标定旧 denominator 与 running output numerator；P/PV/alpha 必须保持同一 tile identity | 已讲透真实 FA recurrence |
| Four-stage FA pipeline | Cube 内 QK/PV 串行交错、Vector 内 P/GU drain-first；三条 8-slot GM FIFO 传 payload，`EXP_RING==QK_PRELOAD` 保存 sideband alpha，三段计数保证每 Tile 四阶段各一次 | 已讲透 A3 non-causal DSL 主路径 |
| `PIPE_V` barrier 证明 | PTOAS 依据 alias/dependency 插入同步；pto-isa 再按生成文本删减。当前 `gu` matcher 不强制存在 MTE2→V wait，softmax parser 失败会被当作无依赖 | 已讲透 patch 边界，硬件时序待 trace |
| BaseMemInfo/alias | root、scope、候选地址、字节包络与 unknown-range 共同描述可能访问范围；已知本地物理区间可跨 SSA root 比较 | 已讲透 InsertSync 基础 |
| RAW/WAR/WAW 生成 | `now.use×front.def`、`now.def×front.use`、`now.def×front.def`；同 pipe 变 barrier，跨 pipe 变 set/wait | 已讲透线性与控制流基础 |
| Event ID 分配 | 每个有向 pipe pair 独立维护 8-ID 生命周期池；slot-keyed event 逐 lane 绑定，分配失败降级原位置 `PIPE_ALL` | 已讲透 compiler contract |
| PlanMemory physical reuse | SSA `BufferLife` 只决定规划复用资格；异步 reader 的物理 ownership 必须由 materialized address 上的跨 root WAR event 延长到设备完成 | 已讲透 legacy level2 主路径 |
| Modern PlanMemory touching gate | `freeIndex==allocIndex` 仅通过 strict-lifetime gate；A3 的 load-derived + split-TPOP + same-writer 组合由 target gate 禁止共址，semantic gate 继续约束通用 inplace | 已讲透 hard-gate 边界，target 设备证据待补 |
| Modern PlanMemory phi/loop gate | 同一 `scf.if` result 位的对向、本地 root 可越过静态 lifetime overlap；select/view/result 必须保留 root-set closure；任一 loop-carried root 取消互斥豁免 | 已讲透 branch/loop 证明边界 |
| Modern PlanMemory placement | `slotBytes=alignUp(rawBytes, alignment)`，group footprint 取 member 最大值；非 Cube space 才按 totalBytes 降序，全部 legal group 与 fresh 以 fits/cost/projectedBytes/stable order 比较，容量压力只可推翻性能偏好 | 已讲透 greedy placement 主路径，权重待真机标定 |
| ReserveBuffer placement | `size` 是 byte count、result 是 `i32 base`；Level 1/2 由 PlanMemory 做 aligned first-fit，Level 3 由作者显式给 base；resolve 后 marker 退化为常量 | 已讲透地址生命周期；internal-hole 记账待回归 |
| Pipe peer/flag ABI | function-local `id` 只绑定本地 handle；跨函数 key 为 owner function + reserve name + direction；payload base 与 `flag_base` 分属 byte-address/16-ID 资源域，最终进入 `TPipe` value/type | 已讲透 compiler 主路径；device flag 清零待验证 |
| TPipe entry ownership | GlobalData 以 `TALLOC→显式写→TPUSH→TPOP→显式读→TFREE` 完成交接；TileData 的 A2/A3 free 通知折叠进 TPOP，而 A5 TFREE 执行真实 release | 已讲透主协议 |
| split/nosplit slot contract | split 改变 subblock view/执行，不改变切分前 full-entry `SLOT_SIZE`；同 peer component 禁止混用 split=0 与非零 split | 已讲透 compiler contract |
| TFREE lifecycle verifier | 可选 pass 只证明同 block、单 outstanding、borrowed entry last use 在 free 前；当前未接入默认 pipeline | 已审计局部证明边界 |
| TPipe control-flow balance | branch 必须在所有 peer 上产生相同 transaction delta；loop 每迭代应净余额为零；析构 drain 只确认已发出的 pending free credit，不能修复不对称路径 | 已讲透运行时守恒 |
| TPipe component balance proof | component identity、单 endpoint borrow safety 与跨 endpoint transaction equality 是三份独立证明；最小 module analysis 应组合 sequence/branch/loop effect，并在 predicate/trip-count unknown 时 fail closed | 已完成源码边界与最小设计；实现和动态验证待补 |
| CPU_SIM TPipe FIFO | `SharedState` 同时维护 cursor、occupied、direction、lane claim、busy 与 TileData byte storage；publish 到 final free 前 slot 不可复用，非空 GM workspace 不再切换 TileData payload backend | 已讲透 matched/跨环主路径；bounded negative fault injection 待补 |
| CPU_SIM DIR_BOTH ownership | C2V/V2C 各有 `SlotNum` 容量与独立 payload/cursor/sync state；`commit_seq` 在 delayed free 后保持方向内 FIFO；untyped `TFREE` 按 `(direction,slot)` outstanding queue 归还最老 borrow | 正常路径已闭合；PipeEpoch/no-reset fault Golden 待补 |
| CPU_SIM instruction trace / recovery audit | `InstructionTraceRecord` 记录 worker identity、worker-local sequence、opcode 与 Tile/Scalar operand；合并 JSONL 的 worker chunk 顺序不是全局因果时钟。恢复审计必须另以 owner/revision、stable reason、evidence hash、前后 state hash 与资源差量构成，并与 canonical state 原子提交 | 执行 trace 事实已验证；durable audit/schema/replay/correlation 待实现 |
| Cross-backend correlation / evidence join | 公共层统一 logical operation/attempt/generation 与 typed causal DAG，不统一 native topology：A2/A3 mode2 一次 broadcast/reduce 可实现多条逻辑边，A5 必须逐 subblock/pipe 闭包，CPU_SIM 跨 worker 因果必须由 launch/event adapter 补充。physical event/address/sequence 与 timestamp 均不可替代 identity；缺失、冲突或 wrong-generation evidence 为 `UNKNOWN` | identity、causal 与 closure 不变量已讲透；schema/adapter/A5 fault 与真机 Golden 待实现 |
| Partial graph / fail-closed reconciliation | `missing node/edge/participant` 是证据缺口而非 negative witness；deadline 只触发 reload/query/reset/quarantine。late witness 只闭合原 attempt；scoped reset 只证明安全退休，不证明计算成功；allocator 只消费 owner-fenced、revision-CAS 后的 canonical state | deficit 与 reconciliation 边界已讲透；schema/query/reset/CAS/fault Golden 待实现 |

| Grouped A5 VF helper ownership/link | `PTOCodegenBundle.entry_helpers` 以真实 entry 为 key，empty 与 missing 不等价；backend 将其投影为 per-entry `vpto_sources`，因此 mixed AIC/AIV group 只在 AIV ELF 链入静态 local-UB helper。PTOAS 负责 helper 的 VMI→VPTO/LLVM lowering，PyPTO/Bisheng 负责 object/link 与 runtime registration | 已闭合当前 A5 local-UB 主链；dynamic/FIFO capture 与性能矩阵待补 |
| Grouped A5 VF adapter ABI / sync | caller 保留 `TileBuf + parameter_effects`，helper 以 `parameter_indices` 选最小 UB origin 对应的 caller base，并按 `capture_byte_offsets` 重建静态别名；physical MemRef byte origin 与 logical TileView origin 不重复。caller effect 驱动 MTE↔Vector `InsertSync`，helper footprint 驱动 vecscope RAW/WAR/WAW membar，二者不可互换 | 当前静态 local-UB 契约已闭合；effect-underclaim verifier、dynamic/FIFO lifetime、跨 helper alias 与性能待补 |
| VMI→VPTO physical memory legality | VMI logical value 经 layout assignment 后按 1:N 物理化；load 可在 `policy/warn` 下接受未证明的 full-chunk over-read，store 必须保持 exact semantic footprint；readable guard、defined fill 与 consumer observation 是三份证明 | 已讲透当前 VPTO 主路径；shared/EmitC contract 待补 |
| PTOAddressAnalysis / MemoryAccessPlan | `PTOAddressAnalysis` 从 VPTO address-semantics op 构造 root、typed element/op offset，证明 byte/unit delta、同 root difference 与有限 remainder/alignment；它不证明 allocation extent、alias、coverage 或 fill。现有 `VMIMemoryAccessPlan` 是 VMIToVPTO 内部瞬时 plan，应演进为 shared intent + backend candidate，而非复制第二套地址求解器 | 分析能力边界已讲透；shared IR/provenance/parity 待实现 |
| Allocation provenance through view/phi/loop | `subview` 平移 base但不新建 owner，`addptr` 不产生 coverage；phi 保留可达 owner集合，loop需证明 backedge owner稳定、offset range/no-wrap，并联合 backend envelope 检查 `maxOffset+envelope≤guard` | 证明规则已闭合；shared certificate与negative matrix待实现 |
| VPTO/EmitC memory-access parity | 当前 VPTO 运行 VMI semantic pipeline并内部生成 plan/proof，EmitC 从 Tile-level `pto.tload/tstore` 直接生成 `TLOAD/TSTORE`；parity 比较 shared intent/certificate、candidate-specific verdict 自洽性与 semantic result，不要求指令或 proof class 必然相同 | 当前不对称、三值 proof 与 golden contract 已讲透；shared seam/candidate adapter待实现 |
| MemoryAccessVerdict | `Proven/Disproven/Unknown`、`Direct/Fallback/Reject` 与 `Strict/PolicyRelaxed` 三轴正交；policy acceptance 不升级 proof；stable reason code 与 interval/witness 分离 | contract 已定义；IR/schema/golden待实现 |
| Proof invalidation | verdict 只对 intent/address/layout/range/candidate/owner generation/target/policy 的依赖快照有效；rewrite 后旧 analysis 不可消费。当前 VMI proof 调用内销毁，`VPTOSoftPostUpdate` 用 analyze-then-rewrite 与 fresh per-block analysis 避免 stale cache | 当前机制与建议 fingerprint 已分层讲透；shared revision/generation 与 differential golden 待实现 |
| Unknown recovery / guard hoisting | `vldas+vldus` 是 alignment/legalization fallback，不是 exact safety fallback；runtime guard 需 owner extent、整循环 range、candidate envelope、no-wrap 与 generation，false path 只能 exact 或 reject。现有 `VPTOGuardedLICM` 只提升纯 scalar/address 子表达式 | 决策与成本模型已闭合；ABI certificate、guard/slow-path IR 与设备矩阵待实现 |
| Function ABI / allocation certificate | `PtrType` 只有 element type 与 memory space；shape/stride 是 view claim；外部 owner facts 由 trusted runtime 导入，PlanMemory 可从 static bytes/alignment/offset 生成 invocation/reuse-scoped certificate | 契约与来源已定义；shared IR、registry、propagation、lease 与跨 backend golden 待实现 |
| Async lease 与 generation fence | `AsyncEvent` 分离 submit/completion，但未绑定 owner/range/generation；timeout、`Test=false`、cancel requested 都不授权复用。只有同代 completion、confirmed cancel 或可信 execution-domain reset 可结束 quarantine | 当前 EmitC 链与 VPTO fail-closed 已确认；token/cancel/quarantine 实现待补 |
| Runtime Lease Registry | PlanMemory 只产出静态 root/reuse-group/offset；pypto 已用 retained Buffer/object identity 拒绝同地址 stale free。权威 registry 必须位于控制真实 allocation/free list 且能消费 backend terminal evidence 的 runtime owner | 所有权边界与 crash fail-closed 已闭合；durable schema/golden 待实现 |
| Workspace quarantine / admission | simpler `WorkspaceManager` 已将 current backing、run reference 与 obsolete generation 分离；completion facts 未闭合时 whole-block quarantine，有限 `workspace_budget_bytes` 超限即拒绝且不改变 published state。report 明示 partial coverage，retained scheduler-state 的 per-slot current/failed/growth bytes 仍在预算外 | whole-allocation hard gate 已落地；device census、measured reserve、high/low pressure state、structured reason 与 subrange physical release 待补 |
| Catch-up / debt closure / release | canonical revision prefix 只证明 durable append/snapshot/reader 连续性；乱序 capacity action 另以 generation-bound pending set 收敛。`U/P/C` 分别由 manifest、reader fence、capacity receipt+fresh census 闭合；low watermark 从 RTO/space/service-rate 推导，pressure-epoch CAS 分级恢复 admission | 当前源码仅提供完整 completion record-set 与 workspace ownership；Host controller/schema/store/fault Golden 待实现 |
| Admission token / capacity reservation | fresh census 是证据快照而非容量所有权；admission 必须以 pressure epoch + census revision + resource vector 原子预留。token 单次消费，ALLOCATING 失联进入 quarantine；release 需 completion/reset、backend finalize 与 fresh census。`Workspace.bytes` 只描述发布 workspace，不能替代完整 allocation plan | TOCTOU-free 协议已闭合；allocation-plan API、durable ledger、all-rank token、quarantine 与 fault Golden 待实现 |
| Resource intent / lease lowering | PyPTO `PrefetchAsyncContext/AsyncEvent/AsyncSession` 是 invocation-local opaque SSA handle；Artifact requirement、Worker/domain provider 与 dispatch binding 分层。当前 `enable_sdma` 对仅 SDMA 可拒绝的 Worker API 足够，但不编码 engine ABI/scope/required ops；推荐 canonical `ResourceRequirements` 进入 `ArtifactSpec` digest，loader 对齐 compiled metadata，runtime 以 provider profile 做满足关系，地址/handle/generation 不进入 cache key | schema/fingerprint/provider matrix 已闭合设计边界；canonical codec、legacy migration、provider generation 与 fault Golden 待实现 |
| Artifact schema / legacy migration | 当前 artifact schema 进入 `ArtifactKey` digest并以新 slot clean miss；single-chip compiled metadata 只对可唯一解释的 schema 1/2 program-only 语义兼容，kernel capability fail closed。legacy `enable_sdma` 不足以推出 ABI/scope/operations，必须重编译 | 真实迁移先例与最小协议已讲透；ResourceRequirements codec、migration registry、slot GC 待实现 |
| Artifact lifecycle / eviction | 当前 GENERATED/READY 是独立 immutable stage；fresh build/READY promotion 可留下 private tree，`ArtifactBuild` 无 automatic cleanup，object cache/`ArtifactRuntime._chips`/Worker registration 延长 lifetime。private artifact 与 receipt generation 都需先满足 lease/Pin/native terminal；generation 删除还必须先 durable Delete Intent，再以 tombstone rename 分离 namespace retirement 与 byte purge，最后用稳定 identity + fresh Physical Census + `intent_id` CAS 返还容量 | 当前实现仍无 online cleanup；Delete Intent/Census/ledger、lease/refcount/reaper 与 fault-at-every-boundary Golden 待实现 |
| Artifact admission / quota | 当前 `_BuildFlights` 与 persistent per-key `flock` 合并同 key request，但测试明确允许不同 key 并发；共享容量必须以 `committed+reserved<=quota` 为硬不变量，reservation 在 builder 前取得，actual manifest 后 reconcile，crash-after-rename 由 key-fenced recovery 判定 final/释放 | 协议边界已讲透；durable ledger、BuildIntent、size estimator、revision wakeup 与 fault Golden 待实现 |
| Artifact recovery queue / wakeup | 当前 `_BuildFlights` Future 只覆盖进程内 cohort，persistent `flock` 只授权跨进程重新检查；跨 crash progress 需要 canonical record + monotonic revision，waiter 以 observe-subscribe-reload 防丢唤醒。建议 `RecoveryTask` 由稳定 identity 去重，以 reaper epoch + expected revision claim；BLOCKED 按 prerequisite 等待，READY 再做 oldest-runnable 与有限绕过 | 当前没有 journal/reaper/revision watch；durable task schema、runtime terminal adapter、recovery headroom、fairness 与 fault Golden 待实现 |
| Artifact recovery backlog / compaction | 当前 `_lookup_ready_candidates` 只扫描同一 key 的 64-hex READY 目录，超过 32 个 fail closed，并对候选做完整 manifest 验证；它不是 durable/global recovery index。建议 queue 作为 canonical BuildRecord 的可重建派生索引，task durable 后才推进 segment cursor；watermark 分离 discovery/executable/durability debt，snapshot 必须保留 BLOCKED/quarantine/latest revision，旧 segment 等 reader/claim frontier 后再删 | 当前没有 segment journal、cursor、pressure mode、snapshot manifest 或 generation GC；codec、阈值校准、sharded audit、frontier 与 crash matrix 待实现 |
| Artifact snapshot generation GC | `CURRENT` cutover 只关闭新 reader 进入旧 generation；删除证书要求 snapshot cutoff、reader-safe、claim-safe 与 effect-safe 四个无 gap frontier 的最小值覆盖 sealed segment end。ReaderView 保护可读性，ClaimLease 以 task/epoch/source/expected revision fence effect；TTL 不是删除证据 | 当前无 snapshot generation/reader/claim registry/online GC；schema、terminal detector、claim migration、NFS adapter 与 crash Golden 待实现 |
| Artifact stuck-frontier / bounded quarantine | heartbeat、PID 消失与 dead-process `flock` release 只产生 `SUSPECT`，不证明 no-more-read/no-more-effect。terminal certificate 必须绑定 actor/incarnation/generation/revision/witness；证据不足时先把最小 source record durable 迁入 quarantine、fence claim epoch 并 CAS snapshot，未知字节持续计费，预算满则 fail-closed admission | 当前无 certificate codec、trusted witness、quarantine segment、snapshot migration CAS 或容量账；PID reuse、multi-rank/NFS、late effect 与 fault-at-every-boundary Golden 待实现 |
| Distributed process-group terminal / claim migration | `DistributedConfig.device_ids` 定义 expected logical rank set；`DistributedRunHandle` terminal、`DistributedWorker.close`、simpler session-runner process-group reap 与 device-effect terminal 是不同证明层。group certificate 需同一 claim/group epoch 的 exact rank-set coverage；unknown effect 先 quarantine，再以 source/effect/claim epoch/ledger revision CAS 接管 | 当前无 durable receipt codec/log/ACK、supervisor incarnation registry、rank-set aggregator、claim migration/charge CAS；跨节点、PID reuse、late-effect 与真机 fault Golden 待实现 |
| Distributed terminal receipt / takeover replay | 当前 `DistributedRunHandle` 仅缓存进程内 terminal；simpler `COMPLETION` 有 canonical little-endian codec、sequence/length/enum 严格校验，reply/reaper ownership exactly-once，但都不是 durable certificate。建议 receipt 绑定 claim/group/supervisor epoch、rank/source/dispatch/effect/scope；ACK-after-durability，duplicate 幂等、conflict fail closed，takeover 先 CAS owner epoch再 replay | 当前无 receipt/log/snapshot codec、durable ACK、supervisor registry、device-effect adapter、rank aggregator 或 fault-at-every-boundary Golden；segment compaction/retention 待实现 |
| Receipt snapshot / rank frontier / segment compaction | cut 必须按完整 epoch/session/rank identity 维护 contiguous vector frontier；snapshot 等价吸收 prefix，`CURRENT` durable publish 是逻辑提交，reader pin 越代后才可整段 GC；straddling segment 保留或先 copy survivor | 建议协议已闭合；当前无 snapshot/manifest codec、compactor lease、reader pin、filesystem/object-store crash matrix 与真机恢复 Golden |

## 六仓版本与覆盖矩阵

| 仓库 | 最近分析 commit | 已覆盖文件/符号 | 覆盖状态 |
| --- | --- | --- | --- |
| pto-isa | [b1d460ee](https://github.com/hw-native-sys/pto-isa/commit/b1d460ee8c001585ede36b68ba3678dc5a226bbf) | 既有 Tile/DMA/GEMM/TPipe/Reduce/Online Softmax 与 recovery；新增 RDMA completion record export 修正、workspace 完整 allocation-plan 边界、revisioned admission token、resource-vector reservation 与 reclaim/census 闭环 | ISA 深挖 45 |
| simpler | [eadca995](https://github.com/hw-native-sys/simpler/commit/eadca995063e8db456228c518120e06879d2b0d9) | 既有 Worker/task、callable residency 与 logical child ownership；新增 `ExecutionEnvironment` 五元组、`BufferLocation` stale-source fence、borrowed/owned teardown 与 quarantine 边界 | runtime/device 深挖（课程 114–117）；external reset receipt WAL、stable device identity 与 recoverable quarantine 待补 |
| PTOAS | [b43b4404](https://github.com/hw-native-sys/PTOAS/commit/b43b440428318953313ac5903c957755958d5197) | 既有 InsertSync/memplan/ReserveBuffer/Pipe ABI、VPTO live range/remat、LLVM/HiVM/Bisheng machine evidence；新增 four-cell RepetitionJoin 的 blocked paired StatisticalSeal、invalid/valid-extreme 与 stopping 边界 | 跨仓持续深挖（课程 107） |
| pypto | [442b793f](https://github.com/hw-native-sys/pypto/commit/442b793f38ab7ff43ab6304d6bc34fb001841f81) | 既有 Tensor→Tile/partition、prefetch、Artifact recovery 与 grouped VF ABI；新增 `hardware_loop` contract、Reg/Mask-only carry、`scf.for iter_args/yield`、dynamic loop-invariant view-origin capture 与 compile tests | 跨仓深挖 31 |
| pypto-lib | [5b8d1e9](https://github.com/hw-native-sys/pypto-lib/commit/5b8d1e9846ff7401f0f8525bc5a5b67c8191c13e) | build_swa_metadata、decode_sparse_attn_csa、golden | 深挖 1 |
| pypto-serving | [272b874](https://github.com/hw-native-sys/pypto-serving/commit/272b87492695f78d44c2e8cfe808f372706de594) | cache metadata、prepared inputs、_run_l3 | 初步 |

## 已确认接口与不变量

- Grouped A5 VF hardware loop 的回边状态分为两条通道：`VecReg`/`MaskReg` 是 immutable SSA，经 `scf.for iter_args`/`scf.yield` 形成下一版本；borrowed UB Tile 是 mutable reference，不作为 iter_arg，跨迭代 ordering 由地址 footprint 与 `membar` 证明。
- dynamic stop 与 loop-invariant dynamic `TileView.start_offset` 可被 helper 捕获，但 PyPTO 不为动态 stop 插运行时范围 guard；capture root/ownership 在调用期间稳定，per-iteration 只改变可分析的 access offset。
- PTOAS 只有在 mask、IV range 与 footprint 能证明相邻迭代 disjoint 时才能省略 latch barrier；RAW/WAR/WAW 分别映射 typed barrier，多个依赖共享 cut 可合并为 `VV_ALL`。`hardware_loop_policy=Require` 与 PTOAS compilation 都不是 final machine instruction certificate。
- Grouped A5 VF adapter 必须同时保留两种表示：caller 的 `TileBuf` identity/effect 供 PTOAS 建跨 pipe dependency，helper 的 borrowed UB pointer/relative offset 供 VMI/VPTO 建内部 footprint；先降成裸指针会丢 caller ownership，只保留 Tile 又无法形成独立 helper ABI。
- `parameter_indices` 映射 helper 参数到 caller 参数，`capture_byte_offsets` 映射每个 caller capture 到共享 UB base；两者索引空间不同。base 选择最小 static `MemRef.byte_offset`，位移按目标 element width 对齐；`TileView.start_offset` 由 VMI access 单独加入，不能重复进入 capture displacement。
- VF memory effect 从 `read` 开始，任一 `reg.store/reg.scatter` 把同 root 累积为 `readwrite`；masked/partial store 不可降成 whole-Tile `write`。caller event 与 helper vecscope membar 分属外部 pipe 与内部 UB hazard，任何一层都不能替代另一层。

- receipt generation 的 logical retirement、physical purge 与 capacity accounting 是三个提交点；Delete Intent 必须先于 destructive effect，tombstone rename 不替代 Reader Pin，physical absence 只有与稳定 identity、当前 owner fence、新鲜 census revision 和未应用的 `intent_id` join 后才能返还容量。
- online compactor 的删除授权必须同时满足当前 owner epoch/fencing token、`CURRENT` 已越代、segment 被 frontier 完整覆盖、无 unresolved dependency、旧 generation reader pin 归零。lease TTL/reader heartbeat 过期都只允许进入 takeover/suspect 流程，不能直接证明旧 writer 或 native path user 已终止。
- receipt compaction 的 snapshot cut 是按完整 epoch/session/rank identity 分组的无 gap vector frontier；`CURRENT` durable publish 只提交逻辑替代，旧 segment 必须等 reader pin 离开旧 generation 且所有 unresolved dependency 已保留后才可整段删除。straddling segment 只能保留或先 copy survivor 并发布新 manifest。
- private artifact 的安全删除不是 build/publish 事件，而是 `PathRefs=0 ∧ InFlight=0 ∧ NativeUse=0`；terminal 后仍须按当前 reaper generation 先 tombstone、再幂等删除，最后以实例 `charge_id` CAS exactly-once release。rename/partial delete/`ENOENT` 都不能越过 identity 核验，删除完成前继续计入 retained bytes。
- dead-letter 只表示自动删除预算耗尽，不表示 physical bytes 已释放；`DELETE_RETRY/DEAD_LETTER` 都保持 charge。admission 必须原子满足 `live + quarantine + dead-letter + reserved + recovery headroom <= physical budget`，backoff/jitter 无权替代 generation CAS 或 physical absence 证据。
- Artifact per-key flight/flock 只去重同一 identity；不同 key 的并发 builder 必须在调用 builder 前以 ledger revision + census revisions CAS 同一 capacity state。fresh `PUBLISHED` 的 reservation 要转换为 shared live + active private charge，不能因出现 shared handle 就释放。
- cache root 与 private root 可能位于不同 filesystem；admission token 必须携带 `peak_bytes_by_filesystem`，并对每个 filesystem 保持 capacity invariant。`statvfs` 只有在所有 writer 受控或 volume/quota 隔离时才可升级为 hard authority。

- immutable evidence append 与 canonical state apply 是两个线性化域：前者允许 validated multi-writer/idempotent duplicate，后者连同 reset/free 必须以 `owner_epoch + expected_revision` CAS 单写；late witness 不跨 attempt/generation，也不重开 terminal state。
- missing trace/event/semaphore witness 只能证明当前 evidence set 不闭合，不能证明 native action 未发生；timeout 是控制事件，不是 negative witness。
- reconciliation 必须按 frozen contract 重放 identity、schema、digest 与 backend topology closure；late witness 只属于原 attempt，wrong-generation/unknown-schema/conflict 均保持 `UNKNOWN/quarantine`。
- `Complete` 与 `ResetCovered` 必须分开：前者可证明 computation closure，后者只在 scope 覆盖全部 participant/pipeline/generation 时证明旧动作不再触碰 backing。
- allocator 只消费当前 owner 以 expected revision 原子应用的 canonical state；adapter、joiner、timeout 或 notify 均无权直接释放资源。
- fresh census 只提供带时刻的容量证据；只有绑定 pressure epoch、expected census revision 与完整 resource vector 的 conditional reservation 才授予 admission。`Workspace.bytes` 不是 backend 总 charge，token expiry 也不撤销已开始的 allocator 副作用。
- Artifact per-key flight/flock 只串行化同 identity 的 builder/publication，不等于 shared capacity serialization；不同 key 的构建要由 revisioned quota ledger 原子保持 `committed_bytes + reserved_bytes <= quota_bytes`。reclaiming bytes 未物理删除并经 fresh census 确认前不可复用，crash-after-rename 必须先 reconcile valid final。
- Artifact reservation fairness 是带前提的 liveness，不是容量 safety：只有 requester仍 eligible、size不超过quota且系统最终产生足够可提交容量时，才承诺最终 grant；排序策略无权突破 quota invariant。
- pure fit-first 虽然 work-conserving，却可能让大 Artifact 被持续小请求饿死；bounded bypass耗尽后必须为最老 eligible ticket保护后续 release/reclaim headroom。
- same-key leader必须先于 shared capacity reservation，避免多个进程为同一 key 重复占额；WAITING cancel无容量 effect，GRANTED/BUILDING cancel只有在 owner fence或publish reconcile闭合后才能返还 reservation。
- revision notification只授权完整 recheck：waiter必须按 `observe revision → subscribe → re-read → unchanged才sleep` 防 lost wakeup，notify本身不是 grant。
- `BuildDisposition.PRIVATE` 是 builder 已完成但没有 reusable shared handle 的可用结果；compiler exception/cancellation必须传播，不能伪装为 cache fallback。private value可能继续引用私有目录，当前没有 automatic cleanup。
- deadline/SLO 只在已有授权路径之间选择，不能授予容量：shared bytes、private retained bytes与compile slots必须各自原子grant；cache root之外的目录也不是免费空间。
- WAITING取消没有capacity effect；一旦shared/private grant或builder开始，caller timeout只能记录cancel intent，必须等terminal/reconcile证据后才能返还资源。
- 编译期 resource requirement 与 runtime lease binding 必须分离：Artifact/cache identity 记录稳定需求，dispatch 以 hidden slot 借用 concrete workspace；地址、token 和 completion identity 不进入 reusable kernel definition。当前实现的具体稳定域是 Worker lifetime，而非 per-kernel/per-device generation；close 后即使地址相同也不能继承旧 binding。
- opaque handle 的类型相等不等于实例同源：prefetch context/event/session 只能由本地 producer 产生并在同 invocation use-graph 内闭合；跨参数、返回、metadata、alias 或 cross-context wait 必须 fail closed。
- outlined-kernel definition reuse 只减少代码对象，不得删除 caller 的 Call/Submit，也不授权并发 dispatch 共享 ACTIVE lease；dispatch 数、reservation 与 completion record 必须逐实例保留。
- canonical terminal verdict、native release receipt 与 capacity ledger release 是三个线性化点；durable outbox 先记录 action 意图，只有强 witness 或 generation-fenced reset census 才能把 capacity entry 幂等转为 released。
- `TFREE` 归还 TPipe FIFO credit，不是任意 HBM free；A2/A3 TileData release 折叠在 `TPOP`，A5 explicit signal 不是自幂等操作，CPU_SIM outstanding queue 也不提供跨 crash durable receipt。
- ambiguous non-idempotent apply 不能 blind retry、不能回滚已提交 terminal verdict，也不能按“预期差量”返还容量；必须保留 `RELEASE_PENDING`、fence 旧 generation，并以补偿记录和 fresh census 修复 ledger。
- ABA 必须分成两个证明域：generation-bound tombstone 只拒绝旧软件 evidence；旧 DMA/NIC writer 对同址新 allocation 的物理污染只能由覆盖完整 queue/session/registration scope 的 drain/reset fence 排除。
- 安全复用必须 retire-before-reuse：`NoOldWriter` 证据先落盘，再提交 tombstone 与 action-keyed capacity release，最后初始化并 register 新 generation；先 free 后补 tombstone 存在不可接受的同址暴露窗口。
- SDMA persistent `nextPostId` 和 58-bit exhaustion fail-closed 保护同一 workspace 生命周期，不能被扩大解释为跨 destroy/reallocate 的 allocation identity。
- completion watermark 必须是 generation-bound、无洞且已持久化摄取的 logical frontier：SDMA 逐 queue，URMA 逐 `(peer,jetty)`；瞬时最大 record、raw CQ owner bit 或不同 domain 的数值最小值都不能替代。
- tombstone 可压缩要求 producer domain 由 completion frontier 或 scope 完整的 reset certificate 全覆盖、所有 active reader ack 越过 tombstone revision、checkpoint 吸收 `retired_through` 与未决债务；三者是不同坐标空间的合取。
- compaction 必须 manifest-first：先原子发布包含 retired summary 的 checkpoint，再 fencing/reload reader，最后幂等删除旧 segments；反序在 crash 后会同时丢失 tombstone 和替代摘要。
- current `AsyncCompletionRecord.addr` 是 workspace/session 有效期内的 borrowed GM/CQE view，不是 durable identity；落盘前必须绑定 `allocation_id + generation + domain + logical_sequence + owner_epoch`。
- atomic cutover 的权威点是 versioned manifest 的唯一 `CURRENT` pointer CAS/rename：pointer 未切时新对象全是 orphan，pointer 已切后旧对象只能形成可重试空间债，不能再参与状态选择。
- snapshot 覆盖到 revision R 时，replay 必须从 R+1 开始且无无法解释的 gap；checksum 证明字节完整，不证明 snapshot 与 segments 来自同一 cut。

- 跨 backend 证据连接必须先匹配 stable `operation_id + attempt_id + owner_epoch + execution_domain + workspace_generation + backend_profile`，再验证 causal edge；physical event ID、地址、worker sequence 与 timestamp 都不能替代时间身份。
- logical causal DAG 可以统一，native topology 不可抹平：A2/A3 mode2 broadcast/reduce 压缩多条逻辑边；A5 必须逐 subblock、逐 pipe 验证 closure；CPU_SIM 跨 worker edge 必须由 launch/event adapter 提供。
- evidence closure 只在 participant set、typed edge、generation、digest 与 backend scope 全部闭合时成立；缺失、冲突、重复但 payload 不同或 wrong-generation evidence 必须 `UNKNOWN` 并维持 quarantine。
- correlation identity 必须 register-before-submit；completion 后从日志反推 ID 会在 crash-before-log 时留下 untracked action。

- structured admission 的最小正确性边界是：verdict 区分 `AdmitNow/Retryable/RejectPermanent`；recovery priority 只授予能减少 ownership debt 或补齐终态事实的工作；waiter 不得持 ledger/allocator/admission/binding 等 progress dependency；notify 只授权 recheck，不授权复用。
- revision-based wait 必须覆盖“判定后、注册前”的竞态：订阅 observed revision 后再次比较，状态已变化就不睡；醒来重新执行完整 capacity + permission 检查。
- 跨 crash 的 no-lost-wake 依赖 durable level state，而不是可靠 edge notification：状态与 revision 同事务提交后，即使 owner 在 notify 前崩溃，waiter 也能通过 reconnect/full reload 看到新 revision。
- `RECOVERY_ONLY→NORMAL` 必须以当前 owner epoch 与 revision 为 expected value，原子提交 `mode=NORMAL`、`revision+1` 与 `admission_generation+1`；debt、reserve 和 mode 分步写会暴露撕裂快照。
- simpler `WorkspaceManager` 已实现 runtime-owned whole-block ledger：capacity 只回答 fits，overwrite permission 必须等所有 run reference 按真实 drain/copyback/binding facts 退休。
- `ref_count==0` 不等于可 eviction：current backing 属于 device context；只有 obsolete、unreferenced、unquarantined、无 retained mapping 的 generation 能为增长腾预算。
- context 在退休证据闭合前销毁会 quarantine 其仍引用的整个 allocation；terminal sweep 的 `KeepIt` 将 charge 从 `reserved_bytes` 移入 `relinquished_bytes`，不代表 HBM 已 free。
- `workspace_budget_bytes` 是 same-process L2 四类 workspace region 的 hard bound，超限同步拒绝且不改变 published state；`coverage_is_partial=1` 明确它不是 device-wide ceiling。
- `SimplerWorkspaceReport` 排除了 external tensors、run-result/diagnostics、code/ELF、RTS arguments、provider memory；因此 watermark 的 denominator 必须来自 device-wide census，而不是 `reserved_bytes/limit_bytes`。
- retained scheduler-state 每 pipeline slot 独立、fit 时复用且不 shrink；growth 先分配 replacement 再释放 predecessor，释放失败时 current 与 failed predecessor 同时存活，后续 growth fail closed。
- cleanup reserve 只覆盖 progress path 在同一受限 ledger 内的真实 peak；cleanup 不从该池新增内存时 `R_progress=0`，不能保留经验百分比。
- pressure 退出至少需要 `reserved<=L`、cleanup debt 为 0 且 proof 可用；low watermark 只减少抖动，不能替代 ownership/terminal evidence。

- `AsyncLeaseToken` 的最小 identity 必须绑定 execution domain、session generation、submit sequence、src/dst owner-generation-range 与 immutable payload hash；同一 token ID 的不同 payload 必须 fail closed。
- register-before-submit 消除的是“设备可能已接受、registry 却完全没有记录”的 untracked submit；它不能区分 crash-before-submit 与 submit 生效后、状态记录前崩溃，故恢复的 durable `PREPARED` 必须视为 `MAY_HAVE_SUBMITTED`。
- `Wait()==true` 是进程内 completion evidence，不是 durable reuse authority；只有同代 `COMPLETED` record 持久化，或可信 backend query/reset fence，才允许 retire/quarantine release。
- recovery 必须先重建 outstanding-range quarantine，再开放 allocator free list；否则扫描 WAL 期间就可能把旧 dst 发给新 generation。
- SDMA `AsyncEvent.handle` 只编码 `postId + queueCount`；valid handle 不证明 descriptor 已跨过 doorbell，aggregate `DEFER` 可返回尚未 publish 的 future event。
- completion query 必须绑定 backend、execution domain、session/workspace generation、physical post 与 owner-range；相同地址或相同 postDone 数值不能证明同一历史。
- logical leases 共享一个 physical post 时，若 backend 没有 per-SQE completion，必须按整个 post 共同 retire；任一 queue 未完成都不能提前释放子 range。
- `DomainReset` 与 `Completed` 是两类证据；stream destroy/workspace free 调用本身不证明旧 SQ/CQ 已停止写。late-write canary 用于验证 reset/fault path，不能单独授权复用。

- compiler `PlanMemory` 只拥有静态 root/lifetime/reuse group/offset 事实，不能以 SSA `freeIndex` 或相同 planned offset 授权 runtime allocation 复用。
- runtime lease release 必须等待所有相交 range 的同 execution-domain、同 owner generation terminal evidence；证据丢失或 registry crash 时默认 quarantine。
- pypto 当前以 retained Buffer/对象身份区分同地址的新旧 allocation，证明 pointer equality 不足；但该机制尚未关联 async event/range，不能单独阻止迟到 DMA。
- `reuse_epoch`/generation 只用于拒绝 stale evidence；若没有 non-reuse、quarantine 或可信 domain reset，它们不能成为物理执行 fence。

- pointer、view 与 allocation certificate 是三个层次：raw pointer 只有地址/类型/空间，shape/stride 只是索引映射；外部 allocation facts 必须来自 trusted runtime/allocator，PlanMemory-owned local buffer 可静态生成 certificate。
- function argument index 不能作为 owner identity；两个参数可能 alias，同一参数也可能是 interior pointer。对齐保证必须显式有界，PlanMemory slot reuse 或 host free/reallocate 后必须更换 generation。
- `Proven/Disproven/Unknown` 描述证据，`Direct/Fallback/Reject` 描述后端决策，`Strict/PolicyRelaxed` 描述接受模式；三者不可互相替代。
- missing extent/range/alignment 是 `Unknown`；已知 candidate envelope 超过 guard 是 `Disproven`；`load-safety=policy` 放行时 proof 不得升级为 `Proven`。
- 跨 backend parity 固定 shared intent/certificate并验证每个 candidate/verdict 自洽；candidate envelope不同可以得到不同 proof class，但最终 semantic result必须一致。
- `PTOValueEvolutionAnalysis` 的 `expressionCache` 只对当前 `func::FuncOp` IR 快照有效；base/offset/type/loop/range mutation 后，旧 expression 与依赖它的 address fact 必须失效。
- 当前 `VMIMemorySafeReadProof` 在一次 VMI lowering decision 内构造并立即消费，没有跨 pass 持久化；未来 shared verdict 若进入 IR/cache/side table，必须同时实现 dependency fingerprint 与 invalidation。
- pointer 数值相等不证明 allocation continuity；owner lifetime 结束或相同地址被新 generation 复用时，旧 extent/guard certificate 必须失效。
- policy change 可以改变 `Direct/Fallback/Reject`，但不能把旧或不足的 proof 升级为 `Proven`；mutation 后必须先重建事实，再应用 policy。
- stateful `vldas+vldus` 解决非对齐 instruction selection，不保证 physical read set 等于 semantic read set；`policy/warn` 的 early success 仍是 Unknown 的显式放行。
- runtime guard 必须验证 `owner/range/candidate/no-wrap/generation` 的同一快照；guard false 只有 exact fallback 或 reject，不能回到相同 over-read candidate。
- loop safety guard 只有在 owner、extent、trip count、stride、candidate 与 generation 覆盖全部迭代且保持不变时才能提升；`VPTOGuardedLICM` 的 scalar/address LICM 不能替代该证明。

- 当前 VPTO backend 执行 `appendVMISemanticPipeline→VMIToVPTO`，EmitC backend 则从 Tile-level `pto.tload/tstore` 进入 `PTOToEmitC`；两者尚未消费同一个 shared `MemoryAccessIntent`。
- 跨 backend parity 比较 semantic result、`Proven/Disproven/Unknown` proof class 与 stable reason code，不要求生成相同 instruction sequence；candidate-specific fallback 能力可以不同。
- shared seam 必须冻结 direction、semantic coverage、shape/dtype/layout 与 owner/guard/range/lifetime；backend candidate 必须显式报告 physical read envelope 或 exact write set、alignment、scratch、completion 与 fallback。
- Allocation coverage 必须把 owner/guard、dynamic offset range、backend physical envelope 与 lifetime组合；地址 recurrence、descriptor lowering或same-root任一项都不能单独替代该证明。
- `memref.subview` 保留owner并平移base，view extent不新建allocation；`pto.addptr`只增加typed offset；phi-like合流保留所有可达owner候选；`scf.for`必须证明initial/backedge owner集合稳定及range/no-wrap。
- 证明结果必须区分 `Proven / Disproven / Unknown`；`Unknown`只能走runtime guard、exact fallback或fail closed，不能被默认offset/对齐降格为fast path。
- `PTOAddressAnalysis` 只提供 current access 的 root、typed offset/unit、element width，以及可证明的 byte/unit delta、同 root difference 与 remainder/alignment；它不拥有 read/write direction、allocation extent、alias、coverage 或 padding definedness。
- 当前 `VMIMemoryAccessPlan` 已包含 direction、segment address/coverage/transfer/readSafety、valueType、paddingValue 与 layoutSupport，但它只在 `VMIToVPTO` 内瞬时存在；`paddingValue` 尚未 materialize，EmitC 不消费该 plan。
- 跨 backend plan 的最小结构是 shared intent + backend candidate：前者冻结 semantic coverage 与 allocation/guard/fill provenance，后者给出 target、transfer、alignment 与 physical envelope；合法性分别检查 `Pread⊆guard`、`consumerRead⊆semantic∪fill`、`Pwrite=semantic` 与 owner lifetime。
- AddressAnalysis 的 `Unknown(reason)` 不得转换为零 offset、默认对齐或同 root；依赖 analysis 的 rewrite 必须先完成 plan/legality，再统一 mutation，mutation 后旧结果失效。
- `VMIToVPTO` 是 layout-assigned logical VMI value 到有序 physical VPTO value list 的 1:N 转换；pass 成功后不得残留任何 VMI op/type。
- load over-read acceptance、address readability 与 padding definedness 是三份独立证明；默认 `load-safety=policy` 只放行前者，不能推出设备不 fault 或 consumer 可观察 padding。
- store physical write set 必须与 semantic active set 精确一致；aligned arbitrary mask、unaligned Dense/Prefix 与 unaligned Predicate 必须按 instruction coverage 能力分流。
- VMI semantic pipeline 只用于 VPTO backend；EmitC 不运行 `VMIToVPTO`，因此跨 backend valid/guard/fill contract 不能依赖该 pass 自动成立。
- Tile capacity shape 是静态资源/type contract；valid region 是本次运行的真实语义域。
- Valid region 是左上角连续前缀；区外元素除非指令明示，否则不得假设为零或保持不变。
- Tile location 与 layout 都参与指令合法性；shape/dtype 相同不足以证明两个 Tile 可互换。
- `TMOV` 的合法性键必须包含 target、source/destination TileType 与展开后的 layout；A5 的 Vec ND→NZ/ZN 命中显式重排分支，A2/A3 generic Vec copy 不能替代该语义。
- `TileLeft` 是 target-conditioned source alias：A2/A3 展开为 ZZ，A5 展开为 NZ；`TileRight` 在两代均为 ZN。同名 alias 不构成跨 target physical ABI。
- A5 ND→ZN 要求同 dtype、`Rows % (32/sizeof(T)) == 0` 且 `Cols % 16 == 0`；逻辑有效域必须被 source 已初始化域覆盖，完成后的跨 pipe consumer 仍需显式或编译器生成的同步。
- A5 fractal-tail 验证必须把 compile-time reject、runtime fail-closed、raw physical mapping 与 consumer E2E 分开；destination zero-init 不能充当缺写 oracle，dynamic gate 必须先于任何 gather/store。
- 当前 CPU_SIM、A2/A3 与 A5 的 `TRESHAPE` 都让 destination alias source backing；它不产生独立 storage，不 compact padding，任一 handle 的 liveness 不能单独决定 backing 可复用。
- `TTRANS` 的二维语义是 `dst[c,r]=src[r,c]`，source valid `[R,C]` 变为 destination valid `[C,R]`；src/dst 必须拥有独立可写区，区外值不属于指令承诺。
- A2/A3 普通 `TTRANS` 的对齐路径使用 `tmp` 再 UB copy，非对齐路径可直接写 dst；A5 普通路径以 gather/scatter 写 dst 且不读取 `tmp`，但公共 ABI 仍保留该 operand。
- partial-valid layout 组合的最小正确性条件是 `mapped consumer read set ⊆ source valid set ∪ specified fill set`；valid element count 相等不能替代坐标/offset mapping。
- `TRESHAPE` 不传播 destination valid metadata；若 source 每行含 padding hole，flatten 后的连续 valid prefix 可能直接把 padding 重新解释为数据。
- A2/A3 generic Vec `TMOV` 以 source/destination valid 交集限定逻辑域，但按 32 B block 取整物理搬运；padding 被 burst 触碰不自动构成语义错误，consumer 观察到未定义 padding 才破坏 contract。
- GlobalTensor 不拥有 GM；其有效期不得超过底层 allocation，且 stride 单位固定为元素。
- 五维坐标到 GM 的元素 offset 是 `Σ(ik×stridek)`；layout 负责从 Tile `(row,col)` 恢复五维坐标，不能替代 stride。
- ND 的 `validRows=shape0×shape1×shape2×shape3`、`validCols=shape4`；DN 的 `validRows=shape3`、`validCols=shape0×shape1×shape2×shape4`。
- A2/A3 plain ND/DN `TLOAD` 额外受 32 B、`nBurst<4096` 与 backend gap 表达约束；CPU-SIM 数学可执行不等于设备路径合法。
- `TASSIGN(GlobalTensor)`、IR `partition_view` 与 TPipe `subOffset` 分别属于 pointer rebase、逻辑子视图与 transport slot 字节偏移，单位和 owner 不得混用。
- Scheduler/CacheManager 拥有 physical block ID；Serving 打包固定形状 shared tensor。
- SWA 页内连续性允许 page-run；compressed top-k 没有相同保证。
- gather_row.shapes 是静态盒子，valid_shape 是运行期传输范围；必须同时限制目标 subview 与 GM partition。
- Event 是跨 pipe 依赖边；Record/Wait 生命周期必须闭合。
- Auto 模式把放置和同步责任交给编译器，不代表硬件不需要同步。
- PlanMemory 的 SSA last use 只释放地址规划资格，不证明异步 pipe 已完成；重叠字节的旧 readers 完成前，新 writer 不得获得 physical ownership。
- level1/level2 的跨 root reuse contract 要求 PlanMemory 先物化地址，再由已启用的 InsertSync 或等价方案覆盖物理 RAW/WAR/WAW；PlanMemory 单独成功不是完整正确性证明。
- 已知本地物理范围以同 address space 的半开区间比较：端点相接不 alias，不同 SSA root 仍可 alias。
- modern PlanMemory 的 `freeIndex == allocIndex` 是 touching，只免除 strict lifetime overlap；是否共址还必须通过 target-specific 与 semantic no-alias hard gates。
- A3 target gate 只拒绝 `loadDerivedRoot + split-TPOP-derived operand + same DPS writer index` 的组合；它不是“所有 TPOP 永不复用”的全局规则。
- reuse cost 只在 hard gate 通过后选择 group/fresh address；容量压力可改变性能偏好，但不能放松正确性 gate。
- allocator 负责 op 内 storage alias 合法性；InsertSync 负责可由同步边表达的跨 op physical ownership handoff，二者不可互相替代。
- branch-exclusive 豁免只覆盖同一 `scf.if` result 位的对向、本地 root；同一分支 root、外层捕获 root、不同 if root 不因“属于控制流”自动互斥。
- `valueToRoots` 必须对 select、view、region yield/result 做集合闭包；merged alias 的每个可能 root 都必须参与 lifetime、semantic conflict 与 group pairwise gate。
- 任一 root 进入 `scf.for/scf.while` 的 loop-carried closure 后，单次迭代的 branch exclusivity 不足以证明跨 back-edge 不共存，必须取消 phi 豁免并把 lifetime 扩展到整个 loop。
- CPU-SIM 可验证数学语义，但不能单独证明真机跨 pipeline event 正确。
- simpler 负责 task 依赖与运行时序，不解释 KV 分页或 ISA 内部 Tile 语义。
- A2/A3 `DIR_BOTH` 的 C2V/V2C 是两条独立 GM ring；V2C base=`GM_SLOT_BUFFER+SlotNum×SlotSize`。
- 两方向独立 flag 只保证逻辑顺序，不保证 payload 物理隔离；producer 与 consumer 必须共享完全相同的方向 base。
- `pypto` workspace 分配、pipe offset 与 `pto-isa` 地址计算构成跨仓布局 ABI；扩容必须先于启用第二段地址。
- 一个仍在途的 payload 在 ready 到 free 的生命周期内必须独占其完整物理字节区间。
- `TMATMUL` 只消费已经位于 L0A/L0B、role/layout 合法的 Left/Right Tile；普通 Mat Tile 必须先经 `TMOV` 转换。
- K 分块 GEMM 的首 slice 必须初始化 Acc，后续 slice 必须显式累加；fp32 Acc 在全部 K-loop 和 FIX store 完成前保持所有权。
- L1/L0 ping-pong 既需要 MTE2→MTE1→M 的正向可见性，也需要 M→MTE1→MTE2 的反向 slot 复用依赖。
- `gemm_basic` 的 B 逻辑 shape 是 `[K,N]`，物理 ABI 是 contiguous `[N,K]` DN；host transpose-copy 与 kernel layout 必须一致。
- 不同 memory space 可以使用相同数值 offset；`TASSIGN(..., 0x0)` 只在各自 L1/L0A/L0B/L0C 地址域内解释。
- A2/A3 `TMOV(Mat→Left/Right)` 要求 source/destination 静态 shape 相同；它改变 memory location，并按 operand role 选择物理 block routing，不可按同 shape memcpy 删除。
- A2/A3 half 的 Left/Right fractal 基块为 16×16；`Transpose` 分支表示 inner-fractal orientation mismatch，不等同于数学矩阵转置。
- 默认非 compact Left/Right 路径按静态 capacity 组织 MTE1；dynamic valid 不自动缩短搬运，且 destination valid 不得超过 source 已初始化区域。
- CPU-SIM 的逐逻辑元素 TMOV 与 A2/A3 设备 TileLeft alias 不同，只能证明数学语义，不能证明 MTE1 block order。
- Compact tail 必须满足 `capacity ≥ aligned envelope ≥ semantic valid`；MTE1 可多搬对齐 padding，但不得据此缩小 L0 allocation。
- `PadValue::Null` 不承诺 invalid envelope 为零；GEMM 的数学边界必须由 `mad(m,k,n)` 与有效区 TSTORE 重新收紧。
- Compact 只改变 L1→L0 MTE1 extent；若 GM→L1 仍加载完整 base matrix，不能由此推出 HBM/MTE2 或端到端收益。
- `KAligned` 属于 caller-owned Tile 状态；进入读取该字段的 float Compact/TMATMUL 路径前必须有确定初始化。
- PyPTO `tile.load` 的 `shapes` 决定 Tile capacity，`valid_shape` 同时决定 partition sizes 与 destination Tile valid；两端必须共享同一语义有效域。
- `partition_view` 不分配、不复制、不拥有内存；其生命周期受 source Tensor allocation 支配。
- partition offsets 与 strides 都以元素计；PTOAS 通过 signed 64-bit `Σ(offset×stride)` rebase pointer，result shape 取 partition sizes，stride/layout 继承 source。
- 低 rank TensorView/PartitionTensorView right-align 到 rank 5 只是 descriptor 规范化；左补 shape=1、offset=0、size=1，不构成 transpose 或数据搬运。
- final `TLOAD(dst, src)` 信任已经物化的 GlobalTensor descriptor，不重新计算 bounds/stride；动态 OOB、整数宽度和 layout 合法性必须在更早阶段守住。
- A2/A3 TPipe 的 data-ready 是逐 entry 的 record/wait；free-space 才按 `SyncPeriod=(SlotNum<=2?SlotNum:SlotNum/2)` 批量通知与消费，两条同步通道不能合并记账。
- free credit 代表一批按序释放的 `SyncPeriod` 个 slots；producer 只有在 `tileIndex>=SlotNum` 且位于周期边界时才能消费，保证首次 wrap 前不覆盖在途 payload。
- 正常完成时必须满足 `notifiedFree = steadyWaited + destructorDrained`；析构后同一 FlagID 的 credit 余额必须为零，否则多 drain 会死锁、少 drain 会污染下一 dispatch。
- `countPendingFreeCredits(prod.tileIndex)` 隐含所有 produced entries 已被 consumer pop/free；它是正常退出 drain，不是 producer/consumer 数量不匹配时的 cancellation protocol。
- `TROWSUM` 只读取 source 的 `validRow×validCol` 前缀并只定义目标第 0 列的 `validRow` 个值；目标 capacity 的其他元素 unspecified。
- `TCOLSUM` 只读取 source valid prefix 并只定义目标第 0 行的 `validCol` 个值；binary 与 sequential 路径数学等价但依赖链、scratch traffic 和浮点累加顺序不同。
- Reduce scratch 在指令完成前由该调用独占且不得与活跃 src/dst 别名；A2/A3 `TROWSUM` 使用 tmp，A5 当前仅为公共 ABI 保留同一 operand。
- 完整输出 allocation 的初始化属于调用方或测试 harness 责任；已合入 `TMULS→TROWSUM` 测试修复通过 memset 非语义区，而不是改变 reduce 的数学定义。
- sum 的 accumulator dtype 与顺序属于数值 contract；当前设备主路径通常同 dtype，CPU widening 能力不能自动外推到 A2/A3/A5。
- 多 Tile softmax 必须维护每行 running max 与 running denominator；各 Tile 的局部 softmax 不能直接拼接。
- `alpha=exp((old_max-new_max)×scale)` 必须同时重标定旧 global sum 和旧 running output numerator；两侧使用不同 alpha 会静默破坏 attention 结果。
- `m2_global_max/l2_global_sum` 跨 S1 Tile 持有，`l1_exp_max_ififo[slot]` 活到匹配 GU 消费，`runningOTile` 活到最终除 global sum 并 store；这些 buffer 不得提前复用。
- P、PV 与 alpha 必须共享同一 `tile_id`/ring-slot identity；TPipe ready/free 只解决可见性与回收，不替代 sideband identity。
- 当前 FA 主循环以 `S1/Tile_S1` 取 Tile 数；单指令支持 valid tail 不等于整个 kernel 支持非整除 S1。
- 四阶段 FA 只有两个可并行资源域：Cube 上 QK/PV 同域串行，Vector 上 P/GU 同域串行；跨域由 QK C2V、P V2C、PV C2V 三条 FIFO 解耦。
- `EXP_RING==QK_PRELOAD` 是当前调度的 hard invariant；steady state 必须先 `GU(t)` 消费 `alpha[t%ring]`，再由 `P(t+preload)` 复用同一槽。
- 对 N 个 KV Tile，prologue 产生 preload 个 QK/P，steady 处理 `N-preload` 个旧 GU/新 P 对，epilogue drain 最后 preload 个 PV/GU；每个 Tile 四阶段恰好一次。
- 默认 `S1_TILE=256` 时 QK/P/PV 三类 8-slot GM ring 每 block 合计 2 MiB；这属于 transport backing，不能与 192 KiB Vector UB 预算混算。
- PTOAS `InsertSyncAnalysis` 以 root buffer/view alias 和地址区间识别 RAW/WAR/WAW；同 pipe 依赖生成 barrier，跨 pipe 依赖生成 set/wait，控制流与零次循环必须保守处理。
- `PIPE_V` 删除只能在依赖证明成功后进行；解析未知、调用签名变化或变量身份无法恢复时必须 fail-closed 保留 barrier。
- 当前 `gu` matcher 实际允许 `TROWEXPANDMUL → barrier → TADD` 中不存在任何 `wait_flag(PIPE_MTE2, PIPE_V)`；这比文档声称的目标 pattern 更宽。
- 当前 softmax matcher 只识别 `vN` Tile 名并假设第一个 Tile operand 是 destination；解析失败返回空访问集，进而可能把真实依赖误判为无依赖。
- 最终输出数值测试与端到端 latency 不能证明删 barrier 后不存在低概率调度 race，也不能把多项调优的总收益归因给同步删除。
- `BaseMemInfo` 是 compiler 侧访问证据，不拥有运行时内存；依赖判断必须同时考虑 address space、root/view、候选地址区间、字节包络与 unknown-range。
- `InsertSyncAnalysis` 的 RAW/WAR/WAW 分别来自 `now.use×front.def`、`now.def×front.use`、`now.def×front.def`；同 pipe 生成 barrier，跨 pipe 生成共享 `kSyncIndex` 的 set/wait。
- loop body 可能 zero-trip，body 内 `alreadySync` 不能提升到外层；if/else 只有两条路径都覆盖时才能提升同步事实。
- slot-keyed dynamic event 只排序 `slotSSAExpr % slotCount` 对应的 lane，不能作为另一个 region 或整个 pipe pair 的覆盖证据。
- 普通 event ID 池按有向 `(srcPipe,dstPipe)` 隔离且每池 8 个 ID；event 生命周期冲突无法消解时必须在原程序点降级 `PIPE_ALL`。
- `SyncOperation` 从 analysis 创建，经 motion/remove 更新挂载位置与 tombstone，再由 allocator 填 `eventIds`，最终由 `SyncCodegen` 物化为静态或动态 flag/barrier；pass 结束后分析对象统一释放。
- modern PlanMemory 的 `rawBytes` 先按 address-space alignment 得到 `slotBytes`，multi-buffer 的 `totalBytes=slotBytes×slotCount`；每个 address space 独立受 `MemSpec.capacityBytes` 约束。
- `orderBySize` 只对 VEC/BIAS/SCALING 等非 Cube local space 生效；MAT/LEFT/RIGHT/ACC 保留 `allocIndex/stableOrder`，不能把 largest-first 当作全局排序。
- 当前 placement 不是 literal first-fit：每个 root 遍历全部 legal `ReuseGroup`，并与 fresh group 以 `fits → reuseCost → projectedPackedBytes → stable group order` 比较。
- fresh group 的基础 cost 为 1；capacity pressure 可在 fresh slack 小于 `max(totalBytes, alignmentBytes)` 时强制选择已 fit 的 legal reuse，但不能绕过 lifetime/phi、target 或 semantic gate。
- `ReuseGroup.sizeBytes` 取 member `totalBytes` 最大值；顺序 pack 的同一 space 通常不会产生任意中间 hole，主要浪费来自 slot rounding、group max slack 与早期 group 扩张造成的 tail growth。
- group 构建完成后才 materialize offsets；任何 end 超过 capacity 都 fail closed，不回滚、不放松 correctness gate。真正合并 occupied interval 并做 aligned first-fit 的是后续 `reserve_buffer(auto=true)`。
- `ReserveBufferOp` 以 byte count 请求 VEC/MAT local range，结果是 `i32 base`；它没有 Tile shape/dtype/layout，也没有运行时 allocator 生命周期。
- Level 1/2 的 reserve 地址 owner 是 PlanMemory，只允许 `auto=true` 且输入不得预填 base；Level 3 的 owner 是作者，只允许 `auto=false` 与显式 base。
- auto placement 必须用 `alignUp(size, alignment)` 形成半开占用区间；每个成功 placement 都必须把新区间提交给 allocator 账本，不能只返回地址。
- `verifySemanticNoAliasRanges` 只检查 op 声明的 Tile/view no-alias operand pairs，不枚举所有 ReserveBuffer/Tile ranges，不能替代全局布局 verifier。
- frontend pipe `id` 只在单个 function 内将 data op 绑定到 init；跨函数 peer 配对不要求两端 id 相等。
- local peer Pipe 的 module identity 是 `(reserve owner function, reserve name, direction)`；普通 component 必须恰好有两个 init、两个不同参与函数并同意 direction/slot/global contract。
- `reserve/import` 物化的 `i32 base` 属于 payload byte-address domain；`flag_base` 属于 `[0,16)` 同步 ID domain，二者不可比较或共用 allocator。
- 单向 Pipe 占两个偶数对齐 flag ID，`DIR_BOTH` 占四个；只要两个 component 共享任一参与函数，其 flag 半开区间就不得重叠，参与函数集合完全不相交时允许复用。
- `flag_base`、direction、slot sizes/counts 与 nosplit 被编入 `TPipe<...>` 模板 token；local/GM base 作为构造 value operand 传入，后续 TPUSH/TPOP/TFREE 从 handle defining init 恢复同一 token。

- GlobalData `TALLOC/TPUSH/TPOP/TFREE` 只转移 slot 访问资格：`TALLOC/TPUSH` 之间由 producer 独占，`TPOP/TFREE` 之间由 consumer 借用；descriptor SSA lifetime 不得代替 FIFO ownership lifetime。
- split consumer 可以看到 half-view，但 ring stride 与 `SLOT_SIZE` 始终按切分前 full entry 计算；`SLOT_NUM` 也不由 split 改变。
- A2/A3 TileData `TFREE(Pipe&)` 是 API 对称 no-op，因为 free-space notification 已折叠进 TPOP；GlobalData TFREE 仍是实际 release boundary。
- `PTOInferValidatePipeInitPass` 拒绝同一 peer component 混用 split=0 与非零 split，但不要求所有非零 split 枚举完全相同；旧设计文档的“任意混用”结论已滞后。
- `PTOVerifyTFree` 的 matching 只按同 block 后续相同 pipe handle，且禁止同 pipe 多 outstanding pop；它不证明 producer 余额、CFG path balance、entry identity、split matching 或额外 free。
- 可选 pass 的存在不等于默认 pipeline 保证；当前 main pipeline 未加入 `createPTOVerifyTFreePass()`，标准 `ptoas` 成功不能推出该生命周期检查已运行。
- TPipe 安全必须按动态路径比较 peer 的 transaction delta：branch 跳过完整 transaction、loop 每迭代净余额为零是最容易证明的结构；函数级静态调用次数相等不足以保证安全。
- A2/A3 `TPipe::~TPipe()` 的 `countPendingFreeCredits(prod.tileIndex)` 只等待消费者按协议应已发出的残余 credit；它不会创建 credit，也不是 cancellation/reset。不对称路径会在 TPOP、稳态 TPUSH 或析构中 stall。
- 下一 dispatch 安全依赖上一 dispatch 的 flag baseline；正常路径的精确 drain 与连续 dispatch 测试只能证明已配平 transaction，不证明 fault/early-exit 可以恢复。
- A5 local no-split 与 GM/split 的 startup/drain 协议不同；当前 `a5/TFree.hpp` 的 Tile TFREE 具有真实 release 路径，而 `docs/isa/system/ops/TPOP.md` 的 no-op 描述已滞后。
- `PTOInferValidatePipeInitPass` 的 module-level component 只统一 `nosplit`，不计算 endpoint 动态次数；`PTOVerifyTFree` 的 func-level同 block检查只覆盖局部 borrow，二者均不能推出跨 endpoint `P=C=R`。
- component balance 的最小 effect 至少要区分 `push/pop/release`、出口 outstanding 与前缀范围；branch effect 不同、loop trip count 不可比或 peer 符号计数 unknown 时必须 fail closed。
- balance verifier 应在 frontend pipe lowering 和 peer component 形成后、PlanMemory/EmitC 丢失高层 provenance 前运行；从生成 C++ 文本反推控制流会失去稳定的 SSA/SCF 证据。
- CPU_SIM TileData pipe 的 `occupied` 从 producer publish 持续到最后 consumer `free`；`TPOP/wait` 只建立借用，不释放 slot。
- CPU_SIM slot 复用必须同时满足 ring 容量、当前 producer cursor 的 `slot_busy==0` 和 `transfer_dirs==None`；`DIR_BOTH`/多 lane 乱序释放时只看 `occupied` 不安全。
- CPU_SIM 的 `SharedState` 同时拥有 cursor/condition、per-slot protocol state 与 TileData `local_slot_storage`；非空 target GM workspace 不再隐式切换 TileData payload backend，GlobalData contract 不受此结论影响。
- split producer 要等所有 active lanes 完成才 publish，split/no-split consumer 要等最后一个需要的 consumer release 才清 busy/direction；payload 完整性与复用安全是同一 transaction 的两端。
- `reset_for_cpu_sim()` 是测试隔离操作，不是运行时 cancel/reset；存在活跃 producer/consumer 时强制清状态不能证明安全恢复。

- CPU_SIM 的 producer/consumer `cv.wait` 当前没有 timeout；协议故障负向测试若直接调用并最终 `join()`，可能使测试本身永久挂起。
- `reset_for_cpu_sim()` 只适用于参与线程已经 quiescent/join 的隔离边界；`notify_all()` 不会绕过 predicate，无 generation 时还存在旧 waiter 跨 dispatch 消费新 entry 的风险。
- TPipe quiescence 是 `occupied/slot_busy/transfer_dirs/remaining_consumers/borrow/commit_seq/waiter` 等控制字段的联合终态；cursor、单调 sequence 计数和已释放 payload bytes 不需要归零。
- `PROTOCOL_BLOCKED`、`RESIDUAL_STATE` 与 `DATA_MISMATCH` 是三类不同失败；balance/census 不能替代 shape/layout/value 断言，反之亦然。

- checkpoint 的 `covered_lsn` 必须表示恢复闭包已被物化：canonical pipe state、所有 unresolved operation、quarantine set 与 backend witness 可由 checkpoint 加后续 WAL 完整重建；“扫描过”不等于“可删除”。
- compaction watermark 同时受 checkpoint coverage、最早未决 operation/quarantine provenance 与 active reader lease 约束；只有 debt 已进入 checkpoint 的 immutable closure，旧 segment 才可删。
- checkpoint manifest 与 compaction cutoff 只能由当前 owner epoch 以 CAS 发布；旧 owner 的 checksum-valid candidate 不能推进 canonical state，也无权删除新 owner 的恢复证据。
- quarantine 被 checkpoint 物化只表示隔离义务迁移成功，不表示 backing 可复用；释放仍需同代 completion、confirmed cancel 或可信 execution-domain reset。
- 恢复启动必须先重建 quarantine/operation registry，再开放 allocator/free list；WAL segment 缺失永远不能解释为对应 debt 已不存在。
- catch-up watermark 只能证明 canonical revision 的连续前缀；乱序、per-allocation 的 capacity debt 必须另以 generation-bound pending set 收敛，不能压成同一 scalar frontier。
- uncheckpointed、reader-pinned 与 unreclaimed device capacity 分别由 manifest absorption、reader ack/fence、capacity receipt+ledger CAS+fresh census 闭合；任一观测不能越级替代另一类证据。
- recovery-only 的 low watermark 必须由 replay RTO、durable free space、snapshot peak、emergency reserve、检测窗口和 `λ_next` 共同推导；固定百分比不是安全契约。
- mode release 前必须证明下一档 projected evidence rate 小于 compactor effective service rate；当前 debt 清零不保证恢复流量后仍稳定。
- `RECOVERY_ONLY→THROTTLED→NORMAL` 的每次转换必须绑定 pressure epoch、observed revision、debt digest 与 fresh census，并以 CAS fencing stale controller/admission token。
- schema version 是解释规则，不是时间戳；未知 major、额外字段、duplicate key 与类型伪装必须 fail closed，不能降级成默认值。
- canonical digest 只证明语义记录的确定性身份；它不能替代 manifest↔compiled metadata equality，也不能替代 runtime `provider.satisfies(requirement)`。
- legacy migration 只有在旧记录能唯一决定新语义时才可原位解释；缺失 engine ABI、scope 或 required operations 时必须 clean miss/recompile，不能从 `enable_sdma` 猜出完整 contract。
- immutable Artifact 不得原地补写新 schema；兼容恢复或重编译必须产生当前 schema 的新身份/slot，旧 slot 的回收另受 reader/build-promotion fence 约束。

- receipt durability、group certificate 与 capacity release 是三个不同线性化点：ACK 只能覆盖已 `fdatasync` 的 canonical prefix；exact-rank aggregate 仍不能直接释放，必须再以 claim/source/effect/expected ledger revision CAS 消费。
- receipt stable key 下相同 digest duplicate 幂等、不同 digest conflict fail closed；supervisor takeover 必须先 CAS incarnation/owner epoch，再从首条 torn/corrupt record 停止的无 gap prefix 重建状态，旧 epoch late receipt 不得覆盖新状态。

## 待验证推断

- per-Tile whole-effect + helper 内 static footprint 是当前最小可验证契约；将 caller effect 扩展为 byte-range 可能减少跨 pipe假依赖，但需 range schema、dynamic extent、view provenance 与版本矩阵。是否值得实现必须由 event 数、stall 与端到端 latency 证明，当前无 benchmark。
- shared UB base 比每 view 独立 pointer 更能保留 alias 证明并消除 disjoint-case membar；但 dynamic/FIFO runtime base、跨 helper overlap 与 dual-lane contention 尚无 owner/lifetime contract或系统矩阵，不能把静态 local-UB结论外推。

- 独立 helper artifact 能缩小增量编译失效域；系统测试已证明 helper source 变化只重编 AIV、不重编 AIC。但 cold PTOAS/Bisheng/link latency、AIV ELF 增量体积、I-cache 与 barrier stall 尚无 benchmark，不能据结构宣称端到端更快。

- bounded bypass + oldest-ticket headroom holdback 在单 bytes quota 下比 strict FIFO/fit-first更平衡，但 bypass budget、保护触发点、unused headroom与private fallback代价必须由 Artifact size、build latency、wait age和cache hit分布校准；当前无实现或 benchmark。
- `WAIT_SHARED / FALLBACK_PRIVATE / REJECT_RETRYABLE` 是满足deadline与hard resource invariant的最小tri-state候选，但queue ETA、stage-size、private retained lifetime、duplicate compile cost与retry storm需要per-stage telemetry校准；当前没有deadline admission或双预算benchmark。


- A5 `set_intra_block/wait_intra_block` 的实现与规范已经给出 per-subblock/per-pipe 语义，但当前未找到与 `ffts` 同等级的 repeated-credit、late-signal、wrong-sem、partial-lane 与 crash closure 回归；cross-backend adapter 是否能读取足够 native terminal fact 仍须真机与 fault test 验证。
- sidecar evidence registry 比把 correlation header 嵌入 Tile payload 更少干扰 layout/DMA，但其 span 粒度、hash 成本、retention 与故障恢复开销仍需 benchmark 校准。

- 当前 whole-block quarantine 与 allocator/unmap 粒度一致；只有当 runtime 引入可独立复用的 suballocation、owner-generation-range token 与 overlapping lease set 后，interval conflict index 才可能减少物理隔离放大。否则它只增加元数据复杂度，不能返还更多 HBM。
- hard-limit acquire failure 目前没有 structured reason、ticket、revision、deadline、fairness 或 recovery priority；本章给出最小契约，但具体 watermark、cleanup reserve、recovery burst/aging 必须由拒绝率、cleanup service time、quarantine 驻留时间、最大增长与 device idle gap 的分布校准，不能先拍固定百分比。

- PTOAS 现有 `AsyncSession/AsyncEvent/Wait/Test` 已证明 submit 与 completion 被分离，但 opaque event 未绑定 owner/range/generation。课程 45 已定义 token、WAL 顺序与 recovery oracle，然而它们尚未实现；尤其 backend 是否支持 operation-key 去重、跨进程 completion query 或可信 session/device reset，仍须以 late DMA、丢回执、重复 final、registry crash 与容量耗尽测试验证。

- shared pre-backend seam 应把现有 backend-local `VMIMemoryAccessPlan` 演进为 intent/candidate/verdict contract，而不是保留平行同义 plan；课程41已定义 ABI certificate 的最小字段与双来源，但 shared IR/interface、trusted runtime registry、call/phi/async传播、VPTO/EmitC candidate adapter、runtime guard 与 exact slow path 尚未实现。
- `!pto.ptr` 的 allocation extent/guard provenance 若能跨 view/phi/loop 与 PlanMemory generation 保留，dynamic offset range analysis 有望让更多 load 在 strict 模式通过；需要实现、owner-lifetime 规则和 lit 证明。
- full-chunk policy path 比 exact gather/scalar fallback 更利于设备流水只是基于 IR 数量的推断，尚缺 A5 bandwidth、cycle 与 register-pressure 对照。
- 当前英文 `TRESHAPE` 规范已把 A2/A3/A5 保证限制在 source valid region，中文规范尚未同步该段；这应视为文档一致性缺口，而不是两套已确认语义。
- static/dynamic valid-set verifier 可计算 `phi(Cdst)` 并在无法证明其落于 source valid/fill 集时 fail closed；该 verifier 与跨指令 padding-poison E2E 尚未在主干实现。
- A2/A3 generic `TMOV` 的 32 B rounded access 会带来多少真实 UB/MTE stall，必须由 device trace 和 isolated comparison 量化，不能由头文件直接推断。

- 最小 test-only harness 可用 generation、cooperative cancel、wait-site census 与 mutex-protected immutable snapshot 让故障线程可终止；外层子进程 hard deadline 只承担最后的存活保证。该设计尚未在当前主干实现。
- 同一 task cookie/block/pipe key 在不调用 reset 的情况下连续执行两次 matched dispatch，并在每次后断言 quiescence，才能直接证明没有 stale control/payload 跨代污染；现有测试主要在 case 前 reset。

- component-level path verifier 可以为每个 pipe 传播 `(push,pop,release,outstanding,min,max)` symbolic effect：branch merge 要求 successor 等价，loop 要求每迭代本地 borrow 净零，return 要求 outstanding 为零；跨函数 predicate/trip-count provenance 无法证明时应 fail closed。该设计尚未在当前主干实现。
- 真正的 runtime cancellation 需要 quiescence + generation/epoch + backing ownership 回收；仅清 flag 可能把旧 payload/迟到通知误认作下一 dispatch，不能作为安全兜底。
- 由 CPU_SIM 的 `cv.wait` 谓词可推导：少一次 pop 会保留 ready entry，少一次 free 会保留 borrowed/busy entry；继续生产最终在有限 `SlotNum` 上阻塞。当前没有 bounded-time negative test，不能标成实测 deadlock。
- 外部 GM memory 不是天然不能作为 CPU_SIM payload；若重新启用，必须额外证明两端 pointer identity、allocation lifetime/alias 与 mutex publish/wait 的 ordering 覆盖。Issue #281 只证明旧分支至少有一项假设不成立，没有隔离具体哪一项。
- CPU_SIM Host mutex/cv 与 byte storage 证明功能级 FIFO/value/backpressure，不证明 A2/A3/A5 的实际 GM/UB/L1 placement、flag 微架构或 stall 周期。

- A2/A3 plain ND/DN 中 `gmGap` 通过字节数右移 5 位得到；如果 gap 不是 32 B 整数倍，是否由调用前的公共 verifier 拒绝，当前尚未找到闭合证据。
- PyPTO 对动态负 offset 使用 `max(offset,0)`；它避免负 pointer 但会静默改变请求语义，是否需要 strict-error 模式尚未确定。
- 动态 `offset+size<=source extent` 的统一失败路径尚未闭合；当前证据只覆盖类型推导、下界 clamp 与后端地址生成。
- PTOAS 以 signed 64-bit 构造 partition linear offset，issue157 防止 unsigned/32-bit 回归，但乘加溢出没有显式 guard。
- PyPTO 固定 PTOAS v0.57，而本章 PTOAS 源码基线是主干 fe5594a；两者的 dialect/type/template ABI 是否完全一致必须由 pin 组合 CI 证明。
- `TPOP_IMPL(Pipe&, GlobalData&)` 在 A2/A3 `DIR_BOTH` 的 Cube 分支未显式应用 `cons.entryOffset`，是否构成 V2C 直接视图地址错误，尚缺直接调用与设备测试。
- `SyncPeriod` 的批量 credit 可减少同步消息，但对具体吞吐/等待时间的影响需要 device trace 和对照实验。
- TPUSH 文档的 A2/A3 local FIFO 表述可能混淆“GM transport backing”与“consumer-local destination”。
- `TMATMUL` 文档与 CPU simulator 声明/检查静态 shape equality，但当前 A2/A3 wrapper 可见检查只覆盖 dtype/location；下层 verifier 是否统一拒绝 mismatch 尚未确认。
- `gemm_basic` 理论 GM 请求量约 39 MiB、算术强度约 79 FLOP/byte，但 L2 reuse 与 MTE/MMAD overlap 未经本课程设备 trace 验证。
- `gemm_basic` 每个输出 core 的 32 个 K-slice 静态 TMOV payload 为 1.5 MiB、24 core 合计 36 MiB；是否成为 wall-time 瓶颈尚缺 MTE1/M stall device trace。
- Compact 的 aligned request envelope 已由源码闭合，但真实 MTE1 transaction、周期、stall 与端到端收益仍需 isolated device trace。
- `Tile::isKAligned_` 当前未见显式默认初始化，而 A2/A3 float Compact/TMATMUL 会读取它；这是否已在所有生成路径被 caller 初始化尚未复现确认。
- CPU `TROWSUM` 允许 `half/bfloat16→float`，而当前设备文档/检查通常要求同 dtype；这是有意 parity 还是 simulator 超集尚未确认。
- A2/A3/A5 对同一浮点输入的 tree/sequential/repeat 分组误差 envelope 与 bitwise 稳定性尚未量化。
- `TCOLSUM` binary 相比 sequential 的真实性能 crossover 取决于 validRow、validCol、tmp traffic 与 barrier，缺少 device trace。
- `pto_macro_fa_softmax` 公共形参把会被更新的 `new_global_max` 标为 `__in__`；该方向标注目前是否参与 IR alias/dependency 推导尚未确认。
- fp32 `p/global_sum` 与 cast 后 fp16 P→PV 路径的端到端误差 envelope，以及不同 Tile_S1/preload 对误差的影响尚未量化。
- TFA 数据生成器注释了 S1=8192 case，而 C++ 仍声明对应测试；默认 CI 是否提供其他 golden 来源尚未闭合。
- `QK_PRELOAD=3/4 × S1_TILE=256/512 × KV_SPLIT` 的组合正确性、FIFO stall 与 exp-ring wrap 尚缺系统矩阵；现有 case1..case8 不能替代故障注入。
- 文档把 `gu` barrier 删除与 MTE2→V wait 绑定，但当前 matcher 不要求 wait；无 wait 的 pattern 在真实设备上是否安全需要指令级依赖审计与设备 trace。
- PTOAS emitter、变量命名或 wrapper 签名变化时，当前 `vN`/destination-first 文本解析 contract 是否仍成立，尚无版本化 golden 证明。
- PR #136 的性能改善同时包含 pipeline 参数、共享缓冲与 barrier patch；各项收益尚无隔离实验，不能据总 latency 推断 barrier 删除收益。
- 开放 PR #948 提议补强 local address provenance、overflow 与 inexact subview envelope；截至 2026-08-26 仍未作为当前 `e19aff7d` 基线的既有保证。
- modern memplan 设计文档计划了 `plan_memory_five_gates_lifetime_touching.pto` 与 `plan_memory_five_gates_target_hazard.pto`，但当前主干树没有这两个 direct lit；target gate 的 split/alias-view 正负例与 A3 真机 race 仍待补。
- A3 target hazard 的软件判定已闭合，但公开材料没有给出队列、端口或 writeback 级微架构时序；具体硬件成因只能标记为推断。
- `syncFinder` 从 may-zero loop 传播而 `alreadySync` 不传播的状态机仍缺 must/may 形式化证明；当前主要依赖回归测试守边界。
- 8-ID event pool 在深层 loop/branch、多 region multi-buffer 压力下的 `widen/reallocate→PIPE_ALL` 触发频率与设备 stall 尚未量化。
- reuse penalty `10/20/6/12/4`、lookahead=1 与 pressure reserve 是候选排序 heuristic，不是周期模型；尚缺 workload sweep 与真机 stall/latency 标定。
- Cube local space 关闭 size-first 的 bank/operand-pattern 收益只有代码和设计动机，没有 L0/L1 bank trace；具体微架构成因仍是推断。
- 当前 bank-risk 只用 whole-root exact co-location 代理，尚未纳入 subview 精确 interval 与 `offset % bankModulo`；fragmentation samples 的文件名也不能证明 modern 的真实 hole 行为。
- 当前 `planReserveBufferBase` 的 tail success 会登记新区间，但 internal-hole early-return 不会；若 `occupied` 真有内洞，连续两个 auto reserve 可由代码推导得到相同 base。当前 root pack 常形成连续前缀，因此该路径是否在主 pipeline 可达仍需 exact lit 证明。
- 现有 reserve direct tests 覆盖 Level contract、单个 base=0 物化与 nested resolve，但未覆盖 internal hole、多 auto reserve、alignment boundary 或 generic post-plan overlap audit。
- `import_reserved_buffer` 两端得到相同 `i32` 数值；该数值在 producer 侧如何经片上互连解释为 peer consumer local address，当前只有 operand 命名与调用形状证据，缺少公开微架构说明。
- 现有 flag tests 覆盖 source-order 稳定分配、9 条单向 Pipe 溢出、incomplete/non-peer 失败和跨端不同 id；尚缺 valid `DIR_BOTH` exact 4-ID、disjoint function-component reuse 与 explicit/auto 混排 golden。
- FileCheck 只能证明 `TPipe` 模板/地址拓扑；多 local peer Pipe 在设备执行、异常退出和 graph replay 后是否清空 ready/free credit，仍需 poison/delay 与跨 dispatch 测试。

- 将 `PTOVerifyTFree` 接入默认 pipeline 会与现有 interleaved two-pop codegen test 直接冲突；应选择保守 single-outstanding、FIFO-aware pairing，还是只在特定 frontend profile 启用，尚无已合入 policy。
- 当前 GlobalData lit 证明 EmitC shape/stride/slot template，不证明异步 TLOAD 完成点先于 TFREE；需要 delay/poison 设备测试。
- `if/loop` 下 exactly-once free、producer/consumer 跨函数累计余额、early-exit cancellation 与下一 dispatch flag 基线尚无统一 verifier 或 E2E。

- 基于 simpler remote wire 的 strict canonical codec 与 PyPTO handle cleanup 边界，推断同样的显式 schema 可承载 durable terminal receipt；但存储引擎选择（segment/SQLite）、`fdatasync` 语义、device-effect witness 和跨节点 durability 均未由当前代码验证。

## 尚未解释的知识债

- Grouped A5 VF 静态 local-UB adapter 与 hardware-loop Reg/Mask/UB 回边契约已闭合；仍缺 final hardware-loop instruction certificate、dynamic stop runtime guard、Tile carry 的 owner/alias/effect contract、direct FIFO/parameter-backed capture、跨 helper alias/异常退出、PyPTO/PTOAS ABI 矩阵，以及真机 nested carry、barrier stall、代码体积和展开版本对照。

- Receipt generation online deletion 仍缺 `DeleteIntentV1` canonical codec、tombstone namespace、Physical Census revision、owner-fenced purge、capacity ledger CAS、跨节点 storage adapter，以及 intent/rename/parent-fsync/per-file-unlink/ledger 每个边界的 process-kill Golden；native callable 的 terminal witness 也未闭合。

- PyPTO Artifact admission/lifecycle 仍缺 durable ticket/BuildIntent schema、individual waiter deadline/cancellation、cancel-after-grant owner fence、revision notification、bounded-bypass/starvation Golden、shared/private/physical双预算、compile-slot admission，以及 `PrivateArtifactLease`、object-cache eviction callback、`ArtifactRuntime.close()`、Worker terminal receipt、shared-owner refcount、crash reaper与failed-rmtree accounting。

- NZ/5HD 的 C0 盒化五维地址映射及其与二维 Tile 的关系。
- GlobalTensor 动态 shape/stride 的乘法溢出、partition OOB 与统一 verifier contract；下界 clamp 已定位，上界/overflow 未闭合。
- static/dynamic partition lowering 重复实现的等价性与长期漂移保护。
- `TMOV/TTRANS/TRESHAPE` 的职责与 partial-valid read-set 已闭合；A5 ND→NZ/ZN 的四层验证协议也已定义，仍欠 runtime verifier、双语规范同步、CPU/A2/A3/A5 raw-bit poison E2E、src/dst/tmp overlap、Cube read/mask trace 与 neutral-fill benchmark。
- A2/A3 `TMATMUL` 的 `m==1→16` 特例如何约束 capacity、valid region、padding 读取与最终 store；缺少 poison-padding 边界测试。
- `gemm_basic` 在真实设备上的 MTE2/MTE1/M/FIX overlap、L2 reuse 和 buffer 容量余量。
- Online Softmax recurrence 与四阶段正常完成路径已闭合；尚欠 S1 tail、全 mask 行、P fp16/sum fp32 误差上界、exp-ring poison/wrap、stage delay 和 early-exit cancellation 注入。
- Reduce 的 accumulator widening、整数 overflow、poison-padding 与 CPU/A2A3/A5 parity contract。
- producer/consumer 数量不匹配或 early-exit 时的 TPipe cancellation、flag 清理与超时协议；课程已确定两向 quiescence、generation 与 poison-on-unknown 边界，但 CPU_SIM/device 仍缺实现、snapshot、bounded wait 和 same-key/no-reset 负向矩阵。
- V2C、DIR_BOTH、同一 kernel 内顺序复用同 FlagID、ACL Graph replay 下的 pending-credit 回归。
- A2/A3 与 A5 在 ready/free credit、local SRAM/GM ring 与析构语义上的逐点差异。
- A2/A3 GM ring 与 A5 consumer SRAM 的 TPUSH/TPOP 差异。
- Tensor Graph → Tile Graph → Block Graph → Execution Graph 的 pass 顺序。
- pl.spmd 到 task payload、resource shape 与物理 core 的映射。
- PTOAS bytecode/device binary、版本 ABI 与跨仓 CI。
- Shared `MemoryAccessIntent/AllocationCertificate/MemoryAccessVerdict` 尚未落地；课程 41–49 已从 ABI certificate、owner closure 推进到 runtime registry、recoverable lease、backend recovery、admission 与 pressure-control boundary。后续仍欠真实 `AsyncLeaseToken/RangeRef/BackendOperationKey/RecoveryVerdict/AdmissionVerdict` schema、WAL frame/CRC/checkpoint、SDMA/URMA/RDMA query adapter、trusted reset witness、ticket/revision queue、device-wide `MemoryCensus`、scheduler-state charge、watermark state machine、interval conflict index、predicate-sensitive owner set、rewrite preservation、EmitC/VPTO parity、cross-backend golden，以及真实 late-write/OOM/A5 guard-page/canary/poison/性能矩阵。
- PyPTO/simpler/PTOAS resource lease 链已明确 versioned `ResourceRequirements`、Artifact fingerprint、provider satisfaction 与 fail-closed legacy migration 边界，但主干仍只有 `enable_sdma` boolean 与 Worker-scoped hidden pointer。仍缺 strict canonical codec、migration registry、manifest/compiled metadata resource mismatch、provider ABI negotiation/generation、rank/scope/operation validation、legacy inventory、old-slot reader/build-promotion GC、stale hidden-arg/same-VA/fatal-reset/graph replay/concurrent dispatch fault Golden，以及 A5 device-wide 与 comm-domain adapter。
- TPipe recovery 主线已推进到 transition audit、cross-backend correlation、typed causal graph、orphan GC 与跨 allocation ABA 防护；仍欠真实 `PipeCheckpoint/CompactionLease/QuarantineRoot/RecoveryDebtRecord/DebtCensus/AdmissionVerdict/RecoveryState/RevisionCursor/StableReason/TransitionAudit/CorrelationId/EvidenceEnvelope/CausalLink/EpochTombstone/ReuseFenceCertificate` schema、canonical/evidence-root hash、frame/segment sealing、fsync/manifest-CAS、linearizable store/watch、atomic reserve/handoff、native signal ordinal/adapter、reader lease、retention/redaction、native query/reset fence、same-VA late-write/crash matrix，以及 A2/A3/A5/graph generation 的 terminal witness。
- durable compaction/backpressure 仍欠 `CatchUpWatermark/DebtClosureProof/PendingCapacity/ModeTransition` schema、snapshot/reader/capacity receipt store、`λ/μ_c` 分位数与 burst estimator、pressure-epoch CAS、fresh census adapter，以及 stale controller、reader resurrection、partial record-set、wrong-epoch apply、ENOSPC 和 crash-at-transition fault matrix。
- `patch_vec_barriers.py` 缺少 matcher 级 negative tests：必须覆盖无 wait 的 GU、RAW/WAR/WAW、非 `vN` 变量、换行调用、alias/view 和 parser error；parser 应改为 tri-state 并在 unknown 时保留同步。
- 生成 C++ 需要固定的 barrier-count/topology golden，并以设备 poison/delay 压测验证删减后的低概率 race；当前 `run.py` 只验证终值与总 latency。
- A2/A3 与 A5 的同步、DMA、layout 和数值差异。
- PlanMemory 跨 root physical WAR、modern hard gates、branch/loop alias closure、greedy placement 与 ReserveBuffer Level/resolve 主链已闭合；仍缺 raw/slot/cursor/base checked arithmetic、internal-hole 多 reserve exact golden、Tile/ReserveBuffer 全局 interval verifier、动态 subview/reinterpret provenance、branch×target×semantic 交叉矩阵，以及 legacy/modern 的 `UB peak + event topology + device latency` 三联对照。
- Pipe peer identity、local base/flag interval、线性 borrow、正常路径析构 drain 与 component balance 的最小静态证明边界已闭合；仍缺 A2/A3 L2G2L vs A5 L2L device ABI、valid DIR_BOTH/disjoint reuse exact golden、verifier 实现与 FIFO-aware pairing、local multi-pipe E2E，以及 fault/cancel/early-exit 后的 entry 与 flag 余额归零证明。
- Event ID exhaustion、dynamic lane 异常退出/early-exit、zero-trip 嵌套控制流需要真机 race/stall 与死锁故障注入，FileCheck topology 不能替代。

- `TerminalReceiptV1`/segment/snapshot canonical codec、ACK-after-durability writer、supervisor incarnation CAS、device-effect adapter、exact-rank aggregator、ENOSPC/readonly/torn-tail/split-brain fault matrix与 log compaction尚未实现。

## 下一批候选主线

1. 主线：课程 100 深挖 grouped A5 VF Reg/Mask layout fixed point：`scf.for iter_args`、VMI layout assignment、group-slot allocation 与 loop backedge 的物理寄存器稳定性。
2. 定义 tombstone safe-cutoff：把 completion consumer watermark、reset certificate scope、reader lease 与 generation wrap policy组合成可验证的 compaction gate；补 same-VA late write、旧 evidence、partial reset 与 crash-at-every-boundary Golden。
3. 将 scheduler-state、allocator committed/free、fragmentation 与 outside peak 接入 device-wide `MemoryCensus`，再用 pressure metrics 校准 high/low watermark；只有 suballocation 可独立返还 HBM 后才评估 interval index。
4. 为 Online Softmax/四阶段 pipeline 增加 max 上升/下降、全 mask、non-divisible S1、exp-ring poison/wrap、stage delay 与 CPU/A2A3 parity CI contract。
5. 为 partition dynamic OOB、signed 64-bit overflow 与 static/dynamic lowering 等价性建立跨仓 CI contract。
6. 用 device trace 量化 QK/PV 与 P/GU overlap、reduce tree、credit batching和 Compact 的同步/搬运 stall。

## 第二次七章知识图谱回顾（课程 08–14）

- **资源盒子到有效语义**：课程 08 用 Compact tail 固化 `capacity ≥ aligned envelope ≥ valid`，明确 padding ownership 与语义边界。
- **上层视图到物理地址**：课程 09 把 `partition_view` 变成 `base + Σ(offset×stride)`，让 Tile valid 与 GlobalTensor descriptor 共用一个有效域。
- **跨核传输到生命周期闭合**：课程 10 证明 ready/free credit、ring wrap 与 destructor drain 是同一 ownership 账本。
- **局部算子到跨 Tile 数学状态**：课程 11–12 从 Reduce 轴语义推进到 Online Softmax 的 running max/sum/output recurrence。
- **数学状态到真实 pipeline**：课程 13 把 QK、P、PV、GU 放进 Cube/Vector 两域与三条 GM FIFO，闭合 preload/steady/epilogue。
- **pipeline 到同步证明**：课程 14 追到 PTOAS InsertSync 与生成后 barrier patch，确认“匹配文本”不能替代“证明依赖不存在”。
- **当前最大缺口**：课程 16–18 已补齐 legacy physical WAR、modern touching/target hard gate 与 branch/loop alias closure；剩余最大缺口转为 fragmentation/capacity 策略、地址 provenance/overflow、branch×target×semantic 组合验证，以及设备级 race/性能归因证据。

## 第三次七章知识图谱回顾（课程 15–21）

- **依赖到同步对象（15）**：`BaseMemInfo → RAW/WAR/WAW → SyncOperation → event ID`，建立设备完成之前的依赖证据。
- **物理复用不是 SSA 复用（16）**：跨 root async WAR 证明地址交接必须延长到旧 reader 真正完成。
- **正确性 hard gates（17–18）**：touching、target hazard、branch exclusivity、alias closure 与 loop back-edge 分别排除不可同步修复的共址反例。
- **安全之后才放置（19）**：reuse cost 与 capacity pressure 只能在合法候选间排序，不能推翻 correctness gate。
- **保留区进入同一容量账本（20）**：ReserveBuffer 把 Tile 图外 FIFO 转成 byte interval，并暴露 internal-hole 登记风险。
- **跨函数 Pipe ABI（21）**：peer symbol 形成逻辑 component，payload base 与 flag interval 分别规划，最终合流为 `TPipe` 模板与构造参数。
- **当前知识图**：课程已连通 `SSA/root lifetime → physical byte ownership → peer identity → synchronization ID → backend type/value ABI`；下一缺口是 handle 所指 entry 从 allocate 到 free 的完整借用协议。



## 第 23 章课程账本增量

- 源码基线：PTOAS [`bdcb319d`](https://github.com/hw-native-sys/PTOAS/commit/bdcb319d6ad43fe4a562e8911e05aebca228b848)，pto-isa [`99ee5208`](https://github.com/hw-native-sys/pto-isa/commit/99ee520889019a883c7a58302548eb3b0af253a6)。
- 新覆盖文件：`PTOVerifyTFreePass.cpp`、`Passes.td`、`ptoas_pipeline.cpp`、Qwen/DeepSeek 控制流样例、A2/A3 与 A5 `TPush/TPop/TFree.hpp`、A2/A3 `tpushpop_cv_nosplit` kernel/main。
- 新覆盖符号：`findMatchingTFree`、`verifySingleOutstandingUntil`、`countPendingFreeCredits`、`shouldWaitFree`、`shouldNotifyFree`、`TPipe::~TPipe`、A5 `uses_local_no_split_credit_protocol`。
- 新确认不变量：每条动态路径的 peer transaction delta 必须一致；loop 每迭代应恢复入口余额；析构 drain 不是 cancel；跨 dispatch FlagID 复用要求上一 dispatch 清空残余 credit。
- 直接测试事实：depth 8、40 transfers 的 pending drain 为 2；连续 80 dispatch 覆盖 stale credit/过量 drain；现有 PTOAS nested-control-flow lit 主要验证 InsertSync，不验证 peer balance。
- 新知识债：`PTOVerifyTFree` direct lit/default policy、component-level branch/loop analysis、predicate provenance、A5/DIR_BOTH fault injection、early-exit recovery 与 A5 TFREE 文档同步。
- 下一章：**TPipe component-level balance verifier——branch merge、loop summary 与跨函数 predicate provenance。**

## 第 24 章课程账本增量

- 源码基线：PTOAS [`bdcb319d`](https://github.com/hw-native-sys/PTOAS/commit/bdcb319d6ad43fe4a562e8911e05aebca228b848)，pto-isa [`f7f4e64a`](https://github.com/hw-native-sys/pto-isa/commit/f7f4e64a910aaf9673fcd5e3c5bd8389afa6ebbc)。
- 新覆盖文件：`PTOInferValidatePipeInitPass.cpp`、`PTOVerifyTFreePass.cpp`、`Passes.td`、`ptoas_pipeline.cpp`、mixed-split/globaltensor-loop lit，以及最新 TPUSH/TPOP/TFREE 中文规范。
- 新覆盖符号：`PipePeerKey`、`classifyPipeUsage`、`resolveNoSplitComponent`、`findMatchingTFree`、`verifySingleOutstandingUntil`、`verifyNoTileUsesAfterTFree`。
- 新确认不变量：component identity、局部 borrow safety、跨 endpoint transaction equality 是三份独立证明；默认 pipeline 当前只包含第一份，第二份是可选局部 pass，第三份尚无已合入 verifier。
- 最小设计：module-level effect summary 组合 sequence/branch/loop，比较 producer push 与 consumer pop/release；branch 不等、trip count/provenance unknown 时 fail closed，后续再逐步支持共享 predicate 的分段等价。
- 直接测试事实：现有 negative lit 能拒绝 peer split/nosplit 冲突，GlobalTensor loop lit 能固定 full-entry EmitC ABI；未找到 `PTOVerifyTFree` direct diagnostic lit，也没有跨函数 branch/loop count mismatch 测试。
- 新知识债：抽取共享 `PipeComponentAnalysis`、实现稳定 effect lattice/diagnostic、predicate/trip-count provenance、FIFO-aware多 outstanding、CPU_SIM 与 A2/A3/A5 fault injection。
- 下一章：**CPU_SIM TPipe FIFO 状态机——用 matched flow、missing pop 与连续 dispatch 故障注入检验静态余额模型。**

## 第 25 章课程账本增量

- 源码基线：pto-isa [`c0e28cfb`](https://github.com/hw-native-sys/pto-isa/commit/c0e28cfb2a293e87161edcb64bed26e31301dd9c)；直接相关修复为 [`1ba4d1f5`](https://github.com/hw-native-sys/pto-isa/commit/1ba4d1f5356deb202815078087124dd32a478c29)。
- 新覆盖文件：`include/pto/cpu/TPush.hpp`、`docs/isa/TPUSH_zh.md`、`TPOP_zh.md`、`TALLOC_zh.md`、`TFREE_zh.md`、`docs/coding/cpu_sim_zh.md`、`tests/cpu/st/testcase/tpushpop/main.cpp`、`tpushpop_cv/main.cpp`。
- 新覆盖符号：`TPipe::SharedState/SharedStateStorage/GetSharedState/reset_for_cpu_sim`、`Producer::allocate/record`、`Consumer::wait/free`、`FindNextTransferSlot`、`PushPendingSlot/PopPendingSlot`、`GetCheckedByteStorageOffset`、`popTileFromVecFiFo`。
- 新确认不变量：publish 到 final free 前 `occupied` 不减；slot 复用需同时验证容量、busy 与 direction；control/payload 必须共享 identity/lifetime/ordering proof；CPU_SIM TileData payload 由 Host slot storage 持有，target GM workspace 不进入 data plane；test reset 不是取消。
- 直接测试事实：10-entry/4-slot 多线程 C2V 流验证跨环 FIFO 顺序；`16×16×f32`、2-slot `DIR_BOTH` 验证 non-null GM workspace 保持 `0xa5` 不变且 C2V/V2C 值正确；未对齐 `uint64_t` 正确搬运；31 B slot 承载 32 B Tile 时 fail fast。合入提交记录 `tpushpop` 21/21 与 `tpushpop_fixpipe` 通过。
- 历史故障证据：Issue [#281](https://github.com/hw-native-sys/pto-isa/issues/281) 的保存输入在旧 CPU_SIM GM-backed TileData 分支上产生非确定输出，真实 A2/A3 通过；该证据定位到 backend selection，但未区分 pointer sharing、lifetime、alias 或 addressing 中的具体失效项。
- 新知识债：test-only bounded wait/cancel、结构化 FIFO census、missing pop/free negative matrix、连续 dispatch 无 reset、多 task/block isolation、GlobalData/TileData contract 并列测试与 A2/A3/A5 slot/flag trace parity。
- 下一章：**CPU_SIM TPipe 故障注入协议——bounded wait、FIFO census 与跨 dispatch 残留检测。**


## 第 26 章课程账本增量

- 源码基线：pto-isa [`a8040450`](https://github.com/hw-native-sys/pto-isa/commit/a8040450238f162985d8b596fbebeb54bfba2bf5)；直接相关 payload layout 修复为 [`06c68ccf`](https://github.com/hw-native-sys/pto-isa/commit/06c68ccfc93d084c2ef84f106898cb1ef2b13c88)。
- 新覆盖文件：`include/pto/cpu/TPush.hpp`、`docs/isa/TPUSH_zh.md`、`tests/cpu/st/testcase/tpushpop/main.cpp`、`tpushpop_cv/main.cpp`。
- 新覆盖符号：`SharedState::commit_seq/next_commit_seq`、producer/consumer 的 predicate wait、`reset_for_cpu_sim`、方向匹配与 pending borrow 状态。
- 新确认不变量：timeout 是 supervisor 存活证据而非 ISA 延迟上限；snapshot 必须先于 cancel/reset；旧线程 join 前不得 reset；quiescence 不要求 cursor、history 或 payload 清零；control balance 与 payload layout 是独立证明。
- 直接测试事实：现有 4-slot/10-entry 流证明正常跨环推进；方向测试只证明短暂阻塞后可由匹配 peer 解锁；部分 `DIR_BOTH` 测试已检查正常终态字段；`06c68ccf` 的三个窄 Vec view case证明完成路径上的 layout/value contract。
- 待验证设计：generation/cancel、wait-site census、immutable snapshot、missing pop/free/错误方向负向矩阵、同 key 无 reset 连续 dispatch，以及 cancellation failure 的 outer-process deadline。
- 下一章：**A2/A3/A5 TPipe 故障证据对齐——ready/free flag、GM/UB/L1 slot 与 CPU_SIM census 的可比边界。**

## 第 27 章课程账本增量

- 源码基线：pto-isa [`a8040450`](https://github.com/hw-native-sys/pto-isa/commit/a8040450238f162985d8b596fbebeb54bfba2bf5)。
- 新覆盖文件：`include/pto/common/fifo.hpp`，A2/A3 与 A5 的 `TPush.hpp/TPop.hpp/TFree.hpp`，两端 `tpushpop_dir_both`，以及 A2/A3 `tpushpop_cv_nosplit` repeated-dispatch 回归。
- 新覆盖符号：A2/A3 `shouldWaitFree/shouldNotifyFree/countPendingFreeCredits`、`ffts_cross_core_sync/wait_flag_dev`；A5 local/GM direction、`set_intra_block/wait_intra_block`、`uses_local_no_split_credit_protocol`。
- 新确认不变量：跨 backend 只比较 `publish/acquire/release/reuse` 抽象事件；A2/A3 TileData release 位于 `TPOP`，A5 local 与 CPU_SIM 位于显式 `TFREE`；cursor/count 相等不能证明 flag generation 已归零；不可观测状态必须保留为 `unknown`。
- 直接测试事实：A2/A3 与 A5 的 `128×64×128, f32, FIFO_DEPTH=2, DIR_BOTH` 测试验证双向数值；A2/A3 depth-8/40-transfer/80-dispatch 回归验证正常 residual-credit drain；PR #240 提供历史穷举记录，但本文未重新上板。
- 新知识债：A2/A3/A5 device trace adapter、missing ready/free bounded negative matrix、真实 timeout 的 blocked-site 归因、A5 GM/GlobalData release 组合、插桩开销与同 `FlagID` 跨代隔离。
- 下一章：**DIR_BOTH early-exit 与跨 Dispatch generation——如何防止一侧残余 ready/free credit 污染下一次同 FlagID 执行。**


## 第四次七章知识图谱回顾（课程 22–28）

- **entry borrow（22）**：从 `TALLOC/TPUSH/TPOP/TFREE` 建立单 entry 的 ownership 与 last-use。
- **路径余额（23）**：branch/loop 必须保持 peer transaction delta；析构 drain 只结算正常 credit。
- **component proof（24）**：component identity、局部 borrow、跨 endpoint effect equality 是三份独立证明。
- **动态 FIFO（25）**：CPU_SIM 将 `allocate/record/wait/free`、payload 与 slot reuse 落为可观测状态机。
- **故障证据（26）**：负向测试必须 bounded wait、snapshot-before-cancel、join-before-reset。
- **跨 backend 对齐（27）**：只以 `publish/acquire/release/reuse` 比较 A2/A3、A5 和 CPU_SIM，不把不可见状态猜成零。
- **时间隔离（28）**：空间 identity 与路径 balance 之外，还需 generation/quiescence；证据 unknown 时必须 poison。
- **当前知识图**：`compiler component → entry ownership → path balance → backend flag/slot → fault evidence → temporal isolation` 已连通。下一阶段回到尚未闭合的 ISA layout/compute 合法矩阵。

## 第 28 章课程账本增量

- 源码基线：pto-isa [`a8040450`](https://github.com/hw-native-sys/pto-isa/commit/a8040450238f162985d8b596fbebeb54bfba2bf5)。
- 新覆盖文件：`include/pto/cpu/TPush.hpp`，A2/A3 与 A5 的 `TPush.hpp/TPop.hpp/TFree.hpp`，`tpushpop_dir_both_concurrent` 与 `tpushpop_cv_nosplit` repeated-dispatch 回归。
- 新覆盖符号：C2V/V2C 四 flag mapping、A2/A3 `countPendingFreeCredits/~TPipe`、A5 `uses_local_no_split_credit_protocol/~TPipe`、CPU_SIM `GetSharedState/reset_for_cpu_sim/commit_seq`。
- 新确认不变量：`Q(g)=Q(g,C2V)∧Q(g,V2C)`；空间 identity 不等于时间 identity；generation 不能替代 in-flight DMA/worker quiescence；证据缺失必须阻止同 component 复用。
- 直接测试事实：正常 DIR_BOTH 并发覆盖空间 ring 隔离；depth-8/40-transfer/80-dispatch 覆盖正常精确 drain；CPU_SIM tests 在 case 前 reset。尚无 same-key/no-reset early-exit、旧 waiter/旧 DMA 跨代测试。
- 新知识债：generation-aware supervisor、parent-owned snapshot、device trace adapter、missing ready/free 真机负向矩阵、ACL Graph replay，以及 A5 GM/GlobalData 跨代测试。
- 下一章：**TMOV 代际合法矩阵——A2/A3 与 A5 的 ND/NZ/ZN、Mat/Left/Right 迁移边界。**

## 第 29 章课程账本增量

- 源码基线：pto-isa [`5a4f74cb`](https://github.com/hw-native-sys/pto-isa/commit/5a4f74cbf627d4aac2e0ce10d5e0d8b118343265)；直接相关 ND→ZN 合入提交为 [`5e98634a`](https://github.com/hw-native-sys/pto-isa/commit/5e98634aadfef35468b9bf8ae96fe8e2d531973c)。
- 新覆盖文件：A2/A3 与 A5 `include/pto/npu/*/TMov.hpp`、`include/pto/common/pto_tile.hpp`、A5 `tmov_nd2nz/tmov_nd2zn` kernel、main 与 golden generator。
- 新覆盖符号：A2/A3 `TMOV_TILE_IMPL/TMovToLeft/TMovToRight`；A5 `CommonCheck/TMovND2NZ/TMovND2ZN/TMOV_TILE_IMPL`；target-conditioned `TileLeft/TileRight` aliases。
- 新确认不变量：`TMOV` 的 semantic key 必须包含 target、TileType 和展开后的 layout；A5 ND→NZ/ZN 是显式物理重排，A2/A3 generic Vec copy 不能冒充；`TileLeft` 同名不等于跨代同格式；logical valid values 保持不代表 byte offset 保持。
- 直接测试事实：A5 ND→NZ 现有真机 case 覆盖 `hifloat8` 的三个 shape；ND→ZN 覆盖三类 element width 与四个 shape，均比较完整 physical bytes。尚无非法组合 negative matrix、partial-valid/tail poison、A2/A3 误用反例或 stall trace。
- 新知识债：`TTRANS/TRESHAPE/TMOV` 职责矩阵、A5 tail/valid contract、`TMOV→TMATMUL` consumer E2E、跨 target expanded-type cache key 与真实 UB/Vector/MTE stall。
- 下一章：**`TTRANS/TRESHAPE` 与 `TMOV` 的边界——逻辑坐标、view 与物理重排分别由谁负责。**

## 第 30 章课程账本增量

- 源码基线：pto-isa [`82eadca4`](https://github.com/hw-native-sys/pto-isa/commit/82eadca42893031d4d30cef5e0a2931cac70b8a9)；alias 相关历史提交为 [`79505654`](https://github.com/hw-native-sys/pto-isa/commit/79505654ab9c19e5dd42d41740d67ffdd4f47d13)、[`b22b57bf`](https://github.com/hw-native-sys/pto-isa/commit/b22b57bf1f6673d751bb9e3ba99c4494c1a92588)。
- 新覆盖文件：`include/pto/common/pto_instr.hpp`，CPU/A2A3/A5 `TReshape.hpp` 与 `TTrans.hpp`，CPU alias test，A2/A3/A5 TTRANS kernel/main/golden。
- 新覆盖符号：`TRESHAPE_IMPL`、`TTRANS_IMPL`、`TTransOperation`、`TTransTile`、`PtoWaitEvents`、`__cce_alias`。
- 新确认不变量：reshape 共享 storage identity；transpose 交换逻辑坐标并生成独立 destination；move 保持逻辑值但可改变 representation/location；valid-element count 相等不等于有效字节连续。
- 直接测试事实：CPU reshape 双向写验证 alias；A2/A3 与 A5 transpose 覆盖 dynamic valid/tail；A5 普通二维路径保留 tmp operand 但不消费其 storage。
- 新知识债：同步 TRESHAPE 文档；补 NPU alias/negative matrix、partial-valid padding poison、src/dst/tmp overlap verifier 与设备 traffic/stall 对照。
- 下一章：**Partial-valid layout 变换——用 padding poison 与 negative matrix 定义 TRESHAPE/TTRANS/TMOV 的组合合法性。**

## 第 31 章课程账本增量

- 源码基线：pto-isa [`e131fa0b`](https://github.com/hw-native-sys/pto-isa/commit/e131fa0b0c5aa052c0926cfeca4369096898ce2b)；直接相关 valid-shape 历史提交为 [`507f8dc5`](https://github.com/hw-native-sys/pto-isa/commit/507f8dc5583841642ff1b9ca655d8ddba640cb4a)。
- 新覆盖文件：`include/pto/common/pto_tile.hpp`，CPU/A2A3/A5 `TReshape.hpp/TTrans.hpp`，A2/A3 `TMov.hpp`，英文/中文 TRESHAPE 规范，CPU reshape alias test 与 A2/A3/A5 dynamic-valid transpose tests。
- 新覆盖符号：`Tile::GetValidRow/GetValidCol/SetValidShape`、`TRESHAPE_IMPL`、`TTRANS_IMPL`、A2/A3 `TMovToVecImpl/TMOV_TILE_IMPL`。
- 新确认不变量：partial-valid 组合必须证明 `mapped consumer read set ⊆ source valid set ∪ specified fill set`；valid numel 相等不证明 offset 连续；物理 padding access 与语义 padding observation 必须分开。
- 直接测试事实：CPU reshape 只覆盖 full-valid alias；A2/A3 与 A5 transpose 覆盖 dynamic valid tail并显式交换 destination valid shape；未找到跨 `TMOV→TRESHAPE→consumer` 的 padding poison 或通用 src/dst/tmp overlap negative matrix。
- 规范差异：英文 TRESHAPE 文档已限制设备保证到 source valid region，中文文档尚未同步；本文将其登记为文档缺口，不推导第二套设备语义。
- 新知识债：实现 static/dynamic valid-set verifier；补跨 dtype/target raw-bit poison E2E；闭合 A5 fractal tail fill 与 `TMATMUL` consumer；以 device trace 量化 rounded transfer/stall。
- 下一章：**A5 ND→NZ/ZN partial-valid tail——fractal rounding、padding ownership 与 `TMATMUL` consumer E2E。**

## 第 32 章课程账本增量

- 源码基线：pto-isa [`bf80e5d5`](https://github.com/hw-native-sys/pto-isa/commit/bf80e5d50ebfbf8ee361c985781a951127909341)；直接相关 ND→NZ 循环重写为 [`1cac07f6`](https://github.com/hw-native-sys/pto-isa/commit/1cac07f6e5efac7609a2b022b78cc48076411ce3)，ND→ZN 实现/测试提交为 [`5e98634a`](https://github.com/hw-native-sys/pto-isa/commit/5e98634aadfef35468b9bf8ae96fe8e2d531973c)。
- 新覆盖文件：A5 `include/pto/npu/a5/TMov.hpp/TMatmul.hpp/TMatmulCommon.hpp`、`include/pto/common/pto_instr.hpp/pto_tile.hpp`、`docs/isa/TMOV.md`、nested `tmatmul.md`、A5 `tmov_nd2nz/tmov_nd2zn/tpushpop_vc` kernel、host test 与 golden generator。
- 新覆盖符号：`TMovNd2NzLoop/TMovToVecNd2Nz/GenerateNd2ZnGather/TMovNdTo2Zn/TMOV_TILE_IMPL`、`TMATMUL/TMATMUL_IMPL/CheckDynamicMmad/mad`、`Tile::GetValidRow/GetValidCol/SetValidShape`。
- 新确认不变量：producer 合法域、defined physical lanes 与 consumer logical read-set 必须组合证明；capacity alignment 不能替代 dynamic-valid alignment；valid metadata 不初始化 padding；`TMATMUL(m,k,n)` 不修复上游缺失的 layout block。
- 代码边界：ND→NZ 以 `ceil16(validRow)` 构造 scatter stride并对 valid columns 做 predicate，但不承诺 fill 未激活 lanes；ND→ZN 只迭代 `validRow/K0 × validCol/16` 个完整 fractal，规范要求两个维度整除，dynamic 域外输入当前会向下截断而非 fail fast。
- 直接测试事实：ND→NZ 仅覆盖三个全对齐 hifloat8 shape；ND→ZN 覆盖 B8/B16/B32 共 12 个 full-fractal shape并比较 raw bits；`tpushpop_vc` 的 `128×64×64 float` case 串起 `TADD→TMOV NZ→TPUSH/TPOP→TMOV Left/Right→TMATMUL→TSTORE`，但仍没有 tail poison。
- 新知识债：ND→ZN runtime alignment verifier、ND→NZ source/destination valid-column 对称检查、M/K/N 边界矩阵、producer-owned neutral fill、Cube physical read/mask trace、Mat staging partial-valid 对照和 padding fill 成本。
- 下一章：**A5 fractal-tail 验证协议——把 runtime alignment fail-closed、source/destination poison、neutral fill 与 `TMATMUL` consumer matrix 落成可执行测试。**

## 第 33 章课程账本增量

- 源码基线：pto-isa [`37ea0a0a`](https://github.com/hw-native-sys/pto-isa/commit/37ea0a0a3c79f5bcec19d23c6dcf8a7d9346dfdb)；最新提交只修改 A2/A3 `TTRANS` 与 CI，A5 `TMOV/TMATMUL` 相关路径未直接变化。直接相关实现提交仍为 [`5e98634a`](https://github.com/hw-native-sys/pto-isa/commit/5e98634aadfef35468b9bf8ae96fe8e2d531973c) 与 [`1cac07f6`](https://github.com/hw-native-sys/pto-isa/commit/1cac07f6e5efac7609a2b022b78cc48076411ce3)。
- 新覆盖文件：A5 `include/pto/npu/a5/TMov.hpp`、`docs/isa/TMOV.md`、`docs/coding/debug_zh.md`，A5 `tmov_nd2zn/tmov_nd2nz` 的 kernel/main/golden，以及 `tpushpop_vc` consumer chain。
- 新覆盖符号：`TMovNdTo2Zn`、`GenerateNd2ZnGather`、`TMovToVecNd2Nz`、`TMovNd2NzLoop`、`TMOV_TILE_IMPL`、`PTO_ASSERT`。
- 新确认不变量：compile-time reject、runtime fail-closed、raw physical mapping 与 consumer E2E 是四份独立证据；destination zero-init 会掩盖 tail 缺写；dynamic alignment gate 必须早于任何 gather/store；process/test failure 不能替代稳定 diagnostic。
- 具体演算：`half A[17,19]×B[19,13]` 的 ND→ZN direct path 应拒绝；显式 pad 到 `Kp=32,Np=16` 时，A/B neutral fill 分别增加 442 B/530 B，MMA 从 4199 增至 8704 次乘加（约 2.07 倍）。
- 直接测试事实：ND→ZN 现有 12 个 case、ND→NZ 现有 3 个 case 均为 aligned shape，host 先把 destination 清零；`tpushpop_vc` 的 `128×64×64 float` E2E 全对齐且只做数值容差比较。
- 最小建议：先补 ND→ZN dynamic `PTO_ASSERT`、source/destination poison raw-byte matrix 与显式 padded `TMATMUL` E2E；等 Cube read/mask trace 和成本证据齐全后再决定是否开放 masked tail producer。
- 新知识债：compile-fail/negative harness、assert diagnostic parity、B8/B16/B32 poison matrix、ND→NZ valid-column 对称检查、explicit/auto sync parity、C padding census、Cube trace 与 neutral-fill benchmark。
- 下一章：**从 ISA 合法域到 PTOAS Verifier——让 layout、dynamic valid guard 与 fill ownership 在 EmitC 前闭合。**

## 第 34 章课程账本增量

- 源码基线：PTOAS [`566d6af8`](https://github.com/hw-native-sys/PTOAS/commit/566d6af8c017e7f44402fb2c4e8d204d8f195b9a)；直接相关 load-safety 合入提交为 [`2e8fe288`](https://github.com/hw-native-sys/PTOAS/commit/2e8fe28801f3fb4929a8390d3db9ecb001232d54)。
- 新覆盖文件：`ptoas_pipeline.cpp`、`PTOValidateVMIIR.cpp`、`Passes.td`、VMIToVPTO memory/conversion/pattern internals、physical-memory-access design、negative-offset 与 alignment-safety lit。
- 新覆盖符号：`appendVMISemanticPipeline`、`PTOValidateVMIIRPass`、`PTOValidateVMILayoutIRPass`、`verifyFullOrSafeReadVRegChunks`、`computeSafeFullReadProof`、`applyLoadSafetyPolicy`、`OneToNVMILoadOpPattern`、`OneToNVMIStoreOpPattern`、`verifyNoResidualVMIIR`。
- 新确认不变量：logical/physical footprint、readability、defined fill 与 consumer observation 必须分离；load policy 可接受未证明 over-read，store 不得越过 semantic footprint；转换成功必须清除全部 VMI；该 pipeline 仅覆盖 VPTO backend。
- 具体演算：`vreg<100xf32>` 为 400 B，物理化为 `2×vreg<64xf32>` 共 512 B，extra footprint 为 28 lanes/112 B；offset `-1` 的 candidate envelope 为 `[-4,508)` B。
- 直接测试事实：negative-offset lit 覆盖 `error/warn/policy/bad-option`；strict alignment matrix 覆盖两类 load residual 与两类 unaligned masked-store 精确拒绝；相关提交记录 `test/lit/vmi_new + test/lit/vpto` 1127/1127 通过。
- 新知识债：真实 A5 fault/poison E2E、allocation guard provenance、dynamic range proof、EmitC parity、exact fallback 性能，以及 VMI extra lane 不进入 consumer semantic result 的全链证明。
- 下一章：**Shared seam 的 MemoryAccessPlan——把 semantic footprint、physical envelope、readable guard 与 defined fill 变成 VPTO/EmitC 共用 contract，并审计 PTOAddressAnalysis 的事实边界。**

## 第五次七章知识图谱回顾（课程 29–35）

- **代际 layout（29）**：TMOV 的合法键由 target、TileType 与展开 layout 共同决定。
- **操作职责（30）**：TRESHAPE、TTRANS、TMOV 分别对应 alias view、逻辑转置与物理表示迁移。
- **partial-valid（31）**：正确性收敛为 consumer read-set 必须落入 source valid 或 specified fill。
- **fractal consumer（32）**：A5 ND→NZ/ZN producer defined lanes 必须与 TMATMUL read-set组合证明。
- **四层验证（33）**：static reject、runtime fail-closed、raw-bit poison 与 consumer E2E 不可互相替代。
- **VMI physicalization（34）**：load over-read policy 与 exact store 把 ISA tail contract带入 1:N lowering。
- **shared ownership（35）**：typed address 只给数学坐标；allocation guard、physical candidate、defined fill 与 alias 仍需独立 owner/proof。
- **当前知识图**：target layout → valid/read-set → producer/fill → VMI coverage → physical envelope → typed address → ownership certificate 已连通。下一阶段优先补 provenance 与 VPTO/EmitC parity。

## 第 35 章课程账本增量

- 源码基线：PTOAS [566d6af8](https://github.com/hw-native-sys/PTOAS/commit/566d6af8c017e7f44402fb2c4e8d204d8f195b9a)；地址分析直接实现提交为 [e033698c](https://github.com/hw-native-sys/PTOAS/commit/e033698cb83ddf97f51bba41465548f8d5435d1b)，配套设计提交为 [0796c496](https://github.com/hw-native-sys/PTOAS/commit/0796c4962db90a710c5296387d4bcd3513d57269)。
- 新覆盖文件：PTOAddressAnalysis.h/.cpp、PTOPrintAddressAnalysis.cpp、VPTOAddressSemantics、VMIToVPTO conversion/memory internals、address-analysis 与 physical-memory legalization design、pipeline，以及 address/VMI memory lit。
- 新覆盖符号：PTOAddressExpr/PTOTypedAddressOffset、getAddresses/getDeltaBytes/getDeltaInUnit/getDifferenceBytes、isKnownAddressAligned/getKnownAddressRemainderBytes、VMIMemoryAccessPlan/VMIPhysicalMemorySegment/VMIMemorySafeReadProof、buildReadAccessPlan/buildWriteAccessPlan。
- 新确认不变量：地址数学不等于 allocation safety；readable guard 不等于 defined fill；同 root/difference 不等于 no-alias；shared plan 应先冻结 intent，再由 backend 选择 candidate并组合证明；mutation 后旧 analysis/certificate 失效。
- 具体演算：实际 lit 的 loop-carried pointer每轮 +1 f32、op offset每轮 +2 f32，因此 address delta=12 B，不能精确换算为 32 B unit；同一 256 B load 在 268 B allocation 中两轮安全，在 256 B allocation 中第二轮越界 12 B，现有裸 pointer address analysis 无法区分。
- 直接测试事实：address_analysis.pto 覆盖 typed recurrence、unit、wrap 与 Unknown；address_semantics_contract.pto 覆盖 current/advance 边界；100-lane static/stateful memref tail lit验证生成形状与 VMI residual，strided/subview lit 保守拒绝。
- 新知识债：shared intent IR、allocation/guard/fill provenance、view/phi/loop owner closure、dynamic range×envelope proof、padding materialization、VPTO/EmitC parity、proof invalidation 与 A5 fault/poison/perf。
- 下一章：**Allocation provenance 穿过 view/phi/loop——memref/subview/addptr 的 root、extent、guard owner 与 dynamic range proof 何时失效。**



## 第 36 章课程账本增量

- 源码基线：PTOAS [48b6cf45](https://github.com/hw-native-sys/PTOAS/commit/48b6cf451632c892f6e206b7bd7332e9041231b8)；最新提交新增 dynamic subview→EmitC 回归和代码质量修复，AddressAnalysis/ValueEvolution 主体相对课程35基线无语义改动。
- 新覆盖文件：PTOAddressAnalysis.h/.cpp、PTOValueEvolutionAnalysis.h/.cpp、PTOToEmitC/Memref/Subview.cpp、PTOSubViewInference.cpp、VPTOSoftPostUpdate.cpp，以及 dynamic subview、address recurrence、nested control-flow/loop lit。
- 新覆盖符号：PTOAddressExpr、getAddresses/getPointerDelta、resolveSourceStrides/computeTotalOffset/computeOffsetPointer、SubViewOp inference/verify、isDirectlyInForBody，以及 ValueEvolution 的 range/no-wrap/Unknown reason。
- 新确认不变量：root是SSA地址锚点而非allocation identity；view平移base但不新建owner；addptr不产生coverage；phi保留owner候选；loop需联合owner稳定、range/no-wrap和\`maxOffset+physicalEnvelope≤guard\`；mutation或owner lifetime结束后旧certificate失效。
- 具体演算：\`f32 A[8,64]\` 为2048 B，单行physical envelope为256 B；\`r∈[0,7]\`时末端恰为2048 B，若允许\`r=8\`则末端2304 B。相同256 B地址递推在不同allocation extent下结论不同，现有AddressAnalysis无法独立区分。
- 直接测试事实：address_analysis覆盖typed recurrence/range/no-wrap与Unknown；dynamic subview tests覆盖pointer/shape/stride legalization；SoftPostUpdate negative-control-flow保持\`scf.if\`内访问不变。它们尚未验证owner extent、lifetime或真实physical-byte guard。
- 新知识债：shared certificate/intent IR、ABI owner/extent导入、predicate-aware phi、loop range×envelope negative matrix、async generation/lifetime、VPTO/EmitC golden与A5 canary/fault/perf。
- 下一章：**同一访问，两种后端——把 AllocationCertificate 接到 shared MemoryAccessIntent，审计 VPTO 与 EmitC 的 candidate、fallback和diagnostic parity。**


## 第 37 章课程账本增量

- 源码基线：PTOAS [`64a183e0`](https://github.com/hw-native-sys/PTOAS/commit/64a183e02addaed0f5c35d684709dd35c1b2715f)；该最新提交为 const、命名与 `SmallVector` 常量等清理，VMI/EmitC 主路径相对课程36基线无直接语义变化。直接相关物理访存合入为 [PR #1260](https://github.com/hw-native-sys/PTOAS/pull/1260)。
- 新覆盖文件：`tools/ptoas/ptoas_pipeline.cpp`、VMIToVPTO conversion/memory/pattern internals、PTOToEmitC `TLoad.cpp/TStore.cpp`、physical-memory-access design，以及 VMI policy与EmitC TLOAD/TSTORE lit。
- 新覆盖符号：`populateMainLoweringPasses/runVPTOBackendPipeline/appendVMISemanticPipeline/runEmitCPreparationPipeline`、`VMIMemoryAccessPlan/VMIMemorySafeReadProof`、`buildReadAccessPlan/buildWriteAccessPlan/applyLoadSafetyPolicy`、`OneToNVMILoadOpPattern/OneToNVMIStoreOpPattern`、EmitC `TLoadOpConversion/TStoreOpConversion`。
- 新确认不变量：当前 VMI semantic pipeline 仅进入 VPTO，EmitC 接收已物理化的 Tile-level access；shared seam 应冻结 semantic intent与allocation proof，后端独立生成 candidate；parity 比较语义、proof class和stable diagnostic，而非逐指令相同。
- 具体演算：`vreg<100xf32>` 的 semantic footprint为400 B，13个32 B block candidate读取416 B，full-carrier candidate读取512 B；guard为512/416/400 B时分别得到双候选可用、仅bounded可用、两者均不可证明。base偏移4 B后bounded envelope变为`[4,420)`。
- 直接测试事实：VMI lit覆盖VPTO backend选择、all-active与negative-offset的strict/warn/policy；EmitC lit覆盖`16×16xf32` TLOAD/TSTORE、L2 bypass与TSTORE overload。当前没有same-intent、same-certificate的双backend golden。
- 新知识债：shared intent/certificate IR、ABI owner/extent导入、EmitC physical-envelope adapter、guarded/exact fallback、stable reason taxonomy、analysis invalidation、A5 guard-page/canary/poison与candidate性能矩阵。
- 下一章：**同一个 Intent，三类结论——把 `Proven / Disproven / Unknown`、stable reason code、direct/fallback/reject 做成 VPTO/EmitC cross-backend golden，并定义 padding poison 与 canary E2E。**


## 第 38 章课程账本增量

- 源码基线：PTOAS [`fde3b353`](https://github.com/hw-native-sys/PTOAS/commit/fde3b353ecc791861658e5c9a5503f61281553ed)；课程37后13个提交主要加入generic scalar lowering等变化，本文涉及的VMI memory internals、EmitC `TLoad.cpp/TStore.cpp` 与直接测试blob未变。
- 新覆盖文件：`VMIToVPTOConversionInternals.cpp`、`VMIToVPTOMemoryInternals.cpp`、VMI pattern internals、EmitC `TLoad.cpp/TStore.cpp`、`ptoas_pipeline.cpp`、safe-tail/short-load/policy与EmitC load-store lit。
- 新覆盖符号：`VMIMemorySafeReadProof`、`computeSafeFullReadProof`、`computeSafeStatefulReadProof`、`verifyFullOrSafeReadVRegChunks`、`applyLoadSafetyPolicy`、`checkStorePhysicalCoverage`、`PTOTLoadToTLOAD`、`PTOTStoreToTSTORE`。
- 新确认不变量：proof class、lowering decision 与 safety mode 三轴正交；policy acceptance 不升级 proof；missing fact 属于Unknown，known counterexample属于Disproven；candidate-specific proof可以跨backend不同，但intent/certificate、语义结果与verdict自洽性必须一致。
- 具体演算：`vreg<100xf32>` semantic payload为400 B、full-carrier candidate为512 B；guard 512 B得到Proven，guard 508 B得到已知4 B shortage/Disproven，raw pointer无extent得到Unknown。
- 直接测试事实：safe-tail memref验证512 B/非零offset可lower；short-load negative验证`[0,288)`超出`[0,284)`；raw pointer/dynamic offset验证missing facts会拒绝；EmitC tests只验证调用、overload与cache hint。当前没有structured verdict或same-intent双backend golden。
- 新知识债：shared intent/certificate/verdict IR、ABI extent导入、EmitC candidate adapter、reason schema version、generic guarded/exact fallback、proof invalidation、A5 guard-page/canary/poison与性能矩阵。
- 下一章：**一份 Proof 能活多久——address/layout/range mutation、owner generation 与 `MemoryAccessVerdict` invalidation。**

## 第 39 章课程账本增量

- 源码基线：PTOAS [`8a0a5689`](https://github.com/hw-native-sys/PTOAS/commit/8a0a5689b39c94288a734aeba8d248b5cdb2fa73)；相对课程 38 的 `fde3b353` 前进 16 个提交，最新 pmode 重构未改变本文 memory proof 语义，`PTOAddressAnalysis.cpp` 仅将 magic constants 命名化。
- 新覆盖文件：`PTOValueEvolutionAnalysis.{h,cpp}`、`PTOAddressAnalysis.{h,cpp}`、`VPTOSoftPostUpdate.cpp`、`VMIToVPTOConversionInternals.cpp`、`VMIToVPTOMemoryInternals.cpp`、address-analysis design，以及 address/safe-tail/alignment/negative-offset lit。
- 新覆盖符号：`PTOValueEvolutionAnalysis::getExpr`、`expressionCache`、`PTOAddressAnalysis::getAddresses`、`VPTOSoftPostUpdatePass::runOnOperation`、`VMIMemorySafeReadProof`、`computeSafeStatefulReadProof`。
- 新确认不变量：analysis/proof 只对依赖快照有效；rewrite 后不得读取旧 ValueEvolution/AddressAnalysis；当前 VMI safe-read proof 为调用内短命对象；pointer equality 不等于 owner continuity。
- 具体演算：`vreg<100xf32>` 语义 400 B、full-carrier candidate 512 B；`memref<128xf32>` offset 0 为 Proven，offset 1 后 readable 上界仅 508 B、短缺 4 B，必须变为 Disproven；`memref<136xf32>` offset 4 则可重新证明安全。
- 直接测试事实：address lit 覆盖 recurrence/range/no-wrap/unknown，safe-tail 与 negative tests 覆盖 envelope/policy；尚无 mutation 后重查同一 analysis、owner generation 或 VPTO/EmitC differential invalidation golden。
- 新设计推导：shared verdict fingerprint 应覆盖 intent/address/layout/range/candidate/owner identity+generation/target/policy；无法比较时重算或降为 Unknown，不能沿用旧 Proven。
- 新知识债：shared revision/generation schema、ABI owner extent 导入、stable reason code、analysis preservation verifier、mutation-differential golden、guarded/exact fallback、A5 guard-page/canary/poison 与编译时 profile。
- 下一章：**Unknown 之后怎么继续——Runtime Guard、Exact Fallback 与 Guard Hoisting 的成本模型。**


## 第 40 章课程账本增量

- 源码基线：PTOAS [`9b81c7a9`](https://github.com/hw-native-sys/PTOAS/commit/9b81c7a9614a179b534532a42ec36273b910244f)；相对课程 39 的 `8a0a5689` 前进 13 个提交，直接相关已合入提交为 [`c62ffd96`](https://github.com/hw-native-sys/PTOAS/commit/c62ffd96bae3d8cd3ca8e371f501ed335a25b176)。
- 新覆盖文件：`VMIToVPTOMemoryInternals.cpp`、`VMIToVPTOPatternInternals1.cpp`、`VMIToVPTOConversionInternals.cpp`、`VMIToVPTOPatternInternals9.cpp`、`VPTOGuardedLICM.cpp`、VMI load/store ISA 与 physical-memory legalization design，以及 strict/policy/stateful/guarded-LICM lit 和 unaligned vmula simulator case。
- 新覆盖符号：`getStatefulReadContract`、`computeSafeStatefulReadProof`、`checkSupportedContiguousLoadAddress`、`applyLoadSafetyPolicy`、`OneToNVMILoadOpPattern::materializeUnalignedContiguousParts`、`VPTOGuardedLICM`。
- 新确认不变量：stateful fallback 解决 alignment/legalization，不是 exact safety fallback；non-strict policy 接受 Unknown 不升级 proof；guard false 只能 exact/reject；hoisted loop guard 必须覆盖最大 physical envelope、no-wrap 与稳定 owner generation。
- 具体演算：四次 `vreg<100xf32>`、32 B 步长时 semantic end 最大 496 B，512 B carrier end 最大 608 B；`E=512` 可 exact 但不可 fast，`E=640` 可一次 guard 后全走 fast。
- 直接测试事实：strict memref test 区分 288 B candidate 与 284 B allocation；raw PtrType test 验证 `vldas/vldus` 且无 `vsldb`；negative-offset test 区分 error/warn/policy；unaligned vmula case验证三种 remainder 的数值；GuardedLICM tests 固定可提升与不可投机边界。当前无 executable runtime guard 或 exact slow path。
- 新知识债：function ABI owner/extent/alignment/generation、shared guard token、exact point/gather/scratch fallback、scratch PlanMemory、fast/slow loop cloning、stable reason code、VPTO/EmitC golden、A5 guard-page/canary/poison 与性能矩阵。
- 下一章：**Extent 从哪里来——把 owner identity、extent、alignment 与 generation 从 function ABI 导入 AllocationCertificate。**

## 第 41 章课程账本增量

- 源码基线：PTOAS [`9b81c7a9`](https://github.com/hw-native-sys/PTOAS/commit/9b81c7a9614a179b534532a42ec36273b910244f)；默认分支自课程40未变化。直接相关历史提交为 [`4f849408`](https://github.com/hw-native-sys/PTOAS/commit/4f849408b76c836e17387e4b8bfa47777b650f01)，其说明明确区分 address-space ABI alignment 与裸 pointer 缺少 allocation length。
- 新覆盖文件：`ptodsl/_types.py`、kernel entry/quick-start docs、`PTOTypeDefs.td`、`PTOAddressAnalysis.{h,cpp}`、`PTOVPTOPtrBoundary.cpp`、`VPTOBufferMaterialization.cpp`、`PTOToEmitCTypeConverter.cpp`、`PTOPlanMemoryModern.cpp`，以及 address/alignment/envelope lit。
- 新覆盖符号：`_PtrDescriptor`、`PtrType`、`getKnownPointerRemainder`、`convertVPTOEmissionBoundaryToPtr`、`materializeBufferPointer`、`MemSpec/RootInfo/ReuseGroup`、`computeStaticBufferBytes`。
- 新确认不变量：pointer、view、certificate 分层；shape/stride 不能冒充 allocation extent；arg index 不能冒充 owner；required alignment 只能在不超过 guaranteed alignment 时判为已知；host reallocation 和 PlanMemory reuse 必须换 generation。
- 具体演算：`vreg<100xf32>` semantic payload为400 B、full-carrier candidate为512 B；guard 512 B得到Proven，guard 400 B时fast candidate越界112 B而exact仍安全，无extent时为Unknown。strided `[4,100]`、stride `[128,1]` 的view end为1936 B而非1600 B。
- 直接测试事实：address analysis固定range/no-wrap/unit/Unknown；strict memory alignment test区分raw pointer缺证据与static memref envelope；short-load alignment验证联合remainder/stateful lowering；33-byte boundary test明确bare `PtrType`不能证明whole-register over-read。当前无可执行certificate导入。
- 新知识债：shared `AllocationCertificate` IR、trusted host registry/ABI、call/cast/subview/phi传播、PlanMemory reuse epoch、async lease、stable reason code、VPTO/EmitC golden、A5 guard-page/canary/poison与性能矩阵。
- 下一章：**Certificate 怎样穿过调用边界——call/cast/subview/phi 的 owner closure、async lease 与 verifier。**

## 第 42 章课程账本增量

- 源码基线：PTOAS [`61e14673`](https://github.com/hw-native-sys/PTOAS/commit/61e14673eb6b5f040a7cf0c64d5286d755abcdf4)；相对课程 41 的 `9b81c7a9` 前进 7 个提交，最新变化以 sync/VMI/codecheck 为主，尚无 `AllocationCertificate` 或 lease 实现。
- 新覆盖文件：kernel entry/subkernel 文档、`ExpandTileOp.cpp`、`Passes.td`、`FoldTileBufIntrinsics.cpp`、`PTOAddressAnalysis.{h,cpp}`、`PTOPlanMemoryModern.cpp`、`PTOOutlineSIMTSections.cpp`、`VPTOSimtLaunch.cpp`，以及 call/cast/subview/phi/SIMT 直接测试。
- 新覆盖符号：`func::CallOp` bridge、`VPTOPtrCastCleanup`、`getAddresses`、`RootInfo/ReuseGroup`、`recordIfBranchExclusivity`、`SimtLaunchOp::verify`。
- 新确认不变量：certificate 传播必须闭合 identity、range 与 lifetime；same pointer bits/same planned offset 不证明 same owner；不同 owner/generation 的 phi 不能合成单一 certificate；slot generation 复用必须晚于真实 device completion。
- 具体演算：`f32[4,100]`、stride `[128,1]`、owner extent 2048 B；第 3 行 base delta 1536 B，semantic end 1936 B，512 B carrier end 2048 B。地址复用到 extent 1936 B 的新 generation 后，旧 proof 失效，exact 仍安全而 carrier 越界 112 B。
- 直接测试事实：PlanMemory phi-family test 验证 0/512 B 地址规划与互斥分支复用；TileOp test 验证 cast bridge 被删除；dynamic subview test验证 shape/stride materialization；SIMT verifier只验证callee/arity/type，均未覆盖 certificate generation 或 completion lease。
- 第六次七章回顾：课程 36–42 已串联 `allocation provenance → shared intent → verdict/action → invalidation → runtime recovery → ABI source → cross-boundary closure`。
- 新知识债：shared certificate/token IR、trusted registry、call ABI、predicate-sensitive owner set、rewrite preservation、PlanMemory epoch、completion/cancel/quarantine、VPTO/EmitC golden 与 A5 fault tests。
- 下一章：**Completion 丢了怎么办——Async Lease、Cancel、Quarantine 与 Generation Fencing。**

## 第 43 章课程账本增量

- 源码基线：PTOAS [`85af360e`](https://github.com/hw-native-sys/PTOAS/commit/85af360eed58068801d21c5e2c740e14f47b146b)；相对课程 42 的 `61e14673` 前进 10 个提交，最新变化没有加入 cancel、quarantine 或 generation 协议。直接相关历史提交为 [`f4ca9eb8`](https://github.com/hw-native-sys/PTOAS/commit/f4ca9eb8e320c1df35eaa739a6b4b85d53a2b8ed)。
- 新覆盖文件：`PTOTypeDefs.td`、`PTOOps.td`、`PTOAsyncCommunicationVerification.cpp`、`PTOSimtVerificationAndAsyncEffects.cpp`、`PTOCollectivePipelineEffectsAndConvertAssembly.cpp`、EmitC `AsyncSession.cpp`、`PTOValidateVPTOIR.cpp`，以及 async EmitC/invalid-shape/VPTO-negative lit。
- 新覆盖符号：`AsyncSessionType/AsyncEventType`、`BuildAsyncSessionOp`、`TPutAsyncOp/TGetAsyncOp`、`WaitAsyncEventOp/TestAsyncEventOp`、`verifyAsyncTransferOp`、`PTOAsyncTransferToEmitC/PTOAsyncEventToEmitC`。
- 新确认不变量：`timeout ≠ cancel requested ≠ cancel confirmed ≠ completion`；`Test=false` 不授权复用；release 必须匹配 owner+generation+event；completion unknown 必须 quarantine；软件 generation 若没有 non-reuse/reset 等执行 fence，不能阻止真实迟到 DMA。
- 具体演算：`partition_tensor_view<128xf32>` 传输 512 B；owner D/generation 11 在 cancel 后若立即复用为 generation 12，迟到 PUT 会覆盖新数据。安全路径把 D/11 隔离到同 generation completion 或可信 session/device reset。
- 直接测试事实：`async_put_get_emitc.pto` 验证 Session/PUT/GET/Wait/Test 的 EmitC 形状；`async_put_invalid_non_1d.pto` 拒绝 `4x32xf32`；`async_session_unsupported.pto` 固定 VPTO fail-closed。三者都没有设备完成时序或故障注入。
- 新知识债：shared `AsyncLeaseToken`、event→owner-range binding、stable status/reason schema、runtime quarantine registry、PlanMemory reuse epoch、cancel/late-ack idempotence、session reset evidence、VPTO parity、late-write canary 与性能矩阵。
- 下一章：**谁拥有 Lease Registry——PlanMemory reuse epoch、runtime allocation registry、crash recovery 与 backend golden。**




## 第 44 章课程账本增量

- 源码基线：PTOAS [`66bd855e`](https://github.com/hw-native-sys/PTOAS/commit/66bd855ed4a860df11c14393a6e64219c48aa723)，pypto [`e5927cff`](https://github.com/hw-native-sys/pypto/commit/e5927cff83b0b23dd913b27cc6e6b9a8c4c776a6)；PTOAS 相对课程43前进6个提交，未新增 async lease/generation 语义。
- 新覆盖文件：`PTOPlanMemoryModern.cpp`、`multi_tile_n4_planmem_e2e.pto`、`plan_memory_reused_tstore_sync_level2.pto`、pypto `runtime_base.py`、`device_tensor.py`、`distributed_runner.py` 及 runtime ownership tests。
- 新覆盖符号：`RootInfo/ReuseGroup/buildSlotOffsets/materializePlannedOffsets`、`Worker.alloc_tensor/free_tensor/_owned_tensors`、`DeviceTensor.buffer`、`DistributedWorker._device_buffers/malloc/free`。
- 新确认不变量：compiler plan 不授权 runtime reuse；权威 registry 必须同时控制 allocation identity/free list 并消费 backend terminal evidence；所有相交 lease 终态前 range 必须 quarantine；software epoch 不替代 execution fence。
- 具体演算：两个 `16×16xf16` root 共用 `[0,512)`；generation 41 的 512 B async write completion unknown 时，不得把地址发给 generation 42。只有同域同代 completion 或可信 reset fence 后，reuse epoch 才从8推进到9。
- 直接测试事实：PTOAS 固定四个512 B slot地址与物理重叠后的 barrier；pypto用同一 `0xDEAD0000` 的不同 Buffer 验证旧 DeviceTensor 不能 free 新 allocation，并在 submit 前拒绝 foreign owner。尚无 event→range 或 crash recovery golden。
- 新知识债：`AsyncLeaseToken/SlotKey` schema、durable register-before-submit WAL、interval conflict index、backend reset evidence、quarantine budget、EmitC/VPTO adapter，以及 A3/A5 late-write/canary/fault/perf matrix。
- 下一章：**一条 Lease 怎样可恢复——`AsyncLeaseToken`、register-before-submit WAL 与 Crash-at-every-boundary Golden。**

## 第 45 章课程账本增量

- 源码基线：PTOAS [`0a3e0173`](https://github.com/hw-native-sys/PTOAS/commit/0a3e0173121a21fea61c9580bf4781cbe32f261d)；相对课程 44 的 `66bd855e` 前进 6 个提交，async op/type、verifier、effects 与 EmitC lowering 文件均未变化。
- 新覆盖文件：`PTOOps.td`、`PTOTypeDefs.td`、`PTOAsyncCommunicationVerification.cpp`、`PTOSimtVerificationAndAsyncEffects.cpp`、`PTOCollectivePipelineEffectsAndConvertAssembly.cpp`、EmitC `AsyncSession.cpp`，以及 async EmitC/invalid-shape/sample。
- 新覆盖符号：`BuildAsyncSessionOp`、`TPutAsyncOp/TGetAsyncOp`、`WaitAsyncEventOp/TestAsyncEventOp`、`verifyAsyncTransferOp`、`PTOAsyncTransferToEmitC/PTOAsyncEventToEmitC`，并定义建议的 `AsyncLeaseToken/RangeRef` 与 WAL state。
- 新确认不变量：token 必须绑定 domain/session generation/submit sequence/src-dst owner-generation-range/payload hash；register-before-submit 不消除 PREPARED ambiguity；`Wait=true` 后仍须 durable completion；recovery quarantine 必须先于 allocator reuse。
- 具体演算：`128xf32` PUT 传输 512 B，src S/18 为 `[0x1000,0x1200)`、dst D/41 为 `[0x8000,0x8200)`、session generation 7、seq 23；任一 PREPARED/SUBMIT_RETURNED 未终态记录都必须阻止 D/42 取得该 range。
- 直接测试事实：EmitC lit 固定 Session/PUT/GET/Wait/Test 文本；negative lit 拒绝 `4x32xf32` 与 `?xf32`；sample 在每次提交后立即 Wait。尚无 runtime WAL、进程崩溃、event 丢失、迟到 DMA 或 reset evidence 测试。
- 新知识债：真实 token/status schema、WAL frame/CRC/torn-write recovery、group commit/checkpoint、interval conflict index、backend operation key/query/reset、quarantine backpressure、EmitC/VPTO adapter，以及 A3/A5 late-write canary。
- 下一章：**WAL 还在，Event 已没了——Backend Recovery Adapter、Session Reset Evidence 与 Late-write Canary。**



## 第 46 章课程账本增量

- 源码基线：PTOAS [`f5eff3ee`](https://github.com/hw-native-sys/PTOAS/commit/f5eff3ee249697f6157088f649c6434fcc9d7c5b)，pto-isa [`327cd586`](https://github.com/hw-native-sys/pto-isa/commit/327cd5869f3a7c4d2c6a1b945b2aed06e7665c5d)；直接相关 pto-isa 提交为 aggregate submit [`513e9e73`](https://github.com/hw-native-sys/pto-isa/commit/513e9e730fd1651323d4ed04e04f203f6921d9b0)。
- 新覆盖文件：PTOAS EmitC `AsyncSession.cpp`、async verifier/effects/lit；pto-isa `comm_types.hpp`、`async_types.hpp`、`sdma_async_batch.hpp`、`sdma_async_detail_post.hpp`、`pto_comm_inst.hpp`、Host `SdmaWorkspaceManager` 与 A2/A3/A5 async PUT tests。
- 新覆盖符号：`AsyncEvent`、`AsyncSession/SdmaRuntimeContext`、`MakeSdmaDeferredEvent`、`SdmaDeferAsyncPut`、`PublishSdmaBatch`、`SdmaEventCheck`、`Wait/Test`，并定义建议的 `BackendOperationKey/RecoveryVerdict`。
- 新确认不变量：valid future handle 不证明 publish；completion query 必须绑定 domain/session/workspace generation；aggregate logical lease 按 physical post 共同 retire；reset witness 与 completion witness 不可互换；canary 只验证 reset 实现。
- 具体演算：A2/A3、两个 `16×i32`、每段 64 B、`batchSize=2`；第一次 DEFER 返回 `(1<<58)|1` 但未 ring doorbell，第二次触发同一 physical post，generation 41 的 128 B 若过早交给 generation 42 会被迟到 DMA 污染。
- 直接测试事实：A2/A3 aggregate suite 覆盖 batch/queue/intermediate event 与 poison 终值，A5 suite 覆盖 64/256/512 B 和多 rank 同步 fallback；均未覆盖 crash、event 重建、workspace reuse、reset scope 或 late-write canary。
- 新知识债：真实 operation-key/verdict schema、SDMA/URMA/RDMA adapter、可信 reset API 与 durable witness、interval index、quarantine 水位/backpressure、VPTO parity，以及 A3/A5 failpoint/canary 真机矩阵。
- 下一章：**Quarantine 不能无限长——Interval Conflict Index、容量水位与 Admission Backpressure。**


## 第 47 章课程账本增量

- 源码基线：simpler [`c605b03c`](https://github.com/hw-native-sys/simpler/commit/c605b03cad7be2a80700efbdf3bd00dbc79812a9)；直接相关已合入为 [PR #2440](https://github.com/hw-native-sys/simpler/pull/2440) / [`9ca91c52`](https://github.com/hw-native-sys/simpler/commit/9ca91c522e8a80483f6a7cf8ad094f994fdcff5f)。最新 PR #2443 的 scheduler-state retained storage仍在 budget 外，佐证 partial coverage。
- 新覆盖文件：`workspace_manager.h`、`memory_allocator.h`、onboard/sim `memory_allocator.cpp`、`device_runner_base.{h,cpp}`、`c_api_shared.cpp`、Python Worker surface，以及 C++/Python workspace budget tests。
- 新覆盖符号：`WorkspaceManager::RegionKey/Block/RunRecord`、`acquire/reference/note_published/note_run_fact/make_room_locked`、`MemoryAllocator::Reservation/finalize_except`、`SimplerWorkspaceReport`。
- 新确认不变量：capacity 不等于 overwrite permission；current backing 即使 idle 也不可为别的 region 回收；只有 obsolete + unreferenced + unquarantined generation 能腾预算；unmap/free 失败继续计费；terminal relinquish 不等于 free。
- 具体演算：6 MiB budget 下同一 staging region 依次增长 1→2→4 MiB；第三次请求先回收 obsolete 的 1 MiB，保留 current 2 MiB，再分配 4 MiB，最终恰为 6 MiB。若旧 generation 被 quarantine，则不会用于腾预算。
- 直接测试事实：reuse 需要 capacity 与 consumer retirement；8 KiB budget 的 over-budget request 在 device allocation 前失败且状态不变；context 销毁会 whole-block quarantine；1→2→4 MiB 测试固定 obsolete-only reclamation；Python surface 固定 invalid route 与 close gate。
- 新知识债：PTO async lease 与 workspace owner 的 shared schema、durable recovery、suballocation/interval index、structured admission reason、水位/queue/deadline/fairness、device-wide reserve，以及 A3/A5 late-write/OOM/failure injection。
- 下一章：**拒绝以后谁先走——Structured Admission Verdict、Recovery-priority Queue 与 Deadlock-free Wakeup。**


## 第 48 章课程账本增量

- 源码基线：simpler [`c605b03c`](https://github.com/hw-native-sys/simpler/commit/c605b03cad7be2a80700efbdf3bd00dbc79812a9)；该 commit 仍是 2026-09-27 默认分支最新提交。直接相关已合入为 workspace ledger [PR #2440](https://github.com/hw-native-sys/simpler/pull/2440) 与 parent-run FIFO regression [PR #2314](https://github.com/hw-native-sys/simpler/pull/2314)。
- 新覆盖文件：`workspace_manager.h`、`device_runner_base.{h,cpp}`、`chip_worker.cpp`、`task_interface.py`、`worker_manager.cpp`、`scheduler.cpp`、`worker-manager.md` 及 workspace/scheduler tests。
- 新覆盖符号：`WorkspaceManager::Admission/acquire/make_room_locked/note_run_fact`、`DeviceRunnerBase::set_workspace_budget/acquire_arena_backing`、`WorkerThread::activate_prepared`；定义建议的 `AdmissionVerdict/AdmissionTicket/admission_revision`。
- 新确认不变量：同一 null refusal 不能决定 retry；只有 progress-capable cleanup/recovery 可越过 normal admission；waiter 不持 progress dependency；revision 关闭判定/注册竞态；notify 只触发完整 recheck。
- 具体演算：6 MiB budget 下 current g2=2 MiB、obsolete but referenced g1=1 MiB、normal g3=4 MiB；初次为 7 MiB 被拒。R1 completion/copyback/bindings 闭合后释放 g1，revision 37→38，重检后恰以 6 MiB commit；若 R1 context destroyed，则转为 quarantine 并继续拒绝。
- 直接测试事实：workspace tests 固定 fits≠permission、over-budget no-side-effect、context-destroyed whole-block quarantine 与 1→2→4 MiB obsolete reclamation；scheduler tests/PR #2314 固定 staged successor 不越过 FIFO predecessor。尚无 reason/ticket/revision、priority、deadline/cancel 或 lost-wakeup test。
- 新知识债：stable reason taxonomy、ticket/revision queue、recovery fairness、deadline/cancel、queue/service metrics、watermark/cleanup reserve/hysteresis/overload shedding，以及 OOM/unmap/late-DMA/reset 的 A3/A5 fault matrix。
- 下一章：**Watermark 不是百分比——Cleanup Reserve、Hysteresis 与 Overload Shedding 的校准。**

## 第 49 章课程账本增量

- 源码基线：simpler [`c5f3ba14`](https://github.com/hw-native-sys/simpler/commit/c5f3ba1449c3c9514e6b55194e4c8a52f4531fc3)；与本章直接相关的 workspace owner 为 [PR #2440](https://github.com/hw-native-sys/simpler/pull/2440)，retained scheduler-state 为 [PR #2443](https://github.com/hw-native-sys/simpler/pull/2443)。最新 DFX [PR #2448](https://github.com/hw-native-sys/simpler/pull/2448) 与本章路径无直接语义变化。
- 新覆盖文件：`workspace_manager.h`、`retained_scheduler_storage.h`、`device_runner_base.{h,cpp}`、A5 `runtime_maker.cpp`、`task_interface.py` 及 workspace/retained-storage/HBG bind tests。
- 新覆盖符号：`SimplerWorkspaceReport`、`WorkspaceManager::make_room_locked/report`、`RetainedSchedulerStorage::acquire/release/abandon_after_reset`、`DeviceRunnerBase::acquire_scheduler_state_storage` 与 A5 `layout.total_size`。
- 新确认不变量：partial report 不是 device ceiling；scheduler-state 每 slot 独立且 current/failed/growth 可重叠；reserve 必须绑定 progress path 的真实同池 peak；high watermark 不覆盖 hard gate；pressure 退出需 low bytes、零 cleanup debt 与 proof available。
- 具体演算：教学 workload 的 `bf16[16,16]` Tile 为 512 B，只描述数据面；在测得 usable 80 MiB、outside peak 28 MiB 后，workspace hard budget 上限为 52 MiB。示例取 `B=48`、`reserved=38`、`R_progress=2`、`A_reaction=4`，得到 `H=42`；8 MiB normal 请求虽未突破 hard limit，却进入 pressure，cleanup 释放 6 MiB 后只有同时满足 `reserved<=L=36`、debt=0、proof available 才重开。
- 直接测试事实：workspace tests 覆盖 partial report、obsolete-only reclamation、idle current 不可驱逐、overbudget no-side-effect、quarantine 与 failed release；retained-storage/HBG tests 覆盖 fit reuse、growth allocate-before-free、failed predecessor、两 slot 隔离及 legacy path。尚无 device-wide census、watermark/hysteresis/shedding、P99/goodput 或真机 OOM 联合矩阵。
- 新知识债：device-wide `MemoryCensus`、scheduler-state current/failed/growth charge、arrival-byte/cleanup-service/fragmentation metrics、pressure epoch、deadline/cancel、stable reason code，以及 OOM/unmap/quarantine/reset/late-DMA 设备矩阵。
- 下一章：**正常 drain 之外——TPipe Early-exit、DIR_BOTH Generation 与 Cross-dispatch Golden。**

## 第七次七章知识图谱回顾（课程 43–49）

- **异步事实（43）**：`Test=false`、timeout 与 cancel requested 都不能授权复用；同代 completion、confirmed cancel 或可信 domain reset 才能结束 quarantine。
- **runtime owner（44）**：PlanMemory 只能描述静态 slot；同时控制 allocator generation、free list 与 backend evidence 的 runtime registry 才能宣布重用。
- **可恢复 lease（45）**：register-before-submit 消除 untracked submit，却留下 `PREPARED` ambiguity；恢复顺序必须先重建 quarantine，再开放 free list。
- **backend witness（46）**：valid handle 不等于 publish/completion；query key 绑定 domain、session/workspace generation、physical post 与 owner-range，shared post 的 logical leases 共同 retire。
- **whole-block gate（47）**：current/obsolete/run-reference 分离；capacity 不等于 overwrite permission，unknown terminal 与 failed release 继续 charge。
- **structured wait（48）**：verdict 区分 retryability；只有 debt-reducing recovery 获得 priority，revision 关闭 lost wakeup，醒后仍须完整重检。
- **pressure control（49）**：partial ledger 不能直接产出百分比 watermark；先测 outside peak、growth overlap、reaction burst 与 cleanup service time，再定义 hard gate 内的 high/low hysteresis 和 shedding。
- 连续主链已形成：`async operation → durable lease → backend witness → runtime ownership → hard admission → structured wakeup → measured pressure control`。
- 下一段回到 ISA/runtime seam：以 TPipe early-exit 和同 FlagID 跨 dispatch 残留为对象，把 generation/quiescence 从推导变成 CPU_SIM、A2/A3/A5 与 graph replay Golden。


## 第 50 章课程账本增量

- 源码基线：pto-isa [`27807720`](https://github.com/hw-native-sys/pto-isa/commit/2780772019759781706fd156f4e0a1218dbd9c12)；相对课程 28 的 `a8040450`，直接相关已合入修复为 [`de6964a6`](https://github.com/hw-native-sys/pto-isa/commit/de6964a6c71d1c3ddc604b0f200a11c808d6bd0c) 与 [`8e0f3124`](https://github.com/hw-native-sys/pto-isa/commit/8e0f3124a51c151206725336bbbb5383c0cc5e0b)。
- 新覆盖文件：`include/pto/cpu/TPush.hpp`、`docs/isa/{TPUSH,TPOP,TFREE}.md`、`tests/cpu/st/testcase/tpushpop/main.cpp`；对照 A2/A3/A5 `TPush.hpp` 的 credit cadence。
- 新覆盖符号：`SharedState/SharedStateStorage/GetSharedState/reset_for_cpu_sim`、`commit_seq/next_commit_seq`、`FindOldestTransferSlot`、`pendingDirections/pendingSlots`、`Consumer::wait/free`。
- 新确认不变量：C2V/V2C 各有独立 bounded capacity；slot 只有完整 commit 后可见；`TPOP` reserve 与 `TFREE` release 分离；untyped free 必须恢复 direction+slot；CPU concrete-slot release 不等于 NPU sparse flag cadence。
- 具体演算：`16×16xf32`、1024 B/Tile、`SlotNum=2`；C2V 满两格时 V2C 仍可提交。交错 pop 形成 `[(C2V,0),(V2C,0)]`，两次 free 必须依次归还两个不同 ring。
- 直接测试事实：8 轮双向满容量+delayed free、32 次双线程 round trip、overlapping pop FIFO、两向 hook storage/reset；相关合入提交记录 CPU tpushpop 32/32 与 fixpipe 3/3。仍无 same-key/no-reset early-exit、bounded waiter cancel、old-thread late write、generation 或 graph replay Golden。
- 与旧章差异：课程 28 定义 temporal safety boundary；本章基于其后合入代码，补齐能承载 abnormal-exit Golden 的 per-direction normal-path oracle，不重复宣称 generation 已实现。
- 新知识债：`PipeEpoch`、snapshot schema、waiter cancel/join、same-key/no-reset failpoint、graph replay、跨 A2/A3/A5 Golden，以及显式 `PopHandle` 的 API/性能成本。
- 下一章：**同一个 FlagID 再次出现——`PipeEpoch`、No-reset Early-exit 与 Graph Replay Golden。**

## 第 51 章课程账本增量

- 源码基线：pto-isa [`15a9e0a0`](https://github.com/hw-native-sys/pto-isa/commit/15a9e0a0845955f5d7a409a7f4d1609a263b5d25)；本章路径相对课程 50 无新的语义实现，重点是审计当前 key/reset 事实并把缺口转成可执行 Golden。
- 新覆盖文件：`include/pto/cpu/TPush.hpp`、`include/pto/common/cpu_stub.hpp`、`docs/coding/cpu_sim.md`、`tests/cpu/st/testcase/tpushpop/main.cpp`。
- 新覆盖符号：`SharedStateStorage::init_state`、`EnsureSharedStateInitialized`、`GetSharedState` 的 numeric/string/static 三路径、`get_task_cookie`、`reset_for_cpu_sim`、`Consumer::pendingDirections/pendingSlots`。
- 新确认不变量：storage 一次性初始化不等于 launch 初始化；key namespace 不等于 generation lease；原地 reset 的安全前置条件是旧参与者已停止；epoch 必须在 wait 返回后/commit 前与 free 前复核；`DIR_BOTH` 两向联合 quiescent 后才能整体复用。
- 具体演算：`16×16xf32`、1024 B/Tile、`SlotNum=2`；D41 在 pop 后漏 free，D42 same-key replay 不得消费旧 A、永久等待或接受迟到 free，只能 `NOT_QUIESCENT/STALE_EPOCH`、cancel+join 或隔离旧 backing。
- 直接测试事实：当前 full-capacity、32 次 round trip、overlapping pop 与 hook reset 覆盖正常闭合和同步清零；未覆盖 same-key/no-reset early-exit、存活 waiter、旧对象 late free、epoch wrap 或 graph replay。
- 新知识债：真实 `PipeEpoch/PipeToken` schema、waiter census、cooperative cancel、bounded join、stable verdict、numeric hook run identity、epoch wrap、A2/A3/A5 adapter、graph executor failpoint，以及迟到 DMA/flag poison E2E。
- 下一章：**一份 Epoch，三种证据——A2/A3 Pending Credit、A5 Local FIFO 与 CPU_SIM Replay Adapter。**

## 第 52 章课程账本增量

- 源码基线：pto-isa [`15a9e0a0`](https://github.com/hw-native-sys/pto-isa/commit/15a9e0a0845955f5d7a409a7f4d1609a263b5d25)；该 head 的最近同步未修改本文 TPipe 路径。直接相关实现为 A2/A3 pending-credit 修复 [`0a15e15c`](https://github.com/hw-native-sys/pto-isa/commit/0a15e15c627deef86b4281fb08e84d39dad793de)、A5 local no-split credit 修复 [`dc6449e4`](https://github.com/hw-native-sys/pto-isa/commit/dc6449e48d33756e619db7087ff9852f59ed1504) 与 CPU_SIM 双向隔离 [`8e0f3124`](https://github.com/hw-native-sys/pto-isa/commit/8e0f3124a51c151206725336bbbb5383c0cc5e0b)。
- 新覆盖文件：`include/pto/npu/a2a3/{TPush,TPop,TFree}.hpp`、`include/pto/npu/a5/{TPush,TPop,TFree}.hpp`、`include/pto/cpu/{TPush,TPop}.hpp`、A2/A3 `tpushpop_cv_nosplit`、A5 `tpushpop_dir_both` 与 CPU `tpushpop` 回归。
- 新覆盖符号：`SyncPeriod`、`shouldWaitFree/shouldNotifyFree`、`countPendingFreeCredits`、A5 `uses_local_no_split_credit_protocol` 与 constructor/destructor credit protocol、CPU `SharedState`；`PipeEpochEvidence/Adapter` 为建议协议，当前代码不存在。
- 新确认不变量：
  1. 统一的是 reuse verdict，不是 backend counter；native snapshot 和 reset scope 必须保留。
  2. A2/A3 `countPendingFreeCredits` 证明正常返回的 expected balance，不证明异常退出后的 flag/device terminal。
  3. A5 local `TPOP` 绑定 UB/L1 slot，最后使用后的显式 `TFREE` 才能发 free；quiescence 还需 flag baseline 与旧 core terminal。
  4. CPU_SIM concrete-slot 状态可作 replay oracle，但缺 epoch、waiter census 与 immutable snapshot 时，`occupied==0` 仍不足以安全 reset。
  5. `DIR_BOTH` 任一方向 `BUSY/UNKNOWN` 都禁止整体 epoch 前进。
- 具体演算：`16×16xf32`、1024 B、`SlotNum=8`、`SyncPeriod=4`；10 次完整传输产生 2 个 free notification、1 次 steady-state wait，normal pending credit 为 1。CPU_SIM 同场景没有 batched credit；若 epoch 41 在第 10 次 record 后退出，则 exact snapshot 以 `occupied=1` 返回 `BUSY`。
- 直接测试事实：A2/A3 depth-8/40-transfer static assert 固定 pending credit 为 2，并记录 80 次连续 dispatch；A5 DIR_BOTH depth-2 覆盖 `UP_DOWN/LEFT_RIGHT` 的 V2C→matmul→C2V local FIFO 与显式 free；CPU suite 覆盖 per-direction capacity、overlapping pop、commit order 与 hook reset。三者均未覆盖同一 failpoint 下的 cross-backend verdict、old-epoch late operation 或 scoped reset。
- 新知识债：真实 evidence/token schema、A2/A3/A5 flag query、reset scope、CPU waiter census/cooperative cancel/immutable snapshot、stable reason code、epoch wrap、graph replay failpoint、late-write/flag-poison canary，以及 adapter query/drain 性能成本。
- 下一章：**Epoch 什么时候能交棒——Cooperative Cancel、Waiter Census、Bounded Join 与 Scoped Reset。**


## 第 53 章课程账本增量

- 源码基线：pto-isa [`15a9e0a0`](https://github.com/hw-native-sys/pto-isa/commit/15a9e0a0845955f5d7a409a7f4d1609a263b5d25)；默认分支最新 head 与课程 52 相同，TPipe 路径无新语义提交，本章针对已确认缺口建立恢复协议。
- 新覆盖文件：`include/pto/cpu/TPush.hpp`、`include/pto/cpu/TPop.hpp`、`include/pto/common/cpu_stub.hpp`、`tests/cpu/st/testcase/tpushpop/main.cpp`；对照 A2/A3、A5 `TPush.hpp` 的 backend reset scope。
- 新覆盖符号：`SharedState::{mutex,cv,occupied,popped_not_freed,slot_busy,commit_seq}`、`Producer::allocate/record`、`Consumer::wait/free`、`reset_for_cpu_sim`；`PipeToken/PipeControl/WaiterGuard/ResetWitness` 为建议协议，当前代码不存在。
- 新确认不变量：
  1. `notify_all()` 只触发 predicate 重检；没有 cancel/epoch 条件时不能让旧 waiter 安全退出。
  2. waiter census 必须与 predicate 检查在同一 mutex/RAII 协议内，否则 cancel 与 sleep 之间存在 lost-wakeup。
  3. epoch 前进前不仅要 `waiters==0`，还要 active producer/consumer、outstanding borrow 与已发布 payload 闭合。
  4. 旧 token 在 wait 返回后、record 前、free 前都必须复核 epoch，避免迟到 commit/free 修改同编号新 slot。
  5. bounded join 超时只能得到 `BUSY/UNKNOWN`；只有覆盖旧 execution domain、direction、slot/flag backing 的 authoritative reset 才能交棒。
  6. `DIR_BOTH` 必须分别 census 两向再联合判定；一向 quiescent 不能释放另一向。
- 具体演算：`16×16xf32`、1024 B/Tile、`SlotNum=2`；epoch 41 的两槽均 committed，consumer 已 pop A 未 free，producer P2 阻塞。cancel 唤醒 P2 后 waiter 归零，但 borrow 与 payload B 仍在；consumer失联且 50 ms join 超时只能 quarantine。旧对象全部退出或 scoped reset complete 后才建立 epoch 42。
- 直接测试事实：32 次 DIR_BOTH round trip 是 reset-before-start、join-before-finish 的正常闭合；hook reset test 只人工设置两向 `occupied=1/2` 后同步清零，没有 waiter/borrow/old object。当前没有 active reset、lost-wakeup、late record/free、join timeout、partial-direction 或 backend-scoped reset Golden。
- 新知识债：真实 token/control schema、RAII census、absolute deadline、immutable snapshot、stable verdict、A2/A3/A5 reset authority、epoch wrap、graph executor failpoint、late DMA/flag poison canary 与性能标定。
- 下一章：**Failpoint 落在哪——PipeToken Immutable Snapshot、Replay Oracle 与 Cross-backend Golden。**


## 第 54 章课程账本增量

- 源码基线：pto-isa [`15a9e0a0`](https://github.com/hw-native-sys/pto-isa/commit/15a9e0a0845955f5d7a409a7f4d1609a263b5d25)；默认分支 head 与课程 53 相同，本章针对已确认的 snapshot/replay 缺口建立确定性恢复判定。
- 新覆盖文件：`include/pto/cpu/TPush.hpp`、`include/pto/cpu/TPop.hpp`、`include/pto/npu/a2a3/{TPush,TPop,TFree}.hpp`、`include/pto/npu/a5/{TPush,TPop,TFree}.hpp`、`tests/cpu/st/testcase/tpushpop/main.cpp`。
- 新覆盖符号：`TPush_impl`、`Producer::allocate/record`、`Consumer::wait/free`、`TPOP_IMPL`、`TFREE_IMPL`、A2/A3 `countPendingFreeCredits` 与 A5 `SyncPeriod`；`PipeToken/PipeSnapshot/ReplayOracle` 为建议协议。
- 新确认不变量：
  1. failpoint 必须对齐 reservation、payload write、publish、borrow、release 的 ownership linearization，不能只靠任意日志行。
  2. immutable snapshot 必须在 freeze admission 后、持有对应 state mutex 时按值复制；mutable pointer 和锁外逐字段读取不构成一致证据。
  3. `occupied=0` 不排除 `slot_busy=1` 的 unpublished reservation；waiter=0 也不排除 published payload 或 outstanding borrow。
  4. replay oracle 必须是无副作用纯函数，相同 durable prefix、snapshot、token 与 backend evidence 必须产生相同 verdict。
  5. cross-backend 只统一 token/failpoint/verdict，不伪造 state 同构；A2/A3 pending credit、A5 local FIFO/core terminal、CPU concrete slot 必须保留原生证据。
  6. `DIR_BOTH` 任一方向为 UNKNOWN/CONFLICT，group 都不得建立新 epoch。
- 具体演算：`16×16xf32`、1024 B/Tile、`SlotNum=2`；epoch41 两槽已 publish，slot0 已 pop 未 free，P2 waiter 被 cancel 后仍有一份 borrow 和两份 published payload。只有同代 drain 或覆盖旧 execution domain/backing/flag 的 reset 才可建立 epoch42。
- 直接测试事实：delayed free、overlapping pop、full-capacity、32 次 round trip、hook reset 与 undersized-slot 测试覆盖正常 FIFO/布局/方向隔离；当前没有 active failpoint、atomic snapshot、stale-token replay、partial-direction reset、late free/DMA 或 torn checkpoint Golden。
- 新知识债：真实 schema、freeze/cancel RAII、snapshot revision、A2/A3/A5 adapter、stable reason code、epoch wrap、snapshot/action durability、graph replay 与真机 flag-poison/late-DMA 测试。
- 下一章：**Snapshot 写下了，Action 做过吗——ResetIntent WAL、Idempotent Replay 与 Torn-checkpoint Golden。**


## 第 55 章课程账本增量

- 源码基线：pto-isa [`15a9e0a0`](https://github.com/hw-native-sys/pto-isa/commit/15a9e0a0845955f5d7a409a7f4d1609a263b5d25)；默认分支 head 与课程 54 相同。当前代码只提供同步 `reset_for_cpu_sim()`，`ResetIntent/ResetActionResult/PipeCheckpoint` 与 WAL 均为本章建议协议。
- 新覆盖文件：`include/pto/cpu/TPush.hpp`、`include/pto/npu/a2a3/TPush.hpp`、`include/pto/npu/a5/TPush.hpp`、`tests/cpu/st/testcase/tpushpop/main.cpp`。
- 新覆盖符号：`TPipe::SharedState/SharedStateStorage/GetSharedState/reset_for_cpu_sim`、`Producer::allocate/record`、`Consumer::wait/free`；建议对象为 `ResetIntent/ResetActionResult/PipeCheckpoint`。
- 新确认不变量：
  1. durable intent 必须先于 destructive reset；否则 action 已发生但恢复器无从发现。
  2. `PREPARED` 只能解释为 `MAY_HAVE_APPLIED`，不能证明 action 尚未执行。
  3. 幂等 action identity 至少绑定 operation ID、expected epoch/revision、snapshot hash、scope、target epoch 与 payload hash；同 ID 不同 payload 必须 fail closed。
  4. 当前 `reset_for_cpu_sim()` 没有 generation 前置条件或 action ledger；跨 epoch 盲重放会清除新 generation 的合法 payload。
  5. RESULT 已 durable、checkpoint torn 时只能重建 checkpoint；重复 reset 会破坏 at-most-once destructive effect。
  6. `DIR_BOTH` 若共享 epoch/execution domain，两个 direction 的 result 必须 group-commit；partial applied/unknown 禁止整体 reopen。
- 具体演算：`16×16xf32`、1024 B/Tile、`SlotNum=2`、`DIR_BOTH`；epoch 41 的 C2V slot0 已 pop 未 free、slot1 已 publish。`op7` reset 后 owner 在 RESULT 前崩溃；若 epoch42 已写 slot0，重放当前清零函数会删除新 Tile，只能依赖 backend `ALREADY_APPLIED` query、权威空态+census 证据或 quarantine。
- 直接测试事实：八轮双向满容量+delayed free、32 次双线程 round trip、两向 hook storage/reset 与 split-lane publish 测试覆盖正常 FIFO、方向隔离及同步清零；没有 intent/action/result failpoint、同 ID 冲突、backend query、frame CRC、torn checkpoint、partial group reset 或真机 late flag 测试。
- 新知识债：真实 token/intent/result/checkpoint schema、WAL frame/CRC/hash chain、backend operation ledger、epoch CAS、group-scope atomicity、quarantine registry、A2/A3/A5 reset/query adapter、graph generation 与真机 torn-write/late-flag Golden。
- 下一章：**WAL 什么时候能截断——Checkpoint Ownership、Segment Compaction 与 Quarantine Registry Atomicity。**

## 第 56 章课程账本增量

- 源码基线：pto-isa [`15a9e0a0`](https://github.com/hw-native-sys/pto-isa/commit/15a9e0a0845955f5d7a409a7f4d1609a263b5d25)；同步 PR [#339](https://github.com/hw-native-sys/pto-isa/pull/339) 未修改本文直接引用的 CPU TPipe 实现与测试。当前公开代码无 WAL/checkpoint/compactor/quarantine registry，本章协议均明确标为建议设计。
- 新覆盖文件：`include/pto/cpu/TPush.hpp`、`tests/cpu/st/testcase/tpushpop/main.cpp`；复核 `SharedStateStorage/GetSharedState/reset_for_cpu_sim`、`Producer::allocate/record` 与 DIR_BOTH delayed-free/round-trip/hook-reset tests。
- 新覆盖建议对象：`PipeCheckpoint`、`CompactionLease`、immutable `QuarantineRoot`、owner-epoch manifest、sealed WAL segment 与 reader lease。
- 新确认不变量：
  1. checkpoint 是 WAL 删除证书；`covered_lsn` 必须表示 canonical state 与全部 unresolved/quarantine closure 已物化，而非仅表示扫描过。
  2. safe cutoff 是 checkpoint coverage、最早未决 provenance 与 active reader lease 的共同下界；debt 未进入 checkpoint 时必须钉住旧 segment。
  3. 只有当前 owner epoch 可 CAS 发布 canonical manifest 与 compaction watermark；old owner 无权以合法 checksum candidate 删除证据。
  4. quarantine 被 checkpoint 吸收只迁移隔离义务，不授权 backing 复用；同代 terminal/reset witness 仍不可少。
  5. 恢复顺序必须先重建 operation/quarantine registry，再开放 allocator；segment absence 不能反证 debt absence。
  6. manifest 发布后的 sealed-segment deletion 可幂等重试；发布前的 temp/orphan checkpoint 不得影响 canonical recovery。
- 具体演算：`16×16xf32`、1024 B/Tile、`SlotNum=2`、`DIR_BOTH`；LSN100–103 含 `op7=UNKNOWN` 与 slot0 quarantine。仅写空 ring/epoch42 后删 segment 会丢失隔离债务；C42 只有同时物化 op7、quarantine root 与 V2C applied witness 后才能删除旧 frame，slot0 仍继续 charge 1024 B。
- 直接测试事实：现有八轮双向两槽 delayed-free、32 次双线程 round trip 与 hook reset 只证明正常 FIFO 闭合、方向隔离与同步清零；不覆盖 filesystem durability、owner takeover、closure verifier、partial delete、ENOSPC 或 registry-first recovery。
- 新知识债：真实 schema、frame/segment 格式、fsync/rename/manifest CAS、reader lease、orphan GC、closure verifier、compaction metrics/backpressure、A2/A3/A5 terminal adapter、graph generation 与 torn filesystem/late-action 真机 Golden。
- 下一章：**Compaction 追不上怎么办——Recovery Debt、磁盘/Quarantine 水位与 Fail-closed Admission。**

## 第八次七章知识图谱回顾（课程 50–56）

- **双向 FIFO（50）**：C2V/V2C 独立 ring 与 outstanding `(direction,slot)` 让准确 free 成为可观察基线。
- **时间身份（51）**：same key/storage 不等于 same generation；early-exit 后必须 cancel、join、quiescence 或 quarantine。
- **backend evidence（52）**：统一 reuse verdict，不伪造 A2/A3 credit、A5 local FIFO 与 CPU concrete-slot 的状态同构。
- **epoch handoff（53）**：waiter 归零不足够；participant、borrow、published payload 与 reset scope 必须一起闭合。
- **immutable decision（54）**：freeze 后同锁复制 snapshot；纯 replay oracle 才能让同一 durable prefix 得到同一 verdict。
- **recoverable action（55）**：durable intent 在 destructive reset 之前；`PREPARED=MAY_HAVE_APPLIED`，result 已落盘时只补 checkpoint。
- **bounded history（56）**：当前 owner 发布的 checkpoint 必须吸收 canonical state 与全部未决债务，之后才能推进 segment cutoff。
- 连续主链已形成：`slot ownership → epoch fence → backend evidence → bounded quiescence → immutable snapshot → idempotent action → durable recovery closure`。下一段研究 recovery debt 的容量控制与长期可运行性。

## 第 57 章课程账本增量

- 源码基线：pto-isa [`15a9e0a0`](https://github.com/hw-native-sys/pto-isa/commit/15a9e0a0845955f5d7a409a7f4d1609a263b5d25)；同步 PR [#339](https://github.com/hw-native-sys/pto-isa/pull/339) 未修改本文直接引用的 CPU TPipe 路径。直接相关正常态修复为 [`8e0f3124`](https://github.com/hw-native-sys/pto-isa/commit/8e0f3124a51c151206725336bbbb5383c0cc5e0b)。
- 新覆盖文件与符号：`include/pto/cpu/TPush.hpp` 的 `Producer::allocate/record`、`Consumer::wait/free`、`reset_for_cpu_sim()`；`tests/cpu/st/testcase/tpushpop/main.cpp` 的双向满容量延迟释放、32 次并发往返与双 state hook reset。
- 新覆盖建议对象：`RecoveryDebtRecord`、`DebtCensus`、vector `AdmissionVerdict`、recovery reserve 与 ledger revision。
- 新确认不变量：
  1. `D_wal`、`D_quarantine`、`D_evidence/D_compact` 不可互换；单一 debt 百分比不能作为 correctness gate。
  2. 普通 admission 必须同时 charge request peak、failure expansion 与 cleanup reserve；只看当前 free slot 会超卖故障后的隔离容量。
  3. checkpoint/reset/compaction 也会临时增加 WAL 或空间，必须从受保护 recovery reserve 原子预占，不能无条件绕过 gate。
  4. 水位负责策略和 hysteresis，worst-case headroom/owner/evidence 完整性负责 fail-closed safety；阈值必须由实测峰值与 service rate 校准。
  5. `notify/revision` 只提示 waiter 重算；只有新 revision 上重新通过 gate 才获得 admission。
  6. 若 recovery debt arrival `λ_d` 持续不小于 retirement `μ_d`，任何 watermark 都无法稳定系统，必须减载、扩容或修复永不 terminal 的 backend。
- 具体演算：`16×16xf32`、1024 B/Tile、`SlotNum=2`、`DIR_BOTH` 的 4096 B 逻辑 entry capacity；epoch41 quarantine 1024 B。故障测试磁盘配置为 12 KiB，总 free 8 KiB，而 checkpoint temp 6 KiB、manifest reserve 2 KiB、普通 WAL 峰值 1 KiB；普通请求必须拒绝，仅 checkpoint recovery 可消费预留并随后 compact 旧 4 KiB segment。
- 直接测试事实：本次执行 `python3 tests/run_cpu.py -t tpushpop`，构建和测试均 PASS；现有回归只覆盖正常 FIFO 容量、顺序、释放和进程内唤醒，不覆盖 WAL/ENOSPC、checkpoint temp、quarantine watermarks、backend stall、crash/restart 或压力状态机。
- 新知识债：真实 debt/admission schema、atomic reserve、durable revision/no-lost-wake、arrival/retirement metrics、recovery task cost model、reader-pinned/owner-conflict reason、A2/A3/A5 terminal adapter，以及磁盘/backing/evidence 正交耗尽与 late-action 真机 Golden。
- 下一章：**Recovery 也会抢资源——Cleanup Queue、Reserved Capacity 与 Starvation-free Drain。**

## 第 58 章课程账本增量

- 源码基线：pto-isa [`15a9e0a0`](https://github.com/hw-native-sys/pto-isa/commit/15a9e0a0845955f5d7a409a7f4d1609a263b5d25)；默认分支相对第 57 章未变化，PR [#339](https://github.com/hw-native-sys/pto-isa/pull/339) 未修改本文直接引用路径。直接相关正常态修复仍为 [`8e0f3124`](https://github.com/hw-native-sys/pto-isa/commit/8e0f3124a51c151206725336bbbb5383c0cc5e0b)。
- 新覆盖文件与符号：`include/pto/cpu/TPush.hpp` 的 `SharedState`、`Producer::allocate/record`、`Consumer::wait/free`、`reset_for_cpu_sim()`、`commit_seq`、`pendingDirections/pendingSlots` 与 `notify_all()`；三项 DIR_BOTH 正常回归。
- 新覆盖建议对象：`CleanupTask`、`CleanupLease`、`ReserveLedger`、protected head claim、dependency priority inheritance 与 owner-fenced reconciliation。
- 新确认不变量：
  1. recovery work 不能绕过 budget；`peak_resource_vector` 必须在 dispatch 前与 `owner_epoch + ledger_revision` 同一 CAS 原子预占。
  2. 年轻 task 只有在 `U+p(young)+p(oldest)≤R` 逐维成立时才能 backfill，不能侵占最老 runnable task 的保护性 reserve。
  3. 最老 task 被 prerequisite 阻塞时，必要前置任务继承其 ticket；否则 strict FIFO 会 head-of-line block，普通 shortest-job-first 又会饿死大 checkpoint。
  4. starvation-free 依赖运行任务最终 terminal/unknown、依赖 DAG 有限无环、且每个 task peak 不超过 reserve；条件破坏时必须稳定 fail closed。
  5. cleanup lease 从 `RESERVED` 持有到 durable result 被 apply；action 返回不等于 debt 已闭合，crash 后不得提前释放 reserve/backing。
  6. owner epoch 换代只撤销旧 owner 的 apply/free 权，不取消已提交的物理 action；旧 `RUNNING` 必须按 `MAY_HAVE_APPLIED` 对账或继续 quarantine。
- 具体演算：`16×16xf32`、1024 B/Tile、`SlotNum=2`、`DIR_BOTH`；故障测试 reserve `(disk=10 KiB, backend_query=1, backing=1 KiB)`。8 KiB checkpoint `C42` 被 1 KiB evidence `E7` 阻塞，`E7` 继承 ticket；`C42` runnable 后保护 8 KiB，连续 2 KiB 小 compaction 最多使用剩余 slack，不能使 `C42` 饥饿。
- 直接测试事实：本次执行 `python3 tests/run_cpu.py -t tpushpop`，构建和测试均 PASS；现有回归证明正常 FIFO 容量、方向顺序、具体 slot 释放和进程内唤醒，不证明 cleanup reserve、公平性、durability 或 owner takeover。
- 新知识债：真实 task/lease/reserve schema、dependency cycle verifier、peak 校准、durable ticket/CAS、跨进程 worker、owner takeover reconciliation、reserve leak repair、backend adapter、revision no-lost-wake，以及 ENOSPC/control-plane partition/late-action 真机 Golden。
- 下一章：**Cleanup 做完，谁来唤醒——Durable Revision、No-lost-wake 与 Recovery-to-Normal Handoff。**

## 第 59 章课程账本增量

- 源码基线：pto-isa [`15a9e0a0`](https://github.com/hw-native-sys/pto-isa/commit/15a9e0a0845955f5d7a409a7f4d1609a263b5d25)；默认分支相对第 58 章未变化，PR [#339](https://github.com/hw-native-sys/pto-isa/pull/339) 未修改本文直接引用的 CPU TPipe 路径。直接相关正常态修复仍为 [`8e0f3124`](https://github.com/hw-native-sys/pto-isa/commit/8e0f3124a51c151206725336bbbb5383c0cc5e0b)。
- 新覆盖文件与符号：`include/pto/cpu/TPush.hpp` 的 `SharedState`、`EnsureSharedStateInitialized/GetSharedState`、`Producer::record`、`Consumer::wait/free`、`reset_for_cpu_sim()`、`commit_seq` 与 `notify_all()`；三项 DIR_BOTH 正常回归。
- 新覆盖建议对象：`RecoveryState`、`RevisionCursor`、generation-bound `AdmissionLease`、linearizable revision watch 与 atomic recovery-to-normal CAS。
- 新确认不变量：
  1. revision 是 canonical state version，不是 notification sequence；状态与 revision 必须在同一 durable transaction 中提交。
  2. notification 可丢失、重复或乱序，只授权 reload；watch 从 observed revision 的下一版本开始，注册后必须再次读取，history compaction 时执行 full reload。
  3. `commit_seq` 只排序当前 CPU FIFO entry，final free 后会清零，不能充当跨 crash/owner 的 revision；比较身份至少绑定 `(owner_epoch, revision)`。
  4. `RECOVERY_ONLY→NORMAL` 只有在 critical debt、cleanup inflight 与 reserve 闭合且 checkpoint/terminal proof 可消费时成立，并原子发布 `mode + revision + admission_generation`。
  5. owner 在 handoff CAS 后、notify 前崩溃不影响正确性；waiter 重连读取最新 durable state。CAS 前崩溃则仍保持 `RECOVERY_ONLY`。
  6. waiter 醒来不继承旧 verdict，也不自动获得 slot；必须在最新 revision/generation 上重新执行 capacity、permission 与 lease CAS。
- 具体演算：`16×16xf32`、1024 B/Tile、`SlotNum=2`、`DIR_BOTH`，两向 entry capacity 合计 4096 B；revision107 有 4 KiB WAL、1024 B quarantine 与一个 unknown action。E7 terminal witness 推进到108，C42 checkpoint/compaction推进到109，最后 CAS 到 `NORMAL@110/generation13`。即使 notify 丢失，2048 B 双向请求也只能重读110后取得 g13 lease；旧 owner/旧 generation 均被 fence。
- 直接测试事实：本次执行 `python3 tests/run_cpu.py -t tpushpop`，构建 PASS，`tpushpop` 在本次环境中 85 ms PASS；现有回归证明进程内 FIFO、wait/notify、方向隔离与同步 reset，不证明 durable watch、notify-before-crash、owner takeover 或 atomic mode handoff。
- 新知识债：真实 state/cursor/lease schema、linearizable store/watch、watch history/GC、跨进程 notification adapter、handoff CAS、device-wide gate 摘要、旧 generation lease 回收、stable reason/transition audit，以及 store partition、stale-owner、late-action 和 A2/A3/A5 真机 Golden。
- 下一章：**Revision 前进了，谁改了什么——Stable Reason、Transition Audit 与 Crash-replay Trace。**

## 第 60 章课程账本增量

- 源码基线：pto-isa [`15a9e0a0`](https://github.com/hw-native-sys/pto-isa/commit/15a9e0a0845955f5d7a409a7f4d1609a263b5d25)；直接关联已合入 [PR #328](https://github.com/hw-native-sys/pto-isa/pull/328) / commit [`2f496bae`](https://github.com/hw-native-sys/pto-isa/commit/2f496baed82fffc3d823acba47dc12ad995b6bf9)，该变更恢复 trace wrapper、补 subblock identity 并完善多次 launch JSONL 回归。
- 新覆盖文件与符号：`include/pto/cpu/trace.hpp` 的 `InstructionTraceRecord/State`、`ReserveInstructionTraceSequenceId`、`PtoInstrTraceScope`、`DumpInstructionTraceJson`；`include/pto/common/cpu_stub.hpp` 的 `LaunchKernelMultiCore`；`include/pto/cpu/TPush.hpp` 的 `SharedState`、`Producer::record` 与 `Consumer::free`。
- 新覆盖建议对象：versioned `StableReason`、`TransitionAudit`、canonical before/after state hash、atomic state+audit transaction 与 crash-replay oracle。
- 新确认不变量：
  1. instruction trace 描述 data-plane 执行，transition audit 描述 control-plane authority change；二者只能以 digest/reference 关联，不能互相替代。
  2. CPU_SIM `sequence_id` 是 worker-local；`LaunchKernelMultiCore` 按 worker chunk 合并文件不构成跨 worker 的 happens-before。
  3. reason code 只选择状态机边，不证明 authority/evidence；transition 必须同时绑定 current owner epoch、previous/new revision、evidence 与前后 state hash。
  4. canonical state、revision 与 audit record 必须原子提交；commit 前 crash 保留旧 revision，commit 后 notify 丢失仍可由 audit replay 得到新 state。
  5. replay 按 `(owner_epoch,new_revision)` 而非 timestamp 排序；相同 transition ID/相同 payload 可幂等重放，冲突 payload、revision gap、未知 schema 或 hash mismatch 均 fail closed。
  6. audit 不保存原始 Tile payload/凭据；checkpoint 只有在 state hash 覆盖 replay 结果且 reader/evidence 引用解除后才能截断历史。
- 具体演算：`16×16xf32`、1024 B/Tile、`SlotNum=2`、`DIR_BOTH`，两向 capacity 合计 4096 B；以 r107 的 4 KiB WAL、1024 B quarantine 与 unknown `op7` 为起点，E7 evidence、C42 checkpoint 与 `RECOVERY_TO_NORMAL` 三条 audit 将状态推进到 `NORMAL@110/generation13`。commit 后 notify 丢失不改变 replay 结果，资源差量或 evidence hash 被篡改则 after-state hash 校验失败。
- 直接测试事实：本次执行 `python3 tests/run_cpu.py -t ttrace --trace-mode`，构建 PASS，`ttrace` 13 ms PASS；执行 `python3 tests/run_cpu.py -t tpushpop`，构建 PASS，`tpushpop` 79 ms PASS。现有测试证明 trace schema/导出和正常 FIFO，不证明 durable audit、crash replay 或 cross-backend correlation。
- 新知识债：真实 reason/audit schema、canonical hash 编码、事务 store、WAL frame/CRC、schema evolution、reader lease、retention/redaction、checkpoint cutoff、evidence registry、tamper/partition detection、cross-backend correlation，以及 A2/A3/A5 真机 Golden。
- 下一章：**一条 Trace 怎样跨 Backend 串起来——Correlation ID、Causal Link 与 A2/A3/A5 Evidence Join。**


## 第 61 章课程账本增量

- 源码基线：pto-isa [`418de18d`](https://github.com/hw-native-sys/pto-isa/commit/418de18dde8fa33773dc5c384fdfe5506463b628)，合入 [PR #342](https://github.com/hw-native-sys/pto-isa/pull/342)；trace 直接关联已合入 [PR #328](https://github.com/hw-native-sys/pto-isa/pull/328) / commit [`2f496bae`](https://github.com/hw-native-sys/pto-isa/commit/2f496baed82fffc3d823acba47dc12ad995b6bf9)。
- 新覆盖文件与符号：`include/pto/cpu/trace.hpp` 的 `InstructionTraceRecord/State`；`include/pto/common/event.hpp` 的 `EventIdCounter/EventBase`；A2/A3 与 A5 的 `TSync.hpp::Event::InitImpl/WaitImpl`；pipeline-sync 规范；`tests/cpu/st/testcase/ffts` 与 `ttrace`。
- 新覆盖建议对象：`CorrelationId`、`EvidenceEnvelope`、typed `CausalLink`、backend topology closure verifier 与 canonical evidence-root hash。
- 新确认不变量：
  1. stable identity 必须在 submit 前分配并绑定 logical operation、attempt、owner epoch、execution domain、workspace generation 与 backend profile。
  2. physical event/semaphore/address/sequence 可复用；timestamp 只供诊断，不能生成 completion 或 cross-worker happens-before。
  3. logical DAG 可以跨 backend 统一，但 native topology 必须保留：A2/A3 mode2 压缩 broadcast/reduce，A5 逐 subblock/pipe 闭包，CPU_SIM 跨 worker边由 adapter 提供。
  4. A2/A3 一次 physical broadcast/reduce 可对应多条 logical edge；participant set 不全时只能 `Partial/UNKNOWN`。
  5. A5 单个 pipeline/subblock witness 的 scope 小于 whole-cluster terminal，不能扩大为整个 workspace reuse authority。
  6. 缺失、冲突、same-ID/different-payload、wrong-generation 或 unknown schema evidence 均 fail closed；旧 attempt 迟到证据只能闭合旧 attempt 的债务。
- 具体演算：`16×16xf32`、ND、1024 B/Tile、两槽 2048 B；`op7/attempt2/owner42/workspace_gen9`。A2/A3 event3 以一次 broadcast 展开两条 consumer edge、以两个 lane signal闭合一次 reduce join；A5 用 sem3/19 分别证明 AIV0/AIV1 与 pipe scope；CPU_SIM 用 `(launch,block,subblock,seq span)` 定位，不能用重复的 `sequence=6,TSTORE` 跨 launch 补洞。
- 直接测试事实：本次执行 `python3 tests/run_cpu.py -t ffts`，构建 PASS，`ffts` 223 ms PASS；执行 `python3 tests/run_cpu.py -t ttrace --trace-mode`，构建 PASS，`ttrace` 15 ms PASS。前者覆盖 A2/A3 mode2 broadcast/reduce、隔离/reset、非法输入与 3000 轮数据可见性；后者覆盖 2 block×2 subblock、多 worker 连续序列与两次独立导出。未覆盖 A5 fault closure 或建议的 cross-backend join。
- 新知识债：真实 schema/registry、native adapter/signal ordinal、evidence-root canonical encoding、owner-fenced join transaction、partial graph reconciliation、A5 repeated/late/wrong-sem tests、duplicate/conflict/crash failpoints、retention/redaction 与 A2/A3/A5 真机 differential Golden。
- 下一章：**Evidence Join 断了一条边怎么办——Partial Graph、Missing Witness 与 Fail-closed Reconciliation。**


## 第 62 章课程账本增量

- 源码基线：pto-isa [`418de18d`](https://github.com/hw-native-sys/pto-isa/commit/418de18dde8fa33773dc5c384fdfe5506463b628)，合入 [PR #342](https://github.com/hw-native-sys/pto-isa/pull/342)；trace 直接关联 [PR #328](https://github.com/hw-native-sys/pto-isa/pull/328)。
- 新覆盖文件与符号：`include/pto/cpu/trace.hpp` 的 `InstructionTraceRecord/State`；`include/pto/common/event.hpp` 的 `EventIdCounter/EventBase`；A2/A3 与 A5 `TSync.hpp::Event::InitImpl/WaitImpl`；pipeline-sync 规范；`tests/cpu/st/testcase/ffts` 与 `ttrace`。
- 新覆盖建议对象：immutable `PartialGraph`、typed `MissingWitness`、`ReconciliationRecord`、strong `NOT_SUBMITTED` witness 与 owner-fenced reconciliation transaction。
- 新确认不变量：
  1. `missing node/edge/participant` 只是证据缺口，不能由日志缺失或 timeout 推导 action 未发生；action 后、append 前 crash 必须视为 `MAY_HAVE_APPLIED/UNKNOWN`。
  2. census 只接纳 identity、schema、digest 与 scope 全部合法的 envelope；wrong-attempt/generation、unknown schema 与 same-ID/different-payload 不得通过集合并集补洞。
  3. reconciliation 的安全序列是 revision reload → native query → trusted scoped reset → quarantine；deadline 只选择分支，不改变事实 verdict。
  4. late witness 只能闭合原 attempt；重新 submit 必须分配新 attempt，`SUPERSEDES` 不等于旧物理动作终止。
  5. `Complete` 可以授权结果提交；`ResetCovered` 只证明 covered generation 不再触碰 backing，通常必须丢弃并重算业务结果。
  6. adapter 追加 evidence、joiner 计算 graph、recovery owner 应用状态、allocator 消费 canonical state；只有最后两步的 owner/revision fence 能解除 quarantine。
- 具体演算：`16×16xf32`、ND、1024 B/Tile、两槽 2048 B；`op7/attempt2/owner42/workspace_gen9` 的四条 required edge 中缺 `AIV1_done→join`。A2/A3 event3 仅见 AIV0 credit、A5 仅见 sem3 而缺 sem19、CPU_SIM worker trace 只到 `TADD`，三者均为 `UNKNOWN`，不能复用 backing；同代 late witness 可闭合，覆盖不足的 reset 不可放行。
- 直接测试事实：本次执行 `python3 tests/run_cpu.py -t ffts`，构建 PASS，`ffts` 317 ms PASS；执行 `python3 tests/run_cpu.py -t ttrace --trace-mode`，构建 PASS，`ttrace` 46 ms PASS。现有测试证明 mode2 credit、隔离/reset/3000 轮可见性和多 worker trace 导出，不证明建议的 partial graph、A5 fault closure 或 crash reconciliation。
- 新知识债：真实 schema/registry、register-before-submit 事务、canonical encoding、native query/reset adapter、A5 repeated/late/wrong-sem、action-before-append crash failpoint、owner-fenced CAS、retention/redaction 与 A2/A3/A5 真机 differential Golden。
- 下一章：**两个 Reconciler 同时补同一张图怎么办——Owner Fence、Revision CAS 与 Late-witness Linearization。**

## 第 63 章课程账本增量

- 源码基线：pto-isa [`418de18d`](https://github.com/hw-native-sys/pto-isa/commit/418de18dde8fa33773dc5c384fdfe5506463b628)，默认分支相对第 62 章未变化；最新已合入同步为 [PR #342](https://github.com/hw-native-sys/pto-isa/pull/342)，trace 直接关联已合入 [PR #328](https://github.com/hw-native-sys/pto-isa/pull/328)。[PR #343](https://github.com/hw-native-sys/pto-isa/pull/343) 截至基线仅作后续同步计划，不作为当前代码事实。
- 新覆盖文件与符号：`include/pto/cpu/TPush.hpp` 的 `SharedStateStorage.init_state`、`EnsureSharedStateInitialized`、`SharedState.mutex/cv/commit_seq` 与 `reset_for_cpu_sim`；`include/pto/cpu/trace.hpp` 的 thread-local `InstructionTraceState`、`ReserveInstructionTraceSequenceId`、`Append/CopyInstructionTraceRecords`；`include/pto/common/event.hpp` 的 `EventIdCounter`；A2/A3 与 A5 `TSync.hpp`。
- 新覆盖建议对象：`ReconcileLease`、generation-bound `CanonicalState`、immutable evidence log、owner-epoch/revision CAS、terminal action ID 与 late-witness audit。
- 新确认不变量：
  1. CPU_SIM initialization CAS、mutex、condition variable、FIFO `commit_seq` 和 worker-local trace sequence 都有明确进程/对象作用域，不能冒充 durable recovery revision。
  2. validated immutable evidence 可以多写者追加；同 ID/同 digest 幂等，同 ID/不同 digest 必须 conflict/quarantine。
  3. canonical verdict、destructive reset 与 allocator free 必须由当前 owner 以 `owner_epoch + expected_revision` 同事务 CAS；epoch 防 stale owner，revision 防 lost update。
  4. lease expiry 只撤销 apply/free authority，不取消已提交 query/reset；迟到返回可追加事实，但产生它的 stale reconciler 无权 apply。
  5. late witness 只闭合原 attempt/generation；`Complete` 或 `ResetCovered` terminal 后只能补 audit，不重新提交业务结果或重新打开 attempt。
  6. evidence durable append 与 canonical CAS 是两个线性化点；网络到达时间、trace 文件顺序、event/semaphore ID 与 timeout 均不能替代。
- 具体演算：`16×16xf32` ND Tile=1024 B，双槽 backing=2048 B；`PARTIAL@r107/owner42` 缂 `AIV1/sem19→join`。owner42 的 Q8 在 owner43 接管后返回并追加 r108；旧 owner CAS 被 epoch fence 拒绝，owner43 基于 r108 提交 `COMPLETE@r109`，backing 只释放一次。若 `RESET_COVERED` 先 terminal，迟到 computation witness 只进 audit，新结果必须 attempt3 重算。
- 直接测试事实：本次执行 `python3 tests/run_cpu.py -t ffts`，Release 构建 PASS，`ffts` 216 ms PASS；执行 `python3 tests/run_cpu.py -t ttrace --trace-mode`，Release 构建 PASS，`ttrace` 11 ms PASS。现有回归证明进程内 mode2 credit/可见性、lane 隔离/reset 和 worker-local trace/export，不证明 durable owner fence、CAS、store partition、late witness 或 allocator exactly-once。
- 建议协议（非当前实现）：multi-writer immutable fact layer + deterministic join + single-writer `owner_epoch/revision` state layer；terminal state 单调，allocator 只消费 canonical result。
- 新知识债：真实 lease/state/evidence schema、linearizable store、atomic epoch/revision CAS、action idempotency、canonical root、adapter signature、lease 校准、conflict resolution、allocator consume/repair，以及 partition/stale-owner/late-witness/A5 真机 Golden。
- 下一章：**CAS 成了，Free 失败怎么办——Idempotent Apply、Compensation Record 与 Capacity Ledger Repair。**

## 第 64 章课程账本增量

- 源码基线：pto-isa [`6a50f62b`](https://github.com/hw-native-sys/pto-isa/commit/6a50f62b0695d7c2ae9a46a8f7ca70ca7a29780e)，合入 [PR #343](https://github.com/hw-native-sys/pto-isa/pull/343)；该 PR 的直接相关变化是 `tests/run_st.sh` 聚合单例失败，本文核心 `TFREE` 语义来自当前规范、backend 头文件与 CPU_SIM 测试。
- 新覆盖文件与符号：`docs/isa/TFREE_zh.md`、common `TFREE` wrapper、A2/A3 与 A5 `TPop/TFree.hpp`、CPU_SIM `SharedState/Consumer::free`、`tpushpop` overlapping/delayed-free/full-capacity tests。
- 新覆盖建议对象（非当前实现）：generation-bound `ApplyRecord`、`CompensationRecord`、action-keyed `CapacityEntry`、queryable native receipt、`native_batch_id→action_id[]` 与 ledger repair transaction。
- 新确认不变量：
  1. `TFREE` 归还 FIFO slot/credit，不是任意 HBM 释放；slot credit 与整块 allocation lifetime 必须分层记账。
  2. A2/A3 TileData release 在 `TPOP`，A5 explicit `TFREE` 发 signal，CPU_SIM 依最老 outstanding pop；portable apply 必须记录真实 native release point。
  3. canonical CAS、native apply receipt 与 capacity release 是三个线性化点；terminal verdict 不因资源回收失败而回滚。
  4. owner epoch、action ID 与 revision CAS 分别防 stale authority、重复 side effect 与 lost update，不能互相替代。
  5. action 后 receipt 前 crash 产生 `UNKNOWN`；non-idempotent action 不能 blind retry，相关容量保持 `RELEASE_PENDING`。
  6. compensation 不是反向 signal；先 fence/reset/quarantine 旧 generation，再以 fresh census 与 repair transaction 幂等修复 ledger。
- 具体演算：`16×16xf32`、1024 B/Tile、`DIR_BOTH` 两向各两槽共 4096 B；C2V `slot0@epoch17` 在 native action 后 ack 前 crash，ledger 暂时只暴露 3072 B，generation fence + reset witness + fresh census 后只返还一次。
- 直接测试事实：审计当前 `tpushpop` 的 overlapping pop/free、split delayed-free 和 DIR_BOTH full-capacity tests；它们证明正常配对下的 credit 守恒，不证明 duplicate/ack-loss/crash/owner takeover/durable repair。本章未把旧 checkout 的运行结果冒充当前基线。
- 新知识债：durable apply/compensation/ledger schema、backend conditional release/query receipt、batch credit identity、reset scope、fresh census adapter、duplicate/wrong-epoch/crash/takeover fault matrix，以及 A2/A3/A5 真机 differential Golden。
- 下一章：**Compensation 也失败怎么办——Bounded Quarantine、Orphan Action GC 与长期容量回收。**

## 第 65 章课程账本增量

- 源码基线：pto-isa [`fc62c8f8`](https://github.com/hw-native-sys/pto-isa/commit/fc62c8f8d1555803695ccb5296a72639454d2922)；核心接口由已合入提交 [`e6334fbd`](https://github.com/hw-native-sys/pto-isa/commit/e6334fbd6c5d6bfdf550201bbdb81a71831a99af) 引入。
- 新覆盖文件与符号：`workspace.hpp` 的 `Workspace/WorkspaceRequest/CreateWorkspace/DestroyWorkspace/AbandonWorkspace`；`comm_types.hpp` 的 `CompletionKind/AsyncCompletionRecord/kCompletionRecordCountError`；`async_event_impl.hpp` 的 `CompletionRecordCount/At`；SDMA `SdmaRuntimeContext.nextPostId`、`PersistSqTails` 与逐 queue `postDone >= postId`。
- 新覆盖建议对象（非当前实现）：generation-bound `OrphanAction`、bounded quarantine budget、completion-record snapshot lease、reset coverage certificate、fresh census 与 action-keyed capacity CAS。
- 新确认不变量：
  1. `DestroyWorkspace` 删除 backend manager 后清空 POD；`AbandonWorkspace` 只清空 POD，不析构 manager，也不证明 native allocation 已释放。
  2. 非空 event 解析失败返回 `kCompletionRecordCountError`，不能降格为 0 records；`CompletionRecordAt.addr == nullptr` 同样是错误。
  3. SDMA event 覆盖的全部 queue、URMA multi-jetty 的全部 jetty 都必须满足各自 predicate，首个完成记录不能授权整体退休。
  4. completion witness 还需 workspace generation/owner fence 才能绑定到当前对象；裸地址或 post ID 相等不足以防 ABA。
  5. bounded quarantine 限制 recovery worker、retry QPS 与 metadata；deadline、retry exhaustion、process exit、abandon 都不能把未知 capacity 变成 free。
  6. orphan 的安全 reclaim 只能来自“同代完整 completion evidence”或“覆盖该代的 scoped reset”，并在 fresh census 后以 action ID 幂等返还 ledger。
- 具体演算：`16×16xf32`、1024 B/Tile、`DIR_BOTH` 两向各两槽共 4096 B；`postId=101, queueCount=2` 先读到 `[103,99]` 时保持 1024 B held、可用 3072 B，后读到 `[103,101]` 且 fence/census 闭合后才恢复 4096 B。
- 直接测试事实：当前 `tput_async_notify_kernel.cpp` 的 65-post ring reuse 与“2 notify + 127 ordinary post” interleaved case 验证 post ID、flag slot reuse、Wait、signal/payload/guard；提交记录报告 header compile 与 URMA 2-rank 6 cases，但 SDMA 跨芯片 runtime 未执行。未发现 abandon/crash/orphan GC/capacity repair direct test。
- 待验证推断：completion record 的具体 cache-coherence、doorbell/CQE 微架构与 reset 覆盖范围不能由公开头文件确认；GC polling/backoff、reset scope 和 quarantine budget 必须用 device trace、故障驻留时间与容量压力分布标定。
- 新知识债：durable orphan store、地址 lease 与 record snapshot、GC fairness/backoff、facade double-destroy/invalid-reuse/abandon tests、reset certificate、fresh census adapter、capacity CAS，以及 SDMA/URMA/RDMA 真机 crash differential Golden。
- 下一章：**GC 说已经收回，如何证明不会误收——Epoch Tombstone、Reuse Fence 与 ABA 防护。**

## 第 66 章课程账本增量

- 源码基线：pto-isa [`fc62c8f8`](https://github.com/hw-native-sys/pto-isa/commit/fc62c8f8d1555803695ccb5296a72639454d2922)，默认分支相对第 65 章未变化；completion/workspace 接口继续基于已合入提交 [`e6334fbd`](https://github.com/hw-native-sys/pto-isa/commit/e6334fbd6c5d6bfdf550201bbdb81a71831a99af)。
- 新覆盖文件与符号：`comm_types.hpp` 的 24 B `AsyncCompletionRecord` 与 sentinel；`async_event_impl.hpp` 的 per-queue/per-jetty record 枚举；SDMA `kSdmaHandleQueueBits/kSdmaHandlePostIdBits`、`GetNextPostIdAddr`、`ReserveSdmaPostEvent`、64-slot payload ring 和 `PersistSqTails`；`TPUT_ASYNC_NOTIFY.md` 的 session/workspace lifetime contract。
- 新覆盖建议对象（非当前实现）：`EpochTombstone`、`ReuseFenceCertificate`、generation-bound evidence envelope、durable allocation registry、register-before-submit transaction 与 action-keyed capacity release。
- 新确认不变量：
  1. ABA 有逻辑与物理两类：tombstone 只能拒绝 wrong-generation software witness，不能阻止旧 DMA/NIC writer 修改同址的新 backing。
  2. `ReuseSafe(A,g+1)` 至少要求 retired tombstone、覆盖 g 的 `NoOldWriter` fence、g+1 fresh init 和 register-before-submit；地址、post ID 或 timeout 都不能替代。
  3. persistent `nextPostId`、64-slot reuse guard 与 58-bit exhaustion fail-closed 的作用域是 live workspace/channel-group；fresh workspace 零初始化后可以重新从 post ID 起点开始。
  4. SDMA `>= expected` 在同址重分配时尤其危险：旧代较大的 late `postDone` 可直接满足新代较小 expected；因此不能只靠扩大 ID 位数或清零内存。
  5. retire-before-reuse 顺序是 `NoOldWriter evidence → tombstone CAS → capacity CAS → g+1 init/register`；反序会暴露新对象或产生重复 capacity credit。
  6. tombstone 不能按 TTL 删除；只有所有旧 witness consumer 越过 watermark，且旧 writer domain 已有不可撤销 fence，才能压缩到 safe cutoff。
- 具体演算：`16×16xf32` ND payload=1024 B，UB scratch=256 B，`queueNum=2`。`alloc-9/g7` 的 `postId=130` 只完成 q0；若错误 free 并同址创建 g8，fresh `postId=1` 会被 g7 晚到的 `postDone=130` 以 `>=1` 假完成。正确协议在 q1 complete 或覆盖两 queue 的 reset 前一直 held；旧 g7 软件 witness 只能补 audit。
- 直接测试事实：当前 65-post ring-reuse 与“`postId=2` + 127 ordinary posts + `postId=130`”测试覆盖 live workspace 中 64-slot reuse、post ID 单调、Wait、payload/signal/guard；提交记录报告 header compile 与 URMA 2-rank 6 cases。它们不覆盖 destroy/reallocate-same-VA、late device write、wrong generation、reset scope、tombstone/free crash window或 generation wrap。
- 待验证推断：设备 MMU/MR 撤销、CQE/post-done cache coherence 与 reset 精确覆盖域无法由公开头文件确认；`NoOldWriter` certificate 必须由 backend 文档、deterministic late-write fault injection 和真机 trace 校准。
- 新知识债：durable allocation/generation registry、tombstone/fence schema、backend drain/reset/MR adapter、same-VA allocator、late-write simulator、generation wrap policy、consumer watermark/reader lease、safe compaction，以及 SDMA/URMA/RDMA 真机 crash differential Golden。
- 下一章：**Tombstone 什么时候可以删除——Completion Watermark、Reset Certificate 与 Safe Compaction。**

## 第 67 章课程账本增量

- 源码基线：pto-isa [`cbca1e9b`](https://github.com/hw-native-sys/pto-isa/commit/cbca1e9b9775c6aedeb49647a4c5e023b8658f88)，由已合入 [PR #347](https://github.com/hw-native-sys/pto-isa/pull/347) 同步；相对第 66 章的 `fc62c8f8`，本文直接引用的 comm 文件、规范与 notify 测试未变化。统一 workspace/completion 接口继续基于已合入提交 [`e6334fbd`](https://github.com/hw-native-sys/pto-isa/commit/e6334fbd6c5d6bfdf550201bbdb81a71831a99af)。
- 新覆盖文件与符号：`comm_types.hpp` 的 `CompletionKind/AsyncCompletionRecord/kCompletionRecordCountError`；`async_event_impl.hpp` 的 SDMA per-queue 与 URMA multi-jetty record 枚举；SDMA `GetPostDoneRecordAddr/ReserveSdmaPostEvent/PersistSqTails/CheckPostDoneIds`；URMA `GetUrmaCompletionRecordAt` 的 CQ slot/lap owner predicate；`workspace.hpp` 与 `TPUT_ASYNC_NOTIFY.md`。
- 新覆盖建议对象（非当前实现）：generation-bound `CompletionWatermark`、scoped `ResetCertificate`、reader lease/ack、`CompactionManifest`、`retired_through` 摘要与幂等 segment GC。
- 结论修正：`CompletionKind` 虽定义 `RDMA_HNS1825_CQE`，当前 `async_event_impl.hpp` 的 record 导出分支只实现 SDMA 与条件编译的 URMA；RDMA 落入 default error。此前账本把 enum 定义写成统一导出能力，现更正为待补知识债。
- 新确认不变量：
  1. completion watermark 是同代、连续、已持久化摄取的 logical frontier，不是瞬时读到的最大 record；sequence 有洞时不能越过。
  2. SDMA 必须逐 queue 维护 `postId` frontier；URMA 必须逐 `(workspace,peer,jetty)` 维护 logical `targetCqe`，raw owner bit 会随 CQ lap 翻转，不能取 max。
  3. reset 只有在绑定 allocation/generation、完整 queue/QP/jetty/MR scope、freeze participant census、reset epoch 与 digest 时，才可替代缺失的 completion frontier；timeout 或“调用过 Reset”不是证书。
  4. device completion frontier 与 evidence-reader revision 属于不同坐标空间；tombstone 删除要求 producer coverage、所有 active reader 越过创建 revision、checkpoint 吸收 retired summary三者合取。
  5. reader lease 过期本身不授权忽略旧 reader；必须 fence 其访问 generation，并在重连时强制加载新 manifest。
  6. compaction 必须先原子发布包含 `retired_through`、frontier/reset digest 与未决 debt 的 manifest，再 fencing/reload reader，最后幂等删除旧 segment；反序 crash 不可恢复。
- 具体演算：`16×16xf32` ND payload=1024 B、UB scratch=256 B、`queueNum=2`；`alloc-9/g7` 的 `maxIssued=[130,130]`，设备 frontier `[130,129]`，reader ack `[220,218]`，tombstone revision 219。q1 与 reader c1 任一未越过都禁止 compaction；q1 可由 scope 完整的 reset certificate 替代。manifest 300 吸收 `retired_through[alloc-9]=7` 后才可删除旧 segment。
- 直接测试事实：当前 65-post ring reuse 与“`postId=2` + 127 ordinary posts + `postId=130`”case 验证 live workspace 的 post ID、64-slot reuse、Wait、signal/payload/guard。提交记录报告 workspace header compile 与 URMA 2-rank 6 cases，明确 SDMA runtime 当时只编译；当前测试树未发现 `CompletionRecordCount/At` 的直接调用。
- 未覆盖风险：watermark 洞、URMA CQ wrap、partial/wrong-scope reset、wrong generation/MR、stale reader、manifest CAS/torn write、ENOSPC、重复 GC、same-VA delayed writer，以及 SDMA/URMA/RDMA 真机 reset-scope differential Golden。
- 下一章：**Compaction 崩溃怎么恢复——Snapshot Manifest、Log Segment 与 Atomic Cutover。**\n\n## 第 68 章课程账本增量

- 日期：2026-10-17
- 章节：**Manifest 换到一半崩了怎么办：Snapshot、Log Segment 与 Atomic Cutover**
- 源码基线：pto-isa [`cbca1e9b`](https://github.com/hw-native-sys/pto-isa/commit/cbca1e9b9775c6aedeb49647a4c5e023b8658f88)，由已合入 [PR #347](https://github.com/hw-native-sys/pto-isa/pull/347) 同步。本文直接引用的 completion/workspace/notify 文件与 [`e6334fbd`](https://github.com/hw-native-sys/pto-isa/commit/e6334fbd6c5d6bfdf550201bbdb81a71831a99af) 对应 blob 一致。
- 课程位置：`completion/reset → tombstone → seal at R → immutable snapshot/manifest → atomic CURRENT → reader ack → segment GC`
- 新覆盖文件与符号：
  - `include/pto/comm/comm_types.hpp`：24 B `AsyncCompletionRecord`、`CompletionKind`、`kCompletionRecordCountError`
  - `include/pto/comm/async_common/async_event_impl.hpp`：SDMA/URMA `CompletionRecordCount/At` 的完整 record-set 边界
  - `include/pto/comm/async/sdma/sdma_async_detail_post.hpp`：`ReserveSdmaPostEvent`、`PersistSqTails`、`CheckPostDoneIds`
  - `include/pto/comm/workspace.hpp`：`DestroyWorkspace` 与 clear-only `AbandonWorkspace`
  - `docs/isa/comm/TPUT_ASYNC_NOTIFY_zh.md` 与 A2/A3 notify tests
- 当前实现边界：仓库没有 `SnapshotManifest`、WAL/journal、segment GC、durable `fsync` 或 `retired_through` 实现；ISA capability 的 `manifest.yaml` 与本文恢复 manifest 无关。
- 新确认不变量：
  1. `AsyncCompletionRecord.addr` 是 borrowed runtime pointer；durable record 必须另带 allocation/generation/domain/logical sequence/owner epoch，重启后不能直接解引用旧地址。
  2. `PersistSqTails` 解决 live workspace 内 kernel/session rebuild 的 post ID 连续性，不提供进程/掉电 crash durability。
  3. compactor 在 revision R seal 旧 segment，新 append 从 R+1 进入新 segment；snapshot 覆盖到 R，replay 必须从 R+1 连续开始。
  4. immutable snapshot、immutable versioned manifest 必须先完整 durable；唯一 `CURRENT` pointer 的原子 replace/CAS 才是 cutover 线性化点。
  5. pointer 未切时新 snapshot/manifest 是 orphan；pointer 已切后旧对象只可形成空间泄漏。恢复禁止扫描“最新时间戳”拼装权威状态。
  6. checksum 只证明单个对象字节完整；revision continuity、owner epoch、capacity conservation 与 generation monotonicity 才证明同一 cut 的语义完整。
  7. reader ack 必须绑定 manifest/owner epoch；失联 reader 只有先撤销访问 token，才可从 active set 移除并删除其旧 segment。
  8. object delete 是幂等清理，不承担 retire/capacity release；orphan sweeper 必须先计算 manifest reachable set 和 owner lease。
- 具体演算：`alloc-9/g7`、`16×16xf32=1024 B`、UB scratch 256 B、SDMA queueNum2，frontier=[130,130]。S5覆盖 revisions181–220，snapshot17吸收 `retired_through=7` 和 capacity receipt，manifest300从 S6/revision221重放；`CURRENT` 切换前 crash 恢复299，切换后删 S0–S5 中途 crash仍恢复300。
- 直接测试/提交事实：当前 A2/A3 notify test 注册 2-rank queue4 的 Set、payload consume、AtomicAdd、65-post ring reuse、interleaved reuse、non-zero group 与并发 AIV；interleaved case 从 postId2 经127 ordinary posts到130。[e6334fbd](https://github.com/hw-native-sys/pto-isa/commit/e6334fbd6c5d6bfdf550201bbdb81a71831a99af) 报告 workspace header compile与URMA 2-rank 6 cases，SDMA runtime 当时仅编译。没有 completion consumer 或 crash-cutover direct test；本章未重跑 NPU。
- 建议协议（非当前实现）：generation-bound `EvidenceRecord`、sealed segment、canonical snapshot、versioned manifest、atomic `CURRENT`、reader token/fence、orphan sweeper 与 idempotent GC。
- 新知识债：durable store/schema、stable identity、owner-fenced rotation、snapshot builder、digest/gap verifier、POSIX/object-store adapter、reader lease、ENOSPC reserve、orphan sweeper、idempotent GC、same-VA late write 与逐 crash-point fault harness。
- 下一章：**Compaction 跟不上 retire 速率怎么办——Checkpoint Cadence、Write Amplification 与 Backpressure。**
\n

## 第 69 章课程账本增量

- 日期：2026-10-18
- 章节：**Compaction 追不上 Retire 怎么办：Checkpoint Cadence、Write Amplification 与 Backpressure**
- 源码基线：pto-isa [`cbca1e9b`](https://github.com/hw-native-sys/pto-isa/commit/cbca1e9b9775c6aedeb49647a4c5e023b8658f88)，默认分支相对第 68 章未变化；统一 workspace/completion facade 继续基于已合入 [`e6334fbd`](https://github.com/hw-native-sys/pto-isa/commit/e6334fbd6c5d6bfdf550201bbdb81a71831a99af)。
- 课程位置：`complete record-set → canonical append → cadence feasibility → snapshot/manifest cutover → reader fence/GC`；不可行时进入 `THROTTLED/RECOVERY_ONLY`，但保留 safety evidence intake。
- 新覆盖文件与符号：
  - `include/pto/comm/comm_types.hpp`：24 B runtime `AsyncCompletionRecord` 与 error sentinel
  - `include/pto/comm/async_common/async_event_impl.hpp`：SDMA/URMA 完整 record-set 枚举
  - `include/pto/comm/async/sdma/sdma_async_detail_post.hpp`：`ReserveSdmaPostEvent/PersistSqTails/CheckPostDoneIds`
  - `include/pto/comm/workspace.hpp`：`DestroyWorkspace` 与 clear-only `AbandonWorkspace`
  - A2/A3 `tput_async_notify` 的 65-post、postId 2→130、queue4 与并发 AIV tests
- 当前实现边界：仓库没有 checkpoint scheduler、durable compactor、write-amplification/backlog metric、emergency segment 或 backpressure controller；本文公式、状态机与接口均为基于当前 ownership/lifetime 事实的 Host recovery 建议。
- 新确认不变量：
  1. cadence 是约束区间：snapshot WA 给下界，replay RTO 与 durable headroom 给上界；交集为空时不能伪造“最佳周期”。
  2. backlog 由 `λ_b-μ_c` 决定；长期 `λ_b≥μ_c` 时调 cadence 只改变粒度，不能恢复稳定。
  3. uncheckpointed bytes、reader-pinned bytes 与 unreclaimed device capacity 是不同债务，不能用单一 queue length 代替。
  4. backpressure 可阻止新 workspace/admission 与非关键重试，不得阻塞已提交 operation 的完整 completion/reset/capacity evidence。
  5. storage pressure 不改变 per-queue/per-jetty completion 合取，也不把 `AbandonWorkspace` 变成 native free。
  6. mode transition 与 census/admission 必须绑定 revision；解除降级需要 fresh low-watermark 稳定窗口，不能由一次瞬时下降触发。
- 具体演算：教学参数 `λ=2000 records/s`、`b=256 B`、snapshot 16 MiB、replay 20k records/s、base 2 s、RTO 8 s、`WA_max=2`、durable headroom 24 MiB，推出 cadence 合法区间 `[32 s,48 s]`；选 40 s 时 WA=1.8×、最坏恢复约 6 s。若 compactor 仅 400 KiB/s 而输入 500 KiB/s，积压每分钟约增 5.86 MiB，必须 backpressure。
- 直接测试/提交事实：当前 notify cases 证明 live workspace 的 post ID、64-slot reuse、payload/signal/guard 与并发行为；`e6334fbd` 报告 workspace header compile、URMA 2-rank 6 cases，SDMA runtime 当时仅编译。它们不覆盖 Host cadence、backlog 收敛、WA、ENOSPC、safety-lane reserve 或 hysteresis；本章未重跑 NPU。
- 新知识债：durable record-size/mix census、snapshot/replay/compaction benchmark、revision-bound watermarks、emergency segment、owner-fenced mode CAS、admission verdict、reader-pinned attribution、object-store/ENOSPC adapter，以及 burst×stale-reader×partial-completion fault Golden。
- 下一章：**Backpressure 后如何安全恢复——Catch-up Watermark、Debt Closure 与 Hysteresis Release。**


## 第 70 章课程账本增量

- 日期：2026-10-19
- 章节：**Backpressure 何时能解除：Catch-up Watermark、Debt Closure 与 Hysteresis Release**
- 源码基线：pto-isa [`cbca1e9b`](https://github.com/hw-native-sys/pto-isa/commit/cbca1e9b9775c6aedeb49647a4c5e023b8658f88)，默认分支相对第 69 章未变化；统一 workspace/completion facade 继续基于已合入 [`e6334fbd`](https://github.com/hw-native-sys/pto-isa/commit/e6334fbd6c5d6bfdf550201bbdb81a71831a99af)。
- 课程位置：`RECOVERY_ONLY → canonical prefix catch-up → vector debt closure → THROTTLED ramp → NORMAL`。
- 新覆盖文件与符号：
  - `include/pto/comm/comm_types.hpp`：24 B `AsyncCompletionRecord`、completion kind 与 error sentinel
  - `include/pto/comm/async_common/async_event_impl.hpp`：SDMA per-queue、URMA multi-jetty 完整 record-set
  - `include/pto/comm/async/sdma/sdma_async_detail_post.hpp`：`CheckPostDoneIds`、persistent `nextPostId` 与 queue conjunction
  - `include/pto/comm/workspace.hpp`：`DestroyWorkspace` 与 clear-only `AbandonWorkspace`
  - A2/A3 `tput_async_notify` 的 queue4、65-post、postId2→130 与 concurrent AIV tests
- 当前实现边界：仓库没有 canonical revision、snapshot/manifest store、reader fence、capacity receipt、fresh census、pressure epoch 或 admission mode controller；本章对象和状态机均为基于当前 completion/workspace 事实的建议协议。
- 新确认不变量：
  1. prefix catch-up watermark 不覆盖乱序 capacity debt，后者需要 generation-bound pending set。
  2. `U/P/C` 三类 debt 分别由 manifest、reader fence、capacity receipt+fresh census 闭合。
  3. low watermark 由 replay RTO、durable headroom、snapshot peak、emergency reserve、检测窗口和下一档输入率求交。
  4. release 前必须证明 `λ_next<μ_c` 并覆盖稳定窗口；debt 瞬时下降不授权 NORMAL。
  5. mode transition 绑定 pressure epoch、revision、debt digest 与 census，并以 CAS fencing stale controller。
- 具体演算：`16×16xf32=1024 B`、UB scratch256 B、SDMA queue4。recovery-only 下 `U=18 MiB`，safety lane50 KiB/s、compactor400 KiB/s，40 秒后降到约4.33 MiB；但 reader pin10 MiB 与 queue frontiers `[130,130,130,129]` 仍阻止 release。reader fence/GC、queue3完成、capacity receipt和fresh census闭合后，下一档300 KiB/s小于400 KiB/s且34 MiB free满足29.86 MiB reserve，才进入 THROTTLED。
- 直接测试/提交事实：notify tests 覆盖2-rank queue4、payload consume、AtomicAdd、65-post、interleaved reuse、non-zero group和concurrent AIV；`e6334fbd` 报告 workspace header compile、URMA 2-rank 6 cases，SDMA runtime当时只编译。当前没有 Host catch-up、debt closure、rate-boundary、mode CAS或crash test；本章未重跑NPU。
- 建议协议（非当前实现）：`CatchUpWatermark`、`PendingCapacity`、`DebtClosureProof`、`ModeTransition`、pressure-epoch CAS 与 staged admission。
- 新知识债：canonical store/schema、reader/owner fencing、capacity census、速率/burst estimator、snapshot/cutover benchmark、stale controller/reader resurrection/wrong-epoch apply/ENOSPC/crash-at-CAS fault matrix。
- 下一章：**放流和分配必须是同一事务——Admission Token、Census Revision 与 TOCTOU-free Capacity Reservation。**

## 第十次七章知识图谱回顾（课程 64–70）

- 已打通：`terminal CAS → idempotent apply/compensation → orphan GC → epoch tombstone/reuse fence → completion/reset watermark → snapshot/manifest cutover → cadence/backpressure → catch-up release`。
- 统一边界：软件 terminal、旧 device writer 消失、physical capacity 返还和新 generation admission 是四个提交点；timeout、地址复用、Host pointer 清空或 used-bytes 下降都不能越级。
- 当前最大盲区：课程协议仍缺 Host durable schema/store、backend reset certificate、reader/owner fencing、capacity census、mode/admission CAS 与 crash-injection harness。
- 后续调整：先闭合 admission token 与 census revision 的 TOCTOU，再评估转入 PTOAS/pypto generation/lease lowering，以把 Host recovery 协议接回完整 PTO 栈。

## 第 71 章课程账本增量

- 日期：2026-10-20
- 章节：**放流不是分配：Admission Token、Census Revision 与 TOCTOU-free Capacity Reservation**
- 源码基线：pto-isa [`b1d460ee`](https://github.com/hw-native-sys/pto-isa/commit/b1d460ee8c001585ede36b68ba3678dc5a226bbf)，为研究时默认分支最新提交；统一 workspace/completion facade 来自 [`e6334fbd`](https://github.com/hw-native-sys/pto-isa/commit/e6334fbd6c5d6bfdf550201bbdb81a71831a99af)。
- 课程位置：`fresh census → revision/epoch reserve → one-shot AdmissionToken → workspace allocation → completion/reset → finalize → capacity release`。
- 新覆盖文件与符号：
  - `include/pto/comm/workspace.hpp`：`WorkspaceRequest`、`Workspace`、`CreateWorkspace`、`DestroyWorkspace`、`AbandonWorkspace`
  - `include/pto/comm/async_common/sdma_constants.hpp`：`kSdmaWorkspaceBytes`
  - SDMA/URMA/RDMA `*WorkspaceManager`：真实 allocation、published workspace size 与 finalize
  - `include/pto/comm/comm_types.hpp`：`AsyncCompletionRecord`、`RDMA_HNS1825_CQE`
  - `include/pto/comm/async_common/async_event_impl.hpp` 与 HNS1825 backend：RDMA completion record export
  - A2/A3 `tput_async_notify` queue4、65-post、concurrent AIV tests
- 源码变化修正：最新 `b1d460ee` 已把 HNS1825 RDMA record 接入 `CompletionRecordCount/At`；第 67 章“kind 已定义但导出未闭合”不再是当前事实。
- 新确认不变量：
  1. fresh census 是 snapshot，不授予容量；检查与扣减必须由 expected revision/pressure epoch CAS 合并。
  2. token 绑定完整 resource vector、owner/rank set 与 request digest，只能消费一次。
  3. `Workspace.bytes` 只描述发布 workspace；reservation 必须计 manager 的 persistent/temporary allocation、stream/queue/CQ 等资源。
  4. token expiry 不撤销已开始的 allocator 副作用；失联 `ALLOCATING` 进入 quarantine。
  5. completion record 是 reclaim 必要证据，不是 free receipt；release 还需 backend finalize 与 fresh census/allocator receipt。
- 具体演算：SDMA published workspace=53,248 B；已知额外 persistent device table 为 3,072 B streams + 64 B op-resource，因此可证明下界=56,384 B，仍不含 runtime stream 资源和动态 `aclnnWsSize`。两个 controller 同读 revision900 时，只有 conditional reserve 的赢家进入 allocator，失败者刷新 revision。
- 直接测试/提交事实：notify tests 证明 live workspace 内 queue/post/wait 行为；`e6334fbd` 提交说明报告 workspace header compile、URMA 2-rank 6 cases 与 SDMA compile；当前没有 admission token、concurrent reservation、partial-rank allocation、crash reconciliation 或 RDMA record direct test，本章未重跑 NPU。
- 建议协议（非当前实现）：`CapacityCensus`、`AdmissionToken`、resource-vector allocation plan/receipt、`RESERVED→ALLOCATING→ACTIVE→DRAINING→RECLAIMING→RELEASED` 与 `QUARANTINED` reconciliation。
- 新知识债：backend dry-run/allocation-plan API、durable ledger、all-rank token、allocator receipt、stream/CQ/SQ census、generation-bound address reuse 与 crash fault matrix。
- 下一章：**资源租约如何进入生成链——pypto/PTOAS 的 Resource Lease Lowering 边界。**

## 第 72 章课程账本增量

- 日期：2026-10-21
- 章节：**Resource Lease 不该成为普通 Tensor：Prefetch Handle 的 Locality Contract 与 Lowering 边界**
- 源码基线：PyPTO [`d7f69564`](https://github.com/hw-native-sys/pypto/commit/d7f69564aed501502e90ae5ec6bc6e8db5d200d5)，PTOAS [`739480c3`](https://github.com/hw-native-sys/PTOAS/commit/739480c309c265feee7703cdde42fe89da60b1d9)，均为研究时默认分支最新提交。
- 课程位置：`resource intent → invocation-local opaque handles → Artifact requirement → revisioned runtime reservation → hidden workspace binding → PTOAS/EmitC → event/session completion`。
- 新覆盖文件与符号：
  - PyPTO `prefetch_ops.py`、`type.h`、`prefetch_async.cpp`：`PrefetchAsyncContextType/AsyncEventType/AsyncSessionType`、flat-static-logical-1D GM verifier、AIV affinity
  - `pto_ops_prefetch.cpp`、`pto_codegen.cpp`、`pto_backend.py`：whole-source partition view、hidden `ptr<i8>`、`get_dma_workspace`、Artifact `enable_sdma`
  - `deduplicate_outlined_kernels_pass.cpp`：local producer/consumer、same-context wait、no escape/forwarding、definition reuse 保留 dispatch
  - PTOAS `PTOOps.td`、`TLoad.cpp`、`tprefetch_async_emitc.pto`：context/event/session type、workspace pointer、`TPREFETCH_ASYNC` 与 `event.Wait(session)`
- 新确认不变量：
  1. Tensor 表达逻辑数据；opaque handle 表达 invocation-local 控制能力；runtime lease 表达容量所有权，三者不能互相替代。
  2. 用户 IR 无 workspace operand；codegen/runtime hidden ABI 负责绑定，provider 缺失 fail closed。
  3. handle type 相同不代表实例同源；event/session 必须由同一 local context 产生并闭合。
  4. definition dedup 不能合并 caller dispatch、reservation、ACTIVE lease 或 completion identity。
  5. PTOAS 可验证已绑定 pointer/type/shape，却没有全局 census/revision/rank 并发信息，不承担 admission。
- 具体演算：`[1,4096] FP32` 的逻辑 prefetch 范围为 16 KiB，但上一章证明 SDMA workspace 当前可见资源下界至少 56,384 B；`src.nbytes` 与 `enable_sdma=True` 都不能替代完整 resource vector。两个等价 kernel definition 可合并为一个，两个 caller dispatch 与两份 lease binding 仍必须保留。
- 直接测试/提交事实：PyPTO op/codegen tests 覆盖 shape/type、hidden arg 顺序、AIV-only、Artifact 配置；dedup test 仅允许 `discard/wait`，拒绝 return/metadata/alias/parameter/cross-context 且始终保留两个 call；A2/A3 ST 做 `1×128 FP32` bit-exact copy；PTOAS lit 检查 context/TPREFETCH/session/wait EmitC。PR #3080 报告 17,952 UT、CTEST 3/3 与 43 层模型 compile-only，未做硬件数值执行。
- 建议设计（非当前实现）：versioned `ResourceRequirement` 进入 Artifact digest；runtime 消费课程 71 的 token 生成 generation-bound `LeaseBinding` 并填 hidden launch slot；completion/finalize/receipt 后 release。
- 新知识债：requirement schema/cache fingerprint、dispatch generation fence、partial-rank/provider mismatch、stale hidden arg、concurrent dispatch、provider crash/reset、graph replay 与 A5/simulator parity。
- 下一章：**Kernel 定义可复用，Lease 不能复用——Dispatch Binding、Generation Fence 与 Hidden-arg ABI。**


## 第 73 章课程账本增量

- 日期：2026-10-22
- 章节：**Kernel 定义可复用，Lease 不能复用：SDMA Hidden Binding 与 Generation Fence**
- 源码基线：PyPTO [`390a7536`](https://github.com/hw-native-sys/pypto/commit/390a75363f06dd5e538dcb749b92742a20962bde)，simpler [`7503761a`](https://github.com/hw-native-sys/simpler/commit/7503761a6c01a6d07ccd8d9c82b8060da843d1af)，均为研究时默认分支最新提交；两仓最新改动与本文 SDMA binding 路径无直接语义变化。
- 课程位置：`Artifact requirement → PyPTO Worker capability gate → simpler provider provision → InitArgs/GlobalContext → hidden GM pointer → dispatch`。
- 新覆盖文件与符号：
  - PyPTO `compiled_program.py`、`runner.py`、`device_runner.py`、`worker.py`、`execute_artifact.py`：`CompiledProgram.__call__`、`_execute_on_device`、`ChipWorker.current/_check_binding/_run_chip`、one-shot Worker 与 `cid` cache
  - simpler `worker.py`、`device_runner_base.cpp/.h`、`comm_hccl.cpp`、`intrinsic.h`：`enable_sdma`、`ensure_dma_workspace_provisioned`、`ensure_aicpu_init_launched`、`SdmaWorkspaceManager`、`GlobalContext::dma_workspace`、`get_dma_workspace`
  - `docs/design/run-completion-fence.md`：caller-stream capture/replay rejection、borrowed context generation 与 borrowed-SDMA rejection
- 新确认不变量：
  1. Artifact `enable_sdma` 是 requirement，不是 provider/lease identity；普通 Worker 必须在 register 前拒绝 SDMA Artifact，SDMA Worker 可运行普通 Artifact。
  2. provider 与 workspace address 在 Worker lifetime 内稳定，可被多个 dispatch 借用；dispatch 输入/完成事实仍逐次存在。
  3. `ChipWorker` 可跨 run 复用同一 callable 的 `cid`，但 `close→init` 会创建 fresh simpler Worker；同址不等同代。
  4. hidden pointer 经 `InitArgs → GlobalContext → get_dma_workspace` 注入，wrapper 只借用、不拥有、不释放。
  5. 当前 A2/A3 SDMA provider 没有 per-device generation gate；SDMA capture/replay 安全靠组合路径被拒绝，不是靠自动 rebind。
- 具体演算：`K([1,4096] FP32)` 的逻辑 prefetch 为 16 KiB；`W0` provision `H0/P0` 后，两次 run 复用 `cid=7` 与 `P0`，但用户地址分别为 `X0/X1`。关闭 `W0`、创建 `W1/H1/P1` 后，即使 `P1==P0`，旧 graph 也没有 generation 证据可证明有效。
- 直接测试事实：PyPTO UT 覆盖同 callable register-once/run-twice、普通 active Worker 拒绝 SDMA requirement、one-shot capability 转发、close 后 fresh backend、混合 Artifact batch 的 capability 提升；simpler sim UT 以 inert 16 KiB block 验证相同发布链及顺序 Worker 独立 ownership。尚无 provider generation、same-VA、fatal reset、stale GlobalContext 或 SDMA replay Golden；本章未重跑 NPU。
- 建议设计（非当前实现）：若未来开放 replay，以 `environment_identity + context_generation + provider_generation + capability_digest + workspace_addr` 校验 binding；失配时 invalidate/re-record，不能凭地址相等复用。
- 新知识债：versioned capability/requirement schema、Artifact/cache fingerprint、provider generation、A5 onboard parity、same-VA/fatal-reset/stale-pointer/concurrent-replay fault matrix。
- 下一章：**一个 `enable_sdma` 布尔值够不够——Capability Schema、Artifact Fingerprint 与 Provider Matrix。**


## 第 74 章课程账本增量

- 日期：2026-10-23
- 章节：**一个 enable_sdma 布尔值够不够：Capability Schema、Artifact Fingerprint 与 Provider Matrix**
- 源码基线：PyPTO [`94b2d342`](https://github.com/hw-native-sys/pypto/commit/94b2d3424d7cc8d5666e42590c78c568498eb36d)，simpler [`fa6528f4`](https://github.com/hw-native-sys/simpler/commit/fa6528f4e45c42242e2162c2ba0192d09cbd3b88)，均为研究时默认分支最新提交；当日最新改动与本文资源契约路径无直接语义变化。
- 课程位置：`prefetch intent → versioned ResourceRequirements → ArtifactSpec digest → manifest/compiled metadata check → provider satisfies → hidden binding`。
- 新覆盖文件与符号：
  - PyPTO `pto_backend.py`、`_artifact_contract.py`、`_artifact_manifest.py`、`_artifact_runtime.py`：`enable_sdma` 发射、`ExecutionCapabilities` 的 executor 边界、spec digest、load-time metadata 对齐
  - PyPTO `test_prefetch_codegen.py`、`test_artifact_cache.py`、Worker/execute-artifact tests：bool 传播、cache slot 分离、tamper invalidation、capability gate 与 batch OR
  - simpler `dma_workspace.h`、`comm.h`、`device_runner_base.cpp/.h`：SDMA/URMA slot、supported/required mask、only-declinable-SDMA policy、单 opaque handle 的 multi-bit guard
  - A2/A3 `comm_hccl.cpp`、common `comm_sim.cpp`、A5 `comm_hccl.cpp`：real 48-stream provider、SIM inert 16 KiB provider、A5 device-wide support mask 0
- 新确认不变量：
  1. 当前 Worker 对外 bool 是刻意的最小策略接口：只有 SDMA 可由 caller 拒绝；恢复任意 engine bitmask 会重新混淆 provider policy 与 Artifact semantics。
  2. Artifact resource contract 至少需 version、engine kind、ABI major、scope 与 required operations；它的 canonical record 必须进入 spec digest，并在 load 前与 compiled metadata 对齐。
  3. provider compatibility 是满足关系，不是字典相等；A2/A3 real、SIM inert 与 A5 comm-domain/device-wide 必须按 scope/operation 分辨。
  4. address、handle、device/rank、channel count、health 与 provider generation 属于 runtime binding，不能进入 Artifact cache key。
  5. 不同语义契约产生不同 cache slot 是正确隔离；同一契约跨 Worker generation 复用 Artifact、重新绑定 provider 才是目标。
- 具体演算：`[1,4096] FP32` prefetch 为16,384 B，随后 `[1,128]` Tile load/store 为512 B。A2/A3 real provider可满足 worker-device SDMA；SIM inert provider只能证明生命周期/注入并需按 operation semantics 判定；A5 onboard device-wide mask为0，不能用 comm-domain URMA/RDMA 冒充。
- 直接测试事实：codegen tests 覆盖 hidden pointer 与 bool；Worker tests 覆盖 fail-before-register、普通 Artifact 向上兼容与 batch OR；SIM test 覆盖非零 inert block 和顺序 Worker ownership；artifact-cache tests 覆盖 execution capability slot/tamper。尚无 resource schema canonical digest、ABI upgrade、scope/operation mismatch、A5 provider matrix或multi-provider handle test；本章未重跑 NPU。
- 建议设计（非当前实现）：新增 versioned `ResourceRequirements` 并纳入 `ArtifactSpec` digest；compiled metadata携带同一 record；loader先做相等校验，runtime再做 `provider.satisfies(requirement)`；迁移期保留派生的 `enable_sdma` bool adapter。
- 新知识债：canonical serialization/default normalization、legacy bool 保守映射与强制重编译、provider profile registry、SIM operation semantics、A5 scope adapter、ABI v1→v2 invalidation、multi-provider ownership与tamper/fault matrix。
- 下一章：**旧 Artifact 如何安全升级——Capability Schema Versioning、Canonical Digest 与 Legacy Migration。**

## 第 75 章课程账本增量

- 日期：2026-10-24
- 章节：**旧 Artifact 不能靠猜升级：Schema Versioning、Canonical Digest 与 Fail-closed Migration**
- 源码基线：PyPTO [`9f3ca535`](https://github.com/hw-native-sys/pypto/commit/9f3ca53526bc31ccf7b7ec42064f4449f9db1acf)，simpler [`0de9f72d`](https://github.com/hw-native-sys/simpler/commit/0de9f72d9f73e3b379b90a55313cbff69fc8fdac)。最新提交分别为 parser validation refactor 与 framework eager queue，未增加 ResourceRequirements schema。
- 直接相关历史：PyPTO [PR #2760](https://github.com/hw-native-sys/pypto/pull/2760) 将 artifact manifest 升至 schema 2，并让旧 persistent slot clean miss；[PR #3077](https://github.com/hw-native-sys/pypto/pull/3077) 建立 shared CompiledArtifact 与 schema 3 metadata，同时保留受限 program-only legacy。
- 课程位置：`prefetch intent → Artifact identity → schema classifier → migrate/recompile → canonical digest → metadata equality → provider binding`。
- 新覆盖文件与符号：PyPTO `_artifact_contract.py`、`_artifact_manifest.py`、`artifact_cache.py`、`_artifact_metadata.py`、`_artifact_runtime.py`、`pto_backend.py`；simpler `dma_workspace.h`、`comm.h`。
- 新确认不变量：schema bump 必须进入身份并选择新 slot；canonical digest 不代表 compatibility；旧记录只有在唯一语义可证明时才迁移；manifest/metadata 校验必须早于 runtime code load 与 provider side effect。
- 具体演算：`FP32[1,4096]` prefetch 为 16,384 B，`FP32[1,128]` Tile 为 512 B。建议 schema-1 requirement canonical JSON 为 108 B、digest `fcac8cae…ec11e7`；ABI/schema 2 digest 变为 `a48173ef…49d588`。legacy `enable_sdma=True` 缺 ABI/scope/operation，结果为 recompile。
- 测试事实：现有 UT 覆盖 capability 分槽/排序规范化、manifest tamper invalid、未知 compiled schema recompile，以及 schema-1 metadata program-only 恢复；尚无 ResourceRequirements codec、legacy SDMA classifier、ABI/scope migration、multi-provider 与 crash-at-migration tests。本章未重跑 NPU。
- 建议设计（非当前实现）：`M(old) -> exactly_one_new | RECOMPILE | REJECT`；禁止原地改写 immutable Artifact，runtime binding 字段不进入 cache digest。
- 新知识债：strict resource codec、migration registry、provider ABI negotiation、legacy inventory、old-slot reader/build-promotion GC 与跨版本 fault matrix。
- 下一章：**旧 Cache Slot 何时可删——Artifact Reader Lease、Build Promotion Fence 与 Generation-safe GC。**

## 第 76 章课程账本增量

- 日期：2026-10-25
- 章节：**旧 Cache Slot 何时可删：Artifact Reader Lease、Build Promotion Fence 与 Generation-safe GC**
- 源码基线：PyPTO [`cc17e872`](https://github.com/hw-native-sys/pypto/commit/cc17e872c82a414cc26ae98620379bf9cb939f40)，simpler [`d78561cc`](https://github.com/hw-native-sys/simpler/commit/d78561ccafb0b60773a6b1ecf58e6722d13800a6)，均为研究时默认分支最新提交；相对第 75 章分别前进 4、6 个提交，未增加 Artifact GC。直接相关下游变更是 simpler [PR #2697](https://github.com/hw-native-sys/simpler/pull/2697) / merge commit [`7401ef5b`](https://github.com/hw-native-sys/simpler/commit/7401ef5b9b458d2f17d7e97bf3ada8ba2b6c6840)。
- 课程位置：`Artifact schema migration → old slot retire → reader/build fence → generation-safe quarantine → idempotent GC`。
- 新覆盖文件与符号：
  - PyPTO `python/pypto/jit/artifact_cache.py`：`ArtifactHandle`、`ArtifactBuild`、`_BuildFlights`、`ArtifactStore.lookup/get_or_build/_publish`、persistent per-key `flock` 与 `RENAME_NOREPLACE`
  - PyPTO `python/pypto/runtime/_artifact_runtime.py`：`ArtifactRuntime._validate/load`、`bind_artifact`、generated→ready promotion 与 source-path retention
  - PyPTO `docs/en/dev/09-artifact-store.md`：concurrent deletion unsupported、readonly reader、published path lifetime
  - PyPTO `tests/ut/jit/test_artifact_cache.py`：publish/hit、stage copy、readonly、orphan/private fallback、multi-process writer tests
  - simpler `python/simpler/worker.py`、`tests/ut/py/test_worker/test_l2_close_drain.py`：accepted run set、native fence、`_cleanup_published`、close-before-workspace-teardown
- 当前实现边界：PyPTO 明确不支持 concurrent cache deletion；`ArtifactHandle` 不带 lease/generation，readonly hit 不拿 key lock，当前无 GC/retire/tombstone/quarantine API。simpler 的 close-drain 只证明 Worker/device 生命周期，不拥有 PyPTO cache 删除权。
- 新确认不变量：
  1. schema/key/spec 变化只令旧 slot logical obsolete，不产生物理删除权。
  2. persistent key lock 串行化同 key builder/stage/spec，但 readonly reader 无锁，因此 GC 只拿 lock 仍存在 lookup→bind/load TOCTOU。
  3. `ArtifactRuntime` 第一次 load 才可能重读 manifest/metadata；promotion 后 compiled object 仍保留 source path，ready 存在不能推出 generated 无 reader。
  4. safe delete 必须合取 `Retired(s,g) ∧ Readers(s,g)=∅ ∧ BuildersFrom(s,g)=∅ ∧ SuccessorValidated ∧ CurrentGeneration(s)=g`。
  5. generation fence 负责阻止未来 lease/build；reader lease与builder drain负责结束过去已获准访问，两者不可互换。
  6. Worker run done 不等于 cleanup published；只有 close/drain、unknown-completion ownership处理和 PyPTO consumer release共同完成 runtime lease release。
  7. reader drain 后以 generation-scoped quarantine rename 提交逻辑删除，再异步 rmtree；rename 本身不是 reader fence。
- 具体演算：`FP32[1,4096]` prefetch 范围 16,384 B。P1 在 revision40 持 `S/g7` lease但未 load；P2 以 g7 promotion ready；g8 successor 已验证。retire CAS 先挡新 reader/build，等待 P2 publish和P1 Worker close/drain后，再在 key lock下复查同代并 rename到 `.trash/<digest>.g7`。
- 直接测试事实：artifact-cache UT 证明 immutable publish、不同 inode promotion、readonly 无写/无锁、orphan不命中、publication失败保留 private build、3进程仅1 publish/2 hit和死进程释放 lock。simpler PR #2697 报告20 cases/78 golden calls，并覆盖 unwaited/dropped handle、close/wait并发、submission race与retry。当前没有 reader lease、promotion-vs-GC、old builder late publish、reader crash、quarantine replay、same-path ABA测试；本章未重跑 NPU。
- 建议协议（非当前实现）：durable generation registry、process/ArtifactRuntime reader lease、existing persistent key lock、BuildIntent、successor validation、quarantine rename、tombstone与idempotent sweeper。
- 新知识债：显式 `ArtifactRuntime.close`、Worker→lease release hook、pidfd/process epoch、generation-aware lookup/publication、quota/census、NFS/object-store adapter、same-path ABA与全边界故障注入。
- 下一章：**Cache 满了先删谁——Rebuild Cost、Warm-set Protection 与 Dependency-aware Eviction。**


## 第 77 章课程账本增量

- 日期：2026-10-26
- 章节：**Cache 满了先删谁：PyPTO Artifact 的 Rebuild Cost、Warm-set 与 Dependency-aware Eviction**
- 源码基线：PyPTO [`c5d03257`](https://github.com/hw-native-sys/pypto/commit/c5d032575aac5f20a77dd3ddb8e54dde94704daa)，为研究时默认分支最新提交。相对第 76 章基线前进 4 个提交，FP4、dynamic extent、immutable sync resource catalog 与 codegen 拆分未改变 Artifact Store。
- 所选仓库：仅 PyPTO。该主题的 identity、stage dependency、statistics、runtime promotion 与 deletion non-goal 均在一个仓闭合，无需引入第二仓。
- 直接相关历史：RFC [#2653](https://github.com/hw-native-sys/pypto/issues/2653) 明确初始 surface 无 online eviction/`max_bytes`/cleanup；[PR #2692](https://github.com/hw-native-sys/pypto/pull/2692) 建立 immutable store，[PR #2723](https://github.com/hw-native-sys/pypto/pull/2723) 接入 persistent JIT/warmup，[PR #2988](https://github.com/hw-native-sys/pypto/pull/2988) 加速 fresh-process READY reuse。
- 课程位置：`generation-safe GC eligible set → per-stage telemetry → marginal rebuild cost → warm-set protection → dependency-aware victim selection`。
- 新覆盖文件与符号：
  - `python/pypto/_cache_config.py`：`CacheStats`、`cache_stats`、`build_ns/lookup_ns` 的 process-local aggregate 边界
  - `python/pypto/jit/_persistent.py`：`JITArtifactStore.lookup_ready`、`resolve_persistent` 的 object→READY→GENERATED→build 命中阶梯
  - `python/pypto/jit/_artifact_manifest.py`：`ArtifactKey/ArtifactSpec`、manifest bytes 与缺失的 per-slot telemetry/provenance
  - `python/pypto/jit/artifact_cache.py`：`ArtifactStore.lookup/get_or_build/_publish` 与 no-concurrent-deletion contract
  - `python/pypto/runtime/_artifact_runtime.py`：GENERATED→READY promotion 与 live path ownership
  - `tests/ut/jit/test_artifact_cache.py`、`tests/ut/runtime/test_prebuilt_artifact.py`：独立 stage、readonly READY、stats 与多进程 build 证据
- 当前实现边界：文档明确没有 online GC、global per-slot statistics、automatic stage preference；cleanup 必须停所有 consumer。不存在 `max_entries/max_bytes`、eviction、dependency index、quota ledger 或 cleanup CLI。
- 新确认不变量：
  1. eviction eligibility 与 economic ranking 分层；score 无权绕过 generation、reader lease 或 build fence。
  2. READY 与 GENERATED 是独立 immutable stage；READY 可在 GENERATED 缺失/损坏后 restore，删除 READY 而保留 GENERATED 只增加 promotion cost，删除两者才回到完整 generation。
  3. victim 价值必须按 survivors 计算边际重建成本，不能只看目录 bytes、mtime/atime 或全局平均 build time。
  4. immutable manifest 只保存稳定 identity/payload inventory；可变 heat/cost 应在外部 telemetry/index，readonly consumer 不写 artifact root。
  5. telemetry 可近似/丢失并只影响效率；generation/lease/build intent 必须精确并决定删除 authority。
- 具体演算：300 MiB quota 下，示例候选 A-R 120 MiB/20 hits、A-G 30 MiB、B-R 90 MiB/1 hit、retired C-G 40 MiB、live-reader D-R 80 MiB。D-R 先按 safety 排除；C-G 因旧 environment 无未来复用价值先删，再删冷 B-R。READY 独立性意味着只删 A-G 不影响当前 A-R restore，但降低未来恢复冗余。
- 测试事实：generated→ready 独立 copy；READY 在 GENERATED 删除/损坏后 readonly hit且 compiler 未调用；relocated READY 不依赖 original sources；orphan READY warmup 不增加 miss/build；三进程同 key 只发布一次。PR #2692/#2723/#2988 的 pass 数与 READY 131.13 ms host preparation 均为 PR 报告，本章未重跑 NPU。
- 每七篇知识图谱回顾：第 71–77 章串起 `fresh census/reservation → resource intent → hidden binding generation → capability schema → migration → lease/fenced GC → cost-aware eviction`。identity 决定能否复用，lease/fence 决定能否删除，cost policy 决定是否值得保留。
- 建议设计（非当前实现）：durable slot generation/lease registry、外部 per-slot telemetry、promotion provenance、warm/probationary segments、survivor-dependent cost model、generation-scoped quarantine 与 idempotent sweeper。
- 新知识债：quota reservation、cross-process telemetry、stage-aware estimator、emergency private fallback、build-storm guard、eviction Golden、capacity ledger 与 crash-at-every-boundary tests。
- 下一章：**多个进程都开始腾空间怎么办——Admission Reservation、Quota Ledger 与 Thundering-herd Control。**


## 第 78 章课程账本增量

- 日期：2026-10-27
- 章节：**三进程不能共享一份空闲量：PyPTO Artifact Admission Reservation 与 Quota Ledger**
- 源码基线：PyPTO [`570c18ec`](https://github.com/hw-native-sys/pypto/commit/570c18ec42a53438e083176919f01e16fbdfecc0)，为研究时默认分支最新提交；相对课程 77 前进 17 个提交，[比较结果](https://github.com/hw-native-sys/pypto/compare/c5d032575aac5f20a77dd3ddb8e54dde94704daa...570c18ec42a53438e083176919f01e16fbdfecc0)未改动 Artifact Store、persistent JIT、runtime promotion 或 cache policy 文件。
- 所选仓库：仅 PyPTO。容量竞争、per-key concurrency、publication 与 private fallback 均在一个仓闭合。
- 课程位置：`eligible eviction → per-key leader → atomic reservation → private build → immutable publish → quota commit/reconcile`。
- 新覆盖文件与符号：
  - `python/pypto/jit/artifact_cache.py`：`_BuildFlights`、`ArtifactStore.get_or_build/_get_or_build/_build_private/_publish`、persistent per-key `flock`、staging 与 `RENAME_NOREPLACE`
  - `python/pypto/jit/_persistent.py`：`resolve_persistent` 的 READY→GENERATED→build 链与 stage promotion
  - `python/pypto/_cache_config.py`：当前 policy/stats 中缺失 quota/reservation 的边界
  - `docs/en/dev/09-artifact-store.md`、RFC #2653、PR #2692/#2723：不同 key 并发、offline cleanup 与 initial non-goals
  - `tests/ut/jit/test_artifact_cache.py`：同 key thread/process dedupe、different-key concurrency、dead-process lock release、copy corruption fallback
- 新确认不变量：
  1. per-key identity/publication serialization 不等于 shared capacity serialization；不同 key 需要共同的线性化点。
  2. directory/free-space census 是 observation，不授予 ownership；builder 前只有 atomic reservation 能维持 `committed+reserved<=quota`。
  3. reclaiming bytes 未物理删除并经 fresh census 确认前不可复用；logical cache quota 与 backing-filesystem peak headroom 必须分账。
  4. private manifest 得出 actual bytes 后必须缩额或 top-up；top-up 失败保留 private build并禁止 shared publish。
  5. TTL 不能单独释放 dead-owner reservation；crash-after-rename 必须在相同 key fence 下检查 valid final并 commit/adopt。
  6. 同 key 容量不足时用 durable BuildIntent 抑制 waiters herd；不同 key 由 ledger CAS 在预算内保留真实并行。
- 具体演算：300 MiB quota、180 MiB committed、P1/P2/P3 各请求 80 MiB不同-key READY。naive scan 让三者都看到120 MiB并最终可能到420 MiB；ledger只允许P1 reserve 80，P2/P3等待revision。P1 actual 72 MiB后释放8 MiB；再确认eviction物理释放40 MiB后才可授予下一份80 MiB。
- 直接测试事实：4线程同 key只有一次 builder；3 spawned process同 key为1 publish/2 hit；different-key barrier证明两个builder并发；copy corruption不发布且private value可用。当前没有 quota/reservation、different-key oversubscription、top-up或crash-at-publication-boundary tests；本章未重跑测试/NPU。
- 建议设计（非当前实现）：durable `QuotaLedger`、`AdmissionReservation`、per-key `BuildIntent`、revision notification、stage-aware estimator、top-up、key-fenced reconciler与六publication边界fault injection。
- 新知识债：ledger schema/durability、process epoch、logical/physical双预算、fairness/cancellation、starvation、remote filesystem语义与Golden。
- 下一章：**谁先拿到下一份容量——Reservation Fairness、Cancellation 与 Starvation-free Wakeup。**

## 第 79 章课程账本增量

- 日期：2026-10-28
- 章节：**谁先拿到下一份容量：PyPTO Artifact Reservation 的公平、取消与无饥饿唤醒**
- 源码基线：PyPTO [`6307a2e2`](https://github.com/hw-native-sys/pypto/commit/6307a2e2c9e53d61141ce1bd9c9d29e6b7418482)，为研究时默认分支最新提交；相对课程 78 前进 5 个提交，[比较结果](https://github.com/hw-native-sys/pypto/compare/570c18ec42a53438e083176919f01e16fbdfecc0...6307a2e2c9e53d61141ce1bd9c9d29e6b7418482)未改动 Artifact Store、persistent JIT 或 cache policy。head PR #3188 与本章无直接关系。
- 所选仓库：仅 PyPTO。真实 leader、flock、cancellation fan-out、private build与publication链均在一个仓闭合；shared fairness protocol也应插在该 ownership边界，无需引入第二仓。
- 课程位置：`persistent miss → same-key in-process/cross-process leader → reservation ticket → bounded bypass/headroom holdback → private build → publish/reconcile → revision wakeup`。
- 新覆盖文件与符号：
  - `python/pypto/jit/_persistent.py`：`resolve_persistent` 的 object→READY→GENERATED→build真实调用链
  - `python/pypto/jit/artifact_cache.py`：`_BuildFlights.run`、`ArtifactStore.get_or_build/_get_or_build/_build_private/_publish`
  - `python/pypto/_fslock.py`：blocking `flock(LOCK_EX)`、process-exit release与缺失的 timeout/fairness contract
  - `docs/en/dev/09-artifact-store.md`、RFC #2653、PR #2692：当前并发/lifetime contract与online quota/eviction non-goal
  - `tests/ut/jit/test_artifact_cache.py`：coalesced cancellation、different-key concurrency、3-process dedupe与dead-process lock release
- 当前实现边界：同进程 follower阻塞在 `Future.result()`，leader `BaseException` 会广播给整个 cohort；跨进程 file lock按 key阻塞。没有 shared quota、ticket sequence、individual cancel token、deadline、bypass debt、wait age或revision notification。
- 新确认不变量：
  1. capacity safety与fairness liveness分层；fairness承诺必须显式依赖未来容量进展与requester仍 eligible。
  2. capacity ticket必须在跨进程 same-key leader确认后创建，否则同一 Artifact的多个进程会重复 reservation。
  3. strict FIFO可能HoL blocking，fit-first可能饿死大请求；bounded bypass耗尽后以headroom holdback给最老 eligible ticket累积grant条件。
  4. WAITING取消可直接终止；GRANTED/BUILDING取消只能记录intent，必须等owner fence、builder final或key-fenced publish reconcile后再release/commit。
  5. revision notification只是hint；waiter醒来必须重读全部capacity、permission、generation与queue state并重新CAS。
- 具体演算：300 MiB quota、220 MiB committed，A/B/C依次请求100/40/30 MiB。允许B有限绕过；随后为A保护headroom，不再让C消耗释放量。B actual 32 MiB提交、eviction fresh census释放60 MiB后available=108 MiB，A获grant并以96 MiB actual归还4 MiB。A若WAITING取消无capacity effect；已BUILDING取消则保持100 MiB reserved直到终态reconcile。
- 直接测试事实：4-thread coalesced leader取消/失败会让所有waiter收到同一异常并允许下一次重试；different-key barrier证明builder并发；3 spawned process同 key为1 publish/2 hit，死进程由kernel释放lock。PR #2692作者报告focused 114 passed、完整UT 11,937 passed/10 skipped/1 xfailed；本章未重跑测试/NPU。
- 建议设计（非当前实现）：durable `ReservationTicket/BuildIntent`、owner process epoch、bounded bypass debt、oldest-ticket protected headroom、individual cancel state、revisioned directed notification与key-fenced reconciler。
- 新知识债：ticket/ledger durability、cancel-after-grant、lost-wakeup、starvation、dead owner、same-key重复reservation、multi-resource fairness、remote filesystem与fault-at-every-boundary Golden。
- ISA知识地图：本章没有新增ISA指令/Tile语义，保持既有状态；新增的是Python生成链的Host admission/liveness边界。
- 下一章：**等不到容量时该阻塞还是私有构建——Admission Backpressure、Private Fallback 与 SLO Budget。**

## 第 80 章课程账本增量

- 日期：2026-10-29
- 章节：**等不到共享容量怎么办：PyPTO Artifact Admission Backpressure、Private Fallback 与 SLO Budget**
- 源码基线：PyPTO [`26d17faf`](https://github.com/hw-native-sys/pypto/commit/26d17faf45daef39f2f909c84b07a0d57061880f)，为研究时默认分支最新提交；相对课程 79 前进 6 个提交，[比较结果](https://github.com/hw-native-sys/pypto/compare/6307a2e2c9e53d61141ce1bd9c9d29e6b7418482...26d17faf45daef39f2f909c84b07a0d57061880f)未改动 Artifact Store、persistent JIT 或 cache policy。head PR #3126 与本章无直接关系。
- 所选仓库：仅 PyPTO。真实 private build、same-key fan-in、flock、publication fallback、object cache与统计链均在一个仓闭合；无需引入第二仓。
- 课程位置：`persistent miss → same-key leader → dual-budget admission → WAIT_SHARED / FALLBACK_PRIVATE / REJECT_RETRYABLE → publish或private retention → release`。
- 新覆盖文件与符号：
  - `python/pypto/jit/_persistent.py`：`resolve_persistent` 的 READY→GENERATED→build、bind/restore与 `owner._artifact_objects`
  - `python/pypto/jit/artifact_cache.py`：`BuildDisposition/BuildFailure/ArtifactBuild`、`_BuildFlights.run`、`ArtifactStore._get_or_build/_build_private/_publish`
  - `python/pypto/_cache_config.py`：`CacheConfig/CacheStats` 的process-local aggregate边界
  - `docs/en/dev/09-artifact-store.md`、`10-jit-cache.md`：private fallback、无online cleanup、compiler timeout与SLO的区别
  - `tests/ut/jit/test_artifact_cache.py`：publication failure、private cohort coalescing、compiler cancellation传播、fork child与different-key concurrency
- 当前实现边界：private fallback覆盖readonly、invalid/storage、lock与publication failure；没有quota waiter、deadline verdict、private byte budget、compile-slot admission或automatic cleanup。compiler/linker 900-second timeout是failure cap，不是request SLO。
- 新确认不变量：
  1. `PRIVATE` 是completed usable build但无reusable shared handle；compiler failure/cancellation必须传播。
  2. private tree位于cache root之外但仍消耗physical disk并由live value/runtime持有，不能视为免费或在函数返回后删除。
  3. deadline只选择已被资源ledger授权的路径；shared bytes、private retained bytes与compile slots必须独立grant。
  4. WAITING可直接取消；grant/build开始后timeout不证明builder停止，也不授权返还reservation。
  5. tri-state最小策略是shared可满足则等待/发布，shared超SLO但private有独立grant则fallback，两者都不可行则structured retryable reject。
- 具体演算：`X: FP32[1,4096]`位于GM，逻辑输入16,384 B；`FP32[1,128]` Tile为512 B。示例shared quota 300 MiB/committed 260 MiB，新stage估计80 MiB；剩余SLO 1.20 s，观测估计shared 1.65 s、private 0.75 s，因此只有获得独立private/compile-slot grant时才fallback。实际private 72 MiB只记入retained账本，compiled object释放前不可回收。时间数字是协议演算，不是仓库benchmark。
- 直接测试事实：publication四边界注入返回PRIVATE且不污染shared；4-thread cohort只build一次并共享private result，下一cohort重新build；compiler error/cancellation广播且允许retry；fork child不继承parent flight；different-key builder并发。PR #2692报告focused 114 passed、全UT 11,937 passed/10 skipped/1 xfailed；PR #2723报告12,181 passed并明确private fallback不跨进程dedupe、没有cleanup/eviction API。本章未重跑NPU。
- 建议设计（非当前实现）：deadline-aware `AdmissionDecision`、shared/private/compile三资源ledger、per-stage ETA/size estimator、cross-process BuildIntent、private retention lease、structured retry hint与fault-at-every-boundary tests。
- ISA知识地图：本章无新增ISA指令或Tile语义；补齐的是Python/JIT到Artifact Store之间的Host backpressure与lifecycle边界。
- 新知识债：durable dual ledger、estimator、cross-process BuildIntent、private retained lease/cleanup、individual deadline、granted/building cancellation、same-filesystem peak headroom、retry storm与故障注入。
- 下一章：**Private Build 何时真正结束——ArtifactRuntime Lease、Retained Bytes 与 Cleanup Handoff。**
## 第 81 章课程账本增量

- 日期：2026-10-30
- 章节：**Private Artifact 何时能删：ArtifactRuntime Retention、对象缓存与 Cleanup Handoff**
- 源码基线：PyPTO [`8dceaa5f`](https://github.com/hw-native-sys/pypto/commit/8dceaa5f4035dc16e3e34961c51de597cfbbd01b)，为研究时默认分支最新提交；相对课程 80 前进 5 个提交，[比较结果](https://github.com/hw-native-sys/pypto/compare/26d17faf45daef39f2f909c84b07a0d57061880f...8dceaa5f4035dc16e3e34961c51de597cfbbd01b)未改动 Artifact Store、persistent JIT 或 `ArtifactRuntime`。最新 PR #3201 与本章无直接关系。
- 所选仓库：仅 PyPTO。private build、stage promotion、object cache、compiled artifact与Worker registration的上游边界均能在一个仓闭合。
- 课程位置：`JIT miss → ArtifactBuild(value/private_directory) → publish/bind → ArtifactRuntime.load → CompiledArtifact callable → optional Worker registration → terminal receipt → lease release/delete`。
- 新覆盖文件与符号：
  - `python/pypto/jit/artifact_cache.py`：`ArtifactBuild`、`_build_private`、`_publish` 的private ownership与staging cleanup边界
  - `python/pypto/jit/_persistent.py`：`resolve_persistent` 与 `owner._artifact_objects` 对compiled object lifetime的延长
  - `python/pypto/runtime/_artifact_runtime.py`：`ArtifactRuntime.load` 的GENERATED→READY promotion、private fallback与 `_chips`
  - `python/pypto/ir/compiled_artifact.py`：`CompiledArtifact.load` 的lazy callable ownership
  - `tests/ut/jit/test_artifact_cache.py`、`tests/ut/runtime/test_prebuilt_artifact.py`、`test_kernel_context.py`：private value retention、private READY reuse、registration-until-close
- 当前实现边界：`mkdtemp` 产出的private tree不是context-managed temporary；fresh publish与READY publish均不自动删除原private tree；decorator object cache没有eviction callback，`ArtifactRuntime`没有close API；Worker lifecycle与artifact runtime分离。
- 新确认不变量：
  1. `PUBLISHED`只证明shared bytes可验证，不证明builder value已停止引用private path；`HIT`才没有builder value/private directory。
  2. 安全删除至少满足 `PathRefs=0 ∧ InFlight=0 ∧ NativeUse=0`，并由拥有对应事实的runtime owner交出terminal receipt。
  3. Python object cache eviction只能减少一个root，不能证明native registration退休；finalizer时机不确定，不能承担正确性。
  4. retained-byte ledger必须在删除成功后扣减；`rmtree`失败或owner crash进入quarantine/reaper，不能先释放quota。
- 具体演算：测试同型 `FP32[16,16]` Add，单Tensor 1,024 B，逻辑单Tile 1 KiB；示例GENERATED private 4 MiB、READY private 24 MiB，promotion/publication后仍计28 MiB，直到object refs、in-flight与Worker registration全部退休。容量数字为协议演算，不是仓库benchmark。
- 直接测试事实：publish-then-hit验证fresh PUBLISHED仍保留private-backed value而HIT不保留；storage/readonly failure验证 `ArtifactRuntime.directory` 落到private root且load复用；四runtime并发只build一次；promotion保持live IR/hash；prepared specialization保留registration直到state.close。PR #2723报告12,181 passed/10 skipped/1 xfailed并明确无cleanup/eviction API；本章未重跑NPU。
- 建议设计（非当前实现）：`PrivateArtifactLease(path,generation,retained_bytes)`、adopt/close handoff、Worker terminal receipt、owner-epoch refcount、quarantine与crash-safe reaper。
- ISA知识地图：本章无新增ISA指令或Tile语义；补齐Python/JIT到Artifact Store、CompiledArtifact和Worker之间的Host artifact生命周期。
- 新知识债：lease schema、shared-owner refcount、object-cache eviction callback、runtime close、native terminal contract、fork/crash epoch、ABA-safe tombstone、failed-rmtree accounting与fault-at-every-boundary matrix。
- 下一章：**多个 Runtime 共享一棵 Private Artifact 怎么办——Lease Refcount、Owner Epoch 与 Crash-safe Reaper。**



## 第 82 章课程账本增量

- 日期：2026-10-31
- 章节：**多个 Runtime 共享一棵 Private Artifact：Lease Refcount、Owner Epoch 与 Crash-safe Reaper**
- 源码基线：PyPTO [`f32ecf3f`](https://github.com/hw-native-sys/pypto/commit/f32ecf3f05d23a83a52283ad7998ca59cd8d291d)，为研究时默认分支最新提交；相对课程 81 前进 2 个提交，[比较结果](https://github.com/hw-native-sys/pypto/compare/8dceaa5f4035dc16e3e34961c51de597cfbbd01b...f32ecf3f05d23a83a52283ad7998ca59cd8d291d)未改动 Artifact Store、persistent JIT、`ArtifactRuntime` 或 kernel runtime。
- 所选仓库：仅 PyPTO。共享 build result、Runtime/object cache、kernel registration generation 与 Worker cleanup 均可在一个仓闭合。
- 课程位置：`resolve_persistent → ArtifactStore.get_or_build/_BuildFlights → ArtifactBuild/private instance → ArtifactRuntime/CompiledArtifact → KernelContext generation → Worker terminal receipt → lease/reaper/delete`。
- 新覆盖文件与符号：
  - `python/pypto/jit/artifact_cache.py`：`ArtifactBuild`、`_BuildFlights`、`get_or_build` 的 cohort sharing 与 fork reset
  - `python/pypto/jit/_persistent.py`、`runtime/_artifact_runtime.py`：object cache、private directory 与 callable retention
  - `python/pypto/runtime/kernel/callable.py`：shared ArtifactKey 与 private object identity
  - `python/pypto/runtime/kernel/context.py`：`pid/generation/owner` registration fencing、close drain
  - `python/pypto/runtime/worker.py`：alias-safe handle、Worker-close-only native unregister 与失败重试
- 当前实现边界：同 key 并发调用者可共享同一个 private `ArtifactBuild`；flight 结束后没有 durable member census；`ArtifactRuntime` 没有 close/lease API；kernel generation 可拒绝 stale registration，但没有把 terminal evidence 交给 filesystem reaper。
- 新确认不变量：
  1. “谁仍在使用”与“谁有权回收”必须分离；member refcount 为零只是必要条件。
  2. 安全删除还需 build/publish flight 结束、native generation CLOSED/reset-fenced、当前 reaper generation 持权、path/instance digest 匹配。
  3. PID、路径、TTL 或 Python finalizer 单独都不能作为回收证据；instance nonce 与 owner/reaper epoch 用于拒绝 ABA/stale actor。
  4. retained bytes 按物理 private instance 计一次，只有删除成功或核验已不存在后才能扣减。
- 具体演算：四个 Runtime 共享一棵 24 MiB READY private tree，空间只记 24 MiB；两个正常 close、一个持有 Worker generation 9 ticket、一个随 owner crash。新 epoch reaper 必须先证明旧 incarnation 死亡并取得 generation 9 terminal/reset fence，随后 tombstone、删除并 exactly-once 扣除 24 MiB。
- 直接测试事实：四线程/多 Store 共享同一个 `ArtifactBuild` 与 private path；fork child 不等待 parent flight；spawn 进程 exactly-one publish 且释放构建锁；32 个并发 prepare 复用一个 registration；generation 篡改被拒绝；相同 private path 的不同对象不复用旧 registration；close 失败保留 owner/registration 供重试。本章未重跑 NPU。
- 建议设计（非当前实现）：`PrivateArtifactLease(artifact_id, owner_epoch, member_id, path_digest, retained_bytes)`、RETIRING/QUIESCENT/TOMBSTONED 状态、CAS reaper generation、native terminal receipt 与 quarantine。
- ISA 知识地图：本章无新增 ISA 指令、Tile、layout 或 memory-location 语义；补齐 Host artifact 从共享 build 到 crash recovery 的 ownership 边界。
- 新知识债：durable lease schema/transaction、owner incarnation 死亡检测、KernelContext terminal receipt、backend reset fence、dual-reaper CAS、path ABA、partial-rmtree 恢复与 retained-byte exactly-once reconcile。
- 下一章：**Reaper 删到一半自己崩了怎么办——Tombstone、Idempotent Delete 与 Retained-byte Exactly-once Reconcile。**


## 第 83 章课程账本增量

- 日期：2026-11-01
- 章节：**Reaper 删到一半崩溃怎么办：PyPTO Private Artifact 的 Tombstone、幂等删除与 Exactly-once 对账**
- 源码基线：PyPTO [`125788cf`](https://github.com/hw-native-sys/pypto/commit/125788cf85fa1c184700de4aa5ee3e8c59c46477)，为研究时默认分支最新提交；相对课程 82 前进 4 个提交，[比较结果](https://github.com/hw-native-sys/pypto/compare/f32ecf3f05d23a83a52283ad7998ca59cd8d291d...125788cf85fa1c184700de4aa5ee3e8c59c46477)未改动 Artifact Store、persistent JIT、`ArtifactRuntime` 或 kernel context。最新 PR #3168 的 paired matmul phase 与本章无直接关系。
- 所选仓库：仅 PyPTO。private build、runtime retention、kernel terminal 与 Artifact Store/RFC cleanup 边界可在一个仓建立证据链；不需要引入第二仓。
- 课程位置：`member lease zero → build flight empty → native terminal/reset fence → reaper generation → tombstone → idempotent delete → retained-byte reconcile`。
- 新覆盖文件与符号：
  - `python/pypto/jit/artifact_cache.py`：`ArtifactBuild/_BuildFlights/_build_private/_publish` 的 private retention 与 staging-cleanup边界
  - `python/pypto/jit/_persistent.py`：`resolve_persistent`、`owner._artifact_objects`、`_fallback_private_root` 的 online-cleanup缺口
  - `python/pypto/runtime/_artifact_runtime.py`：`ArtifactRuntime.load/directory/_chips` 的 private READY retention
  - `python/pypto/runtime/kernel/context.py`：`pid/generation/owner` registration fencing、`close` terminal/retry语义
  - `docs/en/dev/09-artifact-store.md` 与 RFC #2653：concurrent deletion unsupported、offline-only maintenance和future lifetime/lease review边界
  - `test_artifact_cache.py/test_prebuilt_artifact.py/test_kernel_context.py`：private value/path保留、fork flight隔离、storage fallback与close失败重试
- 当前实现边界：PyPTO没有 tombstone、online reaper、durable lease/charge ledger或per-instance byte telemetry；本文状态机与CAS协议是建议设计，不是当前API。
- 新确认不变量：
  1. namespace fence、physical delete与capacity release是三个不同线性化点；tombstone rename不释放blocks。
  2. recursive delete可at-least-once重放；`ENOENT`只有在artifact/path/generation identity核验后才是完成证据。
  3. capacity effect按物理实例`charge_id + reaper_generation` CAS exactly-once；删除完成前一直计入retained bytes。
  4. crash顺序选择删除在前、扣账在后，故只会暂时over-account，不会under-account或重复grant。
  5. logical key、路径、PID、TTL/finalizer都不能替代instance nonce、native terminal receipt与current reaper generation。
- 具体演算：四个Runtime共享24 MiB READY private tree a17；g12 tombstone后删9 MiB即崩溃，g13接管并幂等删除剩余15 MiB；再次崩溃发生在最后unlink与账本提交之间。下一次恢复核对C17与tombstone identity，CAS `CHARGED→RECONCILED`一次性减24 MiB，旧g12与重复replay均无权再次扣账。
- 直接测试事实：fresh PUBLISHED仍保留private value/path；publication/storage failure保留usable private output；same-key四线程只build一次；fork child使用不同private directory；Worker close failure保留owner/registration供重试；相同private path的不同artifact object不复用旧registration。当前没有tombstone、partial-rmtree、dual-reaper或retained-byte ledger测试。
- ISA知识地图：无新增ISA指令、Tile、layout或memory-location语义；更新Artifact lifecycle/eviction条目，补齐Host crash-recovery与capacity-effect边界。
- 新知识债：durable lease/charge schema、transaction/WAL、trash-root权限、directory fsync contract、EXDEV/NFS策略、physical-byte census、dual-reaper CAS、partial-delete harness、quarantine/dead-letter policy与真机NPU故障注入。
- 下一章：**Tombstone 一直删不掉怎么办——Quarantine Backoff、Dead-letter Garbage 与 Capacity Admission。**
## 第 84 章课程账本增量

- 日期：2026-11-02
- 章节：**Tombstone 一直删不掉怎么办：PyPTO Quarantine Backoff、Dead-letter Garbage 与容量准入**
- 源码基线：PyPTO [`be23606f`](https://github.com/hw-native-sys/pypto/commit/be23606f791fa2251d7fccabdb91c75582268fad)，为研究时默认分支最新提交；相对课程 83 前进 1 个提交，[比较结果](https://github.com/hw-native-sys/pypto/compare/125788cf85fa1c184700de4aa5ee3e8c59c46477...be23606f791fa2251d7fccabdb91c75582268fad)未改动 Artifact Store、persistent JIT、`ArtifactRuntime` 或 kernel context。head PR #3227 的 local software pipeline 与本章无直接关系。
- 所选仓库：仅 PyPTO。private build、runtime retention、native terminal、offline-only cleanup contract 与 capacity pressure 可在一个仓形成证据链。
- 课程位置：`member lease zero → native terminal → tombstone → DELETE_RETRY/backoff → DEAD_LETTER(charged) → physical delete → charge reconcile → admission revision`。
- 新覆盖文件与符号：
  - `python/pypto/jit/artifact_cache.py`：`ArtifactBuild/_build_private/_publish` 的 private retention 与仅 staging best-effort cleanup
  - `python/pypto/jit/_persistent.py`：`_fallback_private_root/resolve_persistent/owner._artifact_objects` 的 online-cleanup 缺口
  - `python/pypto/runtime/_artifact_runtime.py`：`ArtifactRuntime.load/directory/_chips` 的 private READY retention
  - `python/pypto/runtime/kernel/context.py`：`ensure_callable/submit/close` 的 registration、ticket terminal 与失败重试
  - `docs/en/dev/09-artifact-store.md`、PR #2723：concurrent deletion unsupported、offline cleanup、private owner release 与 no cleanup/eviction API
  - `test_artifact_cache.py/test_prebuilt_artifact.py/test_kernel_context.py`：private retention、storage fallback、fork/flight 与 close failure 前置证据
- 当前实现边界：PyPTO 没有 online GC、tombstone、backoff、dead-letter、durable capacity ledger、physical census 或 admission token；本文状态机与预算公式均为建议协议。
- 新确认不变量：
  1. `DELETE_RETRY` 与 `DEAD_LETTER` 是调度/运维状态，不是容量释放证据；两者都保持实例全额 charge。
  2. backoff/jitter 只降低 retry storm，不能替代 `artifact_id/path_digest/reaper_generation` 的删除授权。
  3. admission 必须保持 `live + quarantine + dead-letter + reserved + recovery headroom <= physical budget`，并在 builder 前原子 reserve。
  4. physical absence 验证后才以 `charge_id` CAS 推进 capacity revision；失败方向只允许 over-account，禁止 under-account。
  5. TTL、错误次数、operator ack 或逻辑 dead-letter 都不能证明 blocks 已释放。
- 具体演算：教学预算 1,024 MiB，headroom 128 MiB，live 540 MiB、quarantine 180 MiB、dead-letter 96 MiB、reservation 40 MiB，总计 984 MiB。新 build 估计 72 MiB 必须 WAIT/REJECT；修复并物理删除 180 MiB、C17 对账后压力降到 804 MiB，才可原子授予 72 MiB reservation。
- 直接测试事实：fresh PUBLISHED 保留 private path；publication/storage failure 保留 usable private output；same-key/fork 覆盖 flight 边界；Worker close failure 保留 registration。当前没有 backoff、dead-letter、physical-budget admission、retry storm 或 operator requeue 测试。
- ISA 知识地图：无新增 ISA 指令、Tile、layout 或 memory-location 语义；更新 Artifact lifecycle/eviction 条目，补齐 Host artifact 长期失败与 admission pressure 边界。
- 新知识债：durable quarantine/dead-letter schema、错误分类/ACL、retry/SLO metrics、physical census、atomic reservation、capacity revision/no-lost-wake、ENOSPC reserve、NFS/object-store adapter、多 reaper/多进程 fault harness 与 NPU close/crash 注入。
- 下一章：**最后一份容量会不会被双花——Reservation Token、Physical Census Revision 与 Admission CAS。**

## 第十二次七章知识图谱回顾（课程 78–84）

- 主线：`atomic reservation → fairness/cancel → SLO/private fallback → runtime retention → lease/reaper fence → tombstone/reconcile → quarantine/dead-letter admission pressure`。
- 已闭合的逻辑：identity 决定对象是谁；lease/native terminal 决定何时能删；physical absence + charge CAS 决定何时返还；reservation 决定谁能使用返还容量。
- 仍未落地：当前 PyPTO 没有 durable ledger、online reaper 或 physical census，章节 78–84 的容量/回收协议仍需实现与 fault-at-every-boundary Golden。
- 后续路线：先以 reservation token + census revision CAS 收束跨进程 TOCTOU，再回接真实 builder、publication 和 waiter wakeup。

## 第 85 章课程账本增量

- 日期：2026-11-03
- 章节：**最后一份容量会不会被双花：PyPTO Reservation Token、Physical Census Revision 与 Admission CAS**
- 源码基线：PyPTO [`950a30ec`](https://github.com/hw-native-sys/pypto/commit/950a30ec9a0f81b4f9d42fde778ac2ca9e2c82bc)，为研究时默认分支最新提交；相对课程 84 前进 3 个提交，[比较结果](https://github.com/hw-native-sys/pypto/compare/be23606f791fa2251d7fccabdb91c75582268fad...950a30ec9a0f81b4f9d42fde778ac2ca9e2c82bc)未改动 Artifact Store、persistent JIT、`ArtifactRuntime` 或直接测试。
- 所选仓库：仅 PyPTO。per-key flight/flock、private/published 双份字节、runtime retention 与测试都可在一个仓闭合，不需要提前进入 serving。
- 课程位置：`resolve_persistent → _BuildFlights leader → per-key flock/recheck → admission CAS（建议）→ _build_private → _publish → ArtifactBuild/ArtifactRuntime → physical delete/reconcile`。
- 新覆盖文件与符号：
  - `python/pypto/jit/artifact_cache.py`：`ArtifactBuild`、`_BuildFlights.run`、`ArtifactStore.get_or_build/_get_or_build/_build_private/_publish`
  - `python/pypto/jit/_persistent.py`：`_fallback_private_root/resolve_persistent/owner._artifact_objects`
  - `python/pypto/runtime/_artifact_runtime.py`：`ArtifactRuntime.load/directory/_chips` 的 GENERATED→READY 与 private retention
  - `docs/en/dev/09-artifact-store.md`、RFC #2653、PR #2723：per-key publication、offline-only cleanup 与 no quota/eviction boundary
  - `tests/ut/jit/test_artifact_cache.py`：same-key thread/process dedupe、different-key concurrency、fresh PUBLISHED/private retention、publication failure
- 当前实现边界：PyPTO 没有 capacity ledger、physical census、reservation token、revision watch 或 online reaper；本文 `CapacityState/ReservationToken` 与 CAS 状态机是建议设计。
- 新确认不变量：
  1. per-key serialization 只防同 identity 重复构建，不防不同 key 读取同一 stale free-space snapshot。
  2. reservation 必须在 per-key leader + lock 内 recheck miss 后、builder 前原子授予；leader 前会重复计费，builder 后已经可能写爆。
  3. token 按 filesystem resource vector 预留 private/compiler 与 cache staging/final 峰值；`private_root` 在 cache root 外不等于同一物理预算。
  4. `BUILDING` 后 timeout/lease expiry 只记录 cancel intent；PUBLISHED 把 reservation 转为 shared + active-private charge，physical absence + reconcile CAS 后才释放。
  5. census 只有在受控 writer/隔离 quota 前提下是 hard authority；否则是带 revision 的保守 guardrail。
- 具体演算：预算 1,024 MiB、headroom 128 MiB、既有 charge 740 MiB，余 156 MiB；两个不同 key 各需 96 MiB。无 CAS 时合计 1,060 MiB；A 以 revision 41/census 17 CAS 后，B 的 stale CAS 失败并 WAIT。A 的 48 MiB private 物理删除并对账后，B 才在新 revision 获得 grant。
- 直接测试事实：4 thread 同 key只 build 一次；3 spawn process 同 key得到1 PUBLISHED/2 HIT且dead owner释放flock；两个不同 key可在builder barrier内并发；fresh PUBLISHED与publication failure都保留private output。当前没有capacity/CAS/orphan/cross-filesystem测试。
- ISA知识地图：无新增 ISA 指令、Tile、layout 或 memory-location 语义；补齐 Host Artifact 多 writer capacity linearization 与两个 filesystem 的 peak ownership。
- 新知识债：durable ledger/census/token、peak estimator、volume/quota isolation、owner epoch、phase journal、orphan reconcile、no-lost-wake、公平性、双进程 deterministic CAS 与 crash-at-every-phase matrix。
- 下一章：**Reservation 已授予但进程崩了怎么办——Owner Lease、Build Phase Journal 与 Orphan Reconcile。**

## 第 86 章课程账本增量

- 日期：2026-11-04
- 章节：**Reservation Owner 崩溃后谁接管：PyPTO Build Phase Journal、Lease Fence 与 Orphan Reconcile**
- 源码基线：PyPTO [`39474d24`](https://github.com/hw-native-sys/pypto/commit/39474d24d15383d0ba251dbeed8dc15ee49947f6)，为研究时默认分支最新提交；相对课程 85 前进 3 个提交，[比较结果](https://github.com/hw-native-sys/pypto/compare/950a30ec9a0f81b4f9d42fde778ac2ca9e2c82bc...39474d24d15383d0ba251dbeed8dc15ee49947f6)未改动 Artifact Store、persistent JIT、`ArtifactRuntime` 或直接测试。
- 所选仓库：仅 PyPTO。reservation grant、private build、publication、runtime retention 与 crash recovery 可在一个仓内闭合。
- 课程位置：`per-key recheck MISS → reservation CAS → BUILDING/PRIVATE_READY/PUBLISHING journal → PUBLISHED/CHARGED → owner-loss reconcile → RELEASED/quarantine`。
- 新覆盖文件与符号：
  - `python/pypto/jit/artifact_cache.py`：`ArtifactBuild`、`_BuildFlights.run/reset`、`ArtifactStore._get_or_build/_build_private/_publish`
  - `python/pypto/jit/_persistent.py`：`_fallback_private_root/resolve_persistent/owner._artifact_objects`
  - `python/pypto/runtime/_artifact_runtime.py`：`ArtifactRuntime.load/directory/_chips` 的 generated/ready/private retention
  - `docs/en/dev/09-artifact-store.md`、RFC #2653、PR #2723：offline-only cleanup、published path lifetime 与 no eviction boundary
  - `tests/ut/jit/test_artifact_cache.py`：dead-process flock handoff、compiler-error waiter wake、orphan staging、rename-after-sync-failure 与 fork flight reset
- 当前实现边界：PyPTO 没有 durable capacity ledger、reservation token、owner incarnation/epoch、phase journal、process-group terminal receipt、online reaper、physical census 或 runtime member lease；本文状态机是建议协议。
- 新确认不变量：
  1. lock release、owner fencing、physical closure 是三个独立事实；前两者都不能推出 no-more-write。
  2. lease expiry 只触发 reaper claim；`BUILDING/PUBLISHING` reservation 在 writer terminal 与 physical census 前不能释放。
  3. 每次 phase transition 绑定 `reservation_id + owner/reaper epoch + expected revision`；旧 owner 恢复后不能再修改 ledger。
  4. private/staging path 绑定不可复用 reservation identity，shared destination 继续 no-replace publish，防 stale writer 跨 generation 覆盖。
  5. rename 后即使 journal 尚未提交，也以完整 destination manifest/key/spec/digest 为恢复事实，将 reservation exactly-once 转为 shared + retained-private charge。
  6. physical absence + revision CAS 才能进入 `RELEASED`；unknown writer 转 quarantine 并继续计费。
- 具体演算：reservation `R77=96 MiB`、private 48 MiB、cache staging/final 48 MiB。GRANTED 前崩溃且 path absent 可直接 release；BUILDING 写 31 MiB 后崩溃先保留全额，再在 writer terminal 后转 31 MiB quarantine、物理删除并对账；rename 后 journal 丢失则从完整 destination manifest 恢复为 shared 48 + retained-private 48 MiB。
- 直接测试事实：死进程释放 flock 并允许新 builder，但不证明 orphan bytes 清理；compiler exception 清空内存 flight；orphan staging 不命中；rename 后 parent sync 失败保留 private/shared 双份有效输出；fork child 不等待 parent flight。当前没有 durable lease/journal/reaper、stale-owner、double-reaper、crash-at-every-phase 或 NPU process-kill 测试。
- ISA 知识地图：无新增 ISA 指令、Tile、layout 或 memory-location 语义；补齐 Host Artifact reservation 之后的 crash ownership、phase evidence 与 orphan reconcile。
- 新知识债：durable record schema、heartbeat/expiry policy、journal fsync 边界、process-group completion adapter、runtime member lease、stale-owner file-write isolation、physical census、reaper fairness、双 reaper 与 fault-at-every-phase Golden。
- 下一章：**Build Phase Journal 自己损坏怎么办——Torn Record、双槽 Manifest 与 Deterministic Replay。**

## 第 87 章课程账本增量

- 日期：2026-11-05
- 章节：**Build Phase Journal 自己损坏怎么办：双槽 Manifest、Torn Record 与 Deterministic Replay**
- 源码基线：PyPTO [`396e1b6b`](https://github.com/hw-native-sys/pypto/commit/396e1b6b447bc57802fb1ee573b6daae01b3f280)，为研究时默认分支最新提交；相对课程 86 前进 13 个提交，[比较结果](https://github.com/hw-native-sys/pypto/compare/39474d24d15383d0ba251dbeed8dc15ee49947f6...396e1b6b447bc57802fb1ee573b6daae01b3f280)中 PR #3270 改变 private build root 解析，但未加入 durable journal/reaper。
- 所选仓库：仅 PyPTO。当前 artifact completion marker、publication transaction、private ownership 与恢复缺口可在一个仓内闭合。
- 课程位置：`ArtifactStore marker-last publication → 建议 dual-slot BuildRecord → torn/stale-pointer validation → physical census → deterministic replay → ledger effect CAS`。
- 新覆盖文件与符号：
  - `python/pypto/jit/_artifact_manifest.py`：`make_manifest/_unique_object/read_manifest/encode_manifest`
  - `python/pypto/jit/artifact_cache.py`：`_complete_staging/_rename_noreplace/lookup/_get_or_build/_publish`
  - `python/pypto/jit/_persistent.py`：`PYPTO_PROG_BUILD_DIR` 与 private-root 解析变化
  - `tests/ut/jit/test_artifact_cache.py`：invalid/malformed marker、orphan staging、no-replace、copy corruption、rename 后 parent-sync failure
  - `docs/en/dev/09-artifact-store.md`、RFC #2653、PR #2723/#3270：immutable publication、offline cleanup 与 private-root 边界
- 当前实现边界：PyPTO 已实现 canonical artifact manifest 与 marker-last/no-replace publication；没有 reservation BuildRecord、A/B record slots、`CURRENT` pointer、record digest chain、owner/reaper epoch、physical census、online reaper 或 capacity effect CAS。本文双槽状态机是建议协议。
- 新确认不变量：
  1. artifact completion marker 与 build phase journal 是两个不同抽象；前者证明 immutable payload，后者证明 ownership、phase 与 ledger effect。
  2. `CURRENT` 只是 hint；恢复必须独立验证 A/B 的 schema、canonical digest、identity、revision、previous-digest chain、epoch 与合法 transition。
  3. 较高 revision 只有在链接上一有效 record 时才获胜；同 revision 不同内容、断链或两槽都坏必须 quarantine。
  4. final slot 只有通过现有 `read_manifest(key,spec)` 才能作为 crash-after-rename 的 forward evidence，把滞后 journal 单调推进到 PUBLISHED。
  5. ledger charge/release 是独立副作用，必须以稳定 `effect_id` 和 expected revision CAS；重复 replay 不得重复计费或释放。
  6. mtime、PID 存活、目录枚举顺序与单独 path existence 都不能成为恢复 tie-break。
- 测试事实：现有 UT 已覆盖 completion marker 的 missing/changed/extra/malformed/duplicate damage、orphan staging/empty final、copy corruption、no-replace 与 rename 后 parent-fsync failure；尚无 phase journal codec、A/B/CURRENT crash matrix、双 reaper 或 ledger replay 测试。
- ISA 知识地图：无新增 ISA 指令、Tile、layout 或 memory-location 语义；补齐 Host Artifact durability 与 recovery evidence。
- 新知识债：record schema/canonical encoder、slot replace 的 fsync 协议、fault-at-every-boundary Golden、reaper claim、physical identity verifier、ledger effect API、tombstone/compaction、runtime/native terminal adapter。
- 下一章：**Journal 恢复后谁唤醒等待者——Recovery Queue、No-lost-wake 与 Reaper Fairness。**

## 第 88 章课程账本增量

- 日期：2026-11-06
- 章节：**Journal 恢复后谁唤醒等待者：PyPTO Recovery Queue、No-lost-wake 与 Reaper Fairness**
- 源码基线：PyPTO [`6d0ac8b5`](https://github.com/hw-native-sys/pypto/commit/6d0ac8b5a1c1407a5b8b425c6b4ec4ffa1aadb52)，为研究时默认分支最新提交；相对课程 87 前进 [8 个提交](https://github.com/hw-native-sys/pypto/compare/396e1b6b447bc57802fb1ee573b6daae01b3f280...6d0ac8b5a1c1407a5b8b425c6b4ec4ffa1aadb52)。最新 PR [#3294](https://github.com/hw-native-sys/pypto/pull/3294) 是 cast/predicate selection 的 Buffer IR lowering；比较结果未改动 Artifact Store、persistent JIT、`ArtifactRuntime` 或直接测试。
- 所选仓库：仅 PyPTO。现有 Future coalescing、persistent `flock`、immutable publication、private retention 和直接测试足以界定 durable recovery/wakeup 的缺口，无需提前进入 PTOAS 或 serving。
- 课程位置：`journal deterministic replay → RecoveryTask READY/BLOCKED → epoch + expected-revision claim → physical/ledger effect CAS → canonical revision commit → notify hint → waiter full reload`。
- 新覆盖文件与符号：
  - `python/pypto/jit/artifact_cache.py`：`_BuildFlights.run/reset`、`ArtifactStore.get_or_build/_get_or_build/_publish`
  - `python/pypto/jit/_fslock.py`：`file_lock` 的 blocking `fcntl.flock`、process-exit release 与无 durable revision 边界
  - `python/pypto/runtime/_artifact_runtime.py`：`ArtifactRuntime.load/directory/_chips` 的 private READY retention
  - `docs/en/dev/09-artifact-store.md`：per-key process-wide dedupe、offline-only cleanup 与无 eviction/recovery queue 边界
  - `tests/ut/jit/test_artifact_cache.py`：thread Future、compiler-error broadcast、fork reset、different-key concurrency、spawn/flock handoff
- 当前实现边界：PyPTO 只有进程内 `_BuildFlights` Future 与 kernel-managed persistent `flock`；没有 durable phase journal、RecoveryTask、revision watch、online reaper、capacity ledger、recovery headroom 或 runtime member lease。本章的 task schema、wait protocol 与 scheduler 均为建议协议。
- 新确认不变量：
  1. Future、condition variable、socket/eventfd/inotify notification 与 `flock` 都是易失协调；它们只提示重新检查，不能替代 canonical state。
  2. no-lost-wake 的最小协议是 `load(rev r) → subscribe(identity,r) → reload canonical state`；commit 必须先 durable 推进 revision，再 best-effort notify，断线后以 revision/full scan 补偿。
  3. `RecoveryTask.task_id` 必须由 artifact/reservation identity、source revision 与 target action 稳定派生；reaper result 绑定 claim epoch + expected record revision，旧 generation 不能提交新状态。
  4. READY 与 BLOCKED 必须先按 prerequisite 分离；仍有 runtime lease、writer terminal 或 cleanup reserve 条件未满足的 task 不占 runnable head。公平性只在持续 eligible、资源最终可用且 reaper 持续运行的条件下成立。
  5. recovery reserve/headroom 必须与新 admission 隔离；否则容量满时 cleanup 自己也无法启动，形成永久死锁。
  6. waiter 被唤醒后重新执行完整 lookup/admission/runtime 判定；单个 waiter 取消只移除其 subscription，默认不取消仍服务其他 waiter 或容量回收的共享 task。
- 具体演算：A/R77 rev18 为 metadata-only `VERIFY_FINAL`，B/R78 rev31 为 96 MiB READY `DELETE_PRIVATE`，C/R79 rev12 为 512 MiB 但 runtime lease active 的 BLOCKED task。reaper epoch 5 将 A 提交 rev19=PUBLISHED 后在 notify 前崩溃；W_A 以 observed rev18 订阅并 reload 看到 rev19，仍立即 HIT。C 不占 runnable head，B 先删除并以稳定 effect id 对账；C 在 lease terminal 后重新进入 READY，且持续 eligible 时受 aging/有限绕过保护。
- 直接测试事实：4 thread 同 key只 build一次；leader exception/cancel会向4个 Future waiter广播且允许重试；fork child重置父进程 flight；3个spawn process同 key得到1 PUBLISHED/2 HIT；dead process释放同一lock inode。当前没有 commit-before-notify kill、observe/subscribe race、duplicate/out-of-order notify、ABA、double reaper claim、blocked-head、large-task starvation、runtime-lease requeue或delete-before-ledger故障测试。
- ISA知识地图：无新增 ISA 指令、Tile、layout 或 memory-location 语义；新增 Host Artifact recovery queue/wakeup 条目，补齐 crash recovery 的 progress 与 fairness 边界。
- 新知识债：durable `RecoveryTask`/claim schema、revision watch transport、reconnect/full-scan index、runtime/native terminal adapter、cleanup reserve、cost estimator、aging参数、task/result compaction、跨文件系统语义、双reaper故障注入与真机NPU process-group retirement。
- 下一章：**Recovery Queue 越积越多怎么办——Backlog Watermark、Incremental Scan 与 Journal Compaction。**

## 第 89 章课程账本增量

- 日期：2026-11-07
- 章节：**Recovery Queue 越积越多怎么办：PyPTO Backlog Watermark、Incremental Scan 与 Journal Compaction**
- 源码基线：PyPTO [`15cee98e`](https://github.com/hw-native-sys/pypto/commit/15cee98ec9d065283f1310174a4bc5a47b925e0e)，为研究时默认分支最新提交；相对课程 88 前进 [9 个提交](https://github.com/hw-native-sys/pypto/compare/6d0ac8b5a1c1407a5b8b425c6b4ec4ffa1aadb52...15cee98ec9d065283f1310174a4bc5a47b925e0e)。最新提交修复 AutoTile Mat scratch valid extents；比较结果未改动 Artifact Store、persistent JIT、`ArtifactRuntime`、文档或直接测试。
- 所选仓库：仅 PyPTO。当前 Artifact 目录、READY candidate scan、完整 manifest 校验、private/runtime retention 与 UT 已足以界定增量恢复和 compaction 的真实边界，不需要提前进入 serving。
- 课程位置：`canonical BuildRecord segment → budgeted scan → stable RecoveryTask → READY/BLOCKED reaper → effect/revision commit → snapshot cutover → reader/claim frontier → old segment GC`。
- 新覆盖文件与符号：
  - `python/pypto/jit/_persistent.py`：`_MAX_READY_CANDIDATES/_lookup_ready_candidates/resolve_persistent` 的同 key 扫描、上限 32、排序与歧义 fail-closed
  - `python/pypto/jit/_artifact_manifest.py`：`read_manifest/make_manifest` 的 inventory/hash/canonical compare 与 16 MiB manifest bound
  - `python/pypto/jit/artifact_cache.py`：`ArtifactBuild/_build_private/_publish` 的 retained private、`.tmp.*` staging 与 immutable no-replace publication
  - `python/pypto/runtime/_artifact_runtime.py`：`ArtifactRuntime.load/directory/_chips` 的 GENERATED→READY/private retention
  - `docs/en/dev/09-artifact-store.md`、RFC #2653、PR #2723：offline cleanup、无 online GC/index/stats/eviction API 的边界
  - `tests/ut/jit/test_artifact_cache.py`：orphan staging/empty final、publication failpoint、rename 后 fsync failure、same/different-key concurrency 与 dead-process lock handoff
- 当前实现边界：PyPTO 没有 BuildRecord segment、durable cursor、RecoveryTask index、pressure mode、snapshot manifest、reader/claim frontier、online reaper 或 journal compaction；本文协议是基于当前限制的设计推导。
- 新确认不变量：
  1. recovery queue 是从 canonical revision 可重建的派生索引，不是唯一真相；task durable 后才可推进 cursor。
  2. stable `task_id` 绑定 artifact/reservation/source revision/action，使 materialize 后、cursor 前 crash 的 replay 不重复 charge/effect。
  3. watermark 必须同时覆盖 scan horizon、READY/BLOCKED count+bytes、oldest eligible age、journal/snapshot peak；长期 `μ≤λ` 时 compaction 不能制造收敛。
  4. snapshot 必须保留 unresolved/latest revision、BLOCKED/quarantine/effect watermark；控制状态 compaction 不复制或替代 Artifact payload manifest。
  5. `CURRENT` cutover 只是新 generation 发布；旧 segment 在 reader/claim frontier 越过 cutoff 前不可删除。
  6. pressure mode 只改变资源优先级和新 debt admission，不放宽 manifest、epoch/revision、physical absence 与 capacity CAS 安全规则。
- 具体演算：segment S12 revisions 100–107，scan budget 3 records/tick；B 的 96 MiB task materialize 后、cursor 前 crash 由 stable id 去重；C 的 512 MiB delete 因 runtime lease BLOCKED 但继续计费并穿过 cutoff 106 的 snapshot；A terminal history只在 effect durable 后吸收，旧 S12 等 reader/claim frontier 后再删。
- 直接测试事实：现有 UT 证明 orphan staging/empty final 不命中、publication failure 保留 private、rename 后 sync failure 可保留 private/shared、same-key coalescing 与 different-key concurrency；当前没有 cursor/task原子性、segment torn、stale CURRENT、BLOCKED snapshot retention、pressure hysteresis、old reader/claim或full-audit测试。
- ISA知识地图：无新增 ISA 指令、Tile、layout 或 memory-location 语义；补齐 Host Artifact recovery backlog、incremental discovery 与 generation compaction。
- 新知识债：segment/task/cursor schema、canonical codec、snapshot manifest、pressure metrics/threshold calibration、runtime terminal adapter、sharded full audit、multi-scanner/reaper fencing、reader/claim frontier、ENOSPC与跨filesystem/NFS fault Golden。
- 下一章：**Compaction 完成后旧 Segment 何时能删——Reader Frontier、Claim Lease 与 Snapshot Generation GC。**

## 第 90 章课程账本增量

- 日期：2026-11-08
- 章节：**Compaction 后旧 Segment 何时能删：PyPTO Reader Frontier、Claim Lease 与 Snapshot Generation GC**
- 源码基线：PyPTO [`1f25c43d`](https://github.com/hw-native-sys/pypto/commit/1f25c43de09fe935574ffd815843dca26ccd13e9)，为研究时默认分支最新提交；相对课程 89 前进 [1 个提交](https://github.com/hw-native-sys/pypto/compare/15cee98ec9d065283f1310174a4bc5a47b925e0e...1f25c43de09fe935574ffd815843dca26ccd13e9)，仅新增 external kernel contract v1，未改动 Artifact Store、persistent JIT、`ArtifactRuntime`、文档或直接测试。
- 所选仓库：仅 PyPTO。immutable publication、live-path retention、manifest verifier、runtime promotion 与 offline-only cleanup 边界已足以推导 snapshot generation GC，无需引入第二仓。
- 课程位置：`BuildRecord segments → snapshot/manifest durable → CURRENT CAS → old generation RETIRING → ReaderView/ClaimLease frontier → whole-segment tombstone/delete → charge reconcile`。
- 新覆盖文件与符号：
  - `python/pypto/jit/decorator.py`、`_persistent.py`：`JITFunction → resolve_persistent` 的真实入口与缺失 generation pin 边界
  - `python/pypto/jit/artifact_cache.py`：`ArtifactBuild/ArtifactStore.get_or_build/_build_private/_publish` 的 immutable publication、private retention 与 concurrent deletion non-goal
  - `python/pypto/jit/_artifact_manifest.py`：`read_manifest` 的完整 inventory/hash/canonical compare 与 16 MiB 上限
  - `python/pypto/runtime/_artifact_runtime.py`：`ArtifactRuntime.load/directory/_chips` 的 GENERATED→READY/private path ownership
  - `docs/en/dev/09-artifact-store.md`、RFC #2653、PR #2723：offline cleanup、reader path lifetime 与 no online GC 边界
  - `test_artifact_cache.py/test_prebuilt_artifact.py`：private retention、orphan/failure、thread/process dedupe 与 READY candidate 上限前置证据
- 当前实现边界：PyPTO 没有 BuildRecord segment、snapshot generation、ReaderView registry、ClaimLease、frontier aggregator、online segment GC 或 durable charge reconcile；本文为建议协议。
- 新确认不变量：
  1. `CURRENT` cutover 只关闭新 reader 进入旧 generation，不是旧 segment 删除证书。
  2. `safe_delete_through=min(snapshot_cutoff, reader_safe_through, claim_safe_through, effect_safe_through)`，且各项必须是无 gap 的连续前缀。
  3. reader pin 保护证据可读、不授予 effect；claim lease 绑定 `task_id/claim_epoch/source generation+revision/expected revision/effect_id` 并 pin source evidence。
  4. heartbeat/TTL 只是故障检测；没有 incarnation terminal 或 no-more-I/O 证明时，过期 reader 进入 quarantine，不能强删。
  5. GC 只删 `segment.end_revision<=safe_delete_through` 的完整 sealed segment；cutoff 在段中间时必须搬运 tail 或调整边界。
  6. stale claimant 即使读到旧证据，也必须被 claim epoch + expected revision CAS 拒绝提交迟到 effect。
- 具体演算：S12 覆盖 revision 100–107、G8 cutoff=107；R1 仍读 103–105，epoch-5 claim C1 使用 source rev104且effect未落盘，故 safe frontier 仅102，S12不可删。R1 release 后仍被claim/effect卡在103；C1以稳定effect id提交rev108并release后frontier到107，才允许整段删除。
- 直接测试事实：现有UT验证fresh PUBLISHED保留private value/path、invalid/orphan/failure不误命中、same/different-key并发、dead-process flock handoff和READY candidates>32 fail closed；当前没有CURRENT注册竞态、stale reader/claim、cutoff-in-segment、partial-delete或generation rebuild测试。
- ISA知识地图：无新增ISA指令、Tile、layout或memory-location语义；新增Host Artifact snapshot generation GC条目，补齐cutover之后的reader/claim ownership与整段回收边界。
- 新知识债：durable reader/claim schema、incarnation terminal detector、claim migration、frontier aggregation、segment/cutoff policy、CURRENT/manifest codec、NFS/filesystem adapter、partial-delete accounting与fault-at-every-boundary Golden。
- 下一章：**Frontier 卡住怎么办——Stale Reader Diagnosis、Claim Terminal Certificate 与 Bounded Quarantine。**

## 第 91 章课程账本增量

- 日期：2026-11-09
- 章节：**Frontier 卡住怎么办：PyPTO Stale Reader Diagnosis、Claim Terminal Certificate 与 Bounded Quarantine**
- 源码基线：PyPTO [`9339b96d`](https://github.com/hw-native-sys/pypto/commit/9339b96dd6d42e69b1dee8f43316d407887e2d43)，为研究时默认分支最新提交；相对课程 90 前进 [5 个提交](https://github.com/hw-native-sys/pypto/compare/1f25c43de09fe935574ffd815843dca26ccd13e9...9339b96dd6d42e69b1dee8f43316d407887e2d43)，external provider、SIMT/AutoTile 等变更未改动 Artifact Store、persistent JIT、`ArtifactRuntime`、Artifact 文档或直接测试。
- 所选仓库：仅 PyPTO。真实 persistent 入口、immutable publication、path retention、dead-process `flock` handoff 与 offline-only cleanup contract 足以界定 stuck frontier，无需引入第二仓。
- 课程位置：`JITFunction → resolve_persistent → ArtifactStore/ArtifactRuntime live path → snapshot ReaderView/ClaimLease → SUSPECT diagnosis → terminal certificate 或 quarantine migration → frontier/segment GC → charge reconcile`。
- 新覆盖文件与符号：
  - `python/pypto/jit/_persistent.py`：`resolve_persistent/owner._artifact_objects` 的 READY→GENERATED→build 入口与缺失 generation pin
  - `python/pypto/jit/artifact_cache.py`：`ArtifactStore.get_or_build/_build_private/_publish`、per-key `flock`、private retention 与 concurrent deletion non-goal
  - `python/pypto/runtime/_artifact_runtime.py`：`ArtifactRuntime.load/directory/_chips` 的 live path ownership
  - `docs/en/dev/09-artifact-store.md`、RFC #2653、PR #2723：offline cleanup、all-consumer-stop 与 no online GC 边界
  - `tests/ut/jit/test_artifact_cache.py`、`tests/ut/runtime/test_prebuilt_artifact.py`：thread/process dedupe、dead-process lock release、private/runtime retention 与并发 load
- 当前实现边界：PyPTO 没有 BuildRecord segment、durable reader/claim registry、terminal certificate codec、trusted witness、quarantine segment、snapshot migration CAS、capacity ledger、frontier aggregator 或 online GC；本文为建议协议。
- 新确认不变量：
  1. heartbeat/TTL、PID 消失和 `flock` 自动释放只允许 `ACTIVE→SUSPECT`，不能单独推进删除 frontier。
  2. reader identity 必须包含 node/boot/process-start nonce/pid/reader-seq；terminal certificate 绑定 actor、incarnation、generation/revision interval、last I/O、witness 与 digest。
  3. reader terminal 证明 no-more-read；claim terminal 还必须绑定 task/claim epoch/source/expected revision/effect id，证明 no-more-effect 或由 fenced takeover 接管。
  4. 无法证明终止时，先 durable 写入最小 quarantine evidence，再 fence claim epoch、CAS snapshot 与转移 charge；旧 segment 才能释放，quarantine 仍 pin 且计费。
  5. `live + retiring + quarantined + rebuild_headroom <= artifact_budget`；预算满触发 private/readonly/reject admission，不得以 TTL 强删未知对象。
- 具体演算：S12 revision 100–107 共 32 KiB，R1 pin 103–105、C1 epoch5/source104/effect E9。R1 timeout 后 frontier仍102；准确 incarnation 的 supervisor certificate 只让 reader 越过105。C1 effect未知时，把 rev104与claim evidence迁入6 KiB Q9、CAS snapshot并把claim升至epoch6后，才可删S12；Q9直到E9 terminal仍计费。
- 直接测试事实：现有UT验证same-key thread/process dedupe、different-key concurrency、dead-process `flock` handoff、private output retention、并发 runtime load 与 path/hash preservation；不覆盖PID reuse、stale reader/claim、certificate mismatch、quarantine migration crash、late effect或budget full。
- ISA知识地图：无新增ISA指令、Tile、layout或memory-location语义；新增Host Artifact stuck-frontier/bounded quarantine条目。
- 新知识债：certificate canonical codec、supervisor/runtime witness、process-group terminal、claim migration、quarantine bundle/manifest、capacity ledger、NFS/container adapter、PID reuse/multi-rank与fault-at-every-boundary Golden。
- 下一章：**Terminal Certificate 如何跨进程/跨 rank 聚合——Supervisor Witness、Process-group Terminal 与 Claim Migration CAS。**

## 第十三次七章知识图谱回顾（课程 85–91）

- 主线：`capacity revision CAS → reservation owner lease → A/B phase journal → recovery queue/no-lost-wake → incremental scan/backlog pressure → snapshot generation frontier → terminal certificate/bounded quarantine`。
- 已闭合的逻辑：revision CAS 防容量双花；owner/claim epoch 防迟到 effect；journal/queue/snapshot 让恢复有持久证据；terminal certificate 与 quarantine 确保未知 ownership 既不被误删、也不会无界占用整段。
- 仍未落地：PyPTO 当前没有 durable ledger、recovery queue、snapshot/reader/claim registry、certificate/quarantine 或 online GC；七章协议仍需 canonical schema、可信 witness 和 fault-at-every-boundary Golden。
- 后续路线：先把单 actor terminal evidence 接到 distributed Worker 的真实 process-group 生命周期，再回接 PTOAS/runtime generation lowering。


## 第 92 章课程账本增量

- 日期：2026-11-10
- 章节：**Terminal Certificate 如何跨 rank 聚合：PyPTO Process-group Terminal 与 Claim Migration CAS**
- 源码基线：PyPTO [`04aed691`](https://github.com/hw-native-sys/pypto/commit/04aed6915460a98d1ecd07fe29c6e0e7c6da3022) 与 simpler [`c77294c0`](https://github.com/hw-native-sys/simpler/commit/c77294c0323bb3c0f145bf5af8729436a3c64d13)，均为研究时默认分支最新提交。PyPTO 相对课程 91 前进 [7 个提交](https://github.com/hw-native-sys/pypto/compare/9339b96dd6d42e69b1dee8f43316d407887e2d43...04aed6915460a98d1ecd07fe29c6e0e7c6da3022)，未改动本文直接依赖的 distributed runner 文件；simpler 最新提交只新增生产调度基准，remote L3 直接文件 blob 未变。
- 所选仓库：PyPTO（主知识点）+ simpler（紧密执行关系）。PyPTO 定义 expected rank set 与 run/worker 生命周期；simpler 实际拥有 remote L3 session runner process group、cooperative teardown 与 reaper。
- 课程位置：`DistributedConfig.device_ids → DistributedCompiledProgram.prepare → DistributedWorker submit/result/close → simpler Worker(level=3) → session runner process group → terminal receipt aggregate → claim migration CAS → Artifact frontier`。
- 新覆盖文件与符号：
  - PyPTO `distributed_compiled_program.py`：`DistributedConfig.__post_init__/DistributedCompiledProgram.prepare`
  - PyPTO `distributed_runner.py`：`_construct_worker/DistributedWorker/DistributedRunHandle.result/DistributedWorker.close`
  - simpler `remote_l3_worker.py`：`_validate_manifest/_wait_or_kill_runner/_start_session/_serve_connection/_reap_session_runner`
  - PyPTO `test_distributed_worker.py` 与 simpler `test_remote_l3_lifecycle.py`：close drain/idempotency、ready timeout、reply/reaper handoff与 exactly-once reclaim
  - 直接相关历史实现：simpler PR [#1397](https://github.com/hw-native-sys/simpler/pull/1397) 的 eager transactional recursive init 与 process-group cancellation
- 当前实现边界：PyPTO/simpler 没有 durable terminal receipt codec/log/ACK、supervisor incarnation registry、rank-set aggregator、claim migration CAS、quarantine charge ledger 或 online Artifact GC；本文的 certificate/migration 是建议协议。
- 新确认不变量：
  1. expected membership 从 validated `device_ids`/global-rank mapping 派生，不能由到达消息反推；group terminal 是 exact rank-set cover，不是计数 quorum。
  2. local run-handle terminal、host process-tree terminal 与 device-effect terminal 是不同证明层；killpg/reap 不自动证明 device no-more-effect。
  3. receipt 必须绑定 claim/source/group epoch、supervisor incarnation、covered ranks、last dispatch/effect 与 digest；duplicate 幂等，same-rank conflict fail closed。
  4. remote ready reply send 成功只证明 bytes 本地排队；当前 host_tcp 无 ACK/lease，不能作为 durable ownership handoff。
  5. unknown effect 先 durable quarantine source evidence，再以 `claim epoch + source/effect + expected ledger revision` CAS 接管；CAS 成功后旧 epoch late effect 必须被拒绝。
- 具体演算：`device_ids=[4,5,6,7]`，shared FP16 `[4,32,128]`，每 rank `[32,128]=8192 B`。rank 0/1/3 terminal 而 rank2 unknown 时 3/4 不构成 certificate；PG-B 若只能证明 host tree reaped，先把 rev104/effect E9 迁入 Q9并计费，再把 claim epoch5 CAS 到6，旧 S12 frontier才可继续。
- 直接测试事实：PyPTO UT 证明 close 在 outstanding handle complete 前不调用底层 close、完成后拒绝新 submit，且 close 幂等；simpler UT 证明 ready timeout 先 terminate 后 kill、reply成功后交 reaper一次、send/reaper-launch失败时 reclaim一次。当前不覆盖 PID reuse、rank coverage conflict、receipt-before-ACK、supervisor crash、late device effect、双 claimant CAS、charge reconcile或4/8 rank真机故障。
- ISA知识地图：无新增 ISA 指令、Tile、layout 或 memory-location 语义；新增 distributed runtime terminal ownership 与 Artifact frontier 的跨层连接。
- 新知识债：canonical receipt codec、durable receipt log/ACK、supervisor takeover replay、rank-set conflict schema、claim migration/charge CAS、跨节点与真机 fault-at-every-boundary Golden。
- 下一章：**Terminal Receipt 写到哪里——Canonical Codec、Durable Receipt Log 与 Supervisor Takeover Replay。**


## 第 93 章课程账本增量

- 日期：2026-11-11
- 章节：**Terminal Receipt 写到哪里：Canonical Codec、Durable Log 与 Supervisor Takeover Replay**
- 源码基线：PyPTO [`cc802e9b`](https://github.com/hw-native-sys/pypto/commit/cc802e9b84d428351f7693bf813d4c4b97f4994a) 与 simpler [`f65b6130`](https://github.com/hw-native-sys/simpler/commit/f65b613004d8c33939b69141d78484076d9232fd)，均为研究时默认分支最新提交。相对课程 92，PyPTO 前进 [8 个提交](https://github.com/hw-native-sys/pypto/compare/04aed6915460a98d1ecd07fe29c6e0e7c6da3022...cc802e9b84d428351f7693bf813d4c4b97f4994a)，simpler 前进 [15 个提交](https://github.com/hw-native-sys/simpler/compare/c77294c0323bb3c0f145bf5af8729436a3c64d13...f65b613004d8c33939b69141d78484076d9232fd)；本文直接依赖的 distributed handle、remote wire 与 remote session lifecycle 文件未被这些提交改动。
- 所选仓库：PyPTO（主知识点）+ simpler（紧密执行关系）。PyPTO 给出进程内 native wait/cleanup/terminal publication；simpler 提供真实 canonical COMPLETION codec、strict decoder 与 reply/reaper ownership，二者共同界定“可观察完成”到“durable receipt”的缺口。
- 课程位置：`DistributedWorker.submit → simpler TASK/COMPLETION → DistributedRunHandle.result/cleanup → TerminalReceiptV1 → durable append/ACK → exact-rank aggregate → takeover replay → claim/capacity CAS`。
- 新覆盖文件与符号：
  - PyPTO `distributed_runner.py`：`DistributedRunHandle.result/_retire_dispatch_handle/DistributedWorker.close` 的 native wait、cleanup/postprocess、cached terminal 与 frame retire
  - simpler `remote_wire.h/.cpp`：`FrameHeader/CompletionPayload/encode_frame/decode_frame/encode_completion/decode_completion`
  - simpler `remote_l3_worker.py`：`_send_json/_start_session/_serve_connection/_reap_session_runner` 的 reply 与 runner ownership handoff
  - `test_distributed_worker.py/test_remote_wire.cpp/test_remote_l3_lifecycle.py`：timeout/cleanup/close、bad header/version/type/flags/truncation/sequence、send/reaper exactly-once
  - 直接相关历史实现：simpler PR [#1008](https://github.com/hw-native-sys/simpler/pull/1008) 的 transport-neutral canonical wire codec
- 当前实现边界：PyPTO/simpler 没有 `TerminalReceiptV1`、durable receipt writer/log/ACK、supervisor incarnation registry、exact-rank receipt aggregator、device-effect adapter、claim/capacity CAS 或 online segment compaction；本文是建议协议。
- 新确认不变量：
  1. handle terminal、wire completion、Host process-tree terminal 与 durable/device terminal 分层；不能把较弱 observation 冒充较强 scope。
  2. receipt 绑定 claim/group/supervisor epoch、rank-set digest、source revision、dispatch/effect 与 scope；little-endian、bounded length、known enum、zero reserved、digest/CRC 都 fail closed。
  3. ACK 只覆盖 append+durability 后的无 gap prefix；sync 后 ACK 前 crash 通过 stable id+digest duplicate 幂等恢复。
  4. takeover 先 CAS owner/supervisor epoch，再 replay；同 key 异 digest conflict、torn tail、stale epoch 保持 quarantine，不能多数票修复。
  5. receipt durable、group certificate 与 capacity release 是三个线性化点，最终释放仍需 expected ledger revision CAS。
- 具体演算：`device_ids=[4,5,6,7]`，shared FP16 `[4,32,128]`，每 rank 8192 B。rank0 durable+ACK，rank1 sync 后 ACK 前 crash，rank2 missing，rank3 仅 HOST_TREE；replay 将 rank1 duplicate 幂等，DEVICE_EFFECT coverage 仍只有 `{0,1}`，rank2/3 共 16384 B quarantine，全部 32768 B 在 ledger CAS 前仍计费。
- 直接测试事实：现有 UT 固定 handle timeout/cleanup/close、wire header/sequence/bounds/truncation 与 reply/reaper exactly-once；当前没有 append/fsync/ACK crash window、torn record、duplicate/conflict、stale supervisor、split brain、exact-rank durable aggregate、ENOSPC或真机 late-effect 测试。
- ISA知识地图：无新增 ISA 指令、Tile、layout 或 memory-location 语义；新增 distributed terminal receipt 与 supervisor replay 条目，补齐 runtime terminal evidence 到 Artifact recovery ledger 的持久化桥梁。
- 新知识债：receipt/segment/snapshot codec、durability backend、supervisor registry、device-effect witness、rank aggregator、claim/charge CAS、跨节点 storage 与 fault-at-every-boundary Golden。
- 下一章：**Receipt Log 如何压缩——Snapshot Cut、Rank Frontier 与 Crash-safe Segment Compaction。**


## 第 94 章课程账本增量

- 日期：2026-11-12
- 章节：**Receipt Log 如何压缩：Snapshot Cut、Rank Frontier 与 Crash-safe Segment Compaction**
- 源码基线：PyPTO [`7f56be24`](https://github.com/hw-native-sys/pypto/commit/7f56be2474acc1c4db4034755e5df129a0caf404) 与 simpler [`e151a2d5`](https://github.com/hw-native-sys/simpler/commit/e151a2d5433fbc2acdfd21eca41afe3a7cca07c2)，均为研究时默认分支最新提交。相对课程 93，PyPTO 前进 [7 个提交](https://github.com/hw-native-sys/pypto/compare/cc802e9b84d428351f7693bf813d4c4b97f4994a...7f56be2474acc1c4db4034755e5df129a0caf404)，simpler 前进 [15 个提交](https://github.com/hw-native-sys/simpler/compare/f65b613004d8c33939b69141d78484076d9232fd...e151a2d5433fbc2acdfd21eca41afe3a7cca07c2)；直接依赖的 distributed handle 与 remote wire 文件未改动。
- 所选仓库：PyPTO（主知识点）+ simpler（紧密执行关系）。PyPTO 给出 terminal publication、bounded frame 与引用释放边界；simpler 的 `FrameHeader/CompletionPayload` 给出 session/worker/sequence source identity，使 rank frontier 不会跨 session 错并。
- 课程位置：`COMPLETION → DistributedRunHandle terminal → TerminalReceiptV1 → sealed segment → rank-frontier snapshot → CURRENT publish → reader-safe segment GC → takeover/claim CAS`。
- 新覆盖文件与符号：
  - PyPTO `python/pypto/runtime/distributed_runner.py`：`DistributedRunHandle.result`、`_retire_dispatch_handle`、`submit`、bounded frame drain
  - PyPTO `tests/ut/runtime/test_distributed_worker.py`：terminal/frame retirement、timeout ownership、third-submit drain、cached error、close drain
  - simpler `remote_wire.h/.cpp`：`FrameHeader/CompletionPayload/encode_frame/decode_frame/encode_completion/decode_completion`
  - simpler `test_remote_wire.cpp`：frame identity、strict bounds/truncation 与 completion sequence matching
  - 直接相关历史实现：simpler PR [#1008](https://github.com/hw-native-sys/simpler/pull/1008) 的 transport-neutral canonical wire codec
- 当前实现边界：PyPTO/simpler 没有 `TerminalReceiptV1`、receipt segment、`ReceiptSnapshotV1`、manifest/`CURRENT`、rank frontier、compactor lease、reader pin、device-effect witness、rank aggregator 或 claim/charge CAS；本文是建议协议。
- 新确认不变量：
  1. cut 按 claim/supervisor/session/rank identity 维护 contiguous vector frontier，`max(sequence)` 不能跨 gap、rank 或 session。
  2. snapshot 必须与全量日志重放语义等价，并持久化 expected rank-set digest、live gap/conflict/quarantine/claim/charge。
  3. snapshot/manifest durable 后仍须原子发布并持久化 `CURRENT`；它是逻辑提交点，segment unlink 是其后的可重试 GC。
  4. 只有 segment 每条记录都被 frontier 覆盖、无 unresolved dependency 且 reader 已离开旧 generation，才可整段删除。
  5. straddling segment 要么保留，要么先将 survivor 写入新 sealed segment、校验并发布下一代 manifest，禁止原地删记录。
- 具体演算：expected ranks `{0,1,2,3}`，`S17` 全部被 `F={0:45,1:42,2:53,3:34}` 覆盖；`S18` 含 rank2 sequence 55 而 54 缺失，故不能删除。可保留 `S18`，或把 55 等 survivor copy 到新段后再发布/GC。
- 直接测试事实：现有 UT 证明 handle terminal/frame/timeout/close ownership和 wire session/worker/sequence strict matching；当前没有 snapshot/manifest/CURRENT、fsync/rename/unlink crash window、ENOSPC、双 compactor、reader pin、跨节点共享存储或真机 late-effect 测试。
- ISA知识地图：无新增 ISA 指令、Tile、layout 或 memory-location 语义；新增 receipt snapshot/rank frontier/segment GC，补齐 distributed terminal evidence 的长期存储生命周期。
- 新知识债：receipt/snapshot/manifest canonical codec、durability backend、generation lease、reader pin registry、device-effect witness、rank aggregator、claim/charge CAS 与 fault-at-every-boundary Golden。
- 下一章：**Compactor 如何取得唯一租约——Generation CAS、Reader Pin 与双 Supervisor 抢占。**


## 第 95 章课程账本增量

- 日期：2026-11-13
- 章节：**Compactor 如何取得唯一租约：Generation CAS、Reader Pin 与双 Supervisor 抢占**
- 源码基线：PyPTO [`e35f3687`](https://github.com/hw-native-sys/pypto/commit/e35f3687af69f6acdea7d15e199df601f05ba007)，为研究时默认分支最新提交；相对课程 94 前进 [5 个提交](https://github.com/hw-native-sys/pypto/compare/7f56be2474acc1c4db4034755e5df129a0caf404...e35f3687af69f6acdea7d15e199df601f05ba007)，直接依赖的 Artifact Store、persistent JIT、ArtifactRuntime、文档与 UT 未改动。
- 所选仓库：仅 PyPTO。当前 `ArtifactStore → ArtifactHandle → ArtifactRuntime` 已闭合 writer serialization、path ownership 与 reader lifetime 证据，无需引入第二仓。
- 课程位置：`receipt vector frontier → snapshot/manifest → generation lease CAS → CURRENT publish → reader pin drain → fenced segment GC → delete reconcile`。
- 新覆盖文件与符号：
  - `python/pypto/_fslock.py`：`file_lock` 的 POSIX advisory lock、dead-process release 与 cooperating-writer 边界
  - `python/pypto/jit/artifact_cache.py`：`ArtifactStore.lookup/get_or_build/_get_or_build/_publish`、`ArtifactHandle`、no-replace publication 与 concurrent deletion unsupported
  - `python/pypto/jit/_persistent.py`：`resolve_persistent`、`owner._artifact_objects` 的 restored object lifetime
  - `python/pypto/runtime/_artifact_runtime.py`：`ArtifactRuntime.load/handle/directory/_chips`、`bind_artifact/_attach/restore_artifact` 的 path/native owner lifetime
  - `docs/en/dev/09-artifact-store.md`、PR [#2723](https://github.com/hw-native-sys/pypto/pull/2723)：offline-only cleanup、reader path validity 与 no cleanup/eviction API
  - `tests/ut/jit/test_artifact_cache.py`：same-key thread/process dedupe、different-key concurrency、dead-process lock release、fresh publish private retention
- 当前实现边界：PyPTO 没有 receipt/snapshot/manifest/`CURRENT`、online GC、generation lease、reader pin、CAS/durability backend、session epoch fence 或双 Supervisor takeover；本文为基于现有 immutable publication 与 runtime path lifetime 的建议协议。
- 新确认不变量：
  1. per-key `flock` 只消除同 key publication 竞争，不提供 manifest generation 的唯一 compactor authority。
  2. TTL 过期只允许发起 takeover；CAS 必须单调推进 `lease_revision/owner_epoch`，所有 publish/unlink 携 fencing token，旧 token 的副作用必须被拒绝。
  3. reader 先读 `CURRENT=G`、注册 `Pin(G)`、再读 `CURRENT`；若已越代则释放并重试，禁止在 handle 暴露后补 pin。
  4. stale pin 只表示 suspect；必须由 terminal certificate、session/worker epoch fence 或 quarantine 收束，不能按心跳超时直接 GC。
  5. 删除需同时满足 `CURRENT>G ∧ covered ∧ no-unresolved ∧ ActivePins(G)=∅ ∧ token.epoch=current owner_epoch`。
- 具体演算：A 以 lease rev40→41/epoch5 构建 G13 后失联；B takeover 到 rev42/epoch6，A 的迟到 publish/unlink 被 fence。B 发布 `CURRENT=G13` 后，R1 仍 Pin(G12)，故 fully covered 的 S17 也不能删；R1 terminal release 后才 fenced delete，含 gap survivor 的 S18 仍保留或先 rewrite。
- 直接测试事实：现有 UT 证明 4 thread 同 key为1 PUBLISHED+3 HIT、3 spawn process 为1 PUBLISHED+2 HIT、dead process 释放同 inode lock、不同 key 可并发且 fresh PUBLISHED 保留 private path；当前没有双 compactor CAS、late token、pin/revalidate、CURRENT/crash、跨节点存储或 NPU native-user deletion test。
- ISA 知识地图：无新增 ISA 指令、Tile、layout 或 memory-location 语义；新增 Host Artifact compactor authority 与 reader generation pin，补齐 snapshot cutover 到 physical GC 的并发所有权。
- 新知识债：lease/pin canonical codec、CAS/durability backend、pin batching/renew/release journal、session epoch fence、orphan inventory、NFS/object-store adapter、双 Supervisor deterministic race 与 fault-at-every-boundary Golden。
- 下一章：**`CURRENT` 已切换但 unlink 崩溃怎么办——Delete Intent、Physical Census 与幂等 Reconcile。**

## 第 96 章课程账本增量

- 日期：2026-11-14
- 章节：**CURRENT 已切换但 unlink 崩溃怎么办：Delete Intent、Physical Census 与幂等 Reconcile**
- 源码基线：PyPTO [`d0127ff7`](https://github.com/hw-native-sys/pypto/commit/d0127ff79cc0e829e420cd01ffded5f4084cdadb)，为研究时默认分支最新提交；相对课程 95 前进 [6 个提交](https://github.com/hw-native-sys/pypto/compare/e35f3687af69f6acdea7d15e199df601f05ba007...d0127ff79cc0e829e420cd01ffded5f4084cdadb)，未改动本文直接依赖的 Artifact Store、persistent JIT、runtime adapter、文档或 UT。
- 所选仓库：仅 PyPTO。共享 receipt generation 的授权、路径持有、publication 原子边界与恢复缺口可在一个仓内闭合。
- 课程位置：`receipt frontier → snapshot/CURRENT → generation lease + Reader Pin → DeleteIntent → tombstone → PhysicalCensus → ledger CAS`。
- 新覆盖文件与符号：`python/pypto/jit/artifact_cache.py` 的 `ArtifactStore._slot/lookup/_publish` 与 `ArtifactBuild` retention；`python/pypto/jit/_artifact_manifest.py` 的 full inventory；`python/pypto/jit/_persistent.py` 的 `resolve_persistent/owner._artifact_objects`；`python/pypto/runtime/_artifact_runtime.py` 的 `ArtifactRuntime/bind_artifact/restore_artifact/load`；Artifact Store 文档、PR #2692、RFC #2653 与直接 UT。
- 新确认不变量：logical retirement、physical purge、capacity accounting 分离；intent 先于 effect；rename 不替代 pin；absence 必须与稳定 identity、当前 fence、新鲜 census join；同一 `intent_id` 只能结算一次。
- 与课程 83 的差异：课程 83 的对象是单个 private artifact；本章对象是由 `CURRENT` 选择、frontier 覆盖、Reader Pin 保护、双 Supervisor 竞争的共享 receipt generation。
- 测试事实：现有 UT 证明 no-replace publish、copy corruption fail-closed、invalid slot 不在线修复、private retention、3 进程同 key 去重、dead process 释放 flock、rename 后 parent sync 失败时双份有效；没有 online deletion、tombstone/census/ledger 或 process-kill 测试。
- ISA 知识地图：无新增 ISA 指令、Tile、layout 或 memory-location 语义；更新 Host Artifact lifecycle/eviction 条目，补齐共享 generation 的 crash-safe physical deletion 与 capacity accounting 边界。
- 新知识债：DeleteIntent codec、tombstone namespace、census revision、fenced purge、ledger CAS、跨节点 backend、native terminal witness 与 fault-at-every-boundary Golden。
- 下一章：**Grouped A5 VF 的 helper artifact 如何真正执行——`PTOCodegenBundle`、Group Packaging 与 AIV Runtime。**

## 第 97 章课程账本增量

- 日期：2026-11-15
- 章节：**Grouped A5 VF helper 怎样只进入 AIV：PTOCodegenBundle、entry_helpers 与独立链接**
- 源码基线：PyPTO [`d0127ff7`](https://github.com/hw-native-sys/pypto/commit/d0127ff79cc0e829e420cd01ffded5f4084cdadb)，PTOAS [`e26c3f2`](https://github.com/hw-native-sys/PTOAS/commit/e26c3f2af0517a37b71319e2b86ba452eeeecc3a)；直接功能合入为 PyPTO [PR #3416](https://github.com/hw-native-sys/pypto/pull/3416) / [`afa2f835`](https://github.com/hw-native-sys/pypto/commit/afa2f8358aac63727e74ca4ebb8f8e3861a1b921)。
- 所选仓库：PyPTO 为主，PTOAS 为紧密下游。PyPTO 负责 helper capture、entry ownership、artifact/config 与 runtime link；PTOAS 负责 A5 VMI→VPTO/LLVM lowering 与 sync/barrier pipeline。
- 课程位置：`reg_scope → PTOCodegenBundle(VFHelper, entry_helpers) → schema-v4 manifest/per-entry vpto_sources → PTOAS LLVM → Bisheng helper.o → AIV ELF → ChipWorker.run`。
- 新覆盖文件：PyPTO `pto_codegen.h/.cpp`、`vf_codegen.cpp`、`pto_backend.py`、`kernel_compiler.py`、`device_runner.py`、`worker.py`、`03-vpto-vf-integration.md`、`test_reg_bundle.py`、`test_mixed_reg_onboard.py`；PTOAS `ptoas.cpp`、`driver.cpp`、`vmi_ptoas_cli_pipeline.pto`、`vecscope_membar_all.pto`。
- 新覆盖符号/产物：`VFHelper`、`PTOCodegenBundle`、`GenerateBundle`、`RecordEntryHelperUse`、`_CodegenUnit.entry_helpers`、`_emit_unit`、`vpto_sources`、`_compile_vpto_helpers`、helper PTO/LLVM/object、AIV ELF、`CoreCallable/ChipCallable/ChipWorker`。
- 新确认不变量：helper 必须归属真实 callable entry，empty 与 missing 不等价；mixed `1 AIC + 1 AIV` 中 AIC helper 集为空、AIV 链入全部归属 helper；helper 只借用 planner 静态 local UB，不拥有 allocation；PTOAS/Bisheng/link 错误必须在 runtime registration 前 fail closed；helper 内容/工具版本进入缓存 identity。
- 具体演算：`[32,32] BF16 = 1024 elements = 2048 B`；single AIV helper 处理前 64 elements/128 B；dual AIV 两个 helper 分别处理 `[0,64)` double 与 `[64,128)` square，二者均归 AIV entry，完整 1024 elements 逐元素验证。
- 直接测试事实：bundle ownership/determinism/reset isolation、schema-v4 metadata、PTOAS version gate、parameter-backed rejection；PTOAS lit 验证 VMI→VPTO strict/fast lowering 与 vecscope barrier；mixed ST 验证 AIC/AIV config、helper compile 参数、ELF symbol/relocation、cold/warm cache、helper-only AIV invalidation与完整输出。PR #3416 记录 focused UT 377 passed，Ascend 950DT single/dual case 通过并完成 64 次 1024-element exact comparison，但未宣称全量 suite 全绿。
- ISA 知识地图：新增 grouped A5 VF helper ownership/link 条目；没有新增 PTO ISA 指令语义，补齐 register/VMI helper 从 local UB borrow 到 AIV executable 的全栈边界。
- 新知识债：direct FIFO/dynamic capture ownership、adapter effect/sync 证明、ABI/schema 版本矩阵、overlap/underclaim/异常负向测试、cold compile/link/ELF size/barrier benchmark。
- 下一章：**Grouped A5 VF adapter ABI——`parameter_indices`、`capture_byte_offsets`、`parameter_effects` 与 PTOAS sync 如何组成可验证调用契约**；随后追加课程 92–98 七章知识图谱回顾。



## 第 98 章课程账本增量

- 日期：2026-11-16
- 章节：**一个 UB base 怎样同时保真地址与同步：Grouped A5 VF adapter ABI**
- 源码基线：PyPTO [`d0127ff7`](https://github.com/hw-native-sys/pypto/commit/d0127ff79cc0e829e420cd01ffded5f4084cdadb) 与 PTOAS [`e26c3f2`](https://github.com/hw-native-sys/PTOAS/commit/e26c3f2af0517a37b71319e2b86ba452eeeecc3a)，均与课程 97 相同且为研究时默认分支最新提交；直接 grouped execution 合入仍为 PyPTO [PR #3416](https://github.com/hw-native-sys/pypto/pull/3416) / [`afa2f835`](https://github.com/hw-native-sys/pypto/commit/afa2f8358aac63727e74ca4ebb8f8e3861a1b921)。
- 所选仓库：PyPTO 为主，PTOAS 为紧密下游。PyPTO 定义 capture root、adapter/helper ABI、manifest 与真实 alias ST；PTOAS 消费 caller effect 生成跨 pipe event，并消费 helper UB footprint 生成 vecscope membar。
- 课程位置：`planned local UB Tile → VFOperands/root/effect → Tile adapter → parameter_indices/capture_byte_offsets → VPTO helper → caller InsertSync + helper membar → AIV ELF`。
- 新覆盖文件与符号：PyPTO `pto_codegen.h`、`vf_codegen.cpp`、`pto_backend.py`、`test_reg_bundle.py`、`test_alias_helper_sync.py`；`VFOperands`、`EmitVFHelperCall`、`EmitVFAdapter`、`VFHelper.parameter_indices/capture_byte_offsets/parameter_effects`。PTOAS `PTOIRTranslator::UpdateHelperCallInfo`、`ptodsl_tileop_effect_autosync.pto`、`insert_sync_tile_native_args.pto` 与 vecscope membar contract。
- 新确认不变量：
  1. caller Tile identity/effect 与 helper pointer/offset 是互补表示；前者证明外部 MTE↔Vector ordering，后者证明内部 UB overlap。
  2. `parameter_indices` 映射 helper 参数到 caller 参数；`capture_byte_offsets` 映射 caller capture 到最小 static UB origin。physical MemRef byte offset 与 logical TileView origin 只各应用一次。
  3. masked/partial store 累积为 `readwrite`；caller whole-Tile effect 保守但不低报，helper static footprint 再恢复 overlap/disjoint 精度。
  4. caller event 与 helper membar 不可互相替代；parameter-backed/FIFO/dynamic physical capture 在当前 owner/lifetime 证明不足时 fail closed。
- 具体演算：FP32 `[1,128]` UB allocation 的两个 64-element view，origins 0/128 B；helper 以 `parameter_indices=[0]` 取一个 base，`capture_byte_offsets=[0,128]` 重建第二地址，effects 为 `[readwrite,read]`。两 footprint 重叠 128 B，内部插 `VST_VLD`；offset=64 elements 时不交叠，内部 barrier 为零，而 caller 跨 pipe event 可因 whole-Tile effect 保留。
- 直接测试事实：UT 覆盖 base反向选择、view-origin单次应用、alias effect、offset 0/32/64、mixed dtype、dynamic address rejection、manifest与PTOAS版本门；A5 ST 对 WR/RW/WW×offset 0/32/64/128 检查 LLVM/object/ELF barrier，并定义 120 次带 guard 的 exact comparison；PTOAS lit 固定 MTE2→V、V→MTE3 与 PIPE_M→PIPE_V。
- ISA 知识地图：新增 grouped A5 VF adapter ABI/双层同步条目；没有新增 PTO ISA 指令语义，补齐 Tile ownership 到 borrowed UB pointer、跨 pipe event 与内部 membar 的连接。
- 新知识债：effect-underclaim verifier、dynamic/FIFO owner、跨 helper alias、异常路径、版本矩阵，以及 compile/link/ELF/event/membar/dual-lane性能测量。
- 下一章：**Grouped A5 VF hardware loop——loop-carried register/mask、动态 view origin 与跨迭代 UB hazard。**

## 第十四次七章知识图谱回顾（课程 92–98）

- 92–94：distributed handle/remote completion 经 terminal receipt、durable log、rank frontier 与 snapshot，形成可接管的 terminal evidence。
- 95–96：generation lease、Reader Pin、Delete Intent 与 Physical Census 把逻辑 retirement、物理 deletion 与 capacity release 分成三个 fenced 提交点。
- 97：`entry_helpers → per-entry vpto_sources` 把 helper artifact 精确归属到 AIV entry，empty 与 missing 不等价。
- 98：`Tile effect + UB base/offset` 把独立 helper 的调用契约闭合为 caller InsertSync 与 helper membar 两层证明。
- 共同主线：稳定 identity 决定“是谁”，ownership/lifetime 决定“谁能用/删”，effect/terminal evidence 决定“何时可继续”；任何一层缺失都必须 fail closed。
- 路线调整：Host Artifact recovery 保留为知识债，近期先完成已合入 grouped A5 VF 的 loop/dynamic-view/sync 边界，再评估 dynamic/FIFO capture。


## 第 99 章课程账本增量

- 日期：2026-11-17
- 章节：**Grouped A5 VF hardware loop：跨迭代寄存器状态与 UB membar**
- 源码基线：PyPTO [`442b793f`](https://github.com/hw-native-sys/pypto/commit/442b793f38ab7ff43ab6304d6bc34fb001841f81) 与 PTOAS [`5089169d`](https://github.com/hw-native-sys/PTOAS/commit/5089169d517c921842e644a0d5ec09921c6351ab)，均为研究时默认分支最新提交；相对课程 98 分别前进 [13](https://github.com/hw-native-sys/pypto/compare/d0127ff79cc0e829e420cd01ffded5f4084cdadb...442b793f38ab7ff43ab6304d6bc34fb001841f81) 与 [9](https://github.com/hw-native-sys/PTOAS/compare/e26c3f2af0517a37b71319e2b86ba452eeeecc3a...5089169d517c921842e644a0d5ec09921c6351ab) 个提交。直接动态循环历史合入为 PyPTO PR [#3253](https://github.com/hw-native-sys/pypto/pull/3253)，当前 Reg/Mask carry 是 grouped VF 后续实现边界。
- 所选仓库：PyPTO 为主，PTOAS 为紧密下游。PyPTO 定义 hardware-loop 形状、capture 与 SSA carry；PTOAS 消费 `scf.for`、VMI footprint 和 value relay，决定 loop-latch membar。
- 课程位置：`pl.hardware_loop → ForStmt Require → VF helper scf.for iter_args/yield → VMI load/compute/store → PTOAS loop-carried dependence → no barrier / typed membar`。
- 新覆盖文件与符号：
  - PyPTO `dsl_api.py`、`verify_hardware_loop_contract.cpp`、`hardware_loop_analysis.cpp`、`vf_codegen.cpp`、`pto_control_flow_codegen.cpp`、`05_register_add_mul.py`
  - PyPTO `test_reg_bundle.py`：Reg/Mask carry、scalar carry rejection、dynamic view origin、dynamic stop/nesting
  - PTOAS `PTONarrowVPTOLoopCounters.cpp`、`VecScopeMemBarAnalysis.cpp`、loop-carried RAW/WAR/WAW、mask footprint 与 dynamic-disjoint lit
- 新确认不变量：
  1. Reg/Mask 以 immutable SSA carry；Tile/UB 以 mutable borrowed reference 存活，二者不能用同一机制解释。
  2. dynamic view origin 是 loop-invariant capture；capture root/owner 不随迭代改变，VMI access offset 可依赖 IV。
  3. footprint 可证明 disjoint才省略 latch barrier；重叠/未知必须保留 typed membar，多个风险共享 cut 可升级 `VV_ALL`。
  4. dynamic stop 不带自动 range guard；`Require`、生成 `scf.for` 与 PTOAS 编译都不是最终硬件指令/真机证书。
- 具体演算：FP32 `[1024]` 拆成 16 个 64-lane chunk，每迭代两次 256 B load + 一次 256 B store，总 UB vector traffic 12288 B；stride=64 时相邻 footprint disjoint，stride=32 时重叠 128 B并需按访问方向插 barrier。
- 直接测试事实：PyPTO compile tests 覆盖 19-trip VecReg/MaskReg carry、scalar reject、1–4 层/dynamic stop、dynamic INDEX/UINT32 view origin；PTOAS lit 固定 RAW+WAW→`VV_ALL`、look-ahead WAR→`VLD_VST`、prefix mask/dynamic chunk disjoint→无 barrier。直接证据止于 PTOAS compilation/FileCheck，示例明确 codegen-only。
- ISA 知识地图：无新增高层 PTO ISA 指令；新增 grouped A5 VF loop 的 VMI/VPTO 执行语义，把 Python loop、SSA register state、UB footprint 与 loop-latch synchronization 串成闭环。
- 新知识债：final instruction audit、dynamic bound guard、Tile carry owner/alias contract、真机 nested/dynamic/carry Golden、跨 helper alias/异常退出，以及 barrier stall/代码体积/展开对照。
- 下一章：**Grouped A5 VF 的 Reg/Mask layout fixed point——`scf.for iter_args` 如何进入 VMI group-slot allocation。**

## 第 100 章课程账本增量

- 日期：2026-11-18
- 章节：**Reg/Mask carry 如何穿过 VMI：循环 layout fixed point 与 group-slot 物理化**
- 源码基线：PyPTO [`1c445b337e5a`](https://github.com/hw-native-sys/pypto/commit/1c445b337e5af267fd8966fbf4480ed5501932bf) 与 PTOAS [`6c8f9e845496`](https://github.com/hw-native-sys/PTOAS/commit/6c8f9e845496adda51d7e5642caeb58006186742)，均为研究时默认分支最新提交；相对课程 99 分别前进 [8](https://github.com/hw-native-sys/pypto/compare/442b793f38ab7ff43ab6304d6bc34fb001841f81...1c445b337e5af267fd8966fbf4480ed5501932bf) 与 [4](https://github.com/hw-native-sys/PTOAS/compare/5089169d517c921842e644a0d5ec09921c6351ab...6c8f9e845496adda51d7e5642caeb58006186742) 个提交。直接相关 cost-driven planner 合入提交为 PTOAS [`b8fa2e93b5dd`](https://github.com/hw-native-sys/PTOAS/commit/b8fa2e93b5dde141d5f58ac6d83928699e9dbd79)。
- 所选仓库：PyPTO 作为上游边界，PTOAS 为本章主仓。PyPTO 证明 carry 的逻辑类型和 SSA 形状；PTOAS 决定 control-flow equality、layout relation 与 1:N physicalization。
- 课程位置：`pl.hardware_loop(init_values) → VMI scf.for → structural equality → costed layout plan → assigned VMI types → VPTO carriers → backend allocator（待下章）`。
- 新覆盖文件与符号：
  - PyPTO `vf_codegen.cpp`、`pto_control_flow_codegen.cpp`、`test_reg_bundle.py`
  - PTOAS `VMIControlFlowSupport::addForConstraints`、`VMILayoutPlanner`、`VMILayoutStructuralEdgeProvider`、`VMIToVPTODataLayoutInternals.cpp`
  - PTOAS group-slot loop lit 与 DSL-ST numerical Golden
- 新确认不变量：
  1. `scf.for` init、region iter_arg、yield operand、result 是硬 layout equality；zero-trip 单独要求 result 可直接承接 init。
  2. `group_slots<G,K,LS>` 只有映射 lane 有语义，physical carrier 数为 `ceil(G/K)`；padding lane 不能被普通 dense consumer 隐式读取。
  3. assignment 选择逻辑-物理映射，1:N conversion 改写 VPTO SSA arity；actual register numbering/spill 属于更低后端。
  4. 不支持 group-slot 的 consumer 必须显式 group broadcast/materialization 或诊断，不能静默 reinterpret。
- 具体演算：8×16 FP32 UB source 每迭代物理化为两个 `64xf32` carrier，经两次 `vcgadd` 与 `PAT_VL8` 合并；8 个 reduction 结果和 accumulator 使用 `group_slots<8,8>`，循环只 carry 一个 `64xf32` carrier。两次迭代得到 `out[r]=init[r]+2×Σ_c src[r,c]`。
- 直接测试事实：assignment-only FileCheck 固定五个 accumulator SSA 端点同为 `group_slots<8,8>`；assignment+VMI-to-VPTO 固定单-carrier loop、双-carrier source 与 `PAT_VL8`；DSL-ST 以 `atol=rtol=1e-4` 比较 8 个 FP32 输出。未覆盖 zero/dynamic trip、Mask carry、partial packet、`LS>1`、search-budget failure 与 spill。
- ISA 知识地图：新增 VMI control-flow layout 与 group-slot 物理化；明确“carrier/slot allocation”不等于实际寄存器编号分配。
- 知识债：MaskReg layout/granularity；partial packet 与 stride；layout materialization 的循环权重边界；VPTO scheduler/live range；backend register allocation、spill/reload、真机性能与最终指令审计。

### 仓库覆盖矩阵增量

| 仓库 | 本章增量 | 当前覆盖状态 |
| --- | --- | --- |
| hw-native-sys/pto-isa | 无新读取；沿用既有 VPTO/ISA carrier 语义 | ISA 核心地图已较完整；final register/spill 证据待补 |
| hw-native-sys/PTOAS | control-flow equality、cost planner、group-slot assignment、1:N physicalization、lit/DSL-ST | 本章主仓，layout 主链已闭合 |
| hw-native-sys/pypto | Reg/Mask logical carry 与无-layout VMI 输出边界 | 紧密上游，生成边界已闭合 |
| hw-native-sys/simpler | 无新增 | 既有 runtime/task 覆盖保持 |
| hw-native-sys/pypto-lib | 无新增 | 既有 kernel/model/Golden 覆盖保持 |
| hw-native-sys/pypto-serving | 无新增 | 既有 serving/KV/request 覆盖保持 |

- 下一章：**VMI 1:N carrier 的 live range 与实际寄存器分配——从 VPTO SSA 到 spill/reuse 的证据边界。**



## 课程 101 增量（2026-11-19）

- 文章：[VPTO carrier 如何活到后端：live range、rematerialization 与 spill 证据边界]({% post_url 2026-11-19-pto-vpto-live-range-rematerialization-spill-boundary %})。
- 源码基线：PTOAS [`3b344c1277d8`](https://github.com/hw-native-sys/PTOAS/commit/3b344c1277d8b44d04ff9de6dd8325198b83a43c)；相对课程 100 基线前进 8 个提交，直接 scheduler/remat 文件未变，本文补齐既有主线而非源码变更摘要。
- 主知识点：`VPTORegPressureTracker` 以 sched DAG 的 live-in、representative、remaining uses、last use 与 live-out 维护 `current/peak`；A5 `vector=32`、`predicate=7`，`VRegType`/`MaskType` 各贡献 1，`vbitcast/pbitcast` 不重复计数。
- 紧密关联点：rematerialization 按 `schedule → high-pressure analysis → bounded clone → second schedule → commit/rollback` 执行；candidate 必须 cheap、pure、单结果、无 region、dominance 合法且 loop trip count 可知。搜索预算为 16 candidates、depth 2、4 groups/candidate、2 uses/group、96 clones、2048 dynamic micro-ops。
- 具体演算：31 个 `64xi32` 输入 carrier + 2 个索引 carrier 使 vector peak 为 33；两个 candidate/三个 use group 重物化后 vector 为 32，但 predicate 从 6 到 7。最终结果同时满足两类 limit 才提交。
- 已确认边界：PTOAS 这里不编物理寄存器号，不创建 spill buffer，不插 spill/reload。Bisheng auto 比较 scheduler on/off 的 SIMD VF stack bytes 并选较小产物；stack 是风险指标，不能证明具体 SSA value 已 spill，也不保证 ticks 更低。
- 直接测试事实：pressure-set 正例固定 `33→32`、`6→7`；rollback 用例固定无改善 `33→33` 后恢复原 IR；budget 用 48 candidate 触发 16 上限并因最终 33 超限回滚；legality 覆盖 depth、target cost、uncovered use、unknown trip cost；live-through 覆盖跨 `scf.for` region 的 5 个 live-in/live-out；真实工具链脚本验证 on/off/auto stack decision 与 SIM 数值。
- 待验证推断：静态 pressure 下降可能降低 spill 风险，但本章没有 allocator dump、V0/V1 mapping、spill/reload 指令或该合成用例的 ticks，因此不把它写成实际 spill 消除或性能提升。
- 知识债：VPTO→LLVM/hivm emission；Bisheng `VReg number/MaskReg/Stack size` 与 SSA 的可追溯关系；allocator/spill dump；dynamic-trip 替代策略；stack、UB traffic 与 ticks 的相关性。

### ISA 知识地图增量

| 连接 | 本章已确认 | 尚未闭合 |
| --- | --- | --- |
| VPTO carrier → live range | SSA definition/use、live-in/live-out 与 last use 决定活跃集合；多 carrier value 已在 1:N lowering 中拆开计数 | 跨函数 ABI 与真实 kernel 的 carrier-to-VReg mapping |
| live range → static pressure | vector/predicate 独立计数，跨类 release 不能抵消另一个 pressure set | 真实硬件同时活跃寄存器与模型误差 |
| static pressure → remat | 仅 vector peak>32 触发；cheap/pure/已知 trip producer可近用点复制，二次调度验收 | dynamic trip、profile-guided 与更广 op 成本模型 |
| PTOAS → Bisheng | 中层塑造 live range；后端负责实际 allocation/reuse/spill，stack report 仅作 scheduler 选择指标 | 物理编号、spill 位置/指令及可用诊断格式 |

### 仓库覆盖矩阵增量

| 仓库 | 本章增量 | 当前覆盖状态 |
| --- | --- | --- |
| hw-native-sys/pto-isa | 无新增；沿用已建立的 256 B/2048-bit carrier 语义 | ISA 核心语义保持；最终 allocator 非该仓公开职责 |
| hw-native-sys/PTOAS | `VPTOSchedModel`、`VPTORegPressureTracker`、remat candidates/planner/transaction、Bisheng auto 与 5 组测试 | 本章唯一主仓；static pressure/remat 主链闭合 |
| hw-native-sys/pypto | 无新增 | 上一章生成的无物理编号 carrier 作为本章输入 |
| hw-native-sys/simpler | 无新增 | 既有 runtime/task 覆盖保持 |
| hw-native-sys/pypto-lib | 无新增 | 既有 kernel/model/Golden 覆盖保持；后续可选真实 kernel |
| hw-native-sys/pypto-serving | 无新增 | 既有 serving/KV/request 覆盖保持 |

- 下一章：**VPTO emission 到 Bisheng resource report——真实 kernel 的 carrier、VReg/MaskReg 数与 stack 证据链。**

## 课程 102 增量（2026-11-20）

- 文章：[VPTO carrier 到 Bisheng：LLVM/HiVM 发射与资源报告的证据边界]({% post_url 2026-11-20-pto-vpto-llvm-hivm-bisheng-resource-report %})。
- 源码基线：PTOAS [`3ffcf6c7e204`](https://github.com/hw-native-sys/PTOAS/commit/3ffcf6c7e2046641db64be9346d3885ddd6ad701)；相对课程 101 基线前进 [10 个提交](https://github.com/hw-native-sys/PTOAS/compare/3b344c1277d8b44d04ff9de6dd8325198b83a43c...3ffcf6c7e2046641db64be9346d3885ddd6ad701)，直接 emitter/object/Bisheng policy/test 文件未变，最新 Tile conversion saturation 修复与本题无关。
- 所选仓库：仅 hw-native-sys/PTOAS；本章沿上一章明确留下的 backend evidence boundary 深挖，不引入第二仓。
- 课程位置：`VMI 1:N carrier → VPTO scheduling/remat → LLVM/HiVM emission → Bisheng machine scheduling/RA → resource report/object selection → allocator/disassembly Golden（待下章）`。
- 前置依赖：课程 100 的 logical group-slot→physical carrier 映射；课程 101 的 live-in/use/last-use pressure 与 rematerialization transaction。
- 新覆盖文件与符号：
  - `VPTOCANN900LLVMEmitterCommon.cpp::convertVPTOType/VPTOTypeConverter`；`VRegType→LLVM vector`、`MaskType→vector<256xi1>`。
  - `VPTOCANN900LLVMEmitterPipeline.cpp` 与 arithmetic/memory conversion patterns；VPTO op→`llvm.hivm.*`。
  - `ObjectEmission.cpp::emitVPTODeviceObject/compileDeviceLLVMToObject`；LLVM module/bridge link/Bisheng object 生命周期。
  - `BishengScheduler.cpp::StackUsage/readStackUsage/sameFunctions/compareAndSelect/compileWithBishengScheduler`。
  - `arith_select_vpto_llvm.pto`、`pto-bisheng-scheduler-test.cpp`、`check_bisheng_scheduler.py` 与 scheduler framework 设计记录。
- 新确认不变量：
  1. `!pto.vreg<64xf32>` 确定性转换为 `vector<64xf32>`，`!pto.mask<b32>` 转成 `vector<256xi1>`；这保留 lane/payload ABI，不产生物理编号。
  2. LLVM SSA vector count、PTOAS static pressure 与最终 physical VReg count 是不同证据层，不能直接互推。
  3. auto 首次以 Bisheng scheduler on + `--cce-res-usage` 编译 vector target；stack=0 立即保留 on，stack>0 才用同一 LLVM IR 编译 off 临时 object。
  4. `StackUsage` 只保存 `function→stack bytes`；逗号后的 `VReg number/MaskReg(PReg) number` 当前被允许但忽略，不参与决策。
  5. on/off VF 函数集合必须一致；只有 off stack total 严格更小时才复制 off object。相等、更大、格式错、集合不等或报告不可比均保留成功的 on object并告警。
  6. 工具链不支持 report 时先重试 on without report；成功即 fail-visible 保留 on。只有 on 本身失败才恢复性尝试 off；这区分观测能力缺失与编译失败。
  7. object selection 是串行事务：off 使用独立临时 object/log，比较前不能覆盖 on；commit 点是最终路径中的已选 object，而非日志出现。
- 具体演算：`arith_select_vreg` 的两个 `vdups` source和一个 select result都是 `64xf32=256 B` SSA carrier；mask 是 `256xi1=32 B` payload。三个 SSA 不等于三个 physical VReg。真实 #1506 报告示例为 `Stack=128 B, VReg=13, MaskReg=7`；若 on/off stack均128 B则保留on，13/7差异不会影响当前代码。
- 测试事实：codegen lit 固定 vdup/select/vsts 与 vreg/mask LLVM type；32个 fake-compiler scenario 覆盖 zero/smaller/equal/larger、VF去重与集合、格式/溢出、report unsupported、编译失败和显式模式；真实脚本跑off/on/auto并做strict numerical compare及zero/compared/unavailable分支。没有测试提供SSA→machine register mapping或spill/reload反汇编Golden。
- 文档/实验边界：2026-09-20 CANN 9.1.0记录#1506 on/off均128 B，auto编译中位数1.616 s、旧off 1.416 s，ticks差异落在波动内；这是历史特定工具链实验，不是本章复测或普遍收益。
- 待验证推断：stack减少可能降低spill traffic风险，但非零stack不能单独证明vector spill；VReg/MaskReg总数也不能标识SSA value。需要allocator dump、反汇编、版本化schema与同输入配对ticks才能闭环。
- 新知识债：machine live interval/physical register mapping；stack物理地址空间；spill/reload指令与同步；MaskReg字段定义；PTOAS remat×Bisheng mode四象限的配对report/disassembly/traffic/ticks。

### ISA 知识地图增量

| 连接 | 本章已确认 | 尚未闭合 |
| --- | --- | --- |
| VPTO carrier → LLVM type | lane/dtype保留为LLVM vector；mask采用256-bit predicate carrier | 低精度payload与所有instruction constraint的系统覆盖 |
| VPTO op → HiVM | vdup/select/vsts等由conversion patterns生成HiVM call/LLVM op | machine instruction选择、coalescing与临时量 |
| LLVM module → device object | ABI rename、写.ll、可选bridge link、Bisheng编译 | object内machine value与源SSA对应关系 |
| resource log → auto policy | 只解析SIMD VF stack bytes；同VF集合、off严格更小时替换 | VReg/MaskReg稳定schema及多指标决策合理性 |
| resource report → spill/perf | 只能作为风险信号；文档有特定fixture实验 | allocator dump、spill/reload、traffic与跨shape性能因果 |

### 仓库覆盖矩阵增量

| 仓库 | 本章增量 | 当前覆盖状态 |
| --- | --- | --- |
| hw-native-sys/pto-isa | 无新增；沿用256 B carrier与predicate语义 | ISA核心地图保持；机器RA不属于公开ISA规范 |
| hw-native-sys/PTOAS | VPTOTypeConverter、HiVM emission、ObjectEmission、Bisheng stack parser/selection及直接测试 | 本章唯一主仓；编译控制链闭合到resource report |
| hw-native-sys/pypto | 无新增 | 上游生成边界沿用 |
| hw-native-sys/simpler | 无新增 | runtime/task覆盖保持 |
| hw-native-sys/pypto-lib | 无新增 | 后续可选真实kernel fixture，但本章不扩仓 |
| hw-native-sys/pypto-serving | 无新增 | serving/request/KV覆盖保持 |

- 下一章：**Allocator/Disassembly 证据怎样闭环——从 machine VReg 到 spill/reload 与 stack traffic。**

## 课程 103 增量（2026-11-21）

- 文章：[PTOAS 机器级证据边界：ET_REL、Symbol Anchor 与 Spill/Reload Golden]({% post_url 2026-11-21-pto-machine-evidence-et-rel-spill-golden %})。
- 源码基线：PTOAS [`297a791c7c4f`](https://github.com/hw-native-sys/PTOAS/commit/297a791c7c4f632f7c1fc02bf4f777a313b4ea2a)；相对课程 102 基线前进 [4 个提交](https://github.com/hw-native-sys/PTOAS/compare/3ffcf6c7e2046641db64be9346d3885ddd6ad701...297a791c7c4f632f7c1fc02bf4f777a313b4ea2a)。直接相关的 CANN 9.3.0 bridge 修复为 [`15c43c4a0b25`](https://github.com/hw-native-sys/PTOAS/commit/15c43c4a0b25f1307160c1d163d4432bfd9f2c17)，它移除 `llvm-link -S` 并改用 bitcode，说明未版本化文本输出不是稳定证据接口。
- 所选仓库：仅 hw-native-sys/PTOAS；本章继续 backend evidence boundary，不引入第二仓。
- 课程位置：`VMI 1:N carrier → VPTO live range/remat → LLVM/HiVM → Bisheng RA → resource/object → versioned machine evidence → strict SIM/ticks`。
- 新覆盖文件与符号：
  - `ObjectEmission.cpp::compileDeviceLLVMToObject` 与 `--emit-vpto-device-object` 的 ET_REL/Machine 1029/symbol/atomic rename contract。
  - `bisheng_extra_arg_argv.pto` 的 `-mllvm/-Xbisheng/--bisheng-arg/pto.bisheng_args` 逐 token 透传、排序和裸 operand 风险。
  - `arith_select_vpto_llvm.pto` 的两个 `64xf32` source carrier、select result 与 LLVM/HiVM anchor。
  - `check_bisheng_scheduler.py`、device-object readelf integration 与 issue [#1760](https://github.com/hw-native-sys/PTOAS/issues/1760)、[#1726](https://github.com/hw-native-sys/PTOAS/issues/1726)。
- 新确认不变量：
  1. IR/resource/object/runtime 是不同证据层；LLVM vector count、physical VReg count、stack frame、spill event、dynamic traffic 与 ticks 不能互相直接替代。
  2. `ET_REL + Machine 1029 + VF symbol` 只提供机器 object 与函数 anchor，不提供 SSA→physical register 映射。
  3. `stack_bytes / 256` 不是 spill count：frame 可能包含 non-vector local、alignment、split/复用 slot，静态 frame 也不是动态 traffic。
  4. 任何 allocator/disassembly 证据必须绑定 PTOAS/CANN/Bisheng version、完整 argv、LLVM/bitcode digest、object SHA 与 VF symbol。
  5. evidence unavailable 必须显式记录；`DISASSEMBLY_UNAVAILABLE` 不等于零 spill，on/off 必须达到同一 evidence grade 才能比较。
  6. strict SIM functional equality 是资源/性能结论的先决条件；ticks 不可单独定位 spill 因果。
- 具体演算：`arith_select_vreg` 中 `lhs/rhs/chosen` 各为 `64xf32=256 B` SSA carrier；select 前两 source 同时活跃，result 可与死亡 source reuse。报告 `Stack=128 B,VReg=13,MaskReg=7` 不能定位三者、不能推出“半个 VReg spill”，更不能给出动态 bytes。
- 测试事实：device-object 真实工具链测试用 `llvm-readelf` 固定 ET_REL/Machine 1029/symbol；scheduler unit 覆盖 stack parser/选择/失败；真实脚本对 off/on/auto 做 strict SIM 并记录 decision/ticks/compile time；argv lit 只证明 token 到达 command line，不证明 Bisheng 支持某个 debug flag。公开仓没有 allocator dump、SSA→physical map 或稳定反汇编 Golden。
- 规划边界：本文提出 identity manifest、evidence grade 与 `REPORT_UNAVAILABLE / DISASSEMBLY_UNAVAILABLE / SYMBOL_NOT_FOUND / FUNCTIONAL_MISMATCH` taxonomy，均为研究/测试建议，不是当前 PTOAS 公共 API。
- 新知识债：Bisheng/CANN 版本化 disassembler/allocator schema；physical VReg/MaskReg 编号；spill slot address space/opcode；symbol body 切分；dynamic traffic counter；SIM/真机一致性；四象限配对实验。

### ISA 知识地图增量

| 连接 | 本章已确认 | 尚未闭合 |
| --- | --- | --- |
| LLVM/HiVM → machine object | Bisheng 产物可由 ET_REL/Machine 1029/object SHA 定位 | instruction selection、physical VReg 与源 SSA 映射 |
| VF symbol → machine evidence | symbol 是函数 anchor，readelf 可验证符号/重定位 | 稳定 symbol body disassembly 与链接后地址归属 |
| stack/resource → spill | stack bytes 与 VReg/MaskReg total 只作风险信号 | spill/reload opcode、slot/address space 与 value mapping |
| spill → performance | 需 static event、dynamic count、bytes 与 paired ticks 同时成立 | 真机 counter、噪声控制与跨 shape 因果 |

### 仓库覆盖矩阵增量

| 仓库 | 本章增量 | 当前覆盖状态 |
| --- | --- | --- |
| hw-native-sys/pto-isa | 无新增；沿用 256 B VReg carrier 与 UB↔VReg 语义 | ISA 核心地图保持；machine RA 非公开 ISA contract |
| hw-native-sys/PTOAS | device-object identity、symbol anchor、argv pass-through、evidence grade 与直接测试边界 | 本章唯一主仓；公开证据链闭合到 G2/object+resource |
| hw-native-sys/pypto | 无新增 | 上游生成边界沿用 |
| hw-native-sys/simpler | 无新增 | runtime/task 覆盖保持 |
| hw-native-sys/pypto-lib | 无新增 | 后续可选真实 kernel fixture |
| hw-native-sys/pypto-serving | 无新增 | serving/request/KV 覆盖保持 |

- 下一章：**PTOAS rematerialization × Bisheng scheduler 四象限——怎样把 stack、machine evidence 与 ticks 做成配对因果实验。**

## 课程 104 增量（2026-11-22）

- 文章：[PTOAS Rematerialization × Bisheng Scheduler：从 Pressure 到 Stack/Ticks 的四象限归因]({% post_url 2026-11-22-pto-rematerialization-bisheng-four-quadrant %})。
- 源码基线：PTOAS [`297a791c7c4f`](https://github.com/hw-native-sys/PTOAS/commit/297a791c7c4f632f7c1fc02bf4f777a313b4ea2a)，与课程 103 基线相同；本章是对上一章明确知识债的依赖式续讲，不是因源码变化而重访。rematerialization 直接相关合入提交为 [`566d6af8c01`](https://github.com/hw-native-sys/PTOAS/commit/566d6af8c017e7f44402fb2c4e8d204d8f195b9a)，关联 [#1446](https://github.com/hw-native-sys/PTOAS/issues/1446)。
- 所选仓库：仅 hw-native-sys/PTOAS；没有第二仓，避免把真实 kernel 或 serving 问题提前混入后端归因协议。
- 课程位置：`VPTO carrier/live range → scheduler/remat transaction → LLVM/HiVM → Bisheng MISched/RA → object/resource → strict SIM → paired ticks`。
- 新覆盖文件与符号：
  - `tools/ptoas/ptoas.cpp`：`--vpto-scheduler`、`--vpto-scheduler-remat`、`--bisheng-vec-misched` 与 A5 默认策略。
  - `VPTOSchedulerPass.cpp::runFunctionWithRematerialization`、`VPTOSchedulerRematerialization.cpp`、`VPTOSchedulerRematPressure.cpp`：snapshot→clone/rewrite→verify→second schedule→commit/rollback。
  - `ObjectEmission.cpp` 与 `BishengScheduler.cpp::compileWithBishengScheduler`：显式 on/off 与 auto 的 report/selection 不对称。
  - `check_bisheng_scheduler.py`：真实 toolchain 的 off/on/auto、strict CA-model 与 ticks；确认当前脚本硬编码 `--vpto-scheduler-remat=false`。
  - `vpto_scheduler_rematerialization_{pressure_sets,rollback,budget}.pto`：跨 pressure set 验收、无改善回滚与 planner 预算上限。
- 新确认不变量：
  1. 四象限必须固定 `--vpto-scheduler=on`；scheduler off 不等于 remat false，后者只关闭 scheduler 内的可回滚变换。
  2. 实验轴为 `R∈{false,true}` 与 `B∈{off,on}`；`auto` 是基于 stack 的 object 选择策略，不是对称实验单元。
  3. input digest、toolchain、除 R/B 外 argv、shape 与 SIM case 必须相同；每格 object/log/result 独立持有，不可覆盖。
  4. strict SIM functional equality 先于任何性能归因；compile failure、report unavailable、functional mismatch 是分类终态，不得伪装成零或极大 ticks。
  5. remat 主效应需在固定 B 下配对，Bisheng 主效应需在固定 R 下配对；交互为 `(Y11-Y01)-(Y10-Y00)`，只对四格均有效且同 evidence grade 的指标计算。
  6. `pressure_sets` 的 31 个 `64xi32` 输入各为 256 B VReg carrier；测试从 `{vector:33,predicate:6}` 到 `{32,7}`，证明中层合法提交，不证明 stack/spill/ticks。
  7. 显式 Bisheng on/off 当前通常不请求 resource report；auto 在 on stack=0 时短路。缺失的 off stack 不能由 auto sidecar 补造。
  8. stack frame、静态 spill/reload、动态 traffic 与 ticks 是不同证据层；run order 需轮换以避免 cache/负载漂移绑定某格。
- 测试/历史事实：
  - rollback 用例在二次调度成功但 vector peak 33 未下降时要求 `accepted=false`、删除 clones 并恢复顺序。
  - budget 用例从 48 candidates 中最多选择 16、32 clones、64 dynamic micro-ops；最终仍越界时回滚。
  - 当前真实脚本覆盖 Bisheng off/on/auto 与 strict numerical compare，但 remat 固定 false，不是四象限。
  - 历史提交 `566d6af8c01` 在 #1446 E768/K9 TopK 上记录 13281→6412 ticks 及部分 stack 超限失败；因同时改变 VPTO scheduler 且未覆盖固定 scheduler 下四格，只是特定 shape/toolchain 的历史证据。
- 规划边界：observation-only per-cell resource report、四格 manifest、轮换执行与结果 taxonomy 是本章提出的研究/测试协议，不是当前 PTOAS 公共 API。
- 新知识债：显式 on/off 稳定 resource schema；allocator/disassembly；dynamic spill traffic；真机 counter；跨 shape 外部有效性；真实 kernel 四格 artifact identity。

### ISA 知识地图增量

| 连接 | 本章已确认 | 尚未闭合 |
| --- | --- | --- |
| VPTO scheduler → remat | remat 依附 scheduler=on；合法 candidate 仍需二次调度与全 pressure set 验收 | 更广 producer 成本模型、dynamic trip/profile |
| remat → static pressure | clone 靠近 use 缩短 live range；33/6→32/7 展示 vector/predicate 交换 | static 模型与 physical allocation 的误差 |
| static pressure → Bisheng | R 只改中层 IR，B 只改 machine scheduling；必须正交开关 | per-cell allocator interval、physical VReg 与 spill |
| object/resource → strict SIM | object identity 与功能等价是 stack/ticks 比较前置条件 | 稳定 resource/disassembly schema |
| strict SIM → paired performance | 同一重复内配对、轮换 run order，才能估计主效应和交互 | 真机 counters、跨 shape/Tile 泛化 |

### 仓库覆盖矩阵增量

| 仓库 | 本章增量 | 当前覆盖状态 |
| --- | --- | --- |
| hw-native-sys/pto-isa | 无新增；沿用 64xi32=256 B VReg carrier 与 location 语义 | ISA 核心地图保持；machine scheduling/RA 不属公开 ISA contract |
| hw-native-sys/PTOAS | 三组 flags、remat transaction、explicit/auto Bisheng policy、pressure/rollback/budget 与 strict SIM 脚本边界 | 本章唯一主仓；中层→后端四象限归因协议已闭合，四格实测待补 |
| hw-native-sys/pypto | 无新增 | 上游生成边界沿用；下一章可提供固定 VPTO artifact |
| hw-native-sys/simpler | 无新增 | runtime/task 覆盖保持 |
| hw-native-sys/pypto-lib | 无新增 | 真实 kernel/Golden 留待下一章选择 |
| hw-native-sys/pypto-serving | 无新增 | serving/request/KV 覆盖保持，不提前扩展 |

- 下一章：**真实 kernel 的四象限 Artifact Manifest——固定 VPTO input、Bisheng argv、object identity、strict SIM Golden 与轮换 run order。**

## 课程 105 增量（2026-11-23）

- 文章：[PTOAS 四象限 Artifact Manifest：从 Stale Fixture 到 Fail-closed Result Record]({% post_url 2026-11-23-pto-four-cell-artifact-manifest-fail-closed-record %})。
- 源码基线：PTOAS [`297a791c7c4f`](https://github.com/hw-native-sys/PTOAS/commit/297a791c7c4f632f7c1fc02bf4f777a313b4ea2a)，与课程 104 相同；默认分支在本次研究时没有更新。本章沿上一章明确留下的真实 kernel artifact identity 知识债推进，不是源码动态摘要。
- 所选仓库：仅 hw-native-sys/PTOAS；fixture、PTOAS object、strict SIM 与局部 cache manifest 均可在该仓形成直接证据链，无需加入第二仓。
- 课程位置：`live fixture/emitted PTO → canonical argv/toolchain identity → exact fat object → strict SIM/Golden → sealed result → four-cell join（待下章）`。
- 新覆盖文件与符号：
  - `test/vpto/scripts/check_bisheng_scheduler.py::{validate_inputs,compile_sample,validate_sample,main}`：fresh workspace、受控 flags、计时 object、结果写入与失败缺口。
  - `test/vpto/scripts/run_host_vpto_validation.sh::build_one_impl`：第二次 PTOAS 编译、link、host/SIM、Golden 与 `COMPARE_STRICT=1`。
  - `test/dsl-st/legacy_micro_op_dsa_sfu_vmula.py`：迁移后的 1024×f32 `vmula` fixture、GM↔UB 与 16 个逻辑 VReg chunk。
  - `ptodsl/ptodsl/_runtime/cache.py::{NativeBuildArtifacts,write_manifest,is_native_build_current}` 与 `native_build.py::_materialize_native_library`：输入/config digest 的 fail-closed cache reuse，以及并发/持久化边界。
  - `tools/pto-test-opt/pto-bisheng-scheduler-test.cpp`：fake compile 的 decision/report/cleanup 覆盖边界。
- 新确认不变量：
  1. fixture 必须是当前 tree 中可生成/可冻结的 live input；旧路径存在于文档或默认参数不等于 fixture 仍可执行。
  2. 当前默认 `micro-op/dsa-sfu/vmula/kernel.pto` 已被迁移为 DSL ST，`validate_inputs()` 会在真实编译前拒绝旧路径；这是 stale fixture reference，不是数值失败。
  3. `compile_sample()` 的 `timed.fatobj.o` 与 validation runner 重新编译的 `kernel.fatobj.o` 是两个对象；当前没有 digest equality check，所以 compile time 与 ticks/Golden 尚未绑定到同一 artifact。
  4. 可审计 cell 必须满足 `validated_object_digest == built_object_digest == recorded_object_digest`，并绑定 fixture、canonical argv、toolchain、input/Golden、raw log、repetition 与 run-order position。
  5. `COMPILE_FAILED / ARTIFACT_MISMATCH / FUNCTIONAL_MISMATCH / SIM_TIMEOUT / REPORT_UNAVAILABLE / SEALED_VALID` 都是稳定终态；失败不可通过缺行、零值或覆盖旧目录来隐藏。
  6. 同一 cell 的 record 一旦 `PREPARED`，身份字段不可原地变化；重试使用新 `attempt_id`，只有相同 evidence grade 的 sealed cells 才能进入配对差分。
  7. PTODSL cache manifest 证明“内容 + build config 决定 artifact identity”已是当前代码事实，但它不记录最终 object/toolchain/Golden/SIM/run order，不能直接充当实验账本。
- 具体演算：迁移后的 `vmula` 处理 1024 个 `f32`（4096 B），GM→UB 为 32×128 B burst，vecscope 以 `64xf32=256 B` carrier 分成 16 个逻辑 chunk。对 `R1B0`，若归档 object digest 为 `H10` 而 runner 重编译对象为 `H10'≠H10`，即使 strict compare 通过也必须终止为 `ARTIFACT_MISMATCH`。
- 测试/历史事实：真实 scheduler 脚本验证 fresh workspace、flag 控制、非空 object、SIM success、strict compare 与 ticks，但固定 `remat=false`，只跑 off/on/auto；runner 的 legacy 路径会再次编译。fake compiler 测试明确不验证真实 Bisheng 命令/report。2026-10-13 迁移提交报告迁移模块数值回归无失败，但没有同步旧 scheduler fixture 引用。
- 规划边界：`FixtureIdentity/BuildIdentity/ArtifactIdentity/ValidationIdentity` schema、Latin rotation、terminal taxonomy、atomic seal 与 `compile_cell→BuiltArtifact→validate_cell` 接口均为本章提出的实验协议，不是当前 PTOAS 公共 API；本章没有声称完成新的四格实测，也不报告新 stack/ticks 数字。
- 新知识债：live fixture adapter；compile-once/validate-exact-object runner；PTOAS/Bisheng/SIM version codec；fat object canonical digest；atomic manifest seal；失败 taxonomy 直接测试；四格 partial/retry/duplicate/conflict join；resource evidence grade；SIM/真机 artifact parity。

### ISA 知识地图增量

| 连接 | 本章已确认 | 尚未闭合 |
| --- | --- | --- |
| fixture → PTOAS input | legacy `vmula` 已迁入 DSL ST；旧 case path 不再是 live input | 从 DSL emitted PTO 到冻结 artifact 的标准 adapter |
| PTOAS input → object | canonical argv/toolchain/input digest 应决定 cell object；当前只检查非空 | fat object raw/canonical digest、非确定字段与版本 codec |
| object → strict SIM | 当前 runner strict compare 存在，但重新编译后消费第二对象 | compile-once/validate-exact-object、loader 报告实际 digest |
| validation → result | ticks 与 compare 可解析；成功单元写入 `results.json` | terminal failure、原子 seal、中断恢复与冲突检测 |
| result → paired effect | 四格需相同 fixture/身份/evidence grade，run order 应轮换 | 完整 pair join、retry/duplicate 与稳健统计 |

### 仓库覆盖矩阵增量

| 仓库 | 本章增量 | 当前覆盖状态 |
| --- | --- | --- |
| hw-native-sys/pto-isa | 无新增指令语义；沿用 VReg/UB/GM 与 `vmula/vsts` 生命周期 | ISA 核心地图保持；本章补的是 backend artifact 证据身份 |
| hw-native-sys/PTOAS | stale fixture、双编译身份断点、strict SIM、cache manifest 与 fail-closed record 协议 | 本章唯一主仓；四格单元身份契约已闭合，join transaction 待补 |
| hw-native-sys/pypto | 无新增 | 上游生成边界沿用；后续可提供 live emitted PTO adapter |
| hw-native-sys/simpler | 无新增 | runtime/task 覆盖保持 |
| hw-native-sys/pypto-lib | 无新增 | 真实 kernel/Golden 可在 artifact contract 稳定后接入 |
| hw-native-sys/pypto-serving | 无新增 | serving/request/KV 覆盖保持，不提前扩展 |

- 下一章：**Four-cell Join Transaction——完整 pair 提交、partial retry 与 evidence-grade 一致性。**

## 课程 106 增量（2026-11-24）

- 文章：[PTOAS Four-cell Join Transaction：完整对提交、Partial Retry 与冲突封存]({% post_url 2026-11-24-pto-four-cell-join-transaction-retry-conflict %})。
- 源码基线：PTOAS [`72e84642cbfc`](https://github.com/hw-native-sys/PTOAS/commit/72e84642cbfcc303ad06053a3f9ac820d10e13d7)；相对课程 105 基线前进 [14 个提交](https://github.com/hw-native-sys/PTOAS/compare/297a791c7c4f632f7c1fc02bf4f777a313b4ea2a...72e84642cbfcc303ad06053a3f9ac820d10e13d7)。直接研究的 scheduler runner、validation runner、cache 与 native build 四个 blob 未变化；本章是在最新基线上闭合既有 join 知识债，不是仓库动态摘要。
- 所选仓库：仅 `hw-native-sys/PTOAS`；四格 cell、artifact cache、board result fail-closed pattern 与直接测试均在同仓，未引入无因果关系的第二仓。
- 课程位置：`live fixture → per-cell artifact identity → immutable CellAttempt → PairJoin → four-cell RepetitionJoin → paired effect/interaction → statistical seal（待下章）`。
- 新覆盖文件与符号：
  - `test/vpto/scripts/check_bisheng_scheduler.py::{main,validate_sample,compile_sample}`：固定 remat=false、off/on/auto 顺序、只 append 成功 row、逐次覆盖 `results.json` 的恢复边界。
  - `test/vpto/scripts/run_host_vpto_validation.sh`：`set -euo pipefail`、build/link/SIM/Golden/compare 的进程失败传播与“缺 terminal record”差异。
  - `ptodsl/ptodsl/_runtime/cache.py::{NativeBuildArtifacts,write_manifest,is_native_build_current}` 与 `native_build.py::_materialize_native_library`：输入/config digest 的 fail-closed reuse、manifest-last 发布方向，以及无 locking/temp/fallback 的当前并发边界。
  - `.github/scripts/report_a5_board_results.py::{BoardSummary,load_results,render_not_validated}` 与 `report_a5_board_results_test.py`：缺结果不是通过、SKIP/未生成显式可见的仓内模式。
  - `tools/pto-test-opt/pto-bisheng-scheduler-test.cpp`：fake compile 的 duplicate/conflicting report、fallback、失败与 retry 文件清理覆盖，但不验证四格 join。
- 新确认不变量：
  1. cell 成功不等于 repetition 成功；interaction 只能由同 repetition 的四个唯一 winner 计算。
  2. `CellKey` 不含 attempt；每次尝试用 `AttemptKey=CellKey+attempt_id` 不可变持有，重试必须显式 `supersedes_record_digest`。
  3. 同 `AttemptKey` 同 record digest 是幂等 duplicate；同 key 不同 digest 是 `RECORD_CONFLICT`，不得按 mtime 自动选择。
  4. pair 与四格必须满足相同 fixture/toolchain/base argv 和指标所需 evidence grade；`REPORT_UNAVAILABLE` 可保留 raw ticks，但不可参与需要 report 的 effect。
  5. 执行前确定性失败可单 cell retry；SIM/设备执行已经开始后的失败可能改变测量窗口，默认新建 repetition 并按轮换顺序重跑四格。
  6. 统计读取者只消费 sealed join 引用的 raw record digests，不扫描工作目录自行补格。
  7. join 发布的 linearization point 是 conditional/atomic publish，不是最后一个 worker 退出；冲突或未知 schema 必须 fail closed。
- 具体演算：初始 `C00=1010(G2), C10=SIM_TIMEOUT, C01=980(G1), C11=900(G2)` 时为 `JOIN_INCOMPLETE/GRADE_MISMATCH`，不能计算 interaction。完整 G2 重跑得到 `Y00=1010,Y10=930,Y01=970,Y11=900` 后，remat effects 为 `-80/-70`，Bisheng effects 为 `-40/-30`，interaction 为 `+10` ticks；这些是协议演算，不是真机性能结论。
- 测试事实：scheduler fake compiler 覆盖 report parsing、fallback、编译失败与 cleanup；board reporter 单测覆盖 missing TSV fail、失败详情和通知失败隔离；native build 测试覆盖缺失/错误 output fail fast。当前公开代码没有 Four-cell join、supersedes、record conflict、atomic seal、crash replay 或并发 publisher 的直接测试。
- 规划边界：`CellKey/AttemptKey/CellTerminal/PairJoin/RepetitionJoin` schema、revision CAS、临时写+fsync+原子发布、execution-stage full-quartet retry 与 property/crash tests 均为本章提出的协议，不是当前 PTOAS 公共 API。
- 新知识债：join schema/version codec；terminal append；supersedes DAG；evidence-grade lattice；atomic/conditional publish；compile-once/validate-exact-object；四格 fault injection；跨 repetition 稳健统计；SIM/真机 parity。

### ISA 知识地图增量

| 连接 | 本章已确认 | 尚未闭合 |
| --- | --- | --- |
| cell artifact → terminal record | object/Golden/ticks 身份必须先于 join 固定；失败也需 terminal | compile-once exact object 与 loader digest |
| terminal attempts → unique winner | duplicate 幂等、conflict 隔离、retry 需显式 supersedes | schema/version、并发 publisher 与 crash recovery |
| two cells → PairJoin | 固定另一实验轴、同身份/grade 才能 seal effect | grade lattice 与 repair-lane policy |
| four cells → RepetitionJoin | 四个唯一 winner 同 repetition 才能计算 interaction | 原子发布、revision CAS 与直接 fault tests |
| repetition → statistics | 统计只读 sealed join，raw values 可重算 | 稳健估计、异常值、停止规则与真机外部有效性 |

### 仓库覆盖矩阵增量

| 仓库 | 本章增量 | 当前覆盖状态 |
| --- | --- | --- |
| hw-native-sys/pto-isa | 无新增指令；沿用 `vmula` 的 GM/UB/VReg 与 load-compute-store 生命周期 | ISA 核心地图保持；本章补实验 join，不改 ISA 语义 |
| hw-native-sys/PTOAS | success-only result、cache manifest 发布边界、missing-result fail-closed pattern、Four-cell join 协议 | 本章唯一主仓；per-cell identity 已推进到 pair/repetition 事务 |
| hw-native-sys/pypto | 无新增 | 上游 emitted PTO identity 沿用 |
| hw-native-sys/simpler | 无新增 | runtime/task 与恢复边界保持 |
| hw-native-sys/pypto-lib | 无新增 | 真实 kernel/Golden 待 join/statistical seal 稳定后接入 |
| hw-native-sys/pypto-serving | 无新增 | serving/request/KV 不提前扩展 |

- 第 99～105 章知识图谱回顾：`grouped VF hardware loop/membar → VMI loop layout fixed point → VPTO live range/remat → LLVM/HiVM/Bisheng report → ET_REL/spill machine evidence → 四象限 → artifact manifest`；当前路线先完成 join 与统计 seal，再进入真实 kernel/真机扩展。
- 下一章：**Repetition Statistical Seal——配对样本、run-order block、异常值与停止规则怎样不破坏 Four-cell 因果边界。**

## 课程 107 增量（2026-11-25）

- 文章：[PTOAS Repetition Statistical Seal：配对样本、Run-order Block 与停止规则]({% post_url 2026-11-25-pto-repetition-statistical-seal-blocked-pairs %})。
- 源码基线：PTOAS [`b43b44042831`](https://github.com/hw-native-sys/PTOAS/commit/b43b440428318953313ac5903c957755958d5197)；相对课程 106 基线前进 [6 个提交](https://github.com/hw-native-sys/PTOAS/compare/72e84642cbfcc303ad06053a3f9ac820d10e13d7...b43b440428318953313ac5903c957755958d5197)。直接研究的 scheduler runner、validation runner、策略测试和 scheduler framework 文档在该区间没有语义变化；最新 Linx IR、offset 文档和 VMI combine 变更与本章统计边界无直接关系。
- 所选仓库：仅 `hw-native-sys/PTOAS`；采集顺序、fatobj compile timing、SIM tick/Golden、per-mode median 和直接策略测试均在同仓，不引入无因果关系的第二仓。
- 课程位置：`cell artifact identity → immutable CellAttempt → four-cell RepetitionJoin → run-order block → paired effects/interaction → StatisticalSeal → SIM/NPU promotion（待下章）`。
- 新覆盖文件、符号与历史证据：
  - `test/vpto/scripts/check_bisheng_scheduler.py::{parse_args,run_logged,compile_sample,validate_sample,main}`：`1..10` repetitions、固定 `off/on/auto` 次序、success-only append、逐次覆盖 JSON 与 per-mode compile median。
  - `test/vpto/scripts/run_host_vpto_validation.sh`：fatobj 之后的 host/SIM/strict compare 证据链。
  - `docs/designs/vpto-scheduler-framework.md`：#1506 三次中位数、单次 tick 范围、归因限制与代表性性能 gate 规划。
  - `tools/pto-test-opt/pto-bisheng-scheduler-test.cpp`、`test/lit/vpto/bisheng_vec_misched_cli.pto`：决策分支、报告解析、失败恢复、临时文件清理与 CLI contract；历史合入提交 [`63f6aa7c`](https://github.com/hw-native-sys/PTOAS/commit/63f6aa7ca4e48027531f0c6ab5575a44f8178654)。
- 新确认不变量：
  1. `RepetitionJoin` 而非单个 tick/cell median 是最小统计样本；任一格无效，整组不能产生 effect。
  2. 先在 repetition 内计算 `Y10-Y00`、`Y11-Y01`、`Y01-Y00`、`Y11-Y10` 与 `I=Y11-Y10-Y01+Y00`，再跨 repetition 汇总；四个独立 median 会丢失共同噪声和缺格身份。
  3. run-order 必须进入 manifest；四-repetition 位置平衡 block 使四格各占一次第 1～4 位置，但不能替代 toolchain/device/health 同 cohort。
  4. identity、Golden、health gate 失败是 invalid evidence，整组隔离；合法极端观测保留在主分析并做 robust/sensitivity report，不能按结果删单格。
  5. fixed horizon 在运行前声明。任何 sequential stop 都必须预声明 `N_min/N_max`、effect/precision target 与 repeated-look 校正，不能看到显著后才决定停止。
  6. compile time 与 execution ticks 是不同 metric family；auto 的额外 compile 不能与最终 object tick 混成一个 estimator。
  7. seal 必须引用 raw `RepetitionJoin` digest、order block、analysis version、invalid reason 与 stop reason；新增样本产生新 revision，不能原地改写旧 seal。
- 具体演算：一轮 `Y00=1010,Y10=930,Y01=970,Y11=900` ticks，remat effects 为 `-80/-70`，Bisheng effects 为 `-40/-30`，interaction 为 `+10`。五轮 interaction `[10,10,9,8,10]` 的 median 为 10；公共漂移导致的合法慢轮仍保留，simulator restart/Golden fail 则整轮 invalid。公开 #1506 只有 per-mode 三次范围，无法反推 paired four-cell interaction。
- 测试事实与缺口：fake compiler/CLI 测试验证策略和错误路径，真实 runner 验证 object、SIM success、strict compare 与 tick；当前没有四格 join/order、block balance、invalid whole-repetition、valid extreme、stop manifest、atomic seal、crash replay或 SIM/NPU parity 的直接测试。
- 事实/规划边界：当前 main 没有 `StatisticalSeal`、blocked design、paired bootstrap、MAD/outlier taxonomy 或 sequential stop API；本文定义的是由当前采集能力与缺口推导的协议，不是已合入计划。历史三次中位数是指定工具链/fixture 的实验事实，不是通用性能保证。
- 新知识债：`StatisticalSealV1` codec；order-block verifier；paired estimator/CI；invalid taxonomy；analysis revision CAS；采集 crash replay；环境 telemetry；SIM/NPU cohort 与 parity gate。

### ISA 知识地图增量

| 连接 | 本章已确认 | 尚未闭合 |
| --- | --- | --- |
| four-cell join → statistical sample | 完整 `RepetitionJoin` 是最小统计单位；缺格不能跨轮补齐 | schema、codec 与 property test |
| repetition → paired effects | 先求四个 main-effect contrast 和 interaction，再跨轮汇总 | estimator、CI 与 small-N calibration |
| run order → block | 预声明位置平衡 block，factor 与位置不得混同 | generator/verifier 与 crash resume |
| anomaly → inclusion | invalid evidence 整组隔离；valid extreme 保留并做敏感性分析 | health gate、telemetry 与 taxonomy |
| observations → stopping | fixed horizon 最简单；sequential rule 必须预注册并校正 repeated looks | stop manifest、decision gate 与直接测试 |

### 仓库覆盖矩阵增量

| 仓库 | 本章增量 | 当前覆盖状态 |
| --- | --- | --- |
| hw-native-sys/pto-isa | 无新增指令；ISA object/load-compute-store 语义沿用 | 核心 ISA 地图保持；本章不改语义 |
| hw-native-sys/PTOAS | repetition loop、fixed mode order、fatobj timing、SIM tick/Golden、per-mode median；提出 blocked paired StatisticalSeal | 本章唯一主仓；four-cell evidence 已推进到统计终态 |
| hw-native-sys/pypto | 无新增 | 上游 emitted PTO identity 沿用 |
| hw-native-sys/simpler | 无新增 | runtime/task 与恢复边界保持 |
| hw-native-sys/pypto-lib | 无新增 | 真实 kernel 将在 StatisticalSeal 稳定后接入 |
| hw-native-sys/pypto-serving | 无新增 | serving/request/KV 不提前扩展 |

- 下一章：**Real-kernel Evidence Promotion——从 SIM StatisticalSeal 到 NPU cohort、clock/health evidence 与 parity 判定。**

## 课程 108 增量（2026-11-26）

- 文章：[PTO 真实 Kernel 证据提升：从 SIM StatisticalSeal 到 Golden-gated NPU Cohort]({% post_url 2026-11-26-pto-real-kernel-evidence-promotion-npu-cohort %})。
- 源码基线：pypto-lib [`1e801c98d37b`](https://github.com/hw-native-sys/pypto-lib/commit/1e801c98d37b11e11ce21a03f99ffc2abc374d16)；PTOAS [`7cd970b79963`](https://github.com/hw-native-sys/PTOAS/commit/7cd970b79963e051f35f6180b76f0350ffa64695)。PTOAS 相对课程 107 的 scheduler/runner 直接相关文件无语义变化；pypto-lib 是本章真实 kernel、Golden 与 NPU benchmark 的主证据源。
- 所选仓库：主仓 `hw-native-sys/pypto-lib`；关联仓 `hw-native-sys/PTOAS` 仅承接上一章的 SIM StatisticalSeal parent。二者构成“SIM 候选 → 真实设备证据”的直接因果链，没有扩展到 serving。
- 课程位置：`SIM StatisticalSeal → KernelSpec/RunConfig → compile/replay artifact → dedicated correctness dispatch → Golden validation → NPU benchmark → CI evidence gate → proposed NpuCohortSeal`。
- 新覆盖文件与符号：
  - `golden/runner.py::{RunResult,_run_pipeline,_benchmark_and_report}`：ABI 校验、host Golden、correctness dispatch、validation 先于 benchmark、raw rank samples。
  - `golden/spec.py::TensorSpec` 与 `golden/validation.py::{validate_golden,ratio_allclose}`：shape/dtype/direction/resident ownership 与数值 contract。
  - `.github/scripts/ci_perf.py::{make_capture,benchmark_payload,effective_us}`：correctness、round/warmup、flattened/unstable/all-zero、rank completeness 的 fail-closed gate。
  - `models/qwen3_8_27b/{out_proj.py,a8w8_linear.py}`：`[512,6144]int8 × [5120,6144]int8 → [512,5120]bf16`、`128×128×512` tile、patch grouping、双 accumulator。
  - `tests/golden/test_runner.py`：validation-before-benchmark mutation、device error propagation、missing STRACE 降级边界、raw per-rank sample 完整性。
- 新确认不变量：
  1. SIM tick 与 NPU `effective_us` 属于不同 metric family，不能直接换算 speedup；可提升的是语义身份和实验协议。
  2. dedicated correctness dispatch 与 Golden validation 必须先于 benchmark；Golden 未通过时没有有效性能证据。
  3. benchmark 的有效性不仅需要数值，还需要固定 timing schema、round/warmup、完整 rank set、非 flattened、非 unstable、非 all-zero device span。
  4. `effective_us` 是 post-graph-build orchestration/scheduler span 的并集，不等同 CLI wall time 或单条硬件指令时长。
  5. multi-card 当前 `min(per-rank median)` 是聚合策略，不自动代表 barrier/服务 critical path；聚合策略必须进入 seal。
  6. semantic parity 要求同 KernelSpec、shape/dtype、input/golden/comparator、artifact/toolchain 身份；不是 SIM/NPU 数值相等。
  7. performance effect 只能在同一 NPU health cohort 内由 baseline/candidate 配对估计；clock/temperature/ECC/reset/firmware 不同则 cohort invalid。
- 具体演算：Qwen3.8-27B out projection 有 20 个 SPMD patch block、每 block 12 个 K chunk；逻辑约 16.1B MAC。patch grouping 的 int8 operand 逻辑读取约 94.4 MB，相比 160 个独立 output tile 的 251.7 MB 约减少 2.67×；这是源码结构推导，不是 HBM 实测。
- 测试/事实边界：直接测试证明 validation 顺序、错误传播与 raw samples；当前公开 CI 没有 clock/temperature/ECC/reset 前后快照、artifact/source/input digest、SIM parent seal 或 multi-card critical-path 直接测试。`compile-runtime-workflow.md` 把 benchmark 写在 validation 前，和当前代码/测试不一致，以已合入代码与直接测试为准。
- 规划边界：`NpuCohortSeal`、health before/after、parent seal digest 与 cohort threshold 是本章提出的证据协议，不是当前仓库 API；公开材料不能确认目标机型的具体 telemetry API/阈值。
- 新知识债：设备 health/clock/firmware schema；artifact/input/golden digest；cohort 阈值；AB/BA 轮换；温频漂移检测；multi-card fastest/slowest/barrier 聚合语义；文档顺序修正。

### ISA 知识地图增量

| 连接 | 本章已确认 | 尚未闭合 |
| --- | --- | --- |
| SIM seal → NPU semantic parity | 同 kernel/spec/input/golden/comparator/artifact 身份；不比较 tick 与 µs 数值 | parent digest、artifact canonical digest、SIM/NPU loader identity |
| TensorSpec → device buffers | direction/resident placement 决定上传、持有、readback；纯 output 不上传 | 跨 runtime 的 buffer address/placement telemetry |
| correctness → benchmark | dedicated dispatch 先验证，成功后才 warmup/timed rounds | measured dispatch 逐轮 output/state sampling |
| raw samples → CI metric | rounds/ranks/schema 完整且非 flattened/unstable/all-zero 才产生指标 | clock/temperature/ECC/reset/firmware health gate |
| rank metric → performance claim | 聚合策略决定结论范围；min rank median 不等同 critical path | barrier completion 与服务端到端关联 |

### 仓库覆盖矩阵增量

| 仓库 | 本章增量 | 当前覆盖状态 |
| --- | --- | --- |
| hw-native-sys/pto-isa | 无新增指令；沿用 Tile/GM/片上 buffer 与 load-compute-store 语义 | ISA 核心地图保持；本章补真实设备证据提升 |
| hw-native-sys/PTOAS | 承接课程 107 StatisticalSeal；最新相关 runner 无语义变化 | 关联仓；SIM parent evidence 已闭合到统计 seal |
| hw-native-sys/pypto | 无新增 | Python/IR 生成边界沿用 |
| hw-native-sys/simpler | runtime benchmark 的执行域由 pypto-lib 观察，未扩展 simpler 源码 | task/runtime 内部计时与 telemetry 仍待专题 |
| hw-native-sys/pypto-lib | Golden-gated runner、TensorSpec、validation、BenchmarkStats、CI evidence gate、Qwen3.8-27B out_proj | 本章主仓；真实 kernel 语义到 NPU raw samples 已闭合，health cohort 待补 |
| hw-native-sys/pypto-serving | 无新增 | serving/request/KV 不提前扩展 |

- 下一章：**NPU Cohort Pairing——Baseline/Candidate 轮换、Clock/Temperature Drift 与 Multi-card Aggregation。**

## 课程 109 增量（2026-11-27）

- 文章：[PTO NPU Cohort 配对：AB/BA 去漂移与多卡聚合语义]({% post_url 2026-11-27-pto-npu-cohort-pairing-drift-multicard-aggregation %})。
- 源码基线：pypto-lib [`f4c950cea9e0`](https://github.com/hw-native-sys/pypto-lib/commit/f4c950cea9e038000f7318a840f5f8b0c764751f)，相对课程 108 的 [`1e801c98`](https://github.com/hw-native-sys/pypto-lib/commit/1e801c98d37b11e11ce21a03f99ffc2abc374d16) 前进 15 个提交；最新 DSpark tail-latency 变更未触及本章直接研究文件。直接相关变更：计时 metric/invalid timing [PR #1982](https://github.com/hw-native-sys/pypto-lib/pull/1982)，fastest-rank/slowest-rank 文档契约 [PR #1983](https://github.com/hw-native-sys/pypto-lib/pull/1983)。
- 所选仓库：仅 `hw-native-sys/pypto-lib`。本章研究 Golden 后的 benchmark evidence、CI reducer 与真实 EP8 kernel workload；没有第二仓能为 AB/BA 或设备 telemetry 提供已合入的直接实现，因此不机械扩仓。
- 课程位置：`Golden-gated NPU raw grid → metric selection → rank aggregation → AB/BA paired block（建议）→ health/artifact manifest（待下章）→ NpuCohortSeal`。
- 新覆盖文件与符号：
  - `golden/runner.py::{_benchmark_and_report,_report_effective,_report_aicore_wall,_report_l3_per_rank}`：一次注册、多轮 steady-state、每轮 max-rank headline、per-rank breakdown。
  - `.github/scripts/ci_perf.py::{benchmark_payload,make_capture,checked_benchmark,rank_median,median_timing,render_report}`：`[round][rank][dispatch]` 序列化、metric fail closed、lowest per-rank median。
  - `docs/debug-and-tune/performance-tuning.md` 与 `.claude/rules/benchmarking.md`：fastest-rank 是 tuning floor，不是 end-to-end latency；warmup 不消除 start skew。
  - `tests/golden/test_runner.py::TestBenchReports`：AICore wall 跨 dispatch 求和、raw rank samples、per-rank/slot breakdown 与 CI-safe headline。
  - `models/deepseek_v4_1_flash/gate.py`：BF16 input、FP32 bias/score、UINT32 index、`pl.Mem.Vec`、96 experts 的 128-column envelope。
- 新确认不变量：
  1. evidence identity 必须包含 metric、aggregation、rounds/warmup、rank/device map、dispatch schema 与 artifact/input/Golden identity；任一不同不能直接相减。
  2. runner 的 L3 headline 是每轮跨 rank max 后的汇总；Daily CI 是各 rank 跨轮 median 的最小值。二者分别估计 synchronous critical path 与 fastest-rank kernel floor。
  3. fastest-rank median 不能冒充 step latency；slowest-rank headline 也不能在未分离 start skew 时冒充纯 kernel latency。
  4. baseline/candidate effect 应在相邻 pair 内计算，再跨 pair 汇总；`AB/BA` 位置平衡可抵消一阶线性时间漂移。
  5. warmup 只去除 leading launches，不消除持续的 clock/temperature drift，也不固定 device health。
  6. `fallback_flattened`、`unstable_dispatch_slots`、all-zero、缺 rank/dispatch、metric mismatch 或 health invalid 都使整个 pair invalid，不能只丢一侧。
  7. raw grid 是可重算源证据；单一 aggregate median 不能恢复 rank imbalance、dispatch 结构或 alternative estimand。
  8. 当前 main 没有 AB/BA coordinator、health snapshot、`NpuPairBlock` 或 canonical `NpuCohortSeal`；这些是建议协议，不是已合入 API。
- 具体演算：runner 直接测试的 rank10 两轮 totals 为 `40/46`，rank11 为 `80/90`；per-round max headline median=85，Daily CI lowest per-rank median=43。AB/BA 演算中 A 真值 100、B 真值 97，线性漂移每位置 +1：AB effect=-2、BA effect=-4，block average=-3，恢复真实差值。
- 真实 workload：`dsv4.1-flash-decode-moe-ep8-b64-eplb` 使用 8 cards、384 active tokens、96 experts、12 experts/rank、balanced routing；96 列有效 score 放进 128-column tile envelope。最新提交报告 router service time `44.38→42.54 µs`，但该 commit 实验值不是跨机器保证。
- 测试事实与缺口：runner tests 覆盖 metric/report/raw grid；未发现 `rank_median/median_timing` 独立单测，也没有 baseline/candidate 同 allocation 轮换、health snapshot、device-map permutation、pair crash replay、非线性漂移或 fastest/slowest 联合 gate。
- 新知识债：`NpuPairBlockV1` schema；AB/BA coordinator；clock/temperature/ECC/reset/firmware 采集与 missing policy；device serial/rank map；artifact/input/golden canonical digest；paired effect/CI；kernel-floor 与 critical-path 双 estimand gate。

### ISA 知识地图增量

| 连接 | 本章已确认 | 尚未闭合 |
| --- | --- | --- |
| `BenchmarkStats` → raw evidence | 保留 `[round][rank][dispatch]` 才能重算不同聚合量 | schema version、digest 与 crash-safe persist |
| raw grid → kernel floor | rank 内先合 dispatch、跨 round median、最后取 fastest rank | start-skew 诊断与 device-map 固定 |
| raw grid → critical path | 每轮跨 rank max 后再汇总，表达同步 device path | host skew 与真实通信/负载不均分离 |
| baseline/candidate → paired effect | 同 identity 下 AB/BA，先 pair 内差分再跨 pair 汇总 | coordinator、paired CI 与非线性漂移 gate |
| health → cohort validity | warmup 不等于 health control；reset/ECC/firmware 变化应 fail closed | telemetry API、阈值和机型校准 |

### 仓库覆盖矩阵增量

| 仓库 | 本章增量 | 当前覆盖状态 |
| --- | --- | --- |
| hw-native-sys/pto-isa | 无新增指令；沿用 Tile/Vec memory/valid shape 语义 | ISA 核心地图保持；本章补设备性能证据协议 |
| hw-native-sys/PTOAS | 无新增；课程 107 StatisticalSeal 作为统计前置 | SIM 证据 parent 保持 |
| hw-native-sys/pypto | 无新增 | runtime BenchmarkStats 来源需后续单独追踪 |
| hw-native-sys/simpler | 无新增 | device telemetry/clock 来源仍待确认 |
| hw-native-sys/pypto-lib | raw grid、metric selection、fastest/slowest rank aggregation、EP8 router workload | 本章唯一主仓；paired cohort 尚未实现 |
| hw-native-sys/pypto-serving | 无新增 | serving/request/KV 不提前扩展 |

- 下一章：**NPU Cohort Manifest——Clock/Temperature/ECC/Reset/Firmware 与 Artifact Digest 的 Canonical Seal。**


## 课程 110 增量（2026-11-28）

- 文章：[PTO NPU Cohort Manifest：Artifact Digest 与 Health Snapshot 的 Canonical Seal]({% post_url 2026-11-28-pto-npu-cohort-manifest-artifact-health-seal %})。
- 源码基线：pypto-lib [`dcfa6d601d91`](https://github.com/hw-native-sys/pypto-lib/commit/dcfa6d601d91b1e4f0cb21b0183a8ea8462f0621)，相对课程 109 的 [`f4c950cea9e0`](https://github.com/hw-native-sys/pypto-lib/commit/f4c950cea9e038000f7318a840f5f8b0c764751f) 前进 11 个提交。直接相关变更是 [PR #1992](https://github.com/hw-native-sys/pypto-lib/pull/1992)：host compile/golden 与 device allocation 解耦、每 entry 独立 build root、logical rank 映射到实际 allocation、输出返回原进程验证。
- 所选仓库：仅 `hw-native-sys/pypto-lib`。固定六仓检索未发现第二仓提供已合入的 clock/temperature/ECC/reset/firmware telemetry API；不把负面检索结果扩大为硬件事实，也不机械扩仓。
- 课程位置：`Golden correctness → raw rank grid → metric/aggregation → AB/BA pair → canonical cohort manifest → pair-level seal`。
- 新覆盖文件与符号：
  - `.github/scripts/run_device_tests.py::{run_case,main}`：每 entry 私有 `PYPTO_PROG_BUILD_DIR`，host compile/golden/inflight 分离限流。
  - `.github/scripts/ci_device.py::{prepare_dispatch,submit_dispatch,execute}`：`request.pt` 跨 allocation 传递、logical→physical map、runtime reload、ABI validation、`outputs.pt` 回传。
  - `.github/scripts/ci_perf.py::{prepare_case,replay_prepared,make_capture,run_case,benchmark_payload,run_ci}`：prepared runtime/data、`TASK_DEVICE`、raw `[round][rank][dispatch]` evidence 与发布边界。
  - `golden/runner.py::_validate_compiled_spec_abi`：参数名/顺序/kind/shape/dtype/direction fail-closed；ABI 相同不等于 binary bytes 相同。
  - `tests/golden/test_runner.py::{ABI tests,TestRuntimeDir}`：runtime-dir skip compile、mismatch 在 input/dispatch 前失败、缺目录不执行、raw rank samples。
- 新确认不变量：
  1. artifact identity 至少拆成 ABI digest 与 loaded-bytes digest；前者证明合法调用，后者证明实际实现。
  2. workload/data identity 绑定 case/argv/shape/dtype/stride、input/Golden/comparator、sampling/metric/aggregation；路径与 mtime 不能替代内容 digest。
  3. candidate artifact digest 可按 experiment spec 明确变化；其他 identity 使用字段级 allowlist 固定，新增字段默认 fail closed。
  4. `TASK_DEVICE` 的 physical ID 是 allocation 句柄，不是 stable device identity；无法获得 stable identity 时结论只限同 allocation。
  5. health snapshot 必须在同一 allocation 内形成 before/after 闭环；continuous state 由 platform/firmware/policy version 校准，不能臆造通用温度/频率阈值。
  6. hash 与 telemetry 在 timed region 外；after 缺失、部分卡查询失败、rank permutation、digest mismatch 或 schema/policy 不兼容都使整个 pair invalid。
  7. canonical JSON 必须固定 schema/key/order/number encoding，拒绝 NaN/Infinity；unsupported telemetry 显式记录 reason，不用零或字段缺失伪装。
  8. 当前 main 没有 `NpuCohortManifestV1`、canonical artifact/data digest、health adapter 或 terminal seal；这些是建议协议，不是已合入 API。
- 具体演算：真实 case `dsv4.1-flash-decode-moe-ep8-b64-eplb` 使用 A5、8 cards、384 tokens、EP=8、12 experts/rank。allocation `[4,5,6,7,0,1,2,3]` 必须保存 rank map；任一 stable device replacement、B after snapshot 缺失或 input digest mismatch 都使整个 AB/BA pair invalid，不能保留单边样本。
- 测试事实与缺口：当前 runner tests 覆盖 ABI/runtime-dir/raw samples；当前 main 未找到 `ci_device.py`、canonical digest 或 health snapshot 的直接测试。待补 canonicalization fixture、artifact/data byte mutation、rank permutation/device replacement、telemetry partial failure、after-before crash、attempt retry idempotence、schema conflict 与真机 telemetry 权限/超时。
- 新知识债：telemetry adapter；platform-calibrated health policy；实际 loaded-file census；content-addressed frozen data；stable device identity/topology；atomic attempt publication；manifest join、duplicate/conflict 与 crash replay。

### ISA 知识地图增量

| 连接 | 本章已确认 | 尚未闭合 |
| --- | --- | --- |
| compiled artifact → execution identity | per-case build root 与 ABI validation 是必要隔离；ABI 不能替代 binary bytes digest | loaded-file census、toolchain/runtime/backend canonical identity |
| input/Golden → data identity | tensor bytes 还必须绑定 shape/dtype/stride 与 comparator policy | content-addressed frozen data、large tensor streaming hash |
| allocation → device identity | logical rank 精确映射 physical ID；临时 ID 不等于 stable identity | serial/topology API、跨 allocation identity |
| before/after health → cohort verdict | snapshot 在 allocation 内闭环，telemetry 不进入 timed loop | adapter、counter scope、platform/firmware calibrated policy |
| raw grid → terminal seal | identity/evidence/seal digest 分层；mandatory evidence 缺失整 pair invalid | canonical schema、atomic publish、pair join/crash replay |

### 仓库覆盖矩阵增量

| 仓库 | 本章增量 | 当前覆盖状态 |
| --- | --- | --- |
| hw-native-sys/pto-isa | 无新增指令；沿用 Tile/data bytes 与 layout identity 语义 | ISA 核心地图保持；本章补设备证据封存 |
| hw-native-sys/PTOAS | 无新增；toolchain identity 是 manifest 待封字段 | object/resource/SIM parent evidence 沿用 |
| hw-native-sys/pypto | 无新增 | compile/runtime artifact identity 需后续跨仓追踪 |
| hw-native-sys/simpler | 固定仓检索未发现直接 health adapter，未扩写源码 | runtime telemetry 来源仍待确认 |
| hw-native-sys/pypto-lib | build-root isolation、prepared dispatch、ABI validation、device map、raw grid | 本章唯一主仓；canonical manifest/health seal 尚未实现 |
| hw-native-sys/pypto-serving | 无新增 | serving/request/KV 不提前扩展 |

- 下一章：**NPU Cohort Seal——Manifest Join、Missing Telemetry 与 Pair-level Fail-closed。**

## 课程 111 增量（2026-11-29）

- 文章：[PTO NPU Cohort Seal：Manifest Join、Missing Telemetry 与 Pair-level Fail-closed]({% post_url 2026-11-29-pto-npu-cohort-seal-manifest-join-fail-closed %})。
- 源码基线：pypto-lib [`1b3a89b3b607`](https://github.com/hw-native-sys/pypto-lib/commit/1b3a89b3b6073e783585edaf36af2243e2c3dd28)，相对课程 110 的 [`dcfa6d601d91`](https://github.com/hw-native-sys/pypto-lib/commit/dcfa6d601d91b1e4f0cb21b0183a8ea8462f0621) 前进 [9 个提交](https://github.com/hw-native-sys/pypto-lib/compare/dcfa6d601d91b1e4f0cb21b0183a8ea8462f0621...1b3a89b3b6073e783585edaf36af2243e2c3dd28)。新增 DSpark proposal-first decode 与 Qwen smoke 未改变本章直接研究的 device/perf CI 发布链。
- 所选仓库：仅 `hw-native-sys/pypto-lib`。其他固定仓库没有提供能闭合 manifest join、worker terminal 与 pair publication 的直接已合入实现；不机械扩仓。
- 课程位置：`Golden correctness → raw rank grid → canonical manifest → A/B attempt terminal → manifest join → pair seal → atomic replay（待下章）`。
- 新覆盖文件与符号：
  - `.github/scripts/run_device_tests.py::{run_case,write_results,main}`：expected case set、`missing/pass/fail`、temp+replace 进度快照与 4500s entry containment。
  - `.github/scripts/ci_device.py::{prepare_dispatch,submit_dispatch,execute}`：`request.pt`、logical→physical map、ABI validation、`outputs.pt` 回传与临时目录生命周期。
  - `.github/scripts/ci_perf.py::{benchmark_payload,make_capture,run_case,checked_benchmark,rank_median,run_ci}`：Golden-gated raw grid、timing fail-closed、单 case metric与artifact copy。
  - `tests/golden/test_runner.py::TestBenchReports`：两 rank/两 round raw samples、multi-dispatch AICore wall聚合与per-rank/headline差异。
  - 合入 [PR #1992](https://github.com/hw-native-sys/pypto-lib/pull/1992)：host prepare与device allocation解耦、真实output回传与原entry Golden验证。
- 新确认不变量：
  1. pair join应分为`join_key/cohort_key/variant_key`；variant差异仅由experiment spec字段级allowlist允许，双方仍须匹配expected digest。
  2. worker只发布自身`COMPLETE/FAILED`；无terminal的进程退出由持有expected set/deadline的coordinator合成`MISSING`。
  3. output、Golden、raw grid完整但mandatory after health缺失时，整pair仍无效；不能将telemetry缺失降级为warning。
  4. pair是最小统计单位；任一侧missing/failed/health-invalid/identity-conflict都不生成effect、CI或回归结论。
  5. attempt内的artifact/input/allocation/health/raw evidence不能跨retry拼接；retry必须新attempt identity。
  6. 相同identity+相同digest为幂等duplicate；相同identity+不同digest为conflict并隔离，禁止last-writer-wins。
  7. terminal与seal不可原地重开；late completion只作诊断，derived report可由immutable seals重建。
  8. hash/telemetry位于timed region外；before在warmup前、after在最后measured dispatch及device synchronize后。
- 具体演算：A5、8 cards、384 tokens、EP8、96 experts、12 experts/rank，router有效`[384,96]`置于`[384,128]`Tile envelope。B0 raw grid完整但after health缺rank6，B1只有99/100 rounds；A0/B0与A1/B1都必须INVALID，不能跨attempt拼B0 health与B1 timing。
- 测试事实与缺口：Golden runner tests证明raw结构和聚合量可重算、ABI mismatch在dispatch前失败；当前code search未发现device/perf CI scripts直接单测，也没有canonical join、partial telemetry、worker crash、duplicate/conflict、atomic publish、late terminal与crash replay测试。
- 事实/建议边界：当前main已有单casecorrectness/timing gate、`results.tsv`进度快照和artifact copy；`NpuAttemptTerminal/NpuCohortSeal`、canonical join、coordinator MISSING、atomic seal与WAL均为基于当前边界的建议协议，不是已合入API。
- 新知识债：telemetry adapter与平台policy；stable device identity；loaded-file census；canonical JSON/digest；attempt/pair atomic writer；content-addressed GC；coordinator deadline；late terminal store；WAL/index；真机crash injection。

### ISA 知识地图增量

| 连接 | 本章已确认 | 尚未闭合 |
| --- | --- | --- |
| TensorSpec/compiled ABI → attempt identity | request重建shape/dtype/resident并在dispatch前校验ABI | 实际loaded bytes/toolchain/runtime canonical digest |
| Tile/kernel output → correctness evidence | output回host，由原entry Golden消费后才能进入benchmark | output/evidence content digest与durable引用 |
| raw rank grid → pair evidence | rounds/ranks/dispatch完整且timing有效才可作为单侧evidence | A/B pair join、paired effect与confidence interval |
| before/after health → cohort validity | snapshot缺任一rank使整pair无效；不以零值伪装unsupported | adapter、scope/unit、firmware/platform calibrated policy |
| attempt terminal → pair seal | expected roles固定；duplicate幂等、conflict隔离、late terminal不重开 | atomic publish、WAL/index、crash replay与GC |

### 仓库覆盖矩阵增量

| 仓库 | 本章增量 | 当前覆盖状态 |
| --- | --- | --- |
| hw-native-sys/pto-isa | 无新增指令；沿用Tile valid shape/layout/location语义 | ISA核心地图保持；本章补运行证据事务 |
| hw-native-sys/PTOAS | 无新增；toolchain/artifact digest作为join identity待封存 | SIM/StatisticalSeal parent evidence沿用 |
| hw-native-sys/pypto | 无新增 | IR/compile identity后续跨仓验证 |
| hw-native-sys/simpler | 无新增 | runtime telemetry/loaded-file census仍待确认 |
| hw-native-sys/pypto-lib | request/output、Golden、raw grid、single-case gate与建议pair seal | 本章唯一主仓；atomic replay待补 |
| hw-native-sys/pypto-serving | 无新增 | serving/request/KV不提前扩展 |

- 下一章：**NPU Cohort Replay——Atomic Pair Publication、WAL 与 Coordinator Crash Recovery。**



## 课程 112 增量（2026-11-30）

- 文章：[PTO NPU Cohort Replay：Atomic Pair Publication、WAL 与 Crash Recovery]({% post_url 2026-11-30-pto-npu-cohort-replay-atomic-pair-publication %})。
- 源码基线：pypto-lib [`395d61ce8b2e`](https://github.com/hw-native-sys/pypto-lib/commit/395d61ce8b2e55811d2a995877c17a3a155735a8)，相对课程 111 的 [`1b3a89b3b607`](https://github.com/hw-native-sys/pypto-lib/commit/1b3a89b3b6073e783585edaf36af2243e2c3dd28) 前进 [3 个提交](https://github.com/hw-native-sys/pypto-lib/compare/1b3a89b3b6073e783585edaf36af2243e2c3dd28...395d61ce8b2e55811d2a995877c17a3a155735a8)。这些提交调整 V4.1 Engram、Flash pool/SwiGLU/SWA 与 projection/idle-decode/prefill scratch，没有改变本章直接研究的 CI publication 边界。
- 所选仓库：仅 `hw-native-sys/pypto-lib`。第二仓不会补足该仓已存在的 publisher、atomic helper 与测试证据，因此不机械扩仓。
- 课程位置：`canonical manifest → attempt terminal → pair seal → durable intent → atomic publication → crash replay → artifact attestation（下一章）`。
- 新覆盖文件与符号：
  - [`.github/scripts/run_device_tests.py::{run_case,write_results,main}`](https://github.com/hw-native-sys/pypto-lib/blob/395d61ce8b2e55811d2a995877c17a3a155735a8/.github/scripts/run_device_tests.py)：预建全量 `missing` 快照、主线程收割 future、固定名 temp + replace、4500s entry containment。
  - [`.github/scripts/ci_perf.py::{write_json,make_capture,checked_benchmark,run_ci}`](https://github.com/hw-native-sys/pypto-lib/blob/395d61ce8b2e55811d2a995877c17a3a155735a8/.github/scripts/ci_perf.py)：Golden/timing gate、`raw-result.json` 与四个 artifact 的逐文件发布、可与 raw 不一致的 `report.md`。
  - [`models/qwen3_14b/test_paged_attention_pypto.py::_write_json_atomic`](https://github.com/hw-native-sys/pypto-lib/blob/395d61ce8b2e55811d2a995877c17a3a155735a8/models/qwen3_14b/test_paged_attention_pypto.py)：同目录唯一临时文件、flush + file `fsync` + replace；仍缺 parent-directory `fsync`，且只解决单文件原子替换。
  - [`tests/golden/test_runner.py::TestBenchReports`](https://github.com/hw-native-sys/pypto-lib/blob/395d61ce8b2e55811d2a995877c17a3a155735a8/tests/golden/test_runner.py)：两 rank、两 round、multi-dispatch raw grid 与 AICore wall/per-rank/headline 重算不变量。
  - 合入证据：[PR #1992](https://github.com/hw-native-sys/pypto-lib/pull/1992)、[PR #1715](https://github.com/hw-native-sys/pypto-lib/pull/1715)、[PR #1982](https://github.com/hw-native-sys/pypto-lib/pull/1982)。
- 新确认不变量：
  1. coordinator 必须在 dispatch 前 durable publish `AttemptIntent`；没有 intent 的 crash 不能事后合成 `MISSING`。
  2. `AttemptTerminal` 按 attempt/role/rank 不可变；同 identity+同 digest 幂等，同 identity+不同 digest fail closed。
  3. 只有 durable `PairSeal` 是 pair verdict；file `fsync`、same-filesystem atomic replace 与 parent-directory `fsync` 缺一，均不能宣称 crash-safe commit。
  4. seal 发布是 logical commit；index/report/HTML 是 derived views，丢失后从 immutable seals 重建，不触发 kernel 重跑。
  5. WAL 的最低职责是保存 intent 与 observer/acceptance 顺序、加速 replay；它不能成为第二个 pair verdict 源。
  6. WAL frame 至少包含 version、length、sequence、payload digest/CRC；尾部截断可忽略，已接受 identity 的冲突 payload 必须隔离。
  7. cleanup/GC 失败不能重开已 seal pair；blob 只有在所有 seal 引用可达性确认后才能删除。
  8. 当前 main 没有 `AttemptIntentV1/PairSealV1`、WAL、CAS、directory-fsync publisher 或 crash harness；以上为基于真实 publication gap 的建议协议。
- 具体演算：A5、8 cards、384 tokens、EP8、96 experts、12 experts/rank；router `[384,96]` 位于 `[384,128]` envelope。100 rounds × 8 ranks × 2 dispatches 的单个 float64 raw metric至少 12,800 bytes，因此 seal 引用 content-addressed blob，不内嵌 raw grid。C1（A terminal 后、B 前 crash）在 deadline 后 seal 为 B missing；C2（双 terminal 后、seal rename 前 crash）重放 join 并幂等发布；C3（seal durable、index 未更新）只重建 index。
- 测试事实与缺口：现有 Golden tests 证明 raw 样本顺序与聚合量可重算，也证明 runtime error 会传播；未发现 `run_device_tests.py`、`ci_perf.py` 或 atomic helper 的 power-loss/kill-point 测试。待补 C0–C3 kill matrix、torn WAL、duplicate/conflict、directory-fsync 故障、index rebuild、CAS 引用 GC 与真机 allocation 丢失。
- 事实/建议边界：代码事实是快照 replace、plain JSON write、逐文件 copy 和单文件 atomic helper；测试事实是 raw grid/aggregation/runtime-error；PairSeal/WAL/replay 是建议设计；掉电后目录项是否持久取决于文件系统与 mount 语义，必须实机 crash test，不能只凭 POSIX 调用顺序断言。
- 新知识债：canonical schema 与 digest；exclusive create/CAS；WAL framing/compaction；directory-fsync portability；content-addressed blob GC；coordinator lease/deadline；late-terminal diagnostic store；真实 power-loss harness；loaded binary/toolchain/runtime attestation。

### 七篇知识图谱回顾（课程 106–112）

课程 106–112 把证据链从编译期推进到可恢复的设备性能终态：StatisticalSeal 固定统计单元，ISA 带宽与 EP8 router 建立 workload/shape 锚点，AB/BA cohort 消除位置漂移，Manifest 固定 artifact/data/device/health identity，PairSeal 收敛 missing/conflict，而本章用 durable intent 与 atomic publication 封住 coordinator crash。后续路线因此不再回到“再算一个聚合数”，而是先补 loaded artifact identity，再验证 replay 后证据仍指向同一份实际执行物。

### ISA 知识地图增量

| 连接 | 本章已确认 | 尚未闭合 |
| --- | --- | --- |
| dispatch → intent | expected roles/ranks、manifest digest、deadline 与 policy 必须先 durable | canonical schema、lease 与跨主机 clock |
| terminal → pair join | immutable terminal 可幂等接受；冲突不能 last-writer-wins | CAS/exclusive create、late-terminal store |
| pair join → seal | file fsync + atomic replace + directory fsync 后才是权威 verdict | 文件系统/挂载语义与 power-loss 实测 |
| seal → report/index | derived view 可重建，丢失不重跑 kernel | scalable index、compaction 与 repair tooling |
| WAL → replay | 保存 intent/acceptance 顺序并加速恢复，不拥有 verdict | frame schema、CRC、torn-tail 与 snapshotting |
| seal → CAS/GC | raw grid 以 digest 引用 blob，避免 seal 膨胀 | reachability、retention 与并发 GC |

### 仓库覆盖矩阵增量

| 仓库 | 本章增量 | 当前覆盖状态 |
| --- | --- | --- |
| hw-native-sys/pto-isa | 无新增指令；沿用 Tile shape/layout/location 与真实 workload 语义 | ISA 核心地图保持；本章补证据 durability |
| hw-native-sys/PTOAS | 无新增；object/toolchain identity 留给下一章 | compiler evidence parent 保持 |
| hw-native-sys/pypto | 无新增 | compile/runtime identity 后续跨仓追踪 |
| hw-native-sys/simpler | 无新增 | runtime/device artifact census 仍待确认 |
| hw-native-sys/pypto-lib | results snapshot、perf artifact publisher、atomic JSON helper、Golden raw-grid tests | 本章唯一主仓；PairSeal/WAL/replay 尚未实现 |
| hw-native-sys/pypto-serving | 无新增 | serving/request/KV 不提前扩展 |

- 下一章：**NPU Artifact Attestation——Loaded Binary、Toolchain/Runtime Identity 与 Replayable Evidence。**

## 课程 113 增量（2026-12-01）

- 文章：[PTO 全栈课程（113）：NPU Artifact Attestation——Toolchain Identity 如何钉住 Loaded Binary]({% post_url 2026-12-01-pto-npu-artifact-attestation-loaded-binary-identity %})。
- 源码基线：pypto [`cdafbc17`](https://github.com/hw-native-sys/pypto/commit/cdafbc1778eb1c0fa4bc7f84228471b31c4cbe58)；pypto-lib [`6d3a8d3e`](https://github.com/hw-native-sys/pypto-lib/commit/6d3a8d3e88bae30a2ed02dcf0e262b7d13b17dd5)。pypto-lib 相对上一课程基线前进 [9 个提交](https://github.com/hw-native-sys/pypto-lib/compare/395d61ce8b2e55811d2a995877c17a3a155735a8...6d3a8d3e88bae30a2ed02dcf0e262b7d13b17dd5)，未修改本文依赖的 runner/CI publication 路径。
- 所选仓库：主仓 **pypto**；只加入直接消费 artifact 的 **pypto-lib**，用于验证 `runtime_dir` 重放与性能证据链的衔接缺口。
- 课程位置：第二阶段 runtime/device artifact 边界；承接课程 112 的 crash-safe pair seal，为 device load receipt 建立 host 侧可信父节点。
- 新覆盖文件/符号：
  - pypto [`python/pypto/_identity.py`](https://github.com/hw-native-sys/pypto/blob/cdafbc1778eb1c0fa4bc7f84228471b31c4cbe58/python/pypto/_identity.py)：`ToolchainInputs`、`ToolchainIdentity`、`ArtifactKey`、ELF/payload identity。
  - pypto [`python/pypto/jit/_build_identity.py`](https://github.com/hw-native-sys/pypto/blob/cdafbc1778eb1c0fa4bc7f84228471b31c4cbe58/python/pypto/jit/_build_identity.py)：runtime/PTOAS/compiler/CANN 证据采集与 fail-closed。
  - pypto [`python/pypto/jit/_artifact_manifest.py`](https://github.com/hw-native-sys/pypto/blob/cdafbc1778eb1c0fa4bc7f84228471b31c4cbe58/python/pypto/jit/_artifact_manifest.py)、[`artifact_cache.py`](https://github.com/hw-native-sys/pypto/blob/cdafbc1778eb1c0fa4bc7f84228471b31c4cbe58/python/pypto/jit/artifact_cache.py)：outer inventory、spec/key 校验、staging/rename/fsync publication。
  - pypto [`python/pypto/runtime/_prebuilt.py`](https://github.com/hw-native-sys/pypto/blob/cdafbc1778eb1c0fa4bc7f84228471b31c4cbe58/python/pypto/runtime/_prebuilt.py)、[`_artifact_runtime.py`](https://github.com/hw-native-sys/pypto/blob/cdafbc1778eb1c0fa4bc7f84228471b31c4cbe58/python/pypto/runtime/_artifact_runtime.py)：inner chip/kernel manifest、`prepare_prebuilt/read_prebuilt`、`GENERATED → BINARY_READY`、`load`。
  - pypto-lib [`tests/golden/runner.py`](https://github.com/hw-native-sys/pypto-lib/blob/6d3a8d3e88bae30a2ed02dcf0e262b7d13b17dd5/tests/golden/runner.py)、[`.github/scripts/ci_perf.py`](https://github.com/hw-native-sys/pypto-lib/blob/6d3a8d3e88bae30a2ed02dcf0e262b7d13b17dd5/.github/scripts/ci_perf.py)：`runtime_dir` compile/restore 调用链与当前 evidence payload。
- 已确认不变量：
  1. `pypto/runtime/pto_isa/ptoas/device_toolchain` 五组件 identity 缺任一可靠证据时，持久 artifact key 不可用；不能退化为弱 key。
  2. `ArtifactKey` 同时绑定 environment、source、specialization 与 contract；版本字符串或路径标签不能替代内容/选择证据。
  3. READY outer manifest 必须精确匹配 key/spec/state，并覆盖全部 regular payload 的 path/size/SHA256/executable；link 与 special file 被拒绝。
  4. inner manifest 继续绑定 platform、runtime、orchestration 与每个 kernel 的 `func_id/signature/size/SHA256`，因此完整性和 ABI 语义分层验证。
  5. distributed parent 必须完整覆盖所有 child；任一 child 缺失或损坏时，不允许构造部分 callable。
  6. 全部 binary 先验证，再构造 `CoreCallable/ChipCallable`；验证失败不得隐式重编译后继续计时。
  7. host manifest 证明“哪些字节被交给 runtime”，不能推出 driver/firmware 最终设备物理映像相同。
  8. pypto-lib 当前 `prepared.json/raw-result.json` 没有发布 artifact key、manifest digest 或 loaded-binary receipt，故 pair seal 尚不能独立重放 binary provenance。
- 具体演算：以 `128×128` fp16 GEMM、`64×64` Tile 为例，将 GM→L1→L0A/L0B→L0C(fp32)→GM 的 ISA 工作负载绑定到 outer manifest `O` 和两个 chip child `B0/B1`；8-rank 情形要求 parent 精确覆盖 8 个 child digest。
- 测试事实：pypto `test_prebuilt_artifact.py` 覆盖只读 READY restore、篡改/删除/bool size/path traversal/symlink、缺 child、并发单次编译与 device failure 不回退；`test_build_identity.py` 覆盖 tool/env/wheel/loader 变化和 unknown/dirty/missing CANN fail-closed。pypto-lib runner 测试覆盖 `runtime_dir` 跳过编译及 ABI mismatch 在输入/dispatch 前失败。
- 未覆盖风险：真机跨主机搬运、driver load receipt、firmware drift、设备 UUID、加载后重定位、多 rank canonical receipt、outer 校验后并发 mutation 与 pair seal 联合 replay。
- 事实/推断边界：公开代码能证明 validated host bytes 被送入 native callable 构造器；device text 地址、driver 重写和 firmware admission 仍无公开可验证证据，不作硬件事实声称。
- 新增知识债：CI receipt schema、outer/inner manifest canonical 引用、prepared bundle 跨主机验收、actual loaded device receipt、multi-rank child admission 与 READY/pair seal 联合 replay。

### ISA 知识地图增量

| 维度 | 本章增量 | 状态 |
| --- | --- | --- |
| ISA/Tile 语义 | 无新指令；复用 GEMM 的 GM→L1→L0A/L0B→L0C→GM 生命周期作为 binary provenance 载荷 | 已建立连接 |
| 编译/产物身份 | 五组件 toolchain identity + source/specialization/contract 形成 artifact key | 新补齐 |
| payload 完整性 | outer file inventory + inner runtime/kernel ABI manifest | 新补齐 |
| runtime 消费 | 全 child 预验证后才构造 callable；READY 与 private output 语义分离 | 新补齐 |
| device admission | driver/runtime/firmware、device UUID、加载后映像 receipt | 待下一章 |

### 仓库覆盖矩阵增量

| 仓库 | 本章覆盖 | 结论 |
| --- | --- | --- |
| pto-isa | 无新源码 | ISA 基础不变；以真实 GEMM 生命周期连接 artifact |
| PTOAS | 无新源码 | identity 作为 pypto toolchain 输入被记录，未展开 lowering |
| pypto | 主研究仓 | toolchain identity、ArtifactKey、双层 manifest、READY publication/load |
| simpler | 无新源码 | runtime/device admission 留待 load receipt 章节 |
| pypto-lib | 关联验证仓 | `runtime_dir` 可重放执行，但 CI evidence 未发布 binary receipt |
| pypto-serving | 无新源码 | 尚未进入 serving，避免越级 |

- 下一章：**NPU Load Receipt——Driver/Runtime/Firmware、Device UUID 与 Multi-rank Binary Admission**。

## 课程 114 增量（2026-12-02）

- 文章：[PTO 全栈课程（114）：NPU Load Receipt——从 ChipCallable 到多 Rank 设备准入]({% post_url 2026-12-02-pto-npu-load-receipt-device-identity-multirank-admission %})。
- 源码基线：pypto [`e21d403a`](https://github.com/hw-native-sys/pypto/commit/e21d403a19bd9b62eca0747b5724fe7a55cfe06c)；simpler [`459ce7c2`](https://github.com/hw-native-sys/simpler/commit/459ce7c2f1951d654367ebdd613dd4a19c8b6dce)。pypto 相对课程 113 前进 [8 个提交](https://github.com/hw-native-sys/pypto/compare/cdafbc1778eb1c0fa4bc7f84228471b31c4cbe58...e21d403a19bd9b62eca0747b5724fe7a55cfe06c)，直接研究的 runtime load 路径未变化。
- 所选仓库：主仓 **pypto**；加入唯一直接消费 `ChipCallable` 并完成设备注册/prewarm 的 **simpler**。未机械扩展 PTOAS、pypto-lib 或 serving。
- 课程位置：第二阶段 runtime/device artifact admission；承接课程 113 的 host-side loaded binary identity，把证据边界推进到 Worker-local residency，并为多 Rank receipt golden 建立状态机。
- 新覆盖文件/符号：
  - pypto [`python/pypto/runtime/_artifact_runtime.py::ArtifactRuntime.load`](https://github.com/hw-native-sys/pypto/blob/e21d403a19bd9b62eca0747b5724fe7a55cfe06c/python/pypto/runtime/_artifact_runtime.py)、[`_prebuilt.py::{read_prebuilt,load_prebuilt}`](https://github.com/hw-native-sys/pypto/blob/e21d403a19bd9b62eca0747b5724fe7a55cfe06c/python/pypto/runtime/_prebuilt.py)：全部 chip bytes 先校验，再组装 `CoreCallable/ChipCallable`；不执行、不做 device admission。
  - pypto [`device_runner.py::_execute_on_device`](https://github.com/hw-native-sys/pypto/blob/e21d403a19bd9b62eca0747b5724fe7a55cfe06c/python/pypto/runtime/device_runner.py)：`Worker.init → register → run → close` 的真实跨仓边界。
  - simpler [`python/simpler/task_interface.py::Worker.register_callable`](https://github.com/hw-native-sys/simpler/blob/459ce7c2f1951d654367ebdd613dd4a19c8b6dce/python/simpler/task_interface.py)：canonical descriptor SHA-256、private slot、引用计数与 native failure 回滚。
  - simpler [`chip_callable_layout.h`](https://github.com/hw-native-sys/simpler/blob/459ce7c2f1951d654367ebdd613dd4a19c8b6dce/src/common/task_interface/chip_callable_layout.h)、[`prepare_callable_common.h`](https://github.com/hw-native-sys/simpler/blob/459ce7c2f1951d654367ebdd613dd4a19c8b6dce/src/common/task_interface/prepare_callable_common.h)：immutable upload、child device addresses、whole-image 与 AICore-only hash。
  - simpler [`device_runner_base.cpp::{record_device_orch_callable,register_callable_on_device,commit_device_register}`](https://github.com/hw-native-sys/simpler/blob/459ce7c2f1951d654367ebdd613dd4a19c8b6dce/src/common/platform/onboard/host/device_runner_base.cpp)：residency generation、AICPU register、stream sync、poison/ownership retention 与 host commit。
- 已确认不变量：
  1. `ArtifactRuntime.load` 的成功只证明 host artifact 完整；device admission 从 simpler native staging/prewarm 才开始。
  2. `hashid` 是 platform/runtime 约束下的稳定 logical identity；integer slot 是 Worker/target 私有，不能跨进程或跨 Rank解释。
  3. host callable buffer 在 upload-side address patch 中保持 immutable；device scratch 和 ownership 由 runtime 持有。
  4. enqueue 前失败可安全释放；enqueue 后 timeout/error 必须 poison 并保留 callable image，因为 AICPU 可能仍在读取。
  5. stream sync 后的 `commit_device_register` 形成 Worker-local admission；`aicpu_dlopen_count` 只是 host telemetry，不是 target-authenticated proof。
  6. `content_hash` 覆盖 whole image，`aicore_image_hash` 故意忽略 orchestration bytes；二者是 FNV-1a64 诊断值，不替代 canonical cryptographic receipt。
  7. 多 Rank join 要求 parent key/nonce 一致、rank 集合完整、每个 rank digest 匹配 parent child map；rank-specialized binary 不要求彼此相同。
  8. physical device remap、driver/runtime/firmware drift、target ack 与 durable cohort receipt 当前均未闭合；本文 receipt schema 是基于缺口推导的建议，不冒充现有实现。
- 具体演算：两 Rank fp16 GEMM `A/B=[128,128]`、Tile `[64,64]`；A/B 各 32768 bytes，C fp32 为 65536 bytes。parent 期望 `rank0→H0/U0`、`rank1→H1/U1`；local generation 41/17 可不同，但缺 rank、digest 错配或 logical device 重新映射到 `U2` 均应拒绝 cohort admission。
- 测试事实：`test_chip_callable_upload_immutable.cpp` 验证 host bytes immutable、whole/AICore hash 覆盖边界；`test_callable_diagnostics.cpp` 验证 device/chip/child fingerprint 日志；`test_prepared_callable.py` 验证同 slot 一次 prewarm 后五次 run 不新增 dlopen、双 slot 各一次、缺 entry 时 register/run fail closed。
- 未覆盖风险：stable physical device identity、driver/runtime/firmware canonical identity、AICPU-side nonce-bound acknowledgment、stale/forged receipt、reset/hotplug invalidation、multi-rank missing/conflict join 与 crash-after-prewarm-before-durable-receipt。

### ISA 知识地图增量

| 连接 | 本章已确认 | 尚未闭合 |
| --- | --- | --- |
| validated binary → callable | outer/inner manifest 全量校验后才组装 `ChipCallable` | outer digest 与 runtime receipt 的 canonical 引用 |
| callable → logical registration | SHA-256 descriptor 形成 `hashid`；slot 仅 target-local | 跨进程 stable namespace/ABI version |
| registration → device residency | immutable upload、child address、generation、AICPU prewarm、stream sync/commit | target-authenticated ack 与 durable receipt |
| residency → dispatch | admitted slot 可多次 run；unregister/close 后失效 | reset/hotplug/stale-generation golden |
| rank child → cohort | 每 rank 匹配 parent child digest；不强求 binary 相同 | complete-set join、nonce、duplicate/conflict policy |
| logical device → physical target | 当前记录 device index 和 runner-local状态 | stable UUID/topology、driver/runtime/firmware identity |

### 仓库覆盖矩阵增量

| 仓库 | 本章覆盖 | 结论 |
| --- | --- | --- |
| pto-isa | 无新源码 | ISA 核心地图保持；GEMM shape/Tile 作为真实 binary workload anchor |
| PTOAS | 无新源码 | compiler/object identity 沿用课程 113，不重复展开 |
| pypto | 主研究仓 | artifact load、prebuilt callable assembly、device runner 跨仓调用 |
| simpler | 直接关联仓 | hashid/private slot、device upload、AICPU prewarm、sync/commit 与 residency generation |
| pypto-lib | 无新增 | 性能 pair evidence 后续消费 receipt；本章不扩写 CI |
| pypto-serving | 无新增 | ISA/runtime 基础尚在闭合，不提前转 serving |

- 下一章：**NPU Load Receipt Golden——Device Remap、Stale Generation 与 Multi-rank Join 的故障注入**。


## 课程 115 增量（2026-12-03）

- 文章：[PTO 全栈课程（115）：Residency Generation Golden——旧 callable slot 为什么不能冒充新载荷]({% post_url 2026-12-03-pto-residency-generation-stale-slot-multirank-join-golden %})。
- 源码基线：simpler [`1302d371`](https://github.com/hw-native-sys/simpler/commit/1302d371d25c6f856231b26e85e10e88c1f9a657)，相对课程 114 的 [`459ce7c2`](https://github.com/hw-native-sys/simpler/commit/459ce7c2f1951d654367ebdd613dd4a19c8b6dce) 前进 [10 个提交](https://github.com/hw-native-sys/simpler/compare/459ce7c2f1951d654367ebdd613dd4a19c8b6dce...1302d371d25c6f856231b26e85e10e88c1f9a657)。近期 [PR #3369](https://github.com/hw-native-sys/simpler/pull/3369) 调整 A3 HBG launch image 生命周期；本章 identity packet 与 stale-generation tests 未在差异中改动，结论以当前提交复核。
- 所选仓库：只选 **simpler**。本章研究的是 Worker-local residency 与多 endpoint registration visibility；pto-isa、PTOAS、pypto、pypto-lib、pypto-serving 均不是直接解释该因果链所必需，避免机械扩仓。
- 课程位置：第二阶段 runtime/device admission，承接课程 114 的 load boundary；没有重讲已完成的 ISA 基础，也未进入 serving。
- 新覆盖文件/符号：
  - [`device_runner_base.h/.cpp`](https://github.com/hw-native-sys/simpler/blob/1302d371d25c6f856231b26e85e10e88c1f9a657/src/common/platform/onboard/host/device_runner_base.cpp)：`CallableState::residency_generation`、`record_device_orch_callable`、`register_callable_on_device`、`commit_device_register`。
  - [`aicpu_executor.cpp`](https://github.com/hw-native-sys/simpler/blob/1302d371d25c6f856231b26e85e10e88c1f9a657/src/a5/runtime/tensormap_and_ringbuffer/aicpu/aicpu_executor.cpp)：AICPU load 后将 generation 写入 `orch_so_table_[id].kernel_identity`。
  - [`kernel_invocation.h`](https://github.com/hw-native-sys/simpler/blob/1302d371d25c6f856231b26e85e10e88c1f9a657/src/common/tensormap_and_ringbuffer/kernel_invocation.h) 与 [`kernel_launch_admission.h`](https://github.com/hw-native-sys/simpler/blob/1302d371d25c6f856231b26e85e10e88c1f9a657/src/common/tensormap_and_ringbuffer/kernel_launch_admission.h)：`KernelCallableIdentity`、40-byte invocation header、descriptor envelope、`run_epoch` 与先验证后写输出。
  - [remote L3 protocol](https://github.com/hw-native-sys/simpler/blob/1302d371d25c6f856231b26e85e10e88c1f9a657/docs/remote-l3-worker-design/protocol.md) 与 [`worker.py`](https://github.com/hw-native-sys/simpler/blob/1302d371d25c6f856231b26e85e10e88c1f9a657/python/simpler/worker.py)：prepare/commit/abort、public handle publication、cleanup-uncertain。
- 新确认不变量：
  - public hashid、target-private `callable_id`、residency generation 与 run epoch 分属不同身份作用域，不可互换。
  - slot identity 必须与非零 generation 联合；run identity 必须与 descriptor offset/bytes 和非零 epoch 联合。
  - invocation 任一字段失败必须在输出 mutation 之前拒绝；enqueue 后 timeout 不能等同 not-started，相关 ownership 必须保留并 poison state。
  - 多 endpoint handle 仅在全员 commit 后发布；partial commit 必须按 committed/prepared 集合分别 unregister/abort；cleanup 未确认时阻断同 hashid 复用。
- 具体演算：`callable_id=3, generation=7, epoch=19`，FLOAT32 DEVICE tensor shape `[8]`、stride `[2]`、offset 3、scalar 73；source mutation 后 packet 保持 descriptor/scalar 快照；next occupant generation 8、epoch 20/0、descriptor mismatch 均被拒绝。
- 测试证据：
  - [`test_kernel_invocation.cpp`](https://github.com/hw-native-sys/simpler/blob/1302d371d25c6f856231b26e85e10e88c1f9a657/tests/ut/cpp/common/tensormap_and_ringbuffer/test_kernel_invocation.cpp)：snapshot、stale generation/epoch、descriptor mismatch 与 reject path 输出不变。
  - [`test_launch_entry_args_tmr.cpp`](https://github.com/hw-native-sys/simpler/blob/1302d371d25c6f856231b26e85e10e88c1f9a657/tests/ut/cpp/common/platform/test_launch_entry_args_tmr.cpp)：registered identity、next occupant、completion epoch 18/19。
  - [`test_callable_identity.py`](https://github.com/hw-native-sys/simpler/blob/1302d371d25c6f856231b26e85e10e88c1f9a657/tests/ut/py/test_callable_identity.py)：prepare/commit exception、只清理 committed worker、只 abort uncommitted worker、cleanup-uncertain 阻断 live handle。
- 事实/推断边界：代码与测试证明同一 runner execution domain 内的 slot ABA、stale launch 与协议级 partial visibility fail closed；它们不证明 generation 跨 reset/remap 持久，也不构成绑定 physical device UUID、driver/runtime/firmware、artifact/image hashes 与 nonce 的 target-authenticated receipt。
- 知识债：physical device identity；device index remap/reset/hotplug；counter wrap 与重建；真实多 NPU partial commit/response loss；crash 后 durable uncertain/tombstone；target acknowledgment。

### ISA / 全栈知识地图增量

| 层次 | 本章补齐 | 状态 |
| --- | --- | --- |
| ISA payload | Tile/shape 已降为 DEVICE tensor descriptor；packet 不复制 tensor bytes | 沿用既有 ISA 生命周期，无新指令语义 |
| runtime local identity | `callable_id + generation + descriptor envelope + run_epoch` | stale slot/run golden 已闭合 |
| distributed visibility | hashid complete-set prepare/commit/abort；cleanup-uncertain fail closed | fake endpoint fault injection 已闭合 |
| physical execution receipt | stable device UUID/topology、driver/runtime/firmware、target nonce/ack | 待课程 116 |

### 仓库覆盖矩阵增量

| 仓库 | 本章覆盖 | 结论 |
| --- | --- | --- |
| pto-isa | 无新源码 | 核心 ISA 地图已完成；本章只引用其 payload 生命周期 |
| PTOAS | 无新源码 | lowering/object identity 沿用前章，不重复展开 |
| pypto | 无新源码 | logical artifact/load 边界已由课程 113–114 覆盖 |
| simpler | 主研究仓 | residency generation、run epoch、multi-endpoint visibility 与 fault injection |
| pypto-lib | 无新增 | 未进入 kernel/model library 新主题 |
| pypto-serving | 无新增 | 不提前转 serving |

- 下一章：**Physical Device Binding Receipt——device index remap、reset/hotplug 与 target acknowledgment**。

## 课程 116 增量（2026-12-04）

- 文章：[PTO 全栈课程（116）：Physical Device Binding 的下界——logical rank、private ownership 与 peer-unmap receipt]({% post_url 2026-12-04-pto-device-binding-logical-rank-ownership-peer-unmap-receipt %})。
- 源码基线：simpler [`50987371`](https://github.com/hw-native-sys/simpler/commit/5098737128a1832eea9d525df137e6704189cb85)，相对课程 115 的 [`1302d371`](https://github.com/hw-native-sys/simpler/commit/1302d371d25c6f856231b26e85e10e88c1f9a657) 前进 [23 个提交](https://github.com/hw-native-sys/simpler/compare/1302d371d25c6f856231b26e85e10e88c1f9a657...5098737128a1832eea9d525df137e6704189cb85)。直接研究已合入 [PR #3443](https://github.com/hw-native-sys/simpler/pull/3443) 与 [PR #3429](https://github.com/hw-native-sys/simpler/pull/3429)。
- 所选仓库：只选 **simpler**。allocation ownership 与 distributed teardown 属于同一 Buffer 生命周期；其他五仓不参与这条因果链，不机械扩仓。
- 课程位置：第二阶段 runtime/device；承接课程 115 的 callable generation，把证据边界从“执行哪个 slot”推进到“哪个 logical child 持有 backing、何时允许释放”。
- 新覆盖文件/符号：
  - [`device_memory.py::{DynamicDeviceMemory,FixedDeviceMemory}`](https://github.com/hw-native-sys/simpler/blob/5098737128a1832eea9d525df137e6704189cb85/python/simpler/device_memory.py)：动态 allocation 与固定 window 的 capability 分离。
  - [`worker.py::{device_memory,_malloc_device_buffer,_record_device_alloc,_free_device_buffer,_release_global_domain_node}`](https://github.com/hw-native-sys/simpler/blob/5098737128a1832eea9d525df137e6704189cb85/python/simpler/worker.py)：logical rank selection、private frozen snapshot、owner/bounds/lifetime gate、先撤销 provenance 后 native free、domain release。
  - [`buffer-abi.md`](https://github.com/hw-native-sys/simpler/blob/5098737128a1832eea9d525df137e6704189cb85/docs/buffer-abi.md)：canonical identity、backend descriptor 与 typed view 的职责分离。
  - [`remote-l3-worker-design/protocol.md`](https://github.com/hw-native-sys/simpler/blob/5098737128a1832eea9d525df137e6704189cb85/docs/remote-l3-worker-design/protocol.md)：task completion/cancel 不构成 Fabric reclamation proof；owner release 等待全 participant unmap。
- 新确认不变量：
  1. L3 `worker_id` 是 `device_ids` 的 logical index；`device_ids=[3,1]` 中 rank 0 当前映射 device 3，不能把 0 当 physical id。
  2. canonical identity 管 allocation incarnation，private `owner_worker_id` 管 endpoint，descriptor 管 byte bounds；三者不能由可变 public Buffer 替代。
  3. accepted/in-flight/abandoned consumer 未退休时不能 free；free 必须先撤销 provenance，再调用 native allocator，失败时宁可保守残留也不保留可 dispatch 的 dangling capability。
  4. global window 的 task completion/cancel 不等于 remote unmap；owner release 必须晚于全 peer acknowledgment，partial fan-out 先使 public committed view 失效。
  5. 上述证明只在当前 Worker/session 拓扑内成立；没有 stable device UUID、boot/reset epoch、driver/runtime/firmware identity 或 target nonce ack，不能称为 durable physical-device receipt。
- 具体演算：L3 `device_ids=[3,1]`；logical rank 0 分配 `float32[3]`（12 bytes），只能向 rank 0 dispatch/free。直接单测再用 13-byte allocation 验证 offset 9 写 4 bytes 成功、offset 10 写 4 bytes 越界、wrong-rank/cross-Worker free 拒绝、正确 free 后 committed bytes 回落。
- 测试证据：`test_l3_memory_is_bound_to_its_child_rank` 固定 logical/physical 映射与 ownership/bounds；`test_global_domain_unmap_failure_on_remote_node` 固定任一 peer timeout 使 reclaim 失败；`test_l2_global_domain_unmap_refuses_unsettled_run` 固定 abandoned run 阻止 quiescence；`test_node_release_invalidates_committed_view_before_partial_fanout_failure` 固定 partial release fail closed；`test_local_global_domain_public_buffer_does_not_mutate_registered_owner` 固定 private snapshot 抵抗 public owner mutation。
- 知识债：stable device UUID/topology fingerprint、boot/reset epoch、device index remap、hotplug invalidation、driver/runtime/firmware identity、target nonce acknowledgment、真实多 NPU teardown timeout 与 crash recovery。

### ISA / 全栈知识地图增量

| 层次 | 本章补齐 | 尚未闭合 |
| --- | --- | --- |
| ISA payload → Tensor backing | Tile/Fragment 由 DEVICE Tensor view 间接引用 canonical Buffer；不复制 device bytes | 无新 ISA 指令语义 |
| logical child binding | selector rank → private owner → chip dispatch/copy/free | 跨 Worker/session 的 stable physical identity |
| allocation lifetime | identity generation、bounds、active-use、provenance-first revoke | reset 中断、crash 后 durable tombstone |
| distributed teardown | all-peer unmap ack → owner release；partial failure 先隐藏 committed view | 真机 Fabric timeout、late access 与 recovery golden |
| physical receipt | 已建立“谁可访问、何时失效”的必要下界 | UUID、boot epoch、software stack digest、nonce-bound target ack |

### 仓库覆盖矩阵增量

| 仓库 | 本章覆盖 | 结论 |
| --- | --- | --- |
| pto-isa | 无新源码 | 核心 ISA 地图保持；本章补 runtime backing lifecycle |
| PTOAS | 无新源码 | lowering/object identity 沿用前章，不重复展开 |
| pypto | 无新源码 | artifact/callable load 边界已由课程 113–114 覆盖 |
| simpler | 主研究仓 | device-memory selector、private allocation ownership、peer-unmap/release receipt |
| pypto-lib | 无新增 | 未进入 kernel/model library 新主题 |
| pypto-serving | 无新增 | 不提前转 serving |

- 下一章：**Reset-Epoch Receipt Golden——device index remap、hotplug 与 target nonce 如何让旧 physical binding fail closed**。

## 课程 117 增量（2026-12-05）

- 文章：[PTO 全栈课程（117）：Reset-Epoch Receipt——DeviceLocation 能挡住 stale binding，却认不出换卡]({% post_url 2026-12-05-pto-reset-epoch-device-location-quarantine-receipt %})。
- 源码基线：simpler [`eadca995`](https://github.com/hw-native-sys/simpler/commit/eadca995063e8db456228c518120e06879d2b0d9)，相对课程 116 的 [`50987371`](https://github.com/hw-native-sys/simpler/commit/5098737128a1832eea9d525df137e6704189cb85) 前进 [15 个提交](https://github.com/hw-native-sys/simpler/compare/5098737128a1832eea9d525df137e6704189cb85...eadca995063e8db456228c518120e06879d2b0d9)。直接复核当前源码，并回溯已合入 [PR #2587](https://github.com/hw-native-sys/simpler/pull/2587) 与 [PR #2695](https://github.com/hw-native-sys/simpler/pull/2695)。
- 所选仓库：只选 **simpler**。本章研究 direct L2 external pointer 从 native environment binding 到 submit/quarantine 的一条生命周期；其他五仓不参与这条因果链。
- 课程位置：第二阶段 runtime/device physical binding 与 recovery；承接课程 116 的 logical ownership，不重复 ISA 指令语义，也不进入 serving。
- 新覆盖文件/符号：
  - [`chip_worker.h/.cpp`](https://github.com/hw-native-sys/simpler/blob/eadca995063e8db456228c518120e06879d2b0d9/src/common/worker/chip_worker.cpp)：`ExecutionEnvironment`、`next_environment_incarnation`、owned/borrowed `context_generation`、成功 teardown 清除与失败 cleanup 保留。
  - [`worker.py`](https://github.com/hw-native-sys/simpler/blob/eadca995063e8db456228c518120e06879d2b0d9/python/simpler/worker.py)：`device_location` 捕获五元组，`_attach_source_buffers_locked` 在 materialization 前 reserve/rollback source use。
  - [`buffer.py`](https://github.com/hw-native-sys/simpler/blob/eadca995063e8db456228c518120e06879d2b0d9/python/simpler/buffer.py)：`BufferLocation`、`_DeviceBufferSource`、PID-before-mutex、range/overlap/descriptor/liveness gate。
  - [recovery 文档](https://github.com/hw-native-sys/simpler/blob/eadca995063e8db456228c518120e06879d2b0d9/docs/troubleshooting/aicore-retirement-recovery.md)：owned fatal recovery 与 borrowed process-lifetime quarantine 的责任边界。
- 新确认不变量：
  1. environment 五元组任一字段变化或变成 `None`，旧 source 必须在 identity mint、mapping/materialization 与 native call 前拒绝。
  2. `context_generation`、Buffer generation、run epoch 是三条独立时钟，不能互相替代。
  3. successful teardown 才能清空 environment；failed teardown 保留原 binding、资源与 cleanup debt。
  4. caller-supplied borrowed generation 是可消费的逻辑声明，不是硬件测得的 reset counter；ordinal 也不是 stable physical identity。
  5. environment mismatch 只证明本次未提交，不能证明旧 run 已完成；late ACK 不能自动完成先前失败的 close/drain/release。
- 具体演算：borrowed `E0=(pid,41,77,0,true)`，外部 pointer `0x8000`、64 B，构成 `FLOAT32[4,4]`；新 environment `E1=(pid,42,78,0,true)` 后旧 wrap/descriptor/submit 全部早拒绝。若 external reset 后 E0 未变化，当前代码无法观测 ordinal 背后的换卡或 VA reuse。
- 测试证据：
  - [`test_source_environment_change_refuses_before_identity_or_attachment`](https://github.com/hw-native-sys/simpler/blob/eadca995063e8db456228c518120e06879d2b0d9/tests/ut/py/test_worker/test_l2_argument_binding.py) 改变字段 0–4 与 `None`，固定无 identity burn、无 materialize、无 native call、无 attachment/use。
  - [`TestChipWorkerExecutionEnvironment`](https://github.com/hw-native-sys/simpler/blob/eadca995063e8db456228c518120e06879d2b0d9/tests/ut/py/test_chip_worker.py) 固定 owned/borrowed 唯一性、generation=77、refusal 保留 identity、成功 finalize 清除；failed close 必须保留 binding 到 retry。
- 事实/推断边界：当前代码/测试证明本进程 native environment 换代 fail closed；PR #2587 明确声明它不检测 external RTS reset，也不证明 arbitrary pointer ownership。stable device identity、boot/reset epoch、software-stack identity 与 fresh target ACK 组成 receipt 是基于缺口的设计推断。
- 知识债：external owner generation 真实性、stable device ID、hotplug/remap/VA-reuse 故障注入、receipt WAL、quarantine budget 与外部恢复后的受控回收。

### ISA / 全栈知识地图增量

| 层次 | 本章补齐 | 尚未闭合 |
| --- | --- | --- |
| DEVICE Tensor source | external pointer → `BufferLocation` → frozen descriptor → source use → L2 materialization | 无新 ISA 指令语义 |
| native environment | PID + incarnation + context generation + ordinal + ownership policy | external reset 与 physical identity |
| generation axes | context、Buffer、run 三代独立，分别阻断 context/pointer/slot ABA | 跨进程 durable epoch join |
| failure/recovery | mismatch 早拒绝；failed teardown 与 unknown completion 保留 debt/quarantine | reset receipt WAL、recoverable quarantine |
| target evidence | retirement epoch/COND nonce 证明局部 Core quiescence | whole-device stable identity 与 reset commit ACK |

### 仓库覆盖矩阵增量

| 仓库 | 本章覆盖 | 结论 |
| --- | --- | --- |
| pto-isa | 无新源码 | 核心 ISA 地图保持；本章补 runtime pointer binding |
| PTOAS | 无新源码 | lowering/object identity 沿用前章，不重复展开 |
| pypto | 无新源码 | artifact/load 边界已覆盖，本章不扩仓 |
| simpler | 主研究仓 | ExecutionEnvironment、BufferLocation、source attach 与 quarantine |
| pypto-lib | 无新增 | 未进入 kernel/model library 新主题 |
| pypto-serving | 无新增 | 不提前转 serving |

- 下一章：**Reset Receipt WAL——external owner 如何把 quarantine、physical reset、stable identity 验证与 epoch commit 组成 crash-safe 事务。**

