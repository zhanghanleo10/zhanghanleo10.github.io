# vLLM 源码课程账本

## 总体路线

`入口 API 与 Renderer/InputProcessor → 请求对象与跨进程边界 → EngineCore → Scheduler → KV Cache Manager → Executor/Worker → ModelRunner → Attention → Sampling → 分布式执行 → CUDA Graph/torch.compile → Serving → 测试、性能与故障诊断`

## 当前阶段

- 阶段 9：测试、性能与故障诊断，聚焦 fatal failure、timeout、资源回收和诊断证据链。
- 当前主线：第 105 章沿 Engine utility `call_id`、MultiprocExecutor 无标签 response MQ、Future oldest-first 与 drain-then-raise，确认完整旧轮可在共同 deadline 内收齐时 FIFO 对齐成立；timeout 后才到达的旧 response 仍无法自证身份。下一章以可控 duplicate/conflict/missing-rank 构造 `(executor_epoch, rpc_seq, rank)` demux 与 bounded quarantine Golden。

## 已完成章节

| 日期/章节 | 主题 | vLLM commit | 文章 |
| --- | --- | --- | --- |
| 2026-08-10 01 | `LLM.generate → Renderer → InputProcessor → EngineCoreRequest` | [`751f2ccd`](https://github.com/vllm-project/vllm/commit/751f2ccdd3b7ed2ba65dcb04dbd93187edc25b2d) | [请求边界]({{ '/articles/vllm-input-pipeline-request-boundary/' | relative_url }}) |
| 2026-08-10 02 | `SyncMPClient → Msgpack/ZMQ/Tensor IPC → EngineCoreProc.input_queue` | [`51562de5`](https://github.com/vllm-project/vllm/commit/51562de5ab16bacd821d7130187b6bebdd293f93) | [跨进程 wire protocol]({{ '/articles/vllm-enginecore-request-wire-protocol/' | relative_url }}) |
| 2026-08-10 03 | `ADD/ABORT 双队列 → output buffer/backpressure → EngineDeadError` | [`bd653607`](https://github.com/vllm-project/vllm/commit/bd6536071cec4dcd8cf91c0e2aa04aec83fc1c37) | [取消、背压与故障传播]({{ '/articles/vllm-enginecore-abort-backpressure-failure/' | relative_url }}) |
| 2026-08-13 04 | `EngineCore.add_request → Request.from_engine_core_request → Scheduler.add_request` | [`98f86b9c`](https://github.com/vllm-project/vllm/commit/98f86b9c02329200a0390aecfe598e27928cbf40) | [Scheduler admission]({{ '/articles/vllm-scheduler-request-admission/' | relative_url }}) |
| 2026-08-14 05 | `Scheduler.schedule waiting loop → prefix lookup → KVCacheManager.allocate_slots → SchedulerOutput` | [`827a2af8`](https://github.com/vllm-project/vllm/commit/827a2af806c4e4ea7bcc280f57f793e6a5fcc676) | [第一个物理 Batch]({{ '/articles/vllm-scheduler-first-physical-batch/' | relative_url }}) |
| 2026-08-15 06 | `running slot growth → victim selection → PREEMPTED → prefix lookup → resumed output` | [`615d4cfa`](https://github.com/vllm-project/vllm/commit/615d4cfadeb3d5ea1df248eb59aa128af5dbd441) | [Preemption 与重算闭环]({{ '/articles/vllm-scheduler-preemption-recompute-resume/' | relative_url }}) |
| 2026-08-16 07 | `SchedulerOutput → GPUModelRunner v2 → RequestState/BlockTables → slot_mapping` | [`fa9d67f7`](https://github.com/vllm-project/vllm/commit/fa9d67f7828e9bc105912ddf41dc384105732b1e) | [设备状态与 Slot Mapping]({{ '/articles/vllm-scheduler-output-modelrunner-device-state/' | relative_url }}) |
| 2026-08-17 08 | `GPUModelRunner.sample_tokens → AsyncOutput → Scheduler.update_from_output → finish/free` | [`dc9ae4b8`](https://github.com/vllm-project/vllm/commit/dc9ae4b8ac2331991ad7091812ef82ece4f8fdc2) | [ModelRunnerOutput 返回事务]({{ '/articles/vllm-modelrunner-output-commit-transaction/' | relative_url }}) |
| 2026-08-18 09 | `BlockTables → Attention metadata → KV cache update → paged read` | [`c296851a`](https://github.com/vllm-project/vllm/commit/c296851a7d173fa89d2eefbca0243be42ae9b5e0) | [Attention 的三张地址表]({{ '/articles/vllm-attention-kv-write-paged-read-metadata/' | relative_url }}) |
| 2026-08-19 10 | `compute_logits → logits processors → Gumbel-max → logprobs → AsyncOutput` | [`f1178f3a`](https://github.com/vllm-project/vllm/commit/f1178f3a06fa30a0cc282376924210cedad08c44) | [一次 GPU Sampling 事务]({{ '/articles/vllm-gpu-sampling-logits-gumbel-logprobs/' | relative_url }}) |
| 2026-08-20 11 | `last PP rank sampling → PPHandler broadcast → generation filter → canonical output rank` | [`bf2866f8`](https://github.com/vllm-project/vllm/commit/bf2866f8bf5bb20628e2b93835be3c281a9b4ca4) | [PP Token 广播与状态收敛]({{ '/articles/vllm-pipeline-parallel-sampling-broadcast-state-convergence/' | relative_url }}) |
| 2026-08-21 12 | `SchedulerOutput fan-out → TP/PP data plane → canonical output/failure` | [`d29f7f5c`](https://github.com/vllm-project/vllm/commit/d29f7f5c9294be8e489dac34d45a939b95a06336) | [TP × PP Executor DAG]({{ '/articles/vllm-tp-pp-executor-dag-control-data-failure/' | relative_url }}) |
| 2026-08-22 13 | `local dispatch → DP mode/token consensus → ForwardContext → capture/replay` | [`8bdc70ec`](https://github.com/vllm-project/vllm/commit/8bdc70ec7b379279ec0152343239c2d50aced687) | [分布式 CUDA Graph Key 契约]({{ '/articles/vllm-distributed-cudagraph-key-padding-address-contract/' | relative_url }}) |
| 2026-08-23 14 | `Dynamo full graph → FX partition → PiecewiseBackend/RangeEntry → CUDAGraphWrapper` | [`30b34171`](https://github.com/vllm-project/vllm/commit/30b34171b113887e0e08d7f6d06e2e5a5c33b9d2) | [torch.compile 切图边界]({{ '/articles/vllm-torch-compile-piecewise-splitting-boundaries/' | relative_url }}) |
| 2026-08-24 15 | `HTTP disconnect → AsyncLLM.generate → OutputProcessor tombstone → EngineCore ABORT → KV fence` | [`a7195188`](https://github.com/vllm-project/vllm/commit/a7195188a4b45dec40030467ec6b69b4f1283c8e) | [Serving 断连取消]({{ '/articles/vllm-serving-disconnect-abort-lifecycle/' | relative_url }}) |
| 2026-08-26 16 | `EngineCoreOutputs → AsyncMPClient queue → output_handler → collector coalescing → SSE` | [`a447955a`](https://github.com/vllm-project/vllm/commit/a447955acad919a6902d65f0af2d4f76c0335ed3) | [单槽输出合并]({{ '/articles/vllm-serving-output-coalescing-slow-consumer/' | relative_url }}) |
| 2026-08-27 17 | `P×n Core child → ParentRequest n-way → merge_async_iterators P-way → flattened choice index` | [`d1e5e66e`](https://github.com/vllm-project/vllm/commit/d1e5e66ee30ba4bc020ac8e14b05e7a8c41b9302) | [两级 Fan-in]({{ '/articles/vllm-serving-multi-prompt-parallel-sampling-fanin/' | relative_url }}) |
| 2026-08-28 18 | `HTTP 200 → partial SSE → error payload → [DONE] / cancel→abort` | [`6ec92bcb`](https://github.com/vllm-project/vllm/commit/6ec92bcbc8ef9af25cb4834ba3d922115792fbeb) | [HTTP 200 后的错误终态]({{ '/articles/vllm-serving-sse-error-terminal-after-http-200/' | relative_url }}) |
| 2026-08-29 19 | `Core failure → MPClient latch/queue → output_handler → all collectors → /health/watchdog` | [`99013d77`](https://github.com/vllm-project/vllm/commit/99013d77d332a2d21d7214b57fa495f2bad2b448) | [EngineCore 失效广播]({{ '/articles/vllm-enginecore-failure-broadcast-health-readiness/' | relative_url }}) |
| 2026-08-30 20 | `SchedulerOutput → Multiproc RPC deadline → TimeoutError → Core fail-stop → worker termination` | [`680e2177`](https://github.com/vllm-project/vllm/commit/680e2177e473ed8dfaa9773f7ead185b369cab46) | [TP RPC timeout 与单卡 hang 盲区]({{ '/articles/vllm-execute-model-timeout-hang-failstop-gap/' | relative_url }}) |
| 2026-08-31 21 | `SchedulerOutput → log_error_detail → prepare_object_to_dump/make_stats → logger → original exception` | [`c92b29a1`](https://github.com/vllm-project/vllm/commit/c92b29a1d40644da710209f862b1be0ebd5c2e74) | [Fatal Dump 证据与隐私边界]({{ '/articles/vllm-fatal-dump-scheduleroutput-evidence-privacy/' | relative_url }}) |
| 2026-09-01 22 | `ModelRunner exception / Worker death / RPC timeout → EngineCore fatal → frontend fanout / process shutdown / resource evidence` | [`8600db5d`](https://github.com/vllm-project/vllm/commit/8600db5dff18054f7a4314f6f8bba4259e3e2a98) | [Fatal 测试矩阵与资源归零]({{ '/articles/vllm-fatal-path-test-matrix-resource-zero/' | relative_url }}) |
| 2026-09-02 23 | `AsyncLLM.shutdown → process deadline → EngineCore request convergence → Executor/Worker device cleanup → Scheduler/Connector shutdown` | [`80389cfe`](https://github.com/vllm-project/vllm/commit/80389cfedd5040e382d64a64b1782f66de1a38bf) | [Shutdown owner 链与进程退出屏障]({{ '/articles/vllm-shutdown-ownership-process-exit-barrier/' | relative_url }}) |
| 2026-09-03 24 | `AsyncLLM.shutdown → EngineCore/Executor/Scheduler cleanup fault → dependency-aware continuation → shared process deadline` | [`0e14198a`](https://github.com/vllm-project/vllm/commit/0e14198a63c03f899a10f3e782e88eca7f11265b) | [Cleanup 故障隔离与有界回执]({{ '/articles/vllm-shutdown-cleanup-fault-isolation-bounded-ack/' | relative_url }}) |
| 2026-09-05 25 | `OutputProcessor registry → Scheduler/deferred free → BlockPool refcount → Connector job → Worker/device teardown` | [`6cbb3c15`](https://github.com/vllm-project/vllm/commit/6cbb3c154ef1449d2b3c9131a237f36faa695734) | [Shutdown Resource Census 五层终态]({{ '/articles/vllm-shutdown-resource-census-five-layer-terminal-state/' | relative_url }}) |
| 2026-09-06 26 | `CPU KV offload event failure → sibling cleanup → device sync failure → mmap release → process boundary` | [`f4eccdad`](https://github.com/vllm-project/vllm/commit/f4eccdadefc6501fafeb1a0bf7f171ff24f984b0) | [Shutdown Fault Injection 与 Completion Unknown]({{ '/articles/vllm-shutdown-fault-injection-completion-unknown/' | relative_url }}) |
| 2026-09-07 27 | `AsyncLLM.shutdown → process manager deadline → Core progress/fatal wire → Python/Rust receiver → rank-scoped aggregate` | [`199cb9b9`](https://github.com/vllm-project/vllm/commit/199cb9b964822e59ab9b58d88e7be31eb419a2ae) | [ShutdownReport 跨进程协议]({{ '/articles/vllm-shutdown-report-wire-protocol/' | relative_url }}) |
| 2026-09-09 28 | `child record-before-destroy → parent latest view → durable checkpoint → deadline 合成 missing final` | [`a97dacb7`](https://github.com/vllm-project/vllm/commit/a97dacb7106ee49f39f3d1fc6ae1800ff724e01d) | [Progress Snapshot 与 Parent-owned Durable Sink]({{ '/articles/vllm-shutdown-progress-snapshot-durable-sink/' | relative_url }}) |
| 2026-09-11 29 | `Worker device fence → Executor expected-rank set → MP/Ray/external launcher terminal aggregate` | [`84030bbe`](https://github.com/vllm-project/vllm/commit/84030bbe3d74d99bad477a3d2e37a973ccd8865c) | [Worker→Executor 的 Rank-scoped Shutdown Ack]({{ '/articles/vllm-shutdown-worker-executor-rank-ack/' | relative_url }}) |
| 2026-09-13 30 | `death-pipe EOF → Worker native hang → grace → SIGTERM → SIGKILL → missing-final synthesis` | [`e52be1a6`](https://github.com/vllm-project/vllm/commit/e52be1a62d3879b1202f4f355d3c3472b560c6f2) | [Multiproc 单 Rank Native Hang]({{ '/articles/vllm-multiproc-single-rank-native-hang/' | relative_url }}) |
| 2026-09-14 31 | `AsyncLLM/MPClient raw duration → parent local deadline → Core drain → Worker fresh 5+4s` | [`9f03b510`](https://github.com/vllm-project/vllm/commit/9f03b510c33575fe40c320b2d266a289e8a4b83a) | [跨层剩余预算契约]({{ '/articles/vllm-cross-layer-remaining-budget-contract/' | relative_url }}) |
| 2026-09-15 32 | `MP process / Ray actor / torchrun rank → backend adapter → late-ack gate → terminal aggregate` | [`a7576447`](https://github.com/vllm-project/vllm/commit/a7576447b86454f5c5729958d921271392ced47f) | [三 Backend Shutdown Golden]({{ '/articles/vllm-shutdown-backend-golden-late-ack-reap/' | relative_url }}) |
| 2026-09-16 33 | `owner milestone → bounded mailbox → parent collector → WAL/fsync → durable ACK` | [`1fd119de`](https://github.com/vllm-project/vllm/commit/1fd119def5a841ada882fa3f33919b96783f9d50) | [ShutdownEvent Sideband 与 Durable Collector]({{ '/articles/vllm-shutdown-event-sideband-durable-collector/' | relative_url }}) |
| 2026-09-17 34 | `framed append → WAL fsync → CRC recovery → atomic terminal checkpoint` | [`95f4925c`](https://github.com/vllm-project/vllm/commit/95f4925c3a03df8cfcaa21633ccc9dd5b426c7a4) | [WAL Frame 与 Atomic Terminal Checkpoint]({{ '/articles/vllm-shutdown-wal-frame-atomic-terminal-checkpoint/' | relative_url }}) |
| 2026-09-19 35 | `ENOSPC/EIO/slow fsync → sync cutoff → TERM/KILL/reap reserve → degraded terminal` | [`729ebac4`](https://github.com/vllm-project/vllm/commit/729ebac4983e1510e035bc579142b0fc210a49a3) | [Durability Failure 与 Containment Deadline]({{ '/articles/vllm-shutdown-durability-failure-containment-deadline/' | relative_url }}) |
| 2026-09-20 36 | `KILL sent → exit observed → direct-child reap → descendant-domain final` | [`a7fda4c8`](https://github.com/vllm-project/vllm/commit/a7fda4c88bfc421d31e33acc5e01e86ebe467ad8) | [join/reap 与 Process Tree Final]({{ '/articles/vllm-kill-join-reap-process-tree-containment-final/' | relative_url }}) |
| 2026-09-21 37 | `MP direct child / Ray actor / external rank → owner-specific terminal → GroupFinal` | [`9b49f923`](https://github.com/vllm-project/vllm/commit/9b49f92344312c41ad61e05282c8e6a2d9bafb7f) | [三种 Owner 的 ProcessFinal]({{ '/articles/vllm-process-final-backend-owner-adapters/' | relative_url }}) |
| 2026-09-22 38 | `owner failure detector → durable CAS takeover → owner_epoch/member token → fenced final` | [`79468c20`](https://github.com/vllm-project/vllm/commit/79468c20ef23227d4e051f807e10fd54fb24e24f) | [Owner Takeover 与 Generation Fencing]({{ '/articles/vllm-owner-takeover-generation-fencing/' | relative_url }}) |
| 2026-09-24 39 | `create/register/kill/reap/final/checkpoint → crash-at-every-boundary → replay oracle` | [`9ef37771`](https://github.com/vllm-project/vllm/commit/9ef37771beac1c1ce6a8b7ceae1f7ebeb6f51800) | [Takeover 的六边界 Golden]({{ '/articles/vllm-takeover-crash-boundary-golden/' | relative_url }}) |
| 2026-09-26 40 | `shared crash state machine → MP/Ray/launcher adapter → deterministic failpoint → replay oracle` | [`8a236460`](https://github.com/vllm-project/vllm/commit/8a2364605c0b0581ea5d0d3720cb1125b47abc6f) | [三 Backend 的 Deterministic Golden]({{ '/articles/vllm-backend-deterministic-failpoint-replay-oracle/' | relative_url }}) |
| 2026-09-27 41 | `registry partition → linearizable owner CAS → OperationLease → backend fence → reconciliation` | [`eb0f2ca3`](https://github.com/vllm-project/vllm/commit/eb0f2ca37f65e496e8c67a7497e818c8a92bae46) | [Registry 分区下的 KILL 权]({{ '/articles/vllm-registry-partition-operation-lease-split-brain/' | relative_url }}) |
| 2026-09-28 42 | `ACTION_UNKNOWN → generation-safe BackendQuery → reconciliation → durable final/quarantine` | [`31842269`](https://github.com/vllm-project/vllm/commit/3184226984b17fe0dba960ace5a2d7d57df44ab6) | [KILL 可能已经发生]({{ '/articles/vllm-action-unknown-backend-query-reconciliation/' | relative_url }}) |
| 2026-09-29 43 | `SchedulerOutput → TP=1 direct call / MP RPC → StepLease deadline → fatal fan-out → generation fence` | [`869278cb`](https://github.com/vllm-project/vllm/commit/869278cbb02fc04a5f10d2eaba2bb251939e1eab) | [进程活着不等于有进展]({{ '/articles/vllm-tp1-step-lease-withheld-response-deadline-parity/' | relative_url }}) |
| 2026-09-30 44 | `StepLease expiry → supervisor CAS → exact member kill → Scheduler/frontend late-output fence → KV quarantine` | [`09c47db1`](https://github.com/vllm-project/vllm/commit/09c47db1ca080793dc2351144cb39513fd7984ca) | [Heartbeat 之后谁动手]({{ '/articles/vllm-supervisor-kill-authority-step-generation-late-output-fence/' | relative_url }}) |
| 2026-10-01 45 | `CUDA event → ModelRunnerOutput → processed_step_seq → KILL completion unknown → range quarantine/reset fence` | [`37d61740`](https://github.com/vllm-project/vllm/commit/37d6174096fd99a8d362c9f5b379f7ec59deedb8) | [KILL 了，GPU 就停了吗]({{ '/articles/vllm-device-completion-witness-kv-quarantine-reset-fence/' | relative_url }}) |
| 2026-10-03 46 | `device completion unknown → context generation → backend reset witness → cross-backend golden` | [`44198f57`](https://github.com/vllm-project/vllm/commit/44198f577fe5cfb4b02297bf6ff7235eb31d742b) | [Reset 到底重置了谁]({{ '/articles/vllm-context-generation-backend-reset-witness/' | relative_url }}) |
| 2026-10-05 47 | `ResetWitness → graph/address generation → preserve-or-recapture → replay admission` | [`13881005`](https://github.com/vllm-project/vllm/commit/138810056093301f4881050fcf2b1786939da387) | [Reset 以后 Graph 还能 replay 吗]({{ '/articles/vllm-cudagraph-address-generation-recapture-fence/' | relative_url }}) |
| 2026-10-06 48 | `partial recapture → per-key local final → TP group commit → graph/eager admission` | [`97bd8c74`](https://github.com/vllm-project/vllm/commit/97bd8c74ebf12c3d847fb59f24966a83bf6f6920) | [Recapture 只成功一半怎么办]({{ '/articles/vllm-cudagraph-per-key-manifest-tp-group-commit-eager-fallback/' | relative_url }}) |
| 2026-10-07 49 | `per-key manifest → durable intent/final → group CAS → live-handle validation → stale-final reconciliation` | [`db6e3cd8`](https://github.com/vllm-project/vllm/commit/db6e3cd8c4f9b84c39fe3c44fab0b1d3117f758b) | [Manifest 写了一半，Owner 崩了]({{ '/articles/vllm-recapture-wal-idempotent-publish-stale-final/' | relative_url }}) |
| 2026-10-08 50 | `absolute deadline → EAGER_ONLY final → late-final fence → orphan graph retirement` | [`9e3e37cb`](https://github.com/vllm-project/vllm/commit/9e3e37cb3c041fa3cb7dc578bca1fa0a004b715a) | [Rank 一直不回怎么办]({{ '/articles/vllm-recapture-deadline-eager-only-orphan-graph-reclamation/' | relative_url }}) |
| 2026-10-09 51 | `orphan retirement → graph-pool census → reclaim witness → recapture admission backpressure` | [`4274ae95`](https://github.com/vllm-project/vllm/commit/4274ae956c7df16b07f6d68ba400e6321de1f47e) | [Graph 删了，显存就回来了吗]({{ '/articles/vllm-cudagraph-pool-census-reclaim-witness-admission/' | relative_url }}) |
| 2026-10-10 52 | `static size coverage → conditional marginal charge → utility queue → anti-thrashing` | [`7d1d8660`](https://github.com/vllm-project/vllm/commit/7d1d8660d620149bc4eadf795cbb80a1f884ddc2) | [Pool 有空间也不能全抓]({{ '/articles/vllm-cudagraph-benefit-per-byte-recapture-queue-antithrashing/' | relative_url }}) |
| 2026-10-11 53 | `durable reservation → owner epoch takeover → worker/pool reconciliation → leak recovery` | [`276fbcff`](https://github.com/vllm-project/vllm/commit/276fbcff2717bd934cfa37c8a2e4c391f3e7237b) | [Ticket 扣了显存，Owner 崩了]({{ '/articles/vllm-cudagraph-durable-reservation-takeover-leak-recovery/' | relative_url }}) |
| 2026-10-12 54 | `ledger + live handle + pool census → dual verdict → quarantine → auditable reclaim` | [`cc9b0f09`](https://github.com/vllm-project/vllm/commit/cc9b0f097d49abfa6fc94d1d773dca1cc2b9619c) | [账、Handle 和 Pool 对不上时信谁]({{ '/articles/vllm-cudagraph-tri-source-reconciliation-quarantine-auditable-reclaim/' | relative_url }}) |
| 2026-10-13 55 | `tri-source quarantine → evidence/capacity/service deadlines → scope ladder → fresh-generation reconciliation` | [`f47792af`](https://github.com/vllm-project/vllm/commit/f47792af7fba76eb8e8f6a564b35cfad316d39f2) | [Quarantine 不能无限长]({{ '/articles/vllm-cudagraph-quarantine-deadline-escalation-minimal-reset/' | relative_url }}) |
| 2026-10-15 56 | `fresh generation → isolated warmup → synthetic oracle → bounded canary → promotion/rollback` | [`8530aed2`](https://github.com/vllm-project/vllm/commit/8530aed2b78a19eb00e242031c22bb78d615eea2) | [Reset 后不能立刻全量接流]({{ '/articles/vllm-cudagraph-warmup-admission-canary-replay-rollback/' | relative_url }}) |
| 2026-10-16 57 | `promotion → stratified sentinel → drift verdict → eager fence → revalidation/retire` | [`a956a812`](https://github.com/vllm-project/vllm/commit/a956a8126e6bd184cb0a6b8f7318fe4717675c2f) | [Promotion 不是永久许可证]({{ '/articles/vllm-cudagraph-sentinel-sampling-drift-revalidation/' | relative_url }}) |
| 2026-10-17 58 | `graph health → safe route → measured capacity → readiness/admission → revalidation backlog` | [`f019e3e1`](https://github.com/vllm-project/vllm/commit/f019e3e1055424075b440dfe40198d5d45e1dfe1) | [Graph 局部降级时服务还算 Ready 吗]({{ '/articles/vllm-serving-readiness-degraded-capacity-revalidation-backlog/' | relative_url }}) |
| 2026-10-18 59 | `EAGER_ONLY backlog → eligibility/budget → utility + aging → isolated revalidation → capacity revision` | [`9c778e9f`](https://github.com/vllm-project/vllm/commit/9c778e9ff8d0c78a241d7f530c441c2dc1d67533) | [谁先修、修多久]({{ '/articles/vllm-cudagraph-revalidation-scheduling-priority-aging-recovery-budget/' | relative_url }}) |
| 2026-10-19 60 | `RecoveryLease → stage submit → completion fence → checkpoint → safe resume` | [`689effee`](https://github.com/vllm-project/vllm/commit/689effee6d07bfeb0afe42d44046141657238c23) | [执行到一半能停吗]({{ '/articles/vllm-cudagraph-preemptible-revalidation-checkpoint-safe-resume/' | relative_url }}) |
| 2026-10-20 61 | `stage completion → attempt fence → all-rank receipt aggregate → promotion CAS` | [`2296c12e`](https://github.com/vllm-project/vllm/commit/2296c12e47be87d44037d14e2a74028710c29f36) | [迟到回执不能复活旧 Attempt]({{ '/articles/vllm-revalidation-attempt-fencing-stage-receipt-exactly-once-promotion/' | relative_url }}) |
| 2026-10-21 62 | `promotion CAS → logical retirement → no-reader/no-writer proof → tombstone/reclaim` | [`532a7d19`](https://github.com/vllm-project/vllm/commit/532a7d19d2ae70b1fd9188d82620d26f028564fb) | [旧 Attempt 的证据何时可删]({{ '/articles/vllm-revalidation-receipt-retention-no-reader-fence/' | relative_url }}) |
| 2026-10-22 63 | `atomic manifest publish → durable tombstone → idempotent delete → GC checkpoint` | [`30aded62`](https://github.com/vllm-project/vllm/commit/30aded62d46dfcf52c815925a8acec5a8bebddc6) | [Manifest 是提交点，删除不是提交点]({{ '/articles/vllm-snapshot-manifest-tombstone-crash-safe-reclamation/' | relative_url }}) |
| 2026-10-23 64 | `GC claim → owner generation takeover → idempotent delete replay → fenced audit checkpoint` | [`432b1003`](https://github.com/vllm-project/vllm/commit/432b1003f8ea7c871750f27bc82815a7ad0252d5) | [两个 GC Owner 都认为自己接管了怎么办]({{ '/articles/vllm-snapshot-gc-claim-lease-generation-audit-checkpoint/' | relative_url }}) |
| 2026-10-24 65 | `audit prefix → immutable checkpoint → reader/writer frontier → reader-safe segment GC` | [`7dc44a00`](https://github.com/vllm-project/vllm/commit/7dc44a00161ace6f8ba7be2cc008f926e5a35fe2) | [Audit Tail 不能无限增长]({{ '/articles/vllm-snapshot-audit-tail-checkpoint-absorption-reader-safe-cutoff/' | relative_url }}) |
| 2026-10-25 66 | `schema/digest/chain/generation validation → LKG selection → retained-tail replay` | [`4e591657`](https://github.com/vllm-project/vllm/commit/4e591657157a021cab997f911d67f50c0d18a71e) | [Checkpoint 也会过期]({{ '/articles/vllm-checkpoint-schema-migration-hash-chain-last-known-good/' | relative_url }}) |
| 2026-10-26 67 | `preemption cursor reset → at-least-once redo → content-addressed publish → side-effect reconciliation` | [`a7407ab4`](https://github.com/vllm-project/vllm/commit/a7407ab44557802ca32a0ba2c2707362d7d21563) | [Replay 不是回滚]({{ '/articles/vllm-kv-offload-replay-redo-late-writer-reconciliation/' | relative_url }}) |
| 2026-10-27 68 | `FS store job → actual written bytes → s/MiB EMA → backpressure policy` | [`ed1a7307`](https://github.com/vllm-project/vllm/commit/ed1a7307950ab5e6593d25123579ed7ca998b350) | [数据幂等了，计账为什么还会错]({{ '/articles/vllm-kv-offload-transfer-receipt-actual-bytes-backpressure/' | relative_url }}) |
| 2026-10-28 69 | `worker quorum → reset fence → secondary JobResult → _jobs.pop → pin/metrics/EMA apply` | [`ebaa8124`](https://github.com/vllm-project/vllm/commit/ebaa8124755b10b956dc0b69082d9a94c12285d6) | [一个 completion 到底只能算几次]({{ '/articles/vllm-kv-offload-completion-exactly-once-apply/' | relative_url }}) |
| 2026-10-29 70 | `promotion failure → logical MISS → old-chunk quarantine → release event → fresh-address reuse` | [`36d4ef65`](https://github.com/vllm-project/vllm/commit/36d4ef654a83e227216b0c0b55cf4041d96b1675) | [失败不等于 DMA 已停]({{ '/articles/vllm-kv-offload-promotion-deferred-release-late-dma-fence/' | relative_url }}) |
| 2026-10-30 71 | `P2P load timeout → immediate failure → deferred chunk → AbortAck/session close → release` | [`83bae492`](https://github.com/vllm-project/vllm/commit/83bae4923f65a7508ba600fbfcecb8022577df1b) | [超时不是释放证明]({{ '/articles/vllm-p2p-load-timeout-abortack-session-release/' | relative_url }}) |
| 2026-10-31 72 | `round_seq → session reap → ZMQ peer identity → late control message → connection epoch fence` | [`17550580`](https://github.com/vllm-project/vllm/commit/17550580e932f15e772185847382d3ae4211f5ec) | [ROUND_SEQ 不是连接代数]({{ '/articles/vllm-p2p-connection-epoch-late-control-message-fence/' | relative_url }}) |
| 2026-11-01 73 | `_peer_gen → retired transfer census → source pin/registration retention → process-restart fence` | [`3a90cc6f`](https://github.com/vllm-project/vllm/commit/3a90cc6fd0504b52bf47d58e8d70cff4b03f2c19) | [进程重启后谁证明旧 RDMA 已失权]({{ '/articles/vllm-p2p-process-restart-peer-generation-retired-transfer-census/' | relative_url }}) |
| 2026-11-02 74 | `promotion target → deferred release → late terminal → session-close asymmetry → restart-safe ownership` | [`ea836290`](https://github.com/vllm-project/vllm/commit/ea836290a7166f7d5b8efb1ae6ef1e2b2faa8b56) | [Session Close 不是复用凭证]({{ '/articles/vllm-p2p-session-close-consumer-slot-quarantine/' | relative_url }}) |
| 2026-11-03 75 | `deferred chunk → capacity census → prepare_write(None) → MISS/recompute → observable release` | [`8cf12773`](https://github.com/vllm-project/vllm/commit/8cf1277362aef963a71cf6860c28387acf6ecb90) | [Quarantine Capacity 与 MISS Backpressure]({{ '/articles/vllm-quarantine-capacity-admission-backpressure/' | relative_url }}) |
| 2026-11-04 76 | `public reset → secondary drain → primary reset → worker reset fence → promotion reopen` | [`d3fb7166`](https://github.com/vllm-project/vllm/commit/d3fb7166e0ac9db82158129face12ae28209757a) | [Drain Contract 与 Worker Fence]({{ '/articles/vllm-reset-drain-worker-fence-backing-retention/' | relative_url }}) |
| 2026-11-05 77 | `main fail-closed → mirror topology → remote slot WRITE/READ → worker quorum → unknown-completion fail-stop` | [`46f36fa2`](https://github.com/vllm-project/vllm/commit/46f36fa294559d080edc61a09e5b57826218a2bf) | [Region Mirror 的 Job Fence]({{ '/articles/vllm-region-mirror-job-fence-timeout-generation-ownership/' | relative_url }}) |
| 2026-11-06 78 | `head owner crash → generation fence → registration revoke census → fresh backing → rebuild activation` | [`70455184`](https://github.com/vllm-project/vllm/commit/7045518494fdf62472947e38fdbe9367ecbd1b71) | [Mirror Generation 与 Rebuild Census]({{ '/articles/vllm-mirror-generation-registration-revoke-rebuild-census/' | relative_url }}) |
| 2026-11-07 79 | `TransferResult → anonymous count → reset fence → generation/job-seq/rank receipt → quorum rebuild` | [`8176238c`](https://github.com/vllm-project/vllm/commit/8176238c97f982ddc266e8bacb2aca9e11926af7) | [Late Completion Fence 与 Quorum Rebuild]({{ '/articles/vllm-job-sequence-late-completion-fence-scheduler-quorum-rebuild/' | relative_url }}) |
| 2026-11-08 80 | `durable job ledger → unknown quarantine → vector watermark → snapshot manifest CAS → segment GC` | [`fd8f3f39`](https://github.com/vllm-project/vllm/commit/fd8f3f398e0b720f58a682edf2888549cea71451) | [Job Ledger 的 Crash-safe Compaction]({{ '/articles/vllm-job-ledger-unknown-transfer-quarantine-retired-generation-compaction/' | relative_url }}) |
| 2026-11-09 81 | `unknown quarantine → backend reset/MR revoke certificate → verified capacity release` | [`3b33a845`](https://github.com/vllm-project/vllm/commit/3b33a845c6733a50aafae933c10ac0be0f18be93) | [Backend Reset Certificate 与 Capacity Release]({{ '/articles/vllm-backend-reset-certificate-registration-revoke-capacity-release/' | relative_url }}) |
| 2026-11-10 82 | `deferred release → durable release intent → generation-fenced allocator CAS → crash replay` | [`05caae03`](https://github.com/vllm-project/vllm/commit/05caae03c20f69436ff7ec23ded339ea104f1a01) | [Crash-safe Capacity Ledger 与 Allocator CAS]({{ '/articles/vllm-crash-safe-capacity-ledger-release-intent-allocator-cas/' | relative_url }}) |
| 2026-11-11 83 | `deferred debt → age×bytes/closure slope → admission escalation → scoped reset` | [`c3cee35a`](https://github.com/vllm-project/vllm/commit/c3cee35ab85ccd1b9f2fb618927d4aa93183dd61) | [Quarantine Debt 与 Admission Escalation]({{ '/articles/vllm-quarantine-debt-age-bytes-closure-rate-admission-escalation/' | relative_url }}) |
| 2026-11-12 84 | `LoadResult peer provenance → per-peer debt → hysteresis admission → deterministic Golden` | [`3319c629`](https://github.com/vllm-project/vllm/commit/3319c629a148c8f7ce088445911d9db4119af134) | [Per-peer Quarantine Controller]({{ '/articles/vllm-per-peer-quarantine-controller-debt-attribution-hysteresis-golden/' | relative_url }}) |
| 2026-11-13 85 | `primary HIT → unpinned window → protected eviction → atomic promotion admission` | [`c07d58dc`](https://github.com/vllm-project/vllm/commit/c07d58dc82d75f7d1a947b3264b460384ec3e18d) | [Guaranteed Headroom]({{ '/articles/vllm-guaranteed-headroom-protected-hits-concurrent-promotion-admission/' | relative_url }}) |
| 2026-11-14 86 | `P2P timeout → deferred release → release witness → generation fence → headroom re-entry` | [`555ae7d1`](https://github.com/vllm-project/vllm/commit/555ae7d1d1989dbf21abb6cee96d8f2cf810ff74) | [Backend Fence 后恢复 Headroom]({{ '/articles/vllm-backend-fence-release-witness-generation-fence-recovery-golden/' | relative_url }}) |
| 2026-11-15 87 | `secondary HIT → primary reservation → allocation failure → MISS/recompute → optional revisioned retry` | [`a16bfee1`](https://github.com/vllm-project/vllm/commit/a16bfee11b92f1809628a8bd1f4bd70cdcb9b576) | [Primary 满了为何直接 MISS]({{ '/articles/vllm-primary-full-miss-capacity-revision-fair-retry/' | relative_url }}) |
| 2026-11-16 88 | `promotion allocation failure → prefix truncation → token budget → recompute debt → wait-or-recompute Golden` | [`1bf414e9`](https://github.com/vllm-project/vllm/commit/1bf414e97acf7563297726531f702cdbea6b2921) | [Promotion MISS 的重算成本]({{ '/articles/vllm-promotion-miss-recompute-cost-wait-or-recompute/' | relative_url }}) |
| 2026-11-17 89 | `normal lookup side effects → async tri-state peek → boundary interval → cross-step debt conservation` | [`3ea7fcdc`](https://github.com/vllm-project/vllm/commit/3ea7fcdc98380289bb496de0ffff24a2746c9c77) | [反事实 Prefix 的无副作用观测]({{ '/articles/vllm-counterfactual-prefix-side-effect-free-peek-attribution/' | relative_url }}) |
| 2026-11-18 90 | `logical token map → CUDA Graph padding → batch GPU Event → conserved diagnostic allocation` | [`a2915755`](https://github.com/vllm-project/vllm/commit/a2915755bf1dcaf80623e36d079713bfb190c1e7) | [共享 Batch 的 Padding 与 GPU Time 守恒]({{ '/articles/vllm-token-debt-gpu-time-padding-cost-conservation/' | relative_url }}) |
| 2026-11-19 91 | `SchedulerOutput → DP/graph shape → per-rank GPU Event → fail-closed evidence join` | [`79897d9f`](https://github.com/vllm-project/vllm/commit/79897d9f47cfe9727749a79253c5b220e71acb39) | [Cost Conservation Golden 的 Join 契约]({{ '/articles/vllm-cost-conservation-step-join-graph-bucket-dp-timing/' | relative_url }}) |
| 2026-11-20 92 | `Trace Replay token path + exact BenchBatch/KV context → fail-closed paired fixture` | [`07e4d6b9`](https://github.com/vllm-project/vllm/commit/07e4d6b957f70075b132b7e0c05c649dcbd0d4b7) | [Paired Replay Fixture]({{ '/articles/vllm-paired-replay-fixture-trace-exact-batch/' | relative_url }}) |
| 2026-11-21 93 | `forced token → real logprob → canonical KV/state digest → fail-closed equivalence` | [`2f170a0f`](https://github.com/vllm-project/vllm/commit/2f170a0fed20fd84dfcf6da2a3a8188a32f67e4e) | [Paired Replay Golden]({{ '/articles/vllm-paired-replay-golden-token-logprob-kv-state-digest/' | relative_url }}) |
| 2026-11-22 94 | `ForwardBench state restore → in-graph Event → rank MAX → AB/BA paired transaction` | [`8c17e469`](https://github.com/vllm-project/vllm/commit/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1) | [Paired Replay 测量事务]({{ '/articles/vllm-paired-replay-measurement-transaction-ab-ba-validation-timing/' | relative_url }}) |
| 2026-11-23 95 | `PP stage graph → correlated timeline → first/last critical path → paired bubble attribution` | [`edccd1e3`](https://github.com/vllm-project/vllm/commit/edccd1e39ede897504babb9a50aa8bba26089bbb) | [PP Paired Timing]({{ '/articles/vllm-pp-paired-timing-stage-timeline-critical-path/' | relative_url }}) |
| 2026-11-24 96 | `exact PP fixture → microbatch identity → clock/timeline/Golden join → terminal PairEvidence` | [`66e8914f`](https://github.com/vllm-project/vllm/commit/66e8914fc93c1b49f27fda3da33b6f1126d37a37) | [PP PairEvidence]({{ '/articles/vllm-pp-pair-evidence-microbatch-clock-abort/' | relative_url }}) |
| 2026-11-25 97 | `PP stage failure → device/CPU timeout → topology revision → terminal reconciliation` | [`b3bad87e`](https://github.com/vllm-project/vllm/commit/b3bad87eb137c6d2fedda152ff2d3e3df3a32952) | [PP Partial-rank Failure]({{ '/articles/vllm-pp-partial-rank-failure-timeout-topology-reconciliation/' | relative_url }}) |
| 2026-11-26 98 | `RankTerminal → AttemptFinal → atomic per-case commit → crash replay` | [`ed686cce`](https://github.com/vllm-project/vllm/commit/ed686ccec527b48de4c8a67927184933886f062a) | [PP AttemptFinal]({{ '/articles/vllm-pp-attempt-final-atomic-case-commit-crash-replay/' | relative_url }}) |
| 2026-11-27 99 | `external launcher → sideband mailbox → RankTerminal/MISSING → AttemptFinal` | [`3aad861c`](https://github.com/vllm-project/vllm/commit/3aad861c8dcd5101b865bb846615a5f9425b426d) | [PP RankTerminal Sideband]({{ '/articles/vllm-pp-rank-terminal-sideband-mailbox-missing-rank/' | relative_url }}) |
| 2026-11-28 100 | `calibration → P2P wait → graph replay → gather → durable terminal accept` | [`e5515106`](https://github.com/vllm-project/vllm/commit/e5515106efc2cbdd51c84a5428062c6b5db90566) | [PP Fault Matrix]({{ '/articles/vllm-pp-fault-matrix-five-injection-points/' | relative_url }}) |
| 2026-11-30 101 | `device/CPU ProcessGroup → executor RPC → FT recovery → launcher containment` | [`6d779a4f`](https://github.com/vllm-project/vllm/commit/6d779a4ff1f8d1e5dd4c7990bb8c314f40b9cba5) | [PP Deadline Budget]({{ '/articles/vllm-pp-deadline-budget-nccl-gloo-rpc-launcher/' | relative_url }}) |
| 2026-12-01 102 | `RPC absolute deadline → queue remaining → evidence/cleanup reserve` | [`08c86d27`](https://github.com/vllm-project/vllm/commit/08c86d27333cce0d8ac73c587e562394bf1ae0be) | [PP Deadline Propagation]({{ '/articles/vllm-pp-deadline-propagation-remaining-budget/' | relative_url }}) |
| 2026-12-02 103 | `UNHEALTHY admission fence → device synchronize → state cleanup → recovery vote` | [`24e6c762`](https://github.com/vllm-project/vllm/commit/24e6c762001615ae2f48512cdaf56869c166aab7) | [PP Device Generation Fence]({{ '/articles/vllm-pp-device-generation-fence/' | relative_url }}) |

| 2026-12-04 104 | `post-DP-sync fault → dirty KV eviction → retry vote → 100-chunk stream resume` | [`c74eab17`](https://github.com/vllm-project/vllm/commit/c74eab17f1fdf681ee4e02c640779a677470b200) | [FT Retry Golden]({{ '/articles/vllm-ft-retry-golden-stream-resume-proof-boundary/' | relative_url }}) |
| 2026-12-05 105 | `outer call_id → inner FIFO drain → timeout late reply → epoch/seq fence` | [`77b6d4ea`](https://github.com/vllm-project/vllm/commit/77b6d4ea221378f0c5e7e10ea70360bb25aaa6fc) | [Generation-tagged RPC Reply]({{ '/articles/vllm-generation-tagged-rpc-reply-late-response-fence/' | relative_url }}) |

## 既有专题（课程前置资料）

- [v0.22.1 EngineCore 基类]({{ '/articles/vllm-enginecore-source-walkthrough/' | relative_url }})：旧版本逐函数专题，后续课程会基于当前 `main` 标注漂移。
- [v0.22.1 EngineCore 派生类]({{ '/articles/vllm-enginecore-subclasses-source-walkthrough/' | relative_url }})：EngineCoreProc/DP/Ray 专题。

## 已覆盖符号

- `LLM.generate`
- `OfflineInferenceMixin._add_completion_requests`
- `OfflineInferenceMixin._render_and_add_requests`
- `OfflineInferenceMixin._add_request`
- `OfflineInferenceMixin._run_engine`
- `BaseRenderer.render_cmpl`
- `LLMEngine.add_request`
- `LLMEngine.step`（仅前端返回边界）
- `InputProcessor.process_inputs`
- `InputProcessor.assign_request_id`
- `InputProcessor._validate_prompt_len`
- `EngineCoreRequest`
- `EngineCoreClient.make_client`
- `MPClient.__init__`
- `SyncMPClient._send_input`
- `MsgpackEncoder.encode/_encode_tensor`
- `MsgpackDecoder.decode/_decode_tensor`
- `TensorIpcSender/TensorIpcReceiver`
- `EngineCoreProc.process_input_sockets`
- `EngineCoreProc._process_input_queue`
- `EngineCoreProc._handle_client_request`
- `EngineCore._process_aborts_queue`
- `EngineCore.step/step_with_batch_queue`
- `EngineCoreProc.process_output_sockets`
- `EngineCoreProc._send_msg_tracking_payload`
- `EngineCoreProc._send_engine_dead`
- `EngineCoreProc.run_engine_core/run_busy_loop/_process_engine_step`
- `UniProcExecutor.execute_model/collective_rpc/check_health`
- `MultiprocExecutor.execute_model/collective_rpc/take_draft_token_ids`
- `BackgroundResources.validate_alive`
- `AsyncLLM.output_handler/OutputProcessor.propagate_error`
- `StepLease/STEP_STARTED/STEP_COMPLETED`（建议协议）
- `Scheduler.sched_step_seq/processed_step_seq/deferred_frees`
- `Request.last_sched_seq`
- `AsyncGPUModelRunnerOutput.get_output`
- `AsyncGPUModelRunnerOutput.__init__/get_output`（copy-stream event 与 device tensor lifetime）
- `WorkerProc.enqueue_output`（device event 到 response MQ 的可见性边界）
- `Scheduler._free_request_blocks/_drain_deferred_frees`
- `GPUWorker.shutdown`、`GPUModelRunner.shutdown/_cleanup_profiling_kv_cache`
- `CuMemAllocator.release_pools/_python_free_callback`
- `DeviceWorkToken/DeviceCompletionWitness/ResetWitness`（第 45 章建议协议，尚未合入）
- `StepToken/supervisor_epoch/member_token`（建议协议）
- `BackgroundResources.validate_alive`
- `MPClient.ensure_alive/start_engine_core_monitor`
- `make_zmq_socket`
- `EngineCore.preprocess_add_request`
- `EngineCore.add_request`
- `Request.__init__`
- `Request.from_engine_core_request`
- `RequestStatus`
- `Scheduler.add_request`
- `Scheduler._enqueue_waiting_request`
- `Scheduler.finish_requests`
- `Scheduler._free_request`
- `EngineCoreRequestType`
- `Scheduler.schedule`（waiting flow）
- `Scheduler._get_local_prefix_cache_hit`
- `KVCacheManager.get_computed_blocks`
- `KVCacheManager.allocate_slots`
- `KVCacheManager.record_prefix_cache_stats`
- `KVCacheBlocks`
- `NewRequestData.from_request`
- `SchedulerOutput`
- `Scheduler.schedule`（running flow 与 preemption rollback）
- `Scheduler._preempt_request`
- `Scheduler._update_after_schedule`
- `Scheduler._make_cached_request_data`
- `CachedRequestData`
- `EngineCore.step`（SchedulerOutput 执行与返回主链）
- `Executor.execute_model`
- `WorkerWrapperBase.execute_model`
- `GPUWorker.execute_model`
- `GPUModelRunner.finish_requests`
- `GPUModelRunner.add_requests`
- `GPUModelRunner.update_requests`
- `GPUModelRunner.gather_batch_req_state`
- `GPUModelRunner.prepare_inputs`
- `GPUModelRunner.prepare_attn`
- `GPUModelRunner.execute_model`（v2）
- `RequestState.add_request/remove_request/apply_staged_writes`
- `BlockTables.append_block_ids/apply_staged_writes`
- `BlockTables.gather_block_tables/compute_slot_mappings`
- `InputBuffers`
- `InputBatch`
- `SamplerOutput`
- `AsyncOutput.__init__/get_output`
- `ModelRunnerOutput`
- `GPUModelRunner.sample_tokens`
- `Scheduler._update_after_schedule`
- `Scheduler.update_from_output`
- `Scheduler._update_request_with_output`
- `AsyncScheduler._update_request_with_output`
- `check_stop`
- `Scheduler._handle_stopped_request`
- `Scheduler.finish_requests`
- `Scheduler._free_request/_free_blocks/_free_request_blocks`
- `CommonAttentionMetadata`
- `build_attn_metadata`
- `DefaultModelState.prepare_attn`
- `FlashAttentionMetadataBuilder.build`
- `Attention.forward`
- `get_attention_context`
- `unified_kv_cache_update`
- `unified_attention_with_output`
- `FlashAttentionImpl.do_kv_cache_update`
- `FlashAttentionImpl.forward`
- `reshape_and_cache_flash`
- `GPUModelRunner.sample`
- `Sampler.add_request/apply_staged_writes`
- `Sampler.__call__`
- `Sampler.apply_sampling_params`
- `Sampler.sample`
- `SamplingStates`
- `gumbel_sample`
- `gumbel_block_argmax`
- `compute_topk_scores`
- `GPUModelRunner.execute_model/sample_tokens`（ModelRunner V2 PP path）
- `PPHandler`
- `PendingRecv`
- `compute_need_sampled_mask`
- `GPUModelRunner.update_pp_decode_requests`
- `GPUModelRunner.postprocess_sampled`
- `GPUWorker.execute_model`（PP IntermediateTensors send/recv）
- `MultiprocExecutor._get_output_rank`

- `Executor.get_class/execute_model/collective_rpc`
- `MultiprocExecutor.execute_model/sample_tokens/collective_rpc/_get_output_rank`
- `FutureWrapper`
- `WorkerProc.worker_busy_loop/enqueue_output/handle_output`
- `GPUWorker.execute_model`
- `AsyncIntermediateTensors`
- `RayDistributedExecutor._execute_dag/_compiled_ray_dag`
- `RayWorkerWrapper.execute_model_ray`
- `RayExecutorV2`
- `BatchDescriptor`
- `CudagraphDispatcher.initialize_cudagraph_keys/dispatch/get_capture_descs`
- `GPUModelRunner._prepare_inputs`（CUDA Graph dispatch 与 DP re-dispatch）
- `coordinate_batch_across_dp`
- `_run_ar/_post_process_cudagraph_mode/_post_process_dp_padding`
- `ForwardContext/set_forward_context`
- `CUDAGraphWrapper/CUDAGraphEntry`
- `GPUModelRunner.capture_model`

- `TorchCompileWithNoGuardsWrapper.__init__/__call__`
- `support_torch_compile`
- `VllmBackend.__call__`
- `split_graph`
- `SplitItem`
- `should_split`
- `PiecewiseCompileInterpreter.call_module`
- `PiecewiseBackend.__init__/__call__`
- `RangeEntry`
- `wrap_with_cudagraph_if_needed`
- `generate_execution_code/compile_execution_fn`
- `CompilationConfig.set_splitting_ops_for_v1`
- `Attention.forward`（custom-op output allocation/mutation boundary）

- `completion.api_router.create_completion`
- `with_cancellation/listen_for_disconnect`
- `OpenAIServingCompletion._create_completion/completion_stream_generator`
- `merge_async_iterators`
- `AsyncLLM.add_request/_add_request/generate/abort`
- `RequestOutputCollector`
- `OutputProcessor.abort_requests/process_outputs`
- `InputProcessor.assign_request_id`（Serving internal ID 生命周期）
- `AsyncMPClient.abort_requests_async`
- `EngineCoreProc.process_input_sockets`（ABORT 双队列）
- `EngineCore._process_aborts_queue`
- `Scheduler.finish_requests/_free_request/_free_request_blocks/_drain_deferred_frees`（取消释放路径）

- `EngineCoreOutput/EngineCoreOutputs`（Serving Host 输出协议）
- `AsyncMPClient._ensure_output_queue_task/get_output_async`
- `AsyncLLM._run_output_handler/generate`（正常输出路径）
- `RequestState.make_request_output/_new_request_output/_new_completion_output`
- `OutputProcessor.process_outputs/propagate_error`（collector 投递与错误广播）
- `RequestOutputCollector.put/get/get_nowait`
- `RequestOutput.add`
- `OpenAIServingCompletion.completion_stream_generator`（SSE 序列化与流内错误）
- `SamplingParams.stream_interval`（请求级降频）

- `CompletionRequest.prompt/n`（多 prompt 与 parallel sampling 输入）
- `OpenAIServingCompletion._create_completion`（per-prompt generator 创建与 P-way fan-out）
- `AsyncLLM.add_request/_add_request`（`n>1` child admission）
- `ParentRequest.__init__/_get_child_sampling_params/get_child_info/get_outputs`
- `merge_async_iterators`（single fast path、P-way task map 与关闭）
- `OpenAIServingCompletion.completion_stream_generator`（二维 choice index 展平）

- `completion.api_router.create_completion`（header 前 JSONResponse 与 streaming 200 分界）
- `GenerateBaseServing._raise_if_error/_convert_generation_error_to_streaming_response`
- `GenerateBaseServing.create_streaming_error_response`
- `create_error_response/sanitize_message`
- `FinishReason.ERROR/GenerationError/EngineGenerateError/EngineDeadError`
- `RequestResponseMetadata.final_usage_info`
- `PrometheusStatLogger.counter_request_success`（`finished_reason` label）
- `OpenAIServingCompletion.completion_stream_generator`（error payload、`[DONE]` 与 cancellation 分界）

- `MPClient.start_engine_core_monitor/_format_exception/get_output_async`（fatal error 双路检测与规范化）
- `AsyncLLM._run_output_handler/is_running/errored/check_health/dead_error`
- `OutputProcessor.propagate_error`（全活跃请求异常广播）
- `RequestOutputCollector.put/get`（Exception 覆盖 pending output）
- `health`（EngineDeadError → HTTP 503）
- `watchdog_loop/terminate_if_errored`
- `VLLM_KEEP_ALIVE_ON_ENGINE_DEATH`
- `engine_error_handler`（非 streaming fatal response 与即时终止检查）

- `EngineCore.step/step_with_batch_queue`（Executor future 等待与 commit 闸门）
- `MultiprocExecutor.execute_model/sample_tokens/collective_rpc/get_response`
- `FutureWrapper.result/_wait_for_response`
- `MultiprocExecutor.start_worker_monitor/_ensure_worker_termination/shutdown`
- `EngineCoreProc._send_engine_dead`（timeout fatal 收敛）
- `UniProcExecutor.collective_rpc/execute_model`
- `AsyncOutputFuture.result`
- `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`
- `VLLM_ENGINE_ITERATION_TIMEOUT_S`
- `VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS`

- `EngineCore.log_error_detail`
- `dump_engine_exception/_dump_engine_exception`
- `prepare_object_to_dump`
- `NewRequestData.anon_repr/CachedRequestData.anon_repr`
- `Scheduler.make_stats`（fatal path 的聚合统计与 drain/reset 副作用）
- `WorkerProc._execute_worker_rpc`
- `MultiprocExecutor.execute_model/collective_rpc`
- `MultiprocExecutor._run_worker_monitor/register_failure_callback/shutdown`
- `BackgroundResources.validate_alive/_format_exception`
- `AsyncLLM.output_handler`（fatal fan-out）
- `OutputProcessor.propagate_error`
- `tests.v1.shutdown.test_forward_error.evil_forward/test_async_llm_model_error/test_llm_model_error`
- `wait_for_gpu_memory_to_clear`
- `test_ray_v2_executor_worker_death/test_ray_v2_executor_shutdown`
- `test_worker_kill_survivor_unhealthy_and_dead_rejects_retry`
- `tests.v1.executor.test_multiproc_executor_timeout`

- `AsyncLLM.shutdown`（cleanup exception propagation）
- `run_engine_core`（active exception 与 `finally` cleanup）
- `EngineCore.shutdown`（Executor/Scheduler/global cleanup ordering）
- `Scheduler.shutdown`（publisher/connector/ec_connector ordering）
- `MultiprocExecutor.shutdown` / `_ensure_worker_termination`
- `WorkerProc.shutdown`
- `GPUWorker.shutdown`
- `GPUModelRunner.shutdown`
- `MultiConnector.shutdown`
- `TieringManager.shutdown`
- `P2PTieringManager._drain_inflight_for_shutdown`
- `vllm.v1.utils.shutdown`

- `OutputProcessor.request_states/parent_requests/external_req_ids`
- `OutputProcessor.propagate_error/_finish_request/abort_requests`
- `EngineCoreProc._handle_shutdown/has_work`
- `Scheduler.finish_requests/_free_request/_free_blocks/_free_request_blocks`
- `Scheduler.deferred_frees/sched_step_seq/processed_step_seq`
- `KVCacheManager.free/pop_blocks_for_free`
- `BlockPool.ref_cnt/free_block_queue/null_block/get_usage/reset_prefix_cache`
- `GPUModelRunner.finish_requests/_remove_request/shutdown`
- `tests.v1.core.test_deferred_block_free`

- `EngineShutdownState`
- `EngineCoreProc.run_engine_core/_handle_shutdown/_send_engine_dead/process_output_sockets`
- `EngineCoreOutputs`
- `BackgroundResources.validate_alive`
- `CoreEngineProcManager.shutdown/monitor_engine_liveness`
- `get_engine_process_shutdown_timeout`
- `rust::engine-core-client::transport::run_output_loop`
- `ElasticState._progress_removing_engine`（`SHUTDOWN_COMPLETE` notification）
- `DPSupervisor._shutdown_children`
- `_join_processes_with_timeout`
- `dump_engine_exception/prepare_object_to_dump`

- `Executor.get_class`
- `RayWorkerHandle.actor/rank/local_rank/node_id/run_ref`
- `RayWorkerHandle.run`
- `RayExecutorV2.start_worker_monitor/_join_monitor_thread/shutdown`
- `RayDistributedExecutor.shutdown/check_health`
- `CoreEngineActorManager.shutdown`
- `ExecutorWithExternalLauncher._init_executor/_distributed_args`
- `UniProcExecutor.shutdown/check_health`
- `test_ray_v2_executor_worker_death/test_ray_v2_executor_shutdown`
- `tests/distributed/test_torchrun_example.py`
- `rust::engine-core-client::tests::python_compat`
- `WorkerProc.shutdown`（response MQ 与真实 Worker cleanup 的生命周期边界）
- `ZmqEventPublisher`（bounded queue/HWM/in-memory replay pattern）
- `ShutdownEvent/ShutdownMailbox/DurableCollector`（本文提出的设计接口，尚未合入）

- `kill_process_tree`
- `v1.utils.shutdown/_shutdown_subprocesses`
- `_SubprocessWrapper.join/monitor_subprocess`
- `MultiprocExecutor._ensure_worker_termination`
- `WorkerProc.make_worker_process`
- `DPSupervisor._shutdown_children`
- `_join_processes_with_timeout`
- `Executor.get_class`
- `WorkerProcHandle.proc`
- `RayWorkerHandle.run_ref`
- `RayExecutorV2.start_worker_monitor/shutdown`
- `ExecutorWithExternalLauncher._distributed_args`
- `UniProcExecutor.shutdown`
- `WorkerWrapperBase.global_rank`
- `ProcessFinal/GroupFinal`（本文提出的设计接口，尚未合入）

- `vllm.v1.utils.shutdown`（TERM、shared-deadline join、KILL tree 边界）
- `CoreEngineProcManager.__init__/shutdown`（partial start 与 manager finalizer）
- `MultiprocExecutor._ensure_worker_termination`（grace→TERM→KILL）
- `CoreEngineActorManager.shutdown`（actor kill 与 placement-group removal）
- `ExecutorWithExternalLauncher.shutdown`（rank-local cleanup boundary）
- `OwnerLease/KillIntent/MemberFinal/GroupFinal`（建议协议）
- deterministic failpoint / replay oracle（建议测试接口）
- `AsyncLLM.shutdown`（API teardown 到 EngineCore owner 的公开关闭入口）
- `OwnerLease/OperationLease/MemberKey`（本文建议协议，尚未合入）
- split-brain reconciliation 与 backend generation fence（第 41 章建议状态机）
- `EngineCoreSentinel.handle_command/retry`（`UNHEALTHY` 恢复与 `DEAD` 拒绝边界）
- `BackendQuery/BackendQueryVerdict/RecoveryRecord`（第 42 章建议协议，尚未合入）
- `TERMINAL_MATCH/LIVE_MATCH/LIVE_DIFFERENT_GENERATION/NOT_FOUND_UNPROVEN`（建议 reconciliation verdict）
- MP direct-child handle/pidfd、Ray actor attempt、launcher job attempt（建议 evidence identity）
- `tests/entrypoints/launchers/test_shutdown.py::_assert_children_cleaned_up`（当前排除 zombie）
- `BatchExecutionDescriptor`
- `CudaGraphManager.capture/dispatch/run_fullgraph/release_graphs`
- `GPUModelRunner.capture_model/needs_cudagraph_capture`
- `CUDAGraphWrapper/CUDAGraphEntry/clear_all_graphs`
- `capture_pool/capture_outside_cumem_pool`
- `ElasticEPScalingExecutor._release_cuda_graphs/warm_and_capture`
- `WorkspaceManager.lock/unlock`
- `GraphGenerationToken/RecaptureFinal`（第 47 章建议协议，尚未合入）
- `RecaptureDecisionDeadline/GraphKeyFinal/LocalGraphLease`（第 50 章建议协议，尚未合入）

- `CUDAGraphEntry`、`CUDAGraphWrapper.__call__/clear_graphs`
- `Executor.compile_or_warm_up_model`（all-worker collective capture boundary）
- `GPUModelRunner.capture_model/_warmup_and_capture/_capture_cudagraphs`
- `GPUModelRunner.profile_cudagraph_memory`（throwaway pool 与异常 teardown）
- `ReservationTicket/owner_epoch/reclaim_witness`（第 53 章建议协议，尚未合入）
- `CudagraphDispatcher.dispatch` 与 `GPUModelRunner force_eager`（per-batch eager gate）
- `CUDAGraphWrapper.clear_graphs/clear_all_graphs`（wrapper 级逻辑 retirement）
- `CuMemAllocator.discard/wake_up`、`CuMemBackend.suspend/discard/preserves_communicators`
- `GPUWorker.sleep/wake_up/discard`、`EngineCore.shutdown/run_engine_core`
- `QuarantineRecord/ResetAttempt/DeadlineDecision`（第 55 章建议协议，尚未合入）
- `CUDAGraphStat/CUDAGraphLogging.observe/generate_metric_table`
- `ModelCudaGraphManager.run_fullgraph`（persistent hidden-state slice 生命周期）
- `GraphHealthRecord/SentinelPolicy/RevalidationVerdict`（第 57 章建议协议，尚未合入）
- `SchedulingPolicy/PriorityRequestQueue/Request.__lt__`（当前 V1 静态 priority ordering）
- `RevalidationJob/RecoveryLease/RecoveryBudget`（第 59 章建议协议，尚未合入）
- `AsyncGPUModelRunnerOutput.async_copy_ready_event/get_output`、`GPUWorker._pp_send_work`（当前 completion/ownership fence）
- `BreakableCUDAGraphCapture.add_eager/replay`（capture 分段，不是任意 job cancellation）
- `RecoveryCheckpoint/StageReceipt/CANCEL_REQUESTED`（第 60 章建议协议，尚未合入）
- `ReceiptRecord/SnapshotRef/reader epoch/writer generation/GC tombstone`（第 62 章建议协议，尚未合入）
- `vllm.snapshot.controller.create_snapshot/restore_snapshot`
- `SnapshotManifest`、`write_manifest_atomic/read_manifest`、`_write_json_atomic`
- `LocalSnapshotTools.publish`、`write_ready_atomic`
- `GCTombstone/GCCheckpoint/immutable object set`（第 63 章建议协议，尚未合入）
- `GCClaim/owner_generation/AuditCheckpoint/capacity receipt`（第 64 章建议协议，尚未合入）
- `AuditCheckpoint/ReaderLease/absorbed_through/reader frontier/writer_closed_through`（第 65 章建议协议，尚未合入）

- `OffloadingWorkerMetadata.completed_jobs/mark_completed/aggregate`
- `OffloadingConnectorWorker.get_finished`（worker completion 生产与 transfer stats）
- `OffloadingConnectorScheduler._update_connector_output`（`pending_count` quorum）
- `OffloadingConnectorScheduler._reset_cache`（`_stale_job_threshold/_reset_fence` generation boundary）
- `TieringOffloadingManager._next_job_id/_register_job/_pop_job/_process_finished_jobs`
- `TieringOffloadingManager.lock/poll_tiers/reset_cache`
- `FileSystemTierManager.get_finished_jobs`、`DualQueueThreadPool.get_finished`
- `ACTIVE/APPLYING/APPLIED` 与 `(manager_epoch,tier_idx,job_id,attempt)`（第 69 章建议协议，尚未合入）
- `JobResult.deferred_release`、`_DeferredRelease`
- `CPUPrimaryTierOffloadingManager.defer_write_release/release_deferred_write/num_deferred_release_chunks`
- `TieringOffloadingManager._complete_promotion/_complete_deferred_releases/reset_cache`
- `TieringMetricsTracker.on_release_deferred/on_deferred_release_done`
- `test_deferred_release_*`、`test_defer_write_release_asserts_on_non_pending_key`、`test_reset_after_deferred_release_succeeds`
- `ClientRole._abort_load/collect_results/on_transfer_done/on_abort_ack/close`、`_InboundLoadState.release`
- `P2PSession._escalate_abort_ack_timeout/_disconnect/close`
- `P2PSecondaryTierManager.submit_load/_poll_once/_reap_dead_sessions/drain_jobs`
- `test_timed_out_load_holds_chunks_until_abort_ack`、`test_load_abort_ack_timeout_*`

- `CPUOffloadingManager._get_num_free_chunks/_allocate_chunks/prepare_store/complete_store/reset_cache`
- `CPUPrimaryTierOffloadingManager._deferred_release_chunk_ids/defer_write_release/release_deferred_write`
- `TieringOffloadingManager.lookup/_initiate_promotion/_complete_promotion/_process_finished_jobs/_complete_deferred_releases/reset_cache`
- `JobResult.deferred_release`、`SecondaryTierManager.drain_jobs`
- `TieringMetricsTracker.on_promotion_allocation_failure/on_release_deferred/on_deferred_release_done/_observe_active_transfer_stats`
- `test_timed_out_load_holds_chunks_until_abort_ack`、`test_cpu_manager` 的 pinned/full 分配路径、`test_tiering_metrics_tracker_records_promotion_allocation_failures`、`test_inference_reuses_a_finished_kv_request_id`
- `OffloadingConnector.get_num_new_matched_tokens`、`OffloadingConnectorScheduler.get_num_new_matched_tokens/_lookup`
- `TieringOffloadingManager.lookup/_initiate_promotion/_flush_pending_promotions/_complete_promotion/_complete_deferred_releases`
- `TieringMetricsTracker.on_release_deferred/on_deferred_release_done/on_promotion_allocation_failure/record_backpressure`
- `TieringOffloadingMetrics.DEFERRED_RELEASE_CHUNKS/DEFERRED_RELEASE_HOLD/PROMOTION_ALLOCATION_FAILURES`
- `EMABackpressureDetector.should_store/update/on_store_failed`
- `ClientRole._abort_load/abort_loads`、`_InboundLoadState.release/aborted_at/ack_expired`
- `test_deferred_release_misses_but_holds_chunks_until_released`、`test_deferred_release_restore_gets_a_fresh_chunk`、`test_deferred_release_partial_failure_holds_only_failed_chunks`

- `AsyncLookupManager.LookupState/LookupPhase/lookup/flush/drain_results/cleanup/_worker`
- `FileSystemTierManager.lookup/on_schedule_end/on_request_finished`、`FsAsyncLookupManager.batch_lookup`
- `OffloadingConnectorScheduler._maximal_prefix_lookup/get_num_new_matched_tokens` 的 `async_init` gate
- `PeekTicket/AttributionTrace/PRESENT-ABSENT-UNKNOWN`（第 89 章建议观测协议，尚未合入）

- `TraceReplayState.apply_trace`
- `LogprobsTensors/LogprobsLists`
- `AsyncOutput.__init__/get_output`（forced token/logprob D2H）
- `LogprobsProcessor.update_from_output/_update_sample_logprobs`
- `triton_reshape_and_cache_flash`
- `PairedReplayGolden/canonical live-state digest/mismatch taxonomy`（第 93 章建议协议，尚未合入）

- `ForwardPipelineExecutor`（PP forward benchmark 专用 external-launcher executor）
- `PipelineBench.run/_prepare_stage/_capture_stage/_stream`
- `PipelineClock.__init__/timestamp`
- `pipeline_timeline/pipeline_warmup_microbatches/clock_uncertainty_us`
- `test_bench_forward_pipeline`
- `PairKey/PairEvidence/stage gap/bubble taxonomy`（第 95 章建议协议，尚未合入）

## 已确认不变量

1. Renderer 负责用户输入到 `EngineInput`；InputProcessor 负责 `EngineInput` 到 `EngineCoreRequest`。
2. `SamplingParams/PoolingParams` 在请求内 clone 后再验证和补默认值。
3. `external_req_id` 保留 API 身份；随机化后的 `request_id` 是 EngineCore 内部身份。
4. `EngineCoreRequest` 是 array-like msgspec wire struct，字段顺序具有协议意义。
5. offline 多请求先逐个加入 EngineCore，物理 batch 由 Scheduler 后续决定。
6. 批量加入中途失败时，前端 abort 已加入请求。
7. MP ADD wire 为 ROUTER identity、单字节 request type、msgpack payload 和可选 auxiliary frames。
8. 默认大 tensor 走 ZMQ auxiliary frame；`torch_shm` 才走共享内存/OOB queue，且当前限制为 spawn、单 DP/TP/PP rank。
9. EngineCore input IO thread完成 decode、multimodal cache 恢复、`Request` 构造和 grammar init，再交给 busy loop 的 `input_queue`。
10. `send_multipart(copy=False)` 保证 Python buffer 保活并避免 msgpack 聚合复制，但不承诺跨进程端到端零拷贝。
11. ABORT 同时进入 `aborts_queue` 和 `input_queue`：前者在 model output 提交前抢占，后者保持 ADD/ABORT 顺序；正确性依赖 Scheduler abort 幂等。
12. 普通与 batch-queue step 都必须在 `scheduler.update_from_output` 前处理执行期间到达的 abort，使最终 step 取消保持 `FINISHED_ABORTED`。
13. reusable msgpack `bytearray` 只有在首帧 `MessageTracker.done` 后才能复用；`max_reuse_bufs` 仅限制空闲池，不限制发送中的 `pending`。
14. ZMQ HWM=0 与无界 Python queues 优先吸收 backlog，不提供有界应用层背压；慢消费者可能将压力转化为内存和尾延迟。
15. EngineCore failure 通过 in-band `ENGINE_CORE_DEAD` sentinel 与本地进程 out-of-band monitor 两条路径汇聚到单向 `engine_dead` latch。
16. `Request` 在 input IO thread 构造，但 `Scheduler.requests/waiting/running` 只能由 busy loop 修改。
17. `Scheduler.add_request` 是 Host 侧逻辑 admission：计算 block hashes 并建立状态，但不分配 KV block。
18. `Scheduler.requests` 是 canonical registry；`waiting`、`skipped_waiting`、`running` 引用同一 `Request` 对象。
19. grammar、remote KV、streaming input 等异步依赖未满足时进入 `skipped_waiting`，仍属于活请求。
20. finished Request 可能因 connector 延迟释放而暂留 registry；存在于 `requests` 不等于仍可调度。
21. waiting request 的物理 admission 以 `KVCacheManager.allocate_slots()` 成功为界；prefix hit、token budget 与 sequence slot 均不是充分条件。
22. waiting allocation 失败时，请求不出队、状态不转 RUNNING、token/input budget 不扣减；FCFS 主路径在队首容量失败时停止继续接纳。
23. 首次入场时 `Request.num_computed_tokens` 只提交本地/外部 cache 已覆盖的进度，本 step 的 `num_scheduled_tokens` 只有在 ModelRunner 输出回到 Scheduler 后才成为已计算进度。
24. prefix cache 查询统计在成功 allocation 后记录；未调度的重试不计数，避免 cache hit rate 被重试次数放大。
25. `SchedulerOutput` 传递 Host 侧 request/block/token 计划；设备 tensor 和 slot mapping 属于 ModelRunner 边界。
26. running request 的 KV continuation 仍以 `KVCacheManager.allocate_slots()` 成功为物理边界；返回 `None` 会触发 victim 选择，而不是产生部分 allocation。
27. FCFS preemption 取 running 队尾；PRIORITY 取数值优先级最低、同优先级到达最晚的 running 请求；两者都不以重算 FLOPs 为目标函数。
28. victim 若已进入本轮 batch，必须同步撤销 token/input/encoder budget、spec metadata 与新 block 计划，保证 `SchedulerOutput` 不包含已重置请求。
29. preemption 释放请求对 KV blocks 的所有权并把 `num_computed_tokens` 清零，但保留 token 历史；恢复进度只能由重新确认的 local/external prefix hit 建立。
30. resumed request 必须替换 Worker/ModelRunner 中的旧 block IDs，不能按普通 cached request 追加；ModelRunner v2 用完整 `NewRequestData`，v1 用 `CachedRequestData.resumed_req_ids` 表达同一不变量。
31. async preemption 必须隔离旧 step 的 in-flight/stale output；队列状态变化与迟到 model output 共同构成正确性协议。
32. ModelRunner v2 的 request slot 是固定容量资源：从 `scheduled_new_reqs` 占用，到 `finished_req_ids/preempted_req_ids` 上报后释放；Scheduler admission 必须计入仍持有 Worker slot 的暂停请求。
33. v2 same-step preempt+resume 必须按 `finish_requests → add_requests` 顺序先 purge 再重建；new/resumed block IDs 用 overwrite，cached continuation 才能 append。
34. request-slot canonical block table 与 current-batch `input_block_tables` 是两层状态；`idx_mapping` 把稀疏 request slot gather 成紧凑 batch row。
35. `slot_mapping` 将 position 映射为物理 KV slot；`CP_SIZE=1` 时为 `block_id × block_size + block_offset`，DCP 下还必须按 interleave/rank 将非本地 token 写成 `PAD_SLOT_ID`。
36. `InputBuffers`、`input_block_tables`、`slot_mappings` 是持久设备 buffer；每 step 更新内容而不重建地址，是 full CUDA Graph 可复用的必要条件，但不是充分条件。
37. CUDA Graph padding 区必须从 actual token 尾部覆盖为 `PAD_SLOT_ID`，不能保留上一 batch 的有效 slot。
38. `Scheduler._update_after_schedule()` 会乐观增加 `num_computed_tokens` 与 `num_in_flight_tokens`；设备返回是对该乐观状态的 commit/rollback，而不是首次记录执行进度。
39. `AsyncOutput` 必须在 copy stream 完成前持有源 GPU tensor，并以 Event 作为 D2H 完成边界；`ModelRunnerOutput.sampled_token_ids` 进入 Scheduler 前已按每请求真实长度裁掉 padding。
40. speculative rejection 只回滚未接受 draft 对应的 computed progress；stale output 的 rejection 属于旧 request generation，不得再次作用于 preemption 后重置的计数。
41. 普通 async preemption 可按序交付迟到 token但不得污染重置计数；same-step resume/reset 或 connector handoff 的 `drop_stale_output` 必须丢弃旧 token，避免同一 position 被提交两次。
42. stop 判断必须逐 token 发生；spec batch 中途命中 EOS/stop/length 时，后续 token、logprobs 和 sampling mask 都必须按最终保留长度裁剪。
43. 前端收到 `finish_reason`、Scheduler 释放 KV ownership、connector 异步 job 释放额外引用、下一 SchedulerOutput 让 Worker purge request slot，是不同但有序的生命周期边界。
44. 异步消费者若寿命超过 Request，必须拥有 job/generation 级 identity 和资源引用；`req_id` 可在 preemption/resume 后复用，不能单独充当 ABA-safe 的工作单元身份。
45. Attention metadata 包含三个独立索引空间：`query_start_loc` 划分 packed query，`slot_mapping` 路由当前 K/V 写入，`block_table + seq_lens` 定义历史 KV 的 paged read 与有效边界。
46. split cache update backend 必须保证当前 K/V write 在 causal attention read 前可见；compiled/graph 模式依赖显式 dummy data dependency 保留隐藏副作用顺序。
47. graph padding 对 cache 必须无副作用：padding slot 为 `PAD_SLOT_ID`，padded block-table rows 不能残留上一 step 的有效物理页。
48. 写侧 slot metadata 与读侧 block table/seq lens 必须来自同一次 KV allocation；任一跨 request alias 都可能成为无异常的静默 KV 污染。
49. GPU v2 Sampler 的 temperature/top-k/top-p/min-p/seed 与 processor 子状态以稳定 request slot 为 owner；紧凑 batch 必须经 `idx_mapping/expanded_idx_mapping` 访问，不能以 row index 直接索引持久状态。
50. logits processor 的执行顺序属于采样语义：约束/bias/penalty/bad words/thinking budget 先于 temperature、min-p、top-k/top-p；被 mask 为 `-inf` 的 token 在后续变换和 Gumbel-max 中必须保持不可选。
51. native Gumbel 随机流由 request seed、logical token position 与 vocab lane 共同确定；`temperature=0` 必须跳过噪声并返回精确 argmax，batch row 重排不得成为显式 seed 的随机输入。
52. FlashInfer 等加速路径只有在能满足当前 mixed-batch 语义时才能使用；greedy、显式 per-request seed 或 processed logprobs 会触发 native fallback。
53. raw 与 processed logprobs 是不同的外部观察语义；`SamplerOutput` 的 GPU token 只有经过 AsyncOutput D2H 与 Scheduler commit 后才成为请求历史。
54. PP 非末 stage 只产生 `IntermediateTensors`；final hidden states、LM Head、logits 与 sampling 由 last PP stage 持有。
55. `PPHandler` 不广播整个 `SamplerOutput`；只广播设备状态收敛所需的 sampled IDs、`num_sampled` 与 `num_rejected`，而 EngineCore 只从 last-PP/TP0 output rank 接收 canonical `ModelRunnerOutput`。
56. deferred sampled output 必须以 request-slot generation 过滤；相同 `idx_mapping` 在 free/reuse 后不是同一生命周期，失配 row 必须映射为 `-1`。
57. sampled-token collective 必须在所有 PP ranks 上保持 skip 决策、调用顺序、shape/dtype 和 stream lifetime 对称；任一失配可能成为 collective hang 而非普通 Python 异常。
58. Multiproc 与 Ray V2 把同一 `SchedulerOutput` 控制计划按同一 RPC 顺序投递给所有 TP/PP workers；所有 layer owner 必须据此更新本地 request/KV state。
59. PP hidden-state 数据沿相同 TP lane 从前一 stage 异步发送到后一 stage；发送 buffer 在 handle 完成前不得复用，TP collective 与 PP P2P 共同构成不可拆分的 step。
60. `PCP=1` 时 canonical output rank 是 last PP stage 的 TP0；唯一的是 Scheduler 的模型 token commit，KV/EC connector sideband 仍可从多 rank 聚合。
61. 非输出 rank 的 Python 异常不保证直接进入 unique-reply RPC；故障可见性还依赖 collective 传播、execute timeout 或 worker process liveness monitor。
62. 任一 rank 部分失败后，未知完成度的 forward/KV side effect 不能作为部分成功提交；当前系统采用 Executor/Engine fail-stop，而非单-rank step recovery。
63. `BatchDescriptor` 是 graph replay 的最小显式 key：FULL 通常保留精确 `num_reqs/uniform`，PIECEWISE 可放宽这些字段；任何影响命令序列的状态都不能被错误省略。
64. DP ranks 的 runtime CUDA Graph mode 取最小值（`NONE < PIECEWISE < FULL`）；只要一个 rank 不能录图，全部 rank 必须采用兼容的更弱路径。
65. 同步 mode 非 NONE 时，DP graph token envelope 取各 rank 本地 padded token 数的最大值；ModelRunner 必须用该 mode 与 token 数重新 dispatch，并验证 descriptor 一致。
66. graph key 一致不是充分条件：持久输入 `data_ptr`、workspace 地址、collective 参与者/顺序和 padding 无副作用语义也必须稳定。
67. `CUDAGraphEntry` 是 rank-local 长寿命资源，与 compiled module/runner 同寿命而非 request 同寿命；未知 shape 应在 dispatch 层回退 eager，不能在 capture 关闭后偷偷新录图。

68. `torch.compile(fullgraph=True)` 只保证 Dynamo 得到完整 FX graph；vLLM backend 仍可在其后按 `splitting_ops` 主动 partition。
69. FX-level split 必须使用 `keep_original_order=True`；KV update 与 attention 还需 dummy tensor dependency 保留隐藏写读顺序。
70. splitting region 不进入 `PiecewiseBackend`；attention 之间的 non-splitting regions 才被 Inductor 编译并包成 PIECEWISE `CUDAGraphWrapper`。
71. attention output 在 custom op 外分配，custom op 通过 mutation schema 原地写入；allocation、mutation 与后继消费的 partition ownership 必须一致。
72. `RangeEntry` 选择 Inductor runnable，`BatchDescriptor` 选择 CUDA Graph replay；两层 shape 路由解决不同问题，不能互相替代。
73. `PiecewiseBackend` 在构造期编译或加载全部 range；运行时 shape 越界必须失败，不能临时扩张编译/capture 集合。
74. splitting ops 的默认集合不仅含 attention，还在 FX early-partition 路径加入 KV-cache update，以隔离 string layer identity 并保住重复 layer artifact 复用。
75. tuple/getitem、`torch.Size` 和 empty allocation 不能任意穿越 AOT submodule 边界；splitter 必须重写或合并这些节点，同时保持 mutation 语义。
76. Streaming response 返回前由 `with_cancellation` 监听 `http.disconnect`；返回后由 `StreamingResponse` 关闭 stream iterator，取消必须沿 `completion_stream_generator → merge_async_iterators → AsyncLLM.generate` 传播。
77. `AsyncLLM.generate` 捕获 `CancelledError/GeneratorExit` 时必须以 collector 的 internal request ID 调用 `abort(internal=True)`；external ID 只用于公开 fan-out/批量身份。
78. Serving abort 先从 `OutputProcessor.request_states` 删除本地状态，再发远端 ABORT；迟到 `EngineCoreOutput` 因无 state 被忽略，不能重新进入已取消 stream。
79. ABORT 的 eager queue 保证执行期间到达的取消先于 `update_from_output`，ordered input queue 保证 ADD/ABORT 相对顺序；双路径正确性依赖 Scheduler finish 幂等。
80. 显式 external abort 可向仍存活消费者产生 `finish_reason=abort` 的 final output；disconnect 路径消费者已取消，二者共享 cleanup 机制但外部可观察语义不同。
81. 请求 terminal 与 KV block 物理复用分离：在途 GPU 写未越过 `processed_step_seq` 时，blocks 必须进入 `deferred_frees`，不能因 Host tombstone 提前复用。
82. `AsyncMPClient.outputs_queue` 没有 `maxsize`；socket reader 通过 `put_nowait` 与 output handler 解耦，因此 handler 落后会转化为 Host backlog，而非 Core 侧等待。
83. `VLLM_V1_OUTPUT_PROC_CHUNK_SIZE` 只限制单次 event-loop 占用时间，不限制 `EngineCoreOutputs`、ZMQ 或 request payload 容量。
84. `RequestOutputCollector` 至多持有一个 pending 对象，但 DELTA 会扩展该对象的 text/token_ids/logprobs；对象数有界不能推出 bytes 有界。
85. DELTA 按 `CompletionOutput.index` 追加并采用最新终态 metadata；CUMULATIVE 按 index 替换最新 snapshot，同时保留其他 choice index。
86. `stream_interval` 的 request 值只能高于 engine default；它降低 Host/SSE 事件频率，不是慢消费者容量协议。
87. collector 的 exception put 覆盖 pending data，保证失败优先于未发送普通 chunk；SSE 已开始后错误只能作为流内事件收敛。
88. 当前输出路径优先隔离 GPU/Core 与单个网络消费者；若要严格有界，必须在无损、上游不停和有限内存三者中显式选择拒绝或背压策略。
89. 多 prompt × `n>1` 是两级 fan-in：每 prompt 的 n 个 child 先经 `ParentRequest`/共享 collector 收敛，外层 merge 只接收 P 个 prompt generator。
90. `n>1` child 是独立 `EngineCoreRequest`，其 `SamplingParams.n` 被改为 1；parent identity、child set 与 output aggregator 都是 frontend Host 状态，不是 Scheduler group。
91. streaming parent finished 以所有 child 首次终态后 `child_requests` 归零为准；重复 child 终态不得再次进入公开输出。
92. `merge_async_iterators` 对每个 active source 最多持有一个 pending `anext`，task/state 上界为 O(P)，但整个调用的 Core request/KV 规模仍为 O(P×n)。
93. SSE `choice.index = local_choice_index + prompt_idx × n`；公开 index 与到达顺序解耦，跨 prompt 交错顺序不属于稳定协议。
94. `FIRST_COMPLETED` 提供 ready-source 及时转发，不提供 round-robin、配额或稳定 tie-break；work-conserving 不等于严格公平。
95. outer source 异常使整个 Completion call 失败并触发其余 source 的 close；单 prompt fast path 也必须显式 `aclose` 底层 generator，才能把关闭传播到 `AsyncLLM.generate` abort。
96. `StreamingResponse` 一旦开始发送，HTTP status 已固定为 200；后续 `ErrorResponse.error.code=500` 是 SSE payload 字段，不能改写 transport status。
97. `FinishReason.ERROR` 必须在 Serving 边界转成 `GenerationError`；连接仍可写时，GenerationError 与普通 Exception 都以 error data frame 后接 `[DONE]` 收敛。
98. `CancelledError`/generator close 不进入普通 `except Exception`，因此 disconnect 不保证 error frame 或 `[DONE]`；其正确性由 abort、tombstone、Scheduler/KV 最终释放定义。
99. `[DONE]` 只表示 SSE iterator 不再产生 event，不蕴含生成成功；客户端必须把已见 error payload 作为最终失败状态。
100. normal stream 尾部才赋 `RequestResponseMetadata.final_usage_info`；error 提前跳转到 catch 时没有 canonical final usage，partial usage 不能自动视为完整计费事实。

101. Core process monitor 与 output channel exception 两条检测路径最终汇入单向 `engine_dead` latch 和 `EngineDeadError`；上层不依赖具体 ZMQ/EOF/exit-code 形态。
102. `output_handler` 的 fatal catch 把同一个异常广播给所有 active collectors；collector 中 Exception 覆盖 pending normal output，错误优先于未消费数据。
103. `EngineDeadError` 是共享 EngineCore 的不可恢复终态；`generate()` 不再发送 per-request ABORT，因为 client/server shutdown 承担全局资源回收。
104. `resources.engine_dead` 或 `output_handler.done()` 任一成立都会使 `errored=True`；后续请求在建立 frontend state 和发送 ADD 之前被拒绝。
105. `/health` 仅在 `check_health()` 正常返回时给 200，只把 `EngineDeadError` 映射为 503；render-only server 固定 200。它检查 fail-stop health/admission，不检查 forward progress。
106. server watchdog 每 5 秒轮询；默认在 `errored && !is_running` 时设置 `server.should_exit`。keep-alive 只禁止 server exit，不恢复请求 admission，也不把 `/health` 改回 200。
107. 官方 Kubernetes/Helm 示例把同一 `/health` 同时用于 readiness 与 liveness，因此流量摘除和容器重启语义被合并；keep-alive 若用于诊断，需要独立的进程 liveness 设计。
108. 当前 `/health` 无法发现进程/handler 存活但 GPU/NCCL 不再前进；PR #45453 的 progress endpoint 方案已关闭且未合入，不能视为现有功能。
109. Multiproc `execute_model` 在 RPC 创建时绑定一个共享绝对 deadline；所有必要 response queue 消耗同一预算，不能按 rank 累加完整 timeout。
110. RPC timeout 只证明 deadline 前未收到必要响应，不证明 GPU/NCCL/MQ 根因，也不保证设备工作已取消。
111. worker process monitor 检测进程退出，不检测 alive-but-stalled forward progress；shutdown grace/TERM/KILL 是检测之后的资源回收阶段。
112. `SchedulerOutput` 只有在 `future.result()` 成功后才进入 `Scheduler.update_from_output`；timeout 时 completion unknown，不能在同一 Engine 中安全原地重试。
113. 当前 V1 runtime 未消费 `VLLM_ENGINE_ITERATION_TIMEOUT_S`；UniProc 对 alive GPU hang 没有由该变量提供的 60 秒 watchdog，不能把配置声明误作生效契约。
114. fatal dump 位于 `future.result/sample_tokens` 与 `Scheduler.update_from_output` 之间；它记录 Host 执行计划，不能证明 device completion。
115. normal step 与 batch queue 都必须用触发异常的 matched `SchedulerOutput` dump，不能错配到更新的一轮计划。
116. `dump_engine_exception` 必须 exception-free，诊断失败不能覆盖原始 model execution exception；`BaseException` 不属于该 dump 契约。
117. token/Tensor 脱敏是字段级协议：New/Cached request token 改为长度、Tensor 只留 metadata，但 SchedulerOutput 其他嵌套字段仍可能保留 request/block/spec/connector 数据。
118. `Scheduler.make_stats()` 是聚合观测而非 registry/KV snapshot；且会 reset prefix stats、connector stats 并 drain eviction events。
119. 当前 dump 只写进程内 logger，没有持久化文件、原子提交、schema version 或跨 rank 一致性边界。
120. fatal evidence 只能证明 scheduler intent 与当时可读的 Host 聚合状态；SIGKILL/native crash、日志截断和设备内部进度仍是明确盲区。
121. fatal 正确性必须分为 F1 故障检测、F2 请求收敛、F3 进程收敛、F4 逻辑资源收敛和 F5 设备资源收敛；任一单层通过都不能替代其余层。
122. forward-error shutdown 测试直接证明 TP=1/2 下在途请求 fatal fan-out、new admission 拒绝和粗粒度 GPU memory 回落，但没有直接断言 Scheduler/KV/connector/Worker state 精确归零。
123. Worker monitor 通过 OS process sentinel 检测 death 并关闭整个 Worker group；alive-but-stalled Worker 只能由 RPC deadline 覆盖。
124. Worker 被 SIGKILL 后不能再提供自身 cleanup acknowledgement；应断言进程消失、parent-owned IPC/actor refs 清理和设备 baseline，而不是虚构 victim 侧逻辑回执。
125. multiprocess timeout 现有直接测试验证 deadline clamp、剩余时间与 FIFO drain 的单元语义；真实 withheld-response 到 ENGINE_CORE_DEAD、collector fan-out 和资源收敛仍无直接 E2E。
126. 进程退出或显存低于阈值只证明地址空间/设备资源粗粒度收敛，不能反证 KV refcount、connector job 与 Worker request state 走过正常逻辑释放路径。

127. `EngineCore.shutdown`、`Scheduler.shutdown` 与 `GPUWorker.shutdown` 的顶层语义是串行 fail-fast；前置 owner 抛异常会跳过后续独立 owner。
128. `run_engine_core()` 的 `finally` cleanup 若再抛异常，可能遮蔽正在传播的原始 fatal exception；`_send_engine_dead()` 已发出并不等价于诊断根因仍被保留。
129. 独立 sibling 可以 best-effort 全部尝试并聚合异常；存在资源依赖时，前置 quiescence 失败必须阻止后置资源销毁，避免 use-after-unmap 一类错误。
130. 任意 C/CUDA cleanup 若在同一进程内不可抢占，就无法同时保证“后续 owner 一定运行”和“总时间严格有界”；硬 deadline 必须由可终止的进程边界承担。
131. `OutputProcessor.propagate_error()` 只向 collector 投递异常；frontend registry 的删除由 `_finish_request` 或 `abort_requests` 完成，error delivery 与 registry zero 必须分开断言。
132. Request finished、从调度队列移除、从 Scheduler registry 删除、KV block 回到 free queue、Worker slot 删除是不同生命周期节点，不能用前一节点替代后一节点。
133. `deferred_frees` 在 newest in-flight step 的 output 处理前持有 blocks；`requests==0` 时它仍可能非空，物理复用必须等待 device completion fence。
134. BlockPool 的 null block 永久占用一个物理块；无 request ownership 时 `num_free_blocks == num_gpu_blocks - 1`。refcount 为零的 prefix-cached block 可以仍保留 hash 并位于 free queue。
135. `GPUModelRunner.shutdown()` 通过 synchronize、断引用、GC 与 allocator cleanup 尝试回收设备资源，但没有结构化 active-slot/tensor-byte 回执；显存回落和进程退出都不能补写进程内 census。
136. fatal `ENGINE_CORE_DEAD` 在 `EngineCore.shutdown()` 之前发送，只证明 fatal detector 已触发；clean shutdown 当前也没有 owner-specific final acknowledgement。
137. fatal sentinel 绕过 `EngineCoreOutputs`，因此不携带 `engine_index`、phase、cause 或 cleanup evidence；Python 与 Rust receiver 都只把它升级为统一 dead error。
138. DP/TP shutdown aggregate 的成功条件必须量化所有 expected ranks；missing final 是显式失败终态，不能从分母中删除。
139. shutdown progress 必须用 generation 与 report sequence 隔离旧实例迟到、重复和乱序帧；PID、request ID 或单向 bool latch 均不足以防 ABA。
140. generic process manager 在本层使用同一 monotonic deadline，但跨机/跨 owner 不能比较裸 monotonic timestamp；应由 parent 持有总预算并逐层传递剩余时间。
141. shutdown evidence 必须遵循 record-before-destroy：危险 owner 开始前先发 `started`，成功返回后才可发 `completed`；只有 started 时后续状态仍为 unknown。
142. accepted progress 的 owner 必须比被观察 child 活得更久；parent 内存 latest view 可抗 child crash，durable checkpoint 才能进一步抗 supervisor crash。
143. collector 必须先比较 generation，再在同一 `(generation, engine_index, rank)` 内比较 `report_seq`；旧代高 sequence 不得覆盖当前代。
144. parent deadline 到达时必须保留每个 expected rank 的最近证据，并为缺 final 合成 `abandoned_by_deadline/completion_unknown`，不得缩小 expected set。
145. shutdown progress 必须是有界 Host 控制帧；原始 prompt/tensor、无界 repr 和未经定义的 child monotonic timestamp 不能进入稳定 wire contract。
146. cleanup evidence 与 containment evidence 是正交维度；`isolated/reaped` 不能升级为 `completed`。
147. backend adapter 只能统一 `request_cleanup/observe_progress/isolate/confirm_gone/checkpoint_terminal` 的语义，不能假设 MP `join`、Ray actor state 和 torchrun rank exit 是同一原语。
148. Ray V2 的 `run_ref→rank` 能定位 actor death，但 `ray.kill`、`RayActorError` 与 run-ref ready 都只证明 actor isolation，不证明 device cleanup final。
149. external launcher 每个进程的 `rpc_rank=0` 是本地 RPC 身份；跨 rank aggregate 必须使用全局 `RANK`，expected-set 和强杀权属于 torchrun/elastic supervisor。
150. late ack 能否进入结果取决于 terminal checkpoint 前是否 durable-accepted，而不是 sender 声称的本地发送时间；terminal 发布后只能进入诊断区。
151. adapter 无法确认进程/actor/rank 已消失时，containment 也必须保持 unknown；不能因为已调用 kill 就释放可能被旧 generation 触碰的共享资源。
152. 当前 `ENGINE_CORE_DEAD` 与普通输出共用 socket，且 fatal sentinel 先于 `EngineCore.shutdown()`；它不能承载 post-cleanup final。
153. MP `WorkerProc.shutdown` 在真实 `worker.shutdown()` 前关闭 response MQ，因此业务 RPC 通道在生命周期上不能承担 Worker cleanup terminal evidence。
154. shutdown sideband producer 必须 non-blocking 且 bounded；progress 可以 latest-wins，terminal 必须拥有不可被 progress 驱逐的独立容量。
155. child 写 terminal slot、collector 内存接受与 WAL durable ACK 是 L0/L1/L2 三种证据；只有 L2 final 可改变 terminal aggregate。
156. collector 按 `(generation, global_rank, owner, seq)` 幂等收敛；terminal checkpoint 后的 late/old event 只能进入诊断区。
157. parent-owned WAL replay 只接受 length/CRC 合法的 durable 前缀；torn/CRC-invalid record 之后不能拼接成功证据。
158. Python/Rust wire schema 必须 versioned、bounded、numeric-code based；不能把任意 exception repr、prompt 或 Tensor 放入稳定 shutdown protocol。

159. shutdown durability 至少分为 collector memory accept、page-cache write、WAL sync 与 terminal checkpoint publish；只有对应 sync 成功后的 offset 才能进入 durable high-water。
160. WAL recovery 必须在首个 length/CRC/schema 非法 frame 处停止；搜索后续 magic 继续拼接可能把 payload 随机字节伪造成成功证据。
161. frame CRC 只证明字节完整，不证明 generation、rank、owner、seq 或状态迁移合法；恢复必须在 CRC 后继续执行协议校验。
162. sync 后 ACK 前 crash 允许 producer 重发；同 key/seq 且 payload 相同应幂等收敛，不同 payload 必须作为 conflicting duplicate fail closed。
163. atomic terminal publish 需要 temp-file sync、rename 与 parent-directory sync；rename 的原子可见性不能单独证明断电持久性。
164. terminal checkpoint 只能引用已同步 WAL prefix，并保存 expected set 与 high-water；replay 不得从实际出现的 ranks 反推 expected set，也不得用 reap 合成 device cleanup completed。
165. durability 是 evidence enhancement，不是 containment prerequisite；collector 的 `ENOSPC/EIO/slow fsync` 不得阻塞或续期 supervisor deadline。
166. ACK 只覆盖 successful sync prefix；short write、sync `EIO` 或阻塞不能推进 `durable_end`，CRC 也不能把未同步 tail 升级为 durable。
167. `sync_cutoff <= contain_deadline - reap_reserve`；group commit 只能消费 cutoff 之前的预算，尾部时间归 TERM/KILL/reap owner。
168. durability verdict 与 containment verdict 正交：证据可降级为 unknown/failed，而 expected-rank set 与隔离动作仍必须完整保留。
169. `SIGKILL` 只证明 supervisor 发起强制终止；`exitcode/sentinel`、`join/waitpid` 与 descendant-domain empty 分别是 S1/S2/S3 证据，不能互相替代。
170. KILL 后必须消费同一 containment deadline 的 `reap_reserve`；逐进程等待不能为每个 rank 重开完整 timeout。
171. direct-child `join` 只证明该 child 已 reap；递归 PID 快照不能稳定证明 shutdown 期间没有新 fork、逃逸或重新托管的后代。
172. 裸 PID 不是 generation-safe identity；跨枚举与发信号的正确性需要 process handle、`pid+create_time` 校验或 pidfd/cgroup 等更强原语。
173. containment terminal 只有在 owned direct handles 已回收且 descendant verdict 明确后才能冻结；超时必须记录 `kill_sent_reap_timeout/tree_unknown`，不能记录 complete。
174. MP、Ray 与 external launcher 可以共享 `ProcessFinal` 语义，但不能共享 `join()` 原语；终态证据必须由真实 owner 生产。
175. MP parent 持有 direct `BaseProcess` handle，因此有权 join/reap；Ray runtime 与 external supervisor 分别拥有 actor OS process 和 rank group，vLLM driver/rank 只能请求并观察。
176. backend-neutral verdict 与 backend-specific evidence 正交；`direct_reaped`、`actor_terminal`、`launcher_reaped` 不能压成无来源的 success bool。
177. external launcher 的 rank-local cleanup 不能升级为 group containment；expected set 必须按 `global_rank/RANK` 聚合，并由 supervisor 发布 group final。
178. final identity 至少绑定 `(generation, owner_scope, global_rank, evidence_ref)`；旧 PID、旧 actor 或旧 launcher attempt 的迟到 terminal 必须被拒绝。
179. create 与 register 是两个提交点；create 成功而 register 未持久化时，registry absence 不能证明 member 不存在，必须 discovery 或 quarantine。
180. destructive action 必须遵守 durable intent-before-action；动作已生效而 ACK 丢失时，恢复只能重放同一 operation，不能生成无 generation 的新 kill。
181. operation id 只在同一 member generation 与 owner epoch 内有效；同 id 同 payload 可幂等，同 id 不同 payload 必须 fail closed。
182. terminal observation、MP direct reap、durable member final 与 group checkpoint 是四个单调证据层，不能跨层推断。
183. takeover golden 必须在 create/register/kill/reap/final/checkpoint 的前后确定性崩溃；只靠 sleep 驱动的 E2E 不能证明 ACK-loss 窗口。
184. checkpoint 只能聚合 durable、generation-matched finals；volatile cache、PID absence 或旧 epoch late-final 不能补齐 expected member set。
185. failure detector、本地 timeout 与 eventual cache 都不能授予 destructive action authority；takeover 必须由 linearizable CAS 产生单调 `owner_epoch`。
186. 只在 final acceptance 检查 epoch 不足以 fencing；action 开始前必须取得绑定 `MemberKey + generation + op_seq + action` 的 `OperationLease`。
187. operation lease 过期只撤销尚未开始的权限；action 已开始、ACK 丢失或 holder 崩溃时必须进入 `ACTION_UNKNOWN`，不能推断未执行。
188. linearizable registry fencing 与 backend target fencing 正交；plain PID、可复用 rank 或无 attempt 的 PG 名称都不能阻止失租旧 owner 误杀新 generation。
189. registry quorum 不可达时 destructive path 必须 fail closed；liveness 降级为 `containment_unknown/quarantine`，不能用本地缓存伪造权限。
190. 分区恢复只接受当前 epoch、generation-matched 的 backend proof；旧 epoch late final 和同 operation id 不同 payload 必须拒绝。
191. `ACTION_UNKNOWN` 表示 destructive action 可能已生效但 canonical terminal 尚不可证明；lease expiry、ACK loss 或 owner crash 都不能把它降级为“未开始”。
192. Backend query 必须使用 journal 中原始 `MemberKey`；当前同名/PID/rank 对象不能回填为旧 target，`LIVE_DIFFERENT_GENERATION` 必须 fence 旧 operation。
193. backend evidence 与 registry authority 正交：backend 证明 attempt 状态，linearizable current epoch 决定谁能接受 evidence、retry action 或写 durable final。
194. `NOT_FOUND` 只有在 attempt-scoped authoritative tombstone 下才能成为 terminal；普通列表缺失、PID absence 或 rank-local disappearance 只能是 unproven absence。
195. MP 的 `direct_reaped`、Ray 的 `actor_terminal` 与 external launcher 的 `launcher_reaped` 可映射到统一 verdict，但必须保留原始 evidence class 和 owner scope。
196. reconciliation replay 必须由 durable journal、current owner epoch、expected member set 与 backend snapshot 确定；同一输入重复执行不能重复计数、重定向 target 或改变 canonical final。
197. process KILL/exit、ModelRunner output 可提交、device work 完成与 physical range 可复用是四种不同证据；任何一层都不能未经 adapter 证明自动升级到下一层。
198. 正常 async scheduling 中，copy stream 先等待 default stream，`AsyncGPUModelRunnerOutput.get_output()` 再同步 event；因此 response MQ 可见性可支撑同进程 `processed_step_seq`，但 event 丢失后不能成为 crash recovery witness。
199. `deferred_frees` 保护的是当前 Scheduler 生命周期和 FIFO step 顺序；其 seq 未绑定 engine/context generation，进程重启后不能据此释放旧 generation ranges。
200. graceful `GPUModelRunner.shutdown()` 的 device synchronize 与强制 `proc.kill()` 是不同路径；KILL 绕过 Python cleanup，当前 parent 侧没有结构化 context teardown/reset evidence。
201. completion unknown 时，KV、activation、workspace 或 connector range 必须 quarantine；只有同 generation completion witness 或覆盖该 scope 的 authoritative reset/teardown witness 才能归还 allocator。
202. 显存 used-bytes 下降是资源回收观测，不包含 event identity、range、context generation 或 reset scope，不能单独证明旧 work 不会影响新 allocation。
203. CUDA Graph descriptor 只证明 shape、模式与 LoRA/microbatch 兼容；graph executable、input/KV/workspace address 与 context/communicator generation 必须另有生命周期保证。
204. workspace 或其他 captured storage 变化前必须先关闭旧 graph admission；Elastic EP 的安全顺序是 release graph、unlock/grow、warmup/capture、lock 后再恢复 replay。
205. `data_ptr()` 数值相等不能排除 allocation/context ABA；跨 reset replay 必须绑定 execution generation，不能依赖偶然的 virtual-address reuse。
206. Sleep Mode 保留 graph 的前提不是普通 reset，而是同一 worker/context 内 graph pool 内容与 virtual mapping 的原址备份恢复；不满足该 witness 时必须 recapture 或 eager。
207. profiling graph 绑定 minimal KV 与 throwaway pool，只能用于估算；真实 KV 初始化后必须丢弃并重捕获，相同 descriptor 不能升级其 lifetime。
208. `CUDAGraphEntry` 先于实际 capture 创建；entry 存在不是 local-ready witness，必须同时验证非空 live graph、descriptor 与当前地址代际。
209. durable ticket 能恢复 intent、owner epoch 与 rank final，不能序列化或复活 worker 进程内的 `cudaGraphExec_t`；worker attempt 死亡必须 recapture 或 eager。
210. reservation lease expiry 只转移协调 authority，不证明 shared pool 已释放；逻辑 budget 返还必须等待 generation/census-bound reclaim witness。
211. coordinator crash 且 workers 存活时可以查询并续用 local graph；持有 handle 的 worker crash 时，同名 durable `LOCAL_DONE` 只能用于对账，不能授权 replay。
212. Python registry 为空、graph handle 失效、pool 引用归零、allocator segment 可复用和 device-free bytes 上升是不同回收证据，不能互相越级替代。
213. owner takeover 必须以单调 epoch fence 旧 publish；查询超时或 ledger/handle/pool 三方不一致时保持 reservation/quarantine 并走 eager。
214. quarantine deadline 只授权“停止等待并选择下一动作”，不能把 `UNKNOWN` 升级为 `RECLAIMED`，也不能替代 handle retirement、lease drain 或 allocator witness。
215. service state 与 capacity state 必须分离：某 graph key 可以 `EAGER_ONLY` 继续服务，同时旧 reservation 保持 `HELD/UNKNOWN`。
216. reset 前必须先 fence new replay、drain generation-bound lease，再 retire handle、执行 allocator/context action，最后读取 fresh census；倒序会与在途 replay 形成 use-after-retire/unmap。
217. `CUDAGraphWrapper.clear_graphs` 只清当前 wrapper entry，`clear_all_graphs` 清本进程所有 wrapper；二者都不是 physical-memory reclaim witness，也不是 per-key API。
218. `CuMemAllocator.discard("cudagraph")` 的作用域是当前 allocator 中该 tag 的全部 mapped allocation，不是单个 `BatchDescriptor`；记录 reset scope 时不得降格为 KEY。
219. 最小故障域是恢复全部被破坏不变量所需的最小真实作用域：key routing、wrapper entries、worker context、TP rank/communicator generation 与 engine control state 分层判断。
220. reset 完成后仍需 current owner/revision、fresh worker attempt/context generation、expected-rank handshake、旧 lease=0 与同 revision pool/allocator census 才能结束 quarantine 和返还预算。
221. V1 priority ordering 是静态 (priority, arrival_time, request_id)；arrival time 只在同 priority 内破平局，当前不存在跨 priority aging。
222. time-varying effective priority 不能直接放进已有 heap comparator；aging 必须在调度边界显式提升到 deadline bucket 或重建有界候选集。
223. revalidation eligibility（generation、fingerprint、expected ranks、隔离状态）是 correctness gate，任何 utility、age 或 deadline 都不能越过。
224. recovery GPU time 与 temporary memory 是不同单位的硬预算；在线、恢复和 failure reserve 必须分别守恒，不能由单一 score 代替 admission。
225. deadline 只保证 job 获得服务决策与升级路径，不授权突破当前 GPU/显存预算；资源不足时应减载、defer 或升级 readiness。
226. RecoveryLease 到期只能阻止尚未开始的新阶段；已发起的 device work 必须由 completion/drain/reset witness 闭合，不能因 lease expiry 假定停止。
227. recovery 的安全抢占点必须落在 Host 可观察的 completion/ownership 边界；`SUBMITTED` 之后只能记录 cancel intent，不能立即返还 stream、buffer 或 reservation。
228. `CUDAGraphWrapper.replay()` 返回只表示 Host 已 enqueue；当前没有 per-graph cancel handle，device completion 仍需 event、synchronize、communication handle 或覆盖该 scope 的 reset witness。
229. persistent CUDA Graph output 是可被下一 replay 覆盖的工作区；跨 pause 保存普通 Tensor view 不能构成 checkpoint，必须复制到隔离存储或在 completion fence 后保存 digest。
230. `RecoveryCheckpoint` 只能保存 control intent、identity、stage receipt 与 snapshot reference，不能序列化或复活 worker 进程内 graph executable。
231. safe resume 必须重新验证 job attempt、graph/worker/context generation、fingerprint、expected ranks、capacity revision、reservation 与 snapshot receipt；任一不匹配都回退到更早安全点。
232. breakable CUDA Graph 的 graph/eager segmentation 只是 capture/replay 编排；若没有 side-effect receipt、static-buffer ownership 与 all-rank fence，segment boundary 不能自动升级为 safe preemption point。
233. TP/PP recovery checkpoint 是 group-level verdict；部分 rank 完成或旧 attempt 迟到 receipt 都不能授权 resume/commit。
234. 当前 initialized snapshot 以 `manifest.json` 的 single-assignment atomic install 作为 artifact 可见性提交点；payload 文件存在本身不构成 reader 可用证明。
235. `fsync(temp) → os.replace → fsync(artifact dir) → fsync(parent dir)` 保证 manifest 的完整可见与命名持久化，但当前没有 flush 全部 captured payload，因此不提供 unclean power-loss durability。
236. crash-safe reclamation 必须先 durable tombstone、后幂等 delete；删除 cursor 只用于加速，不能取代 manifest 可达性与 immutable object set。
237. tombstone 只授权删除其精确列出的 immutable keys；reader 若能绕过 manifest 直接寻址 payload，manifest 便不再是唯一可达性根，协议失效。
238. GC claim expiry 只撤销旧 owner 的 canonical commit authority，不证明其线程、网络 delete 或存储副作用已经停止。
239. 对 frozen、generation-scoped、不可复用的 tombstone key，重复 delete 与 missing 可以安全幂等；这允许旧/新 owner 并发执行物理清理，但不授权旧 generation 发布 checkpoint。
240. GC progress cursor 只优化扫描；最终 empty-census verdict 必须覆盖 tombstone 完整对象集合，不能信任单 owner 的本地进度。
241. `GCCheckpoint`、capacity release 与 tombstone compaction 必须以 current owner generation、tombstone digest 和 expected manifest revision 条件提交；相同 capacity receipt 只能应用一次。
242. 若对象 key 可复用、跨 snapshot 共享或 list 非强一致，则 immutable-set 推理失效，必须增加 object-version conditional delete、refcount/reader fence 或物理隔离。
243. checkpoint absorption 只改变新 reader 的重放起点，不自动证明旧 audit segment 已无读者；逻辑压缩与物理删除必须分开。
244. reader-safe cutoff 必须同时受 checkpoint 吸收边界、最慢 reader 所需 revision 和 writer-closed frontier 约束：`C_safe = min(C_absorbed, R_min - 1, W_closed)`。
245. 当前 `SnapshotManifest` 是 artifact 的 single-assignment truth；audit checkpoint、reader lease 与 `CURRENT` 指针应置于独立 control store，不能原地改写 `manifest.json`。
246. 新 checkpoint 必须先完整写入、校验与 fsync，再以 CAS 发布 `CURRENT`；发布前崩溃只留下可回收 orphan，发布后删旧 segment 前崩溃只造成重复存储。
247. terminal tombstone 的逐事件 detail 可在 reader/writer fence 通过后压缩，但必须保留 `snapshot_id`、`tombstone_digest`、`capacity_receipt_id` 与 `retired_revision`，以拒绝迟到 release 和同 key 重用。

248. GPU→CPU worker completion 与 CPU→secondary `JobResult` 是两套 identity/aggregation plane：前者以 worker quorum 归零，后者以 manager job ID 一次消费。
249. reset 前 job 的迟到 worker completion 不能再提交 store/load effect，但必须递减 `_reset_fence`，作为旧 DMA/worker 工作已排空的 flush witness。
250. 在 producer 至多报告一次且 apply 不抛异常的进程内契约下，secondary `_jobs.pop` 会让第二次 completion 在任何第二次 metrics、pin release 或 EMA effect 前 fail-fast。
251. manager lock 只保证 scheduler 与 tier-poll thread 串行 apply；它不提供 pop 后异常的 rollback、redo 或进程重启恢复。
252. durable `(epoch,tier,job,attempt)` receipt 的触发条件是 completion 能在 manager replacement 后 redeliver；当前本地进程内队列与控制 effect 一起消失，不能仅因“exactly-once”名义引入持久化热路径。
253. `completed_ids` 只能过滤完整 apply 后的重复，不能修复 `pop → metrics → pin release → EMA` 中途失败造成的 partial apply。
254. promotion 的 `success=False` 只提交逻辑失败，不证明异步 writer 已停止；physical chunk reuse 需要独立的 no-more-write witness。
255. deferred failure 必须从 cache policy 移除 key，同时保留 write-pending 计数并禁止 chunk 进入 free list；否则迟到 WRITE 可能破坏 fresh owner。
256. release handle 只表达地址何时可复用，不携带第二次 cache outcome；同一 job 的成功/失败仍只消费一次。
257. event 可由任意线程 set，但 allocator mutation 必须由 manager polling path 在其锁域内执行；secondary tier 不拥有 primary free list。
258. `reset_cache` 前各 tier 的 `drain_jobs` 必须闭合 deferred release，随后 manager 重新消费并断言 jobs、deferred table 与 metrics idle，才可复用整块 primary memory。
259. P2P load timeout 只提交逻辑失败；`AbortAck` 或 late `TransferDone` 才是 request-scoped release witness，missed ack 必须升级为 session teardown，不能直接把 timeout 当成地址安全证明。
260. 已报告失败的 P2P load 仍须由 `ClientRole` 保留，直到 release event set；`LoadResult → JobResult → _DeferredRelease` 只转移 release handle，不转移 primary allocator ownership。
261. `ROUND_SEQ` 只隔离同一 request 的 fetch round，不构成跨重连的 connection generation；session teardown 清理内存态，但 wire-level late message fencing 尚未完成。
262. 当前代码以 session close 作为 release boundary，但 PR/Issue 仍未证明 NIXL teardown 对 stalled remote WRITE 的硬件级 no-more-write 保证；代码事实与硬件充分性必须分开。

263. primary chunk pool 的稳定态守恒为 `N_total = N_unallocated + N_free_list + N_policy_resident + N_deferred`；deferred 已从 policy 删除但仍是物理占用。
264. `N_write_pending = N_normal_pending + N_deferred`；timeout 后提前递减 pending 或把 deferred 放回 free list，都会把未知 writer 的地址错误授权给新 owner。
265. `prepare_store/prepare_write` 只从未分配、free-list 和 policy 能完整驱逐的 idle chunk 取得容量；protected/pinned/deferred 任一导致候选不足时，整次分配原子返回 `None`。
266. secondary 命中但 primary promotion 分配失败时，当前 main 记录 allocation-failure 并返回 `MISS`，而非无限 `RETRY`；安全代价被转换成本地重算和潜在 GPU 压力。
267. tiering `PRIMARY_WRITE_USAGE_PERC` 表示 active promotion，CPU cache write usage继续包含 deferred；诊断 quarantine 必须联合 deferred gauge、hold histogram、CPU write usage 与 allocation-failure counter。
268. quarantine budget 或水位只能限制新的 promotion admission，不能把时间或容量阈值升级为旧 writer 的 no-more-write witness；释放仍需 terminal/fence evidence。
269. `DEFERRED_RELEASE_HOLD` 只在 release 时 observe；未结束 hold 是右删失样本，不能用完成样本 p99 证明当前最老 debt 有界。
270. deferred chunk 仍计入 write-pending，既不在 free list、也不可 eviction；因此 debt 会直接压缩 promotion headroom。
271. promotion allocation failure 是容量已经不足后的滞后信号；提前 admission 必须联合 current bytes、age×bytes、arrival/closure slope 与 conservative free headroom。
272. `free + evictable` 只是潜在 headroom，因为 protected keys 可让 eviction 返回 `None`；强 admission 保证应使用保守 free headroom，或显式建模保护集合。
273. secondary-store EMA backpressure 控制慢 store/cascade，不能替代 consumer-slot quarantine controller；二者只能联动，不能混为同一 closure signal。
274. oldest age 超过协议证据期限只能升级到 peer/session fault、disconnect/reset 或 fail-stop，永远不能直接授权 chunk reuse。

275. 当前 primary 容量不足不进入等待协议：secondary `HIT` 的 promotion reservation 返回 `None` 后，tiering 把它降级为 `MISS`，请求重算；因此 main 没有 waiter 可被“漏唤醒”。
276. 同进程容量 ownership 的线性化点是 manager lock 内完整 victim 选择与 `_allocate_chunks()` 返回具体 chunk IDs；瞬时 free/evictable 数字本身不是 reservation。
277. `release_deferred_write()` 只恢复 pool 供给，不绑定 request/waiter；`held.remove` 阻止重复 release，后续 `_free_list.pop()` 决定唯一消费者，当前不提供先失败者优先或 starvation 保证。
278. 若未来引入异步等待，最小正确顺序是 observe revision、在同一 allocator authority 下 enqueue/subscribe、recheck revision，再在 wake 后重新执行真实 reservation；revision 只能防 lost wakeup，不能授予 slot ownership。
279. strict FIFO 可给出不饥饿基线但会造成多-chunk 队首阻塞；bounded bypass/aging 若用于提高利用率，必须有显式上界、幂等取消与最终 head reservation，参数只能由重算成本和等待尾延迟实验校准。
280. promotion allocation failure 发生在 `TransferJob` 创建前：它没有 copy、job latency 或失败 key 的 primary ownership；现有 counter 只表示 attempt 数。
281. 直接性能后果是连续可信 prefix 缩短；Core 以 `num_new_tokens = request.num_tokens - num_computed_tokens` 将后缀纳入 token/input budget，代价可能跨多个 engine step。
282. 精确 allocation-failure debt 定义为 `oracle_boundary - actual_boundary`，不是 failure count × chunk size；首个 MISS 后未扫描的 secondary suffix 使反事实边界在 main 中不可见。
283. 正常 lookup 在 MISS 后继续会触发更多 promotion并改变被测容量；精确 attribution 需要无副作用 peek/shadow oracle，或明确只报告 actual recompute 与可复用上界。
284. wait-or-recompute 必须比较 capacity wait + promotion + reschedule 与 cause-tagged recompute GPU time/queue externality，并按模型、并发、prompt/tier 分桶；全局固定阈值没有证据基础。

285. production `lookup` 的语义是“查找并尽力使 KV 可消费”：secondary HIT 可触发 primary reservation、eviction、promotion、pending job 与指标，因此不能充当反事实观测。
286. FS secondary existence lookup 也不是纯函数：它创建 request-owned `LookupState`，经历 `PENDING→IN_FLIGHT→RESOLVED`，并依赖 reverse index、generation 与 cleanup。
287. scheduler 线程直接调用 synchronous `batch_lookup` 会违反 tier 非阻塞契约；反事实扫描必须使用独立、受限的异步 observer，而不能偷用 normal lookup state。
288. production lookup 将 backend/iterator error fail-closed 为 MISS；cost attribution 必须保留 `UNKNOWN`，否则会把不可观测错误当作不存在并系统性低估 debt。
289. counterfactual observation 只能提供带时间窗口的 lower/upper boundary，不授予 primary ownership，也不得回写 `num_computed_tokens` 或改变 SchedulerOutput。
290. 跨 step token charge 应取 scheduled interval 与 `[actual_boundary, observed_boundary)` 的交集；其累计值不得超过 boundary debt，必算 tail、abort 后工作与其他 cause 不得重复归因。
291. request identity 可存在于有界 trace，但不能成为 Prometheus 高基数 label；聚合维度只能保留 cause/tier/status 等受控集合。

## 前置依赖与版本注意

- 本课程以每章记录的 `main` commit 为准，不把 v0.22.1 专题中的实现自动视为当前事实。
- 直接向 InputProcessor 传 raw prompt、向 LLMEngine 传 `EngineCoreRequest` 均处于 v0.18 移除迁移期。

## 尚未解释的知识债

- 缺少统一 `PairedReplayGolden` schema、canonical logical KV/state digest、量化 scale/zero-point 与 Mamba/encoder/spec state adapter、expected-rank quorum、corruption injection、digest collision/version、validation overhead 和 CUDA Graph 污染测试；spec/non-spec 测试中的数值容差不能自动成为通用 paired replay 阈值。

- primary-full 路径仍缺已实现的 side-effect-free peek、跨 tier presence/consistency 契约、采样/QPS/in-flight budget、request-local trace retention，以及 FS/P2P store-delete race 与双请求 observer-noninterference Golden；下一步需把已有 token interval 归因接到 ModelRunner/GPU time，并区分 padding、batch sharing、queueing 与 graph bucket。main 也没有 Capacity Revision、waiter queue、取消或 fair retry Golden。

- 缺少未完成 deferred release 的 oldest-age、bytes、age×bytes、arrival/closure rate 与 per-peer attribution；缺少 safe-headroom/max-batch/recovery-reserve 参数来源、hysteresis controller、scoped reset 联动及真机 late-RDMA 容量压力 Golden。


- 缺少真实 `RevalidationJob/RecoveryLease/RecoveryBudget`、per-key traffic/cost estimator、mandatory-deadline bucket、动态 admission/LB 联动，以及 starvation、online spike、partial-rank 与 worker-crash 联合 Golden。

- 缺少实际 `OwnerLease/KillIntent/ProcessFinal/GroupFinal` durable registry、register-before-create token、orphan discovery、destructive-action epoch enforcement，以及 create/register/kill/reap/final/checkpoint 的 deterministic failpoint/replay oracle。
- 缺少 `BackendQueryVerdict/RecoveryRecord`、attempt-scoped tombstone、`ACTION_UNKNOWN` recovery loop、stable evidence reason 和 quarantine policy；尚无 journal + backend snapshot + epoch 的可执行 reconciliation oracle。
- 缺少 MP KILL 后 shared-deadline join/reap、pidfd/start-time identity 与 subreaper/cgroup；缺少 Ray actor run/restart-attempt query、external launcher job-attempt adapter，以及跨 backend zombie/PID-reuse/node-loss/launcher-crash/late-GPU-work golden。

- 缺少实际 `ShutdownEvent/ShutdownWAL/TerminalCheckpoint`、独立 collector process、stable durability reason、short-write/EINTR loop、preallocation/rotation、group-commit benchmark、ENOSPC/EIO/blocked-fsync fault matrix 和 crash-at-every-write harness。

- 缺少不可变、owner-specific 的 `ShutdownCensus` schema 与跨进程 shutdown generation；Core/Worker 死亡后只能标记 census unavailable，不能伪造全零。
- 缺少 BlockPool 守恒审计：非 null block refcount、free queue membership、request tables、deferred frees 与 Connector holds 尚无一次性一致性断言。
- Connector 没有统一 `pending_loads/pending_saves/stopped` 回执；各实现的 background job 与 transport quiescence 仍不可横向比较。
- Worker/ModelRunner 缺 active slots、in-flight batches、device synchronized 和 teardown-done 的结构化快照；allocator memory threshold 仍是弱证据。
- 缺少真实 `DeviceWorkToken/DeviceCompletionWitness/ResetWitness`、context generation 与 backend query；KILL 后 outstanding KV/activation/workspace ranges 没有可恢复的 quarantine registry。
- 缺少 range interval conflict index、quarantine 容量水位/admission backpressure，以及 CUDA/ROCm/MPS/IPC/RDMA reset scope 的 adapter/golden；CUDA Graph 已有 Elastic EP release/recapture 与 Sleep Mode 原址恢复专项路径，但仍缺统一 generation token、per-key manifest 与跨 rank atomic publish。
- 缺少 crash-at-kernel-launch/event-record/D2H/MQ-enqueue 每个边界的真机 late-write canary；现有 forward-error E2E 只验证 EngineDeadError 与显存阈值回落。

- `AsyncMPClient`/DP client 的 engine identity 选择、跨 producer 顺序和线程安全边界。
- hybrid KV groups 下 per-group prefix blocks 如何收敛为统一 `num_computed_tokens`，以及 partial-tail/CoW 的正确性边界。
- watermark、`scheduler_reserve_full_isl` 与 async KV load `reserved_blocks` 的容量策略和配置取舍。
- 多 prompt × `n>1` 的基本 parent/child 与两级 fan-in 已解释；仍缺 sampling streaming 的组合 E2E、单源异常/断连、admission 中途失败回滚、pending task/iterator close 与 KV 归零证明。
- multimodal cache 在线程池下的并发契约，以及 PR #50896 的最终结果。
- Rust EngineCore client 与 Python `EngineCoreRequest`/aux frame 的双向协议兼容测试。
- `torch_shm` 中 payload 发送失败后的 orphan tensor 清理与可观测性。
- 慢/断连 output consumer 下，`AsyncMPClient.outputs_queue` 对象数、collector payload bytes、ZMQ/SSE buffer 与 P99 的联合曲线尚未测量；需要 per-request byte/age 指标和明确的超限 abort/背压策略。
- 大量 waiting 请求的 Host metadata、prompt embedding 和 multimodal feature 内存曲线，以及服务层 admission 上限。
- `connector.on_new_request()` 抛异常时 queue/registry 的回滚原子性。
- EngineCore 硬失败的基本 fan-out、new-admission 拒绝、health 503 与 GPU cleanup 已解释；仍缺 DP/Ray/external launcher 同时失败、keep-alive 下 `request_states` retention、真实 Uvicorn watchdog/503/exit 时序。
- `/health` 不检查 forward progress；alive-but-stalled GPU/NCCL 只能等待其他 timeout/monitor。closed-unmerged PR #45453 未进入当前 `main`。
- `ENGINE_CORE_DEAD` 在 5 秒 output-thread join、4 秒 socket linger 与 frontend shutdown 竞争下的交付边界。
- victim selection 未纳入已计算 token、模型结构或实际重算代价；长短 prompt 混合负载下的浪费、公平性和饥饿边界缺少策略级基准。
- async scheduling 的 stale/drop 基本协议已有源码与 fake-runner 测试；真实 PP×MTP×KVConnector 组合的故障注入、跨 rank 顺序和资源归零仍未覆盖。
- `_compute_slot_mappings_kernel` 缺少覆盖跨 block 边界、resumed replace、graph padding、DCP interleave 与多 KV group 的直接单测。
- ModelRunner metadata preparation（staged write、gather、slot mapping）的实际 GPU 时间及其与 full/piecewise graph 边界尚未通过 trace 量化。
- UVA-backed `all_token_ids` 在长上下文、高并发下的 Host/Device 访问和 page-fault 成本尚未测量。
- Multiproc/Ray V2 的控制面与 PP 数据面职责已下钻；其 fan-out 序列化成本、跨节点 MQ 流量和 batch-queue 峰值内存仍未量化。
- `Scheduler.update_from_output()` 每请求 Host commit loop 在 1K request batch 下的 CPU/P99 成本尚未 trace。
- 除 Mooncake store 外，各 KV/EC connector 的后台 job 是否都具备 generation-safe identity、独立资源引用和 Engine liveness hook，尚未系统审计。
- 缺少一条同时断言 `EngineCoreOutput` 终态唯一、Scheduler registry 删除、KV/connector ref 归零与 Worker slot purge 的跨层 finish transaction 测试。
- 缺少在 `torch.compile`/full CUDA Graph capture+replay 下直接断言 KV update 先于 paged read 的 CI guard。
- 缺少重复 slot、跨 request slot alias、缩 batch 后 stale padding slot 的负向测试。
- FlashAttention 等 backend 的 split/fused cache update、NHD/HND cache layout 与公共 metadata contract 尚未形成统一一致性测试。
- 多 KV cache group 与 DCP interleave 下，写侧 slot 与读侧 block table 对同一 allocation 的一致性尚未系统覆盖。
- 缺少显式 seed 请求跨 batch row 重排、request-slot 复用、preemption/resume 与 graph replay 的端到端 token-sequence 兼容测试。
- 现有 Gumbel 统计测试不保证 RNG 实现升级后的 seeded sequence 兼容；若合入 PR #51367 一类 RNG 变更，需要明确版本承诺与迁移策略。
- mixed batch 中任一请求需要 processor 就可能触发整批 FP32 logits copy；不同 processor mix、词表规模与并发度下的吞吐/P99 台阶尚未量化。
- native 与 FlashInfer sampling 在错误语义、分布、GPU backend 和 raw/processed logprobs 模式上的 parity 尚未建立完整 golden fixtures。
- speculative rejection 如何推进或回滚 RNG logical position，以及 stale output 对随机流的影响尚未下钻。
- `PPHandler` 缺少 generation filter、collective skip 对称与 stream/event 生命周期的直接单测；现有 PP×DP E2E 主要验证长度和存活性。
- 开放 PR #46994 指出的 spec sampled width 与 draft-token relay 问题、PR #52179 指出的 sync cadence 问题尚未合入；需要基于最终 post-image 重做 contract。
- Multiproc、Ray V2、legacy Ray 的主路径已对照；仍缺 `TP>1 × PP>1` 故障注入、非输出 rank exception aggregation、external launcher output ownership 与各 backend connector sideband 的统一 contract。
- `_post_process_cudagraph_mode` 缺少 DP mixed-mode 直接单测；尚无 `DP=2 × TP=2` 下 FULL/PIECEWISE/NONE 收敛与 collective trace 对称性的 CI guard。
- production 路径通常不检查 graph replay 输入 `data_ptr`；stale 地址、workspace resize 与多 stream 共享 graph pool 的 fail-fast 边界尚未建立。
- 缺少真实 `QuarantineRecord/ResetAttempt`、dispatcher generation health gate、per-key retire、generation-bound replay lease、fake-clock 多 deadline controller、pool/key attribution、worker/replica reset adapter，以及 late witness、二次崩溃、partial-rank reset 和 supervisor fail-stop Golden。
- 缺少真实 `RecoveryCheckpoint`/stage lease、CUDA event/PP-TP handle completion receipt adapter、persistent-output snapshot store、load-revision revoke、all-rank safe-resume CAS，以及 stage-point cancel/partial-rank crash/stale receipt/duplicate promotion Golden。
- CUDA Graph padding 的额外 FLOPs、DP all-reduce 同步点、capture pool 显存与 P99 收益缺少按 prefill/decode 分层的实测。
- 缺少真实 decoder layer partition topology golden；operator rename、新 custom op 或条件分支可能改变 split 拓扑而 CI 不报错。
- 缺少 attention output alias/poison 测试，以及 KV update→attention 在 AOT cache load、TP collective 与 CUDA Graph replay组合下的顺序 guard。
- FX early partition 与 Inductor late partition 的 cold start、artifact 复用、graph pool 显存和线上 P99 尚无同模型对照。
- 缺少从真实 ASGI socket disconnect 到 `AsyncLLM.generate` abort、Scheduler terminal、KV/connector ref 归零的跨层测试；当前 mid-stream 测试通过提前退出 async iterator 模拟取消。
- 多 prompt × `n>1` 断连是否完整关闭所有 iterator/child、ADD 尚未被 Core 消费时的快速取消、API 进程硬杀后的孤儿请求回收尚未系统覆盖。
- collector exception 覆盖 pending chunk、SSE error event 与 `[DONE]` 的完整序列缺少端到端断言；logprobs × 长输出 × `n>1` 的 payload 复制成本也未基准化。
- connector 延迟释放与 GPU in-flight deferred fence 同时存在时，缺少断言所有引用和 blocks 最终归零的故障注入。
- 缺少真实 ASGI late-error 联合测试：`HTTP 200 → partial data → error(code=500) → [DONE]`，并同时断言 HTTP 2xx bucket、engine `finished_reason=error` 与 `final_usage_info is None`。
- 缺少 `P>1 × n>1` 单 child error 后所有 merge task、collector、Core child、KV blocks 与 connector refs 归零的跨层故障注入。
- completion streaming 没有 resume cursor/exactly-once contract；partial output 后的 retry、deduplication 与 usage/accounting 语义尚未形成稳定协议。
- `vllm:request_success{finished_reason="error"}` 的命名可能被 dashboard 误聚合；HTTP 2xx 与 engine error 的跨指标告警规则尚未建立。
- 缺少 alive Worker withheld-response 的跨层测试：`execute_model` deadline 到期后应断言 `TimeoutError → ENGINE_CORE_DEAD → all collectors`，并验证 Scheduler/KV/connector/device context 随进程退出归零。
- TP=1 UniProc alive GPU/NCCL hang 目前缺少独立 supervisor/progress watchdog；`VLLM_ENGINE_ITERATION_TIMEOUT_S` 的 V1 语义需要删除、接线或明确弃用。
- MP、Ray V2、legacy Ray 与 external launcher 的 shutdown evidence lattice 已统一；仍缺实际 adapter、Ray cleanup RPC/state confirmation、external supervisor expected-set、terminal-after-late policy 和 shared golden harness。
- 300 秒静态阈值在长 prefill、首次 compile/capture、大 TP collective 与严格 SLO 之间缺少分布式 trace 和 workload-aware 配置准则。

- fatal dump 缺少 Tensor/anon_repr 隐私矩阵、原异常保留、matched batch-queue plan 与 make_stats drain/reset 的直接测试。
- 缺少 deterministic、versioned、bounded 的 structured crash envelope；当前 dict/set 字段顺序不稳定，日志不适合作为机器重放格式。
- 尚未实现 `ShutdownEvent`、独立 bounded mailbox 与 parent-owned durable collector；缺 owner/rank latest snapshot、WAL frame/CRC/repair、durable ACK、terminal checkpoint、三 backend adapter，以及 SIGKILL/native crash 下的可恢复 checkpoint。
- 缺 Python/Rust ShutdownEvent 双向 golden、progress-flood 不覆盖 terminal、collector crash-at-every-write、ENOSPC/fsync failure 和敏感 detail 审计测试。
- `scheduled_spec_decode_tokens` 与 connector/mm metadata 的字段级敏感性尚未形成统一审计和日志大小上限。

- ModelRunner exception 的现有 E2E 已覆盖 fatal fan-out、new-admission 拒绝和 GPU memory threshold，但缺 owner-specific resource census；进程销毁不能替代 F4 精确断言。
- Worker death 的 Ray V2/FT 测试覆盖 callback、状态转换和部分关闭语义，尚缺默认 MP 全链 collector/KV/connector/device cleanup parity。
- multiprocess timeout 只有 fake-clock/deadline 单元测试，尚缺真实 alive Worker withheld-response 的 fatal convergence 与资源基线 E2E。

- 缺少实际 linearizable owner registry、`OperationLease` wire schema、可信 lease clock、MP pidfd/subreaper/cgroup、Ray actor/run-attempt query、launcher job-attempt adapter，以及 partition/clock-jump/PID-reuse/late-GPU-work 联合 golden。
- shutdown fault-injection 尚未形成 owner 矩阵：缺 Executor、Scheduler、Connector、ModelRunner 分别抛错/卡住时对后续 owner、原始 exception 与 process deadline 的联合断言。
- 缺少结构化 `ShutdownReport`，无法区分 `drained`、`failed`、`blocked_by_dependency` 与 `abandoned_by_deadline`。
- P2P tier 已有 3 秒内部 drain，但各 owner 尚未共享父级绝对 deadline；嵌套 per-owner timeout 可能把总关闭时间叠加放大。
- 缺少 cleanup DAG 与资源依赖声明；平铺的 catch-all best effort 会隐藏泄漏，也可能错误关闭仍被失败子层引用的 backing resource。
- initialized snapshot 尚无 payload 全量 flush/power-loss guarantee；revalidation 侧仍缺真实 manifest/tombstone/audit/checkpoint schema、immutable segment manifest、`CURRENT` CAS 与 hash chain、可信 lease clock、reader lease/revoke、writer-closed watermark、object-store CAS/version adapter、shared-object refcount、exactly-once capacity ledger、tombstone retention horizon、last-known-good checkpoint 选择，以及 concurrent creator、late owner、duplicate delete、same-key reuse、reader stall 与 crash-at-every-boundary fault injection。

- KV Offload 缺少 secondary duplicate/unknown completion 负向测试，以及在 `_jobs.pop` 后 metrics、pin release、EMA 各边界注入异常的 partial-apply recovery oracle。
- 若未来 OBJ/P2P completion 可跨 reconnect 或 manager replacement redeliver，缺少显式 manager epoch/attempt identity、可回收 applied receipt 与 cross-crash reconciliation；当前不应无证据地把 durable ledger放进本地热路径。
- P2P `deferred_release` producer、missed-ack disconnect 与 source stall fault 已合入；仍缺 NIXL teardown 的真机 no-more-write 证据、显式 connection generation、late control-message test、poll-stall/reset hard deadline、结构化 `full_due_to_quarantine` admission reason、workload-driven headroom/watermark、quarantine 耗尽→recompute→release 恢复 E2E、process-crash census 与 register/free 全边界 fault injection。

## 第 23 章课程账本增量

- 源码基线：[`80389cfe`](https://github.com/vllm-project/vllm/commit/80389cfedd5040e382d64a64b1782f66de1a38bf)。
- 已覆盖文件：`vllm/v1/engine/async_llm.py`、`core_client.py`、`engine/utils.py`、`engine/core.py`、`core/sched/scheduler.py`、`executor/abstract.py`、`uniproc_executor.py`、`multiproc_executor.py`、`worker/gpu_worker.py`、`worker/gpu/model_runner.py`、`v1/utils.py`。
- 已覆盖符号：`AsyncLLM.shutdown`、`MPClient.shutdown`、`CoreEngineProcManager.shutdown`、`EngineCoreProc._handle_shutdown`、`EngineCore.shutdown`、`Scheduler.finish_requests/_free_request/shutdown`、`MultiprocExecutor.shutdown/_ensure_worker_termination`、`WorkerProc.shutdown`、`Worker.shutdown`、`GPUModelRunner.shutdown`。
- 新确认不变量：
  1. `shutdown_timeout=0` 仍先经过 `finish_requests` 的正常逻辑释放入口；GPU step 未完成时 KV blocks 必须由 fence 延迟归还。
  2. 资源释放职责归最内层 owner；EngineCore 只编排，process manager 只持有 deadline 与 force-kill 权。
  3. Multiproc graceful path 由 death-pipe EOF 使 Worker busy loop 退出并在 `finally` 清理；SIGKILL path 不保证任何 Python cleanup。
  4. `Scheduler.shutdown` 只关闭 publisher/Connector，不显式清空 request registry 或 KVCacheManager；残余对象依赖进程销毁。
  5. 当前最终 acknowledgement 是 EngineCore/Worker process exit，不是 owner-specific resource census。
- 测试证据：process-manager timeout 选择/幂等、Worker grace fake-clock、abort-mid-prefill deferred free；尚无一条真实 MP E2E 同时证明 collector、Scheduler registry、KV block pool、Connector refs、Worker tasks 与 device memory 全部回到基线。
- 新知识债：`EngineCore.shutdown` 缺逐 owner 的 exception isolation；缺 bounded `drained/abandoned/failed` summary；缺 Connector pending transfer、TP/PP/Ray/external launcher 的关闭 parity；缺 SIGTERM→SIGKILL 期间 GPU/NCCL progress 观测。
- 下一章：**Shutdown 故障注入——Executor、Scheduler、Connector cleanup 抛异常时的后续 owner 执行与 bounded acknowledgement。**

## 第 24 章课程账本增量

- 源码基线：[`0e14198a`](https://github.com/vllm-project/vllm/commit/0e14198a63c03f899a10f3e782e88eca7f11265b)；该提交仅更新 kernel benchmark 技能说明，相关 shutdown 文件与逐文件核对时的上一提交一致。
- 已覆盖文件：`vllm/v1/engine/async_llm.py`、`engine/core.py`、`engine/core_client.py`、`core/sched/scheduler.py`、`executor/abstract.py`、`executor/multiproc_executor.py`、`worker/gpu_worker.py`、`worker/gpu/model_runner.py`、`distributed/kv_transfer/kv_connector/v1/multi_connector.py`、`v1/kv_offload/tiering/manager.py`、`v1/kv_offload/tiering/p2p/manager.py`、`v1/utils.py`。
- 已覆盖符号：`AsyncLLM.shutdown`、`MPClient.shutdown`、`BackgroundResources.__call__`、`run_engine_core`、`EngineCore.shutdown`、`Scheduler.shutdown`、`MultiprocExecutor.shutdown/_ensure_worker_termination`、`WorkerProc.shutdown`、`GPUWorker.shutdown`、`GPUModelRunner.shutdown`、`MultiConnector.shutdown`、`TieringManager.shutdown`、`_drain_inflight_for_shutdown`。
- 新确认不变量：独立 owner 应全部获得 cleanup 尝试并聚合异常；依赖 owner 只能在前置 quiescence 成功后释放；硬 deadline 由外层进程监督器保证；cleanup exception 不应遮蔽原始 fatal root cause。
- 直接测试事实：Worker grace fake-clock 测试验证 6 秒 deadline 的 TERM 升级；background-resource 测试验证 timeout 透传；P2P tier 测试验证 transfer 42/43 的 wait-cancel、0.05 秒超时后的 immediate-cancel 与 close-once；尚无顶层 owner fault matrix。
- 新知识债：cleanup DAG、共享 deadline、结构化 `ShutdownReport`、原异常保留、Executor/Scheduler/Connector/ModelRunner 的 throw/hang 故障注入。
- 下一章：**Shutdown resource census——在进程退出前证明 request、KV block、Connector job、Worker state 与 device allocation 到达何种终态。**

## 第 25 章课程账本增量

- 源码基线：[`6cbb3c15`](https://github.com/vllm-project/vllm/commit/6cbb3c154ef1449d2b3c9131a237f36faa695734)；该提交优化 GDN CUDA Graph capture metadata，与本文 shutdown 路径无直接修改。
- 已覆盖文件：`vllm/v1/engine/async_llm.py`、`engine/output_processor.py`、`engine/core.py`、`core/sched/scheduler.py`、`core/kv_cache_manager.py`、`core/block_pool.py`、`worker/gpu/model_runner.py`、`worker/gpu_worker.py`、`tests/v1/core/test_deferred_block_free.py`、`tests/v1/core/test_prefix_caching.py`。
- 已覆盖符号：`OutputProcessor.request_states/propagate_error/_finish_request/abort_requests`、`EngineCoreProc._handle_shutdown`、`Scheduler.finish_requests/_free_request/_free_request_blocks/deferred_frees`、`KVCacheManager.free/pop_blocks_for_free`、`BlockPool.ref_cnt/free_block_queue/null_block`、`GPUModelRunner.finish_requests/_remove_request/shutdown`。
- 新确认不变量：frontend exception delivery 与 registry zero 分离；finished status 与 block reuse 分离；deferred free 必须等待 newest step fence；无请求时 free count 扣除 null block；prefix hash 不等于 request ownership；进程退出不能补写进程内 census。
- 直接测试事实：33-token prompt 在 block size 16 下占 3 blocks；abort 后 free count 保持，直到 newest fence output 被处理才恢复；双请求 deferred entries 可在同一 fence 后排空。尚无全链 collector/Scheduler/Connector/KV/Worker/device 联合 census 测试。
- 新知识债：统一 census schema、generation、BlockPool 守恒、Connector pending-job 接口、各 rank Worker/device 强回执、SIGTERM/SIGKILL partial report。
- 下一章：**Shutdown census fault injection——Executor、Connector 或 device synchronize 失败时的 partial evidence、completion unknown 与共享 kill deadline。**

## 第 26 章课程账本增量

- 源码基线：[`f4eccdad`](https://github.com/vllm-project/vllm/commit/f4eccdadefc6501fafeb1a0bf7f171ff24f984b0)；默认分支最新提交本身与 shutdown 无关。
- 已覆盖文件：`vllm/v1/engine/core.py`、`engine/utils.py`、`v1/utils.py`、`executor/uniproc_executor.py`、`executor/multiproc_executor.py`、`worker/gpu_worker.py`、`worker/gpu/model_runner.py`、`v1/kv_offload/cpu/gpu_worker.py`、`tests/v1/kv_offload/cpu/test_gpu_worker.py`、`tests/v1/executor/test_executor.py`。
- 已覆盖符号：`EngineCore.shutdown`、`CoreEngineProcManager.shutdown`、`_shutdown_subprocesses`、`MultiprocExecutor._ensure_worker_termination`、`GPUWorker.shutdown`、`GPUModelRunner.shutdown`、`SingleDirectionOffloadingHandler.shutdown`、`CPUOffloadingWorker.shutdown`。
- 新确认不变量：
  1. `_transfers.clear()`、tensor/pool 断引用只证明 metadata cleared，不证明 DMA 或 device kernel 已完成。
  2. event wait 失败后未被观察的 transfer 必须标记 `completion_unknown` 或 `not_observed`；本地计数为零不能升级证据。
  3. store/load handler 是可独立尝试的 sibling；mmap backing release 依赖 device quiescence，不能照搬无条件 best effort 的安全结论。
  4. native synchronize 抛错可形成 partial report，永久挂起只能由进程监督器 TERM/KILL 给出有界终止。
  5. 当前外层 process deadline 与 MultiprocExecutor 内层 grace/TERM/KILL budget 分层存在，尚未共享一条端到端绝对 deadline。
- 直接测试事实：已合入 PR #51622 的 mock/unit tests 覆盖双 handler 都运行、event sync failure 后跳过其余 events 并清空局部状态、device sync 成功/失败后均执行 region cleanup；不覆盖真实 DMA、native hang 或跨 rank ack。
- 新知识债：结构化 `ShutdownReport`、record-before-destroy、rank/generation-scoped partial ack、单一绝对 deadline、真实 GPU/Connector/Executor fault matrix、kill 前 durable persistence。
- 下一章：**ShutdownReport wire protocol——用 generation、rank-scoped partial ack 与单一绝对 deadline，把 Core 内证据安全送到进程外。**

## 第 27 章课程账本增量

- 源码基线：[`199cb9b9`](https://github.com/vllm-project/vllm/commit/199cb9b964822e59ab9b58d88e7be31eb419a2ae)。
- 已覆盖文件：`vllm/v1/engine/__init__.py`、`engine/core.py`、`engine/core_client.py`、`engine/utils.py`、`v1/utils.py`、`distributed/elastic_ep/elastic_state.py`、`rust/src/engine-core-client/src/transport.rs`、`tests/v1/engine/test_startup_watch_processes.py`、`tests/v1/engine/test_core_engine_actor_manager.py`、`tests/entrypoints/launchers/test_dp_supervisor.py`。
- 已覆盖符号：`EngineCoreOutputs`、`EngineShutdownState`、`run_engine_core`、`_handle_shutdown`、`_send_engine_dead`、`process_output_sockets`、`BackgroundResources.validate_alive`、`MPClient.shutdown/start_engine_core_monitor`、`CoreEngineProcManager.shutdown/monitor_engine_liveness`、`get_engine_process_shutdown_timeout`、generic process `shutdown`、Rust `run_output_loop`、EEP `SHUTDOWN_COMPLETE`。
- 新确认不变量：fatal sentinel 先于 teardown 且没有 rank/cause/evidence；clean shutdown 无结构化 final ack；aggregate 必须量化全部 expected ranks；generation/report sequence 负责跨实例与乱序隔离；parent 持有总 deadline 和 missing-final 终态；durable evidence 不能只由将被强杀的 child 持久化。
- 直接测试事实：process timeout 参数矩阵验证 ROCm cleanup grace、外层剩余预算保持与 shutdown 幂等；clean ROCm control-flow 测试不含 resource census；BackgroundResources 测试验证 timeout 透传；DP supervisor 的 10 秒 mock drain 验证最终进程消失，不验证 rank/owner report。
- 新知识债：实际 schema 与 tagged envelope、Python/Rust golden、Worker→Executor→Core 聚合、parent durable sink、跨机 clock-domain、重复/乱序/旧 generation/缺 final 故障矩阵。
- 下一章：**Kill 前的最后一份证据——progress snapshot、parent-owned durable sink 与重复/乱序/缺失报告故障注入。**

## 第 28 章课程账本增量

- 源码基线：[`a97dacb7`](https://github.com/vllm-project/vllm/commit/a97dacb7106ee49f39f3d1fc6ae1800ff724e01d)；该提交更新 EC Connector 文档，与本文 shutdown 路径无直接修改。
- 已覆盖文件：`vllm/v1/engine/async_llm.py`、`engine/core.py`、`engine/core_client.py`、`engine/utils.py`、`v1/utils.py`、`logging_utils/dump_input.py`、`entrypoints/launchers/dp_supervisor.py`、`tests/v1/engine/test_startup_watch_processes.py`、`tests/entrypoints/launchers/test_dp_supervisor.py`。
- 已覆盖符号：`AsyncLLM.shutdown`、`MPClient.shutdown`、`CoreEngineProcManager.shutdown`、generic `shutdown`、`run_engine_core` fatal/finally 顺序、`EngineCore.shutdown`、`_send_engine_dead`、`process_output_sockets`、`DPSupervisor._shutdown_children`、`_join_processes_with_timeout`、`dump_engine_exception`。
- 新确认不变量：
  1. final report 不能由可能被 SIGKILL 的 child 独占；child 生成 progress，parent 接受、排序并保存。
  2. record-before-destroy 的 `started` 只能定位 blocked owner，不能升级为 failed 或 completed。
  3. generation 先于 sequence 比较；sequence 只在同一 engine/rank/generation 内单调。
  4. deadline 后保留 latest snapshot，为每个 missing final 合成 abandoned/unknown；正常 rank 的 final 不能替代缺失 rank。
  5. parent memory 只抗 child crash；跨 supervisor crash 需要明确 fsync/ACK 语义的 durable sink。
- 直接测试事实：startup/process-manager 测试覆盖 timeout 选择、幂等和 clean ROCm cleanup；DP supervisor 的 10 秒 mock drain 验证等待预算与最终进程退出，SIGKILL 场景验证整体收敛。二者都不验证 progress frame、latest snapshot 或 kill 前 checkpoint。
- 新知识债：实际 schema、独立有界控制通道、parent WAL/checkpoint 与 durability 等级、Python/Rust golden、Worker→Executor→Core 聚合、MP/Ray/external launcher expected-set、真实 CUDA/NCCL hang 与磁盘/parent crash 矩阵。
- 下一章：**Worker→Executor→Core 的 ShutdownProgress 聚合——device fence、rank expected-set 与 MP/Ray/external launcher terminal contract。**

## 第 29 章课程账本增量

- 源码基线：[`84030bbe`](https://github.com/vllm-project/vllm/commit/84030bbe3d74d99bad477a3d2e37a973ccd8865c)；该提交修复 deferred KV free 下的 zero-progress preemption cascade，与本文 shutdown 聚合路径无直接修改。
- 已覆盖文件：`vllm/v1/engine/core.py`、`executor/abstract.py`、`executor/uniproc_executor.py`、`executor/multiproc_executor.py`、`executor/ray_executor.py`、`executor/ray_executor_v2.py`、`worker/worker_base.py`、`worker/gpu_worker.py`、`worker/gpu/model_runner.py`、`tests/v1/executor/test_executor.py`、`tests/v1/shutdown/test_forward_error.py`、`tests/distributed/test_ray_v2_executor.py`。
- 已覆盖符号：`EngineCore.shutdown`、`Executor.collective_rpc/shutdown`、`UniProcExecutor.shutdown`、`ExecutorWithExternalLauncher`、`MultiprocExecutor.collective_rpc/shutdown/_ensure_worker_termination`、`WorkerProc.worker_main/shutdown`、`RayExecutorV2.shutdown`、`WorkerWrapperBase.rpc_rank/global_rank/shutdown`、`GPUWorker.shutdown`、`GPUModelRunner.shutdown`。
- 新确认不变量：
  1. Executor 必须在 teardown 前冻结本 generation 的 expected worker set；aggregate success 要求 expected ranks 全部具有 `completed_observed` final。
  2. MP 的 death-pipe EOF、process exit/kill 与 Ray actor disappearance 都是 isolation evidence，不能替代 Worker/device cleanup evidence。
  3. MP Worker 在 `WorkerProc.shutdown` 中先关闭 response MQ 再调用真实 Worker shutdown，因此当前业务 MQ 不能承载 post-cleanup final。
  4. `rpc_rank` 与 `global_rank` 在 external launcher 中并不等价；本地 Executor 只能量化一个 Worker，全局 expected set 必须由外层 launcher/supervisor 持有。
  5. `torch.accelerator.synchronize()` 正常返回可形成当前 rank 的 device-completion observation；抛错或永久挂起必须分别保留 failed/unknown，不能由后续断引用或进程消失升级。
- 直接测试事实：MP fake-clock 测试只验证 6 秒 grace 内是否触发 TERM；Ray V2 shutdown 测试验证 TP=2 actor 均不可调用且 MQ 清空；forward-error 测试验证 TP=1/2 请求均收到 `EngineDeadError` 且显存回落。它们都不验证 per-rank owner final 或 expected/final/missing 集合。
- 新知识债：实际 schema、独立 progress channel、MP/Ray/external launcher adapter、Worker owner census、单一剩余预算、Python/Rust golden、KILL 前 checkpoint，以及真实 CUDA/NCCL hang E2E。
- 下一章：**Multiproc 单 Rank native hang 故障注入——progress snapshot、共享 deadline 与 grace→TERM→KILL 的可观测顺序。**

## 第 30 章课程账本增量

- 源码基线：[`e52be1a6`](https://github.com/vllm-project/vllm/commit/e52be1a62d3879b1202f4f355d3c3472b560c6f2)；该提交迁移 DSv4 TileLang kernel，与本文 shutdown 路径无直接修改。
- 已覆盖文件：`vllm/v1/engine/async_llm.py`、`engine/core_client.py`、`engine/utils.py`、`engine/core.py`、`v1/utils.py`、`executor/multiproc_executor.py`、`worker/worker_base.py`、`worker/gpu_worker.py`、`worker/gpu/model_runner.py`、`tests/v1/executor/test_executor.py`、`vllm/envs.py`。
- 已覆盖符号：`AsyncLLM.shutdown`、`MPClient.shutdown`、`CoreEngineProcManager.shutdown`、`get_engine_process_shutdown_timeout`、generic `shutdown`、`run_engine_core`、`EngineCore.shutdown`、`MultiprocExecutor.shutdown/_ensure_worker_termination`、`WorkerProc.make_worker_process/monitor_death_pipe/worker_main/shutdown`、`GPUWorker.shutdown`、`GPUModelRunner.shutdown`。
- 新确认不变量：
  1. death-pipe EOF 是退出请求，不是 cleanup acknowledgement；response MQ 在真实 Worker cleanup 前关闭，不能承载 post-cleanup final。
  2. 内层 Worker 路径默认等待 5 秒 graceful、TERM 后再等 4 秒、随后 KILL；KILL 后未 join，因此函数返回不等于 child 已被 reap。
  3. 外层 EngineCore process manager 使用一次 `time.monotonic()` deadline；内层使用 `time.time()` 并重新分配 5+4 秒，两者不是一条端到端预算。
  4. 单 rank KILL 只产生 isolation evidence；若最后 snapshot 是 `model_runner_sync.started`，其终态必须是 `abandoned_by_deadline/completion_unknown`。
  5. progress 必须由 parent 在 KILL 前保存；expected/final/missing 集合必须按 rank 量化，不能用 `alive_count==0` 代替。
- 直接测试事实：`test_multiproc_executor_worker_termination_timeout` 用 fake clock 验证 timeout=6 时 exits_at=5 不 TERM、exits_at=7 会 TERM；未覆盖 KILL、join/reap、TP>1、真实 child、progress frame、outer-deadline 抢先或 native hang。
- 新知识债：实际 schema、独立有界 sideband、KILL 前 checkpoint、KILL 后 join/reap、单一 remaining budget、Python/Rust golden，以及真实 CUDA/NCCL hang E2E。
- 下一章：**一条 deadline 穿过三层——`AsyncLLM/MPClient → EngineCore → MultiprocExecutor` 的 remaining-budget contract 与 golden timeline。**


## 第 31 章课程账本增量

- 源码基线：[`9f03b510`](https://github.com/vllm-project/vllm/commit/9f03b510c33575fe40c320b2d266a289e8a4b83a)；该提交修复 DSv4 kernel bug，与 shutdown 无直接修改；从第 30 章基线到本提交，本文核对的 11 个实现/测试文件 blob 均未变化。
- 已覆盖文件：`vllm/entrypoints/launchers/launcher.py`、`entrypoints/cli/serve.py`、`v1/engine/async_llm.py`、`engine/core_client.py`、`engine/utils.py`、`engine/core.py`、`v1/utils.py`、`executor/multiproc_executor.py`、`utils/system_utils.py`、`tests/v1/engine/test_startup_watch_processes.py`、`tests/entrypoints/launchers/test_shutdown.py`。
- 已覆盖符号：`launcher.handle_shutdown`、`AsyncLLM.shutdown`、`MPClient.shutdown`、`CoreEngineProcManager.shutdown`、`get_engine_process_shutdown_timeout`、generic `shutdown`、`EngineCoreProc._handle_shutdown/run_engine_core`、`EngineCore.shutdown`、`MultiprocExecutor.shutdown/_ensure_worker_termination`、`kill_process_tree`、multi-API `to_timeout`。
- 新确认不变量：
  1. `AsyncLLM.shutdown(timeout)` 当前不是整函数 deadline：renderer 前置耗时和 manager 后置 background cleanup 都未从 timeout 扣除。
  2. Core 的正 `shutdown_timeout` 只选择 drain mode，本地没有 elapsed/deadline 检查；强时间上界由 parent KILL 提供。
  3. generic process manager 的一次 monotonic deadline 能防止 DP=N 等待膨胀成 `N×timeout`，但只覆盖 join loop；TERM 发送、KILL 后 join/reap 和 child owner phase 未形成同一预算。
  4. Worker 的 `time.time()` 5+4 秒是 fresh local window，会被 parent deadline 截断；interval 应使用 monotonic，并从 outer remaining 扣减。
  5. 跨进程传 relative remaining 与 generation，parent 保留权威 deadline/KILL；不得比较不同 clock domain 的裸 monotonic timestamp。
- 直接测试事实：process-timeout 参数矩阵验证 ROCm `0/0→15`、outer remaining 不续期和幂等；Worker fake-clock 只验证 grace 后是否 TERM；serving E2E 验证 drain/abort、短 timeout 与多 API child 收敛，但使用 10–15 秒 buffer，未证明 `elapsed≤B₀`、phase partial order 或 reap。
- 新知识债：实际 `ShutdownBudget` schema、request-drain/teardown 双字段、独立 sideband、shared fake-monotonic golden、MP/Ray/external adapter、KILL 前 checkpoint、KILL 后 join/reap、clock-jump、Python/Rust parity 与真实 CUDA/NCCL hang E2E。
- 下一章：**同一条时间线，三个 backend——MP/Ray/external launcher 的 deadline golden、late ack 与 reap failure matrix。**


## 第 32 章课程账本增量

- 源码基线：[`a7576447`](https://github.com/vllm-project/vllm/commit/a7576447b86454f5c5729958d921271392ced47f)；该提交修复 ROCm/Ray NIXL 初始化，与本文 shutdown 路径无直接修改。
- 已覆盖文件：`vllm/v1/executor/abstract.py`、`uniproc_executor.py`、`multiproc_executor.py`、`ray_executor.py`、`ray_executor_v2.py`、`v1/engine/utils.py`、`distributed/parallel_state.py`、`tests/distributed/test_ray_v2_executor.py`、`test_torchrun_example.py`、`tests/v1/executor/test_executor.py`、`.buildkite/test_areas/distributed.yaml`。
- 已覆盖符号：`Executor.get_class`、`RayWorkerHandle`、`RayExecutorV2.start_worker_monitor/_join_monitor_thread/shutdown`、`RayDistributedExecutor.shutdown/check_health`、`CoreEngineActorManager.shutdown`、`ExecutorWithExternalLauncher._distributed_args`、`UniProcExecutor.shutdown`、`WorkerProcHandle`。
- 新确认不变量：
  1. cleanup 与 containment 是正交证据；KILL/actor death/rank exit 不能补写 owner `completed`。
  2. late ack 只有在 terminal checkpoint 前 durable-accepted 才能进入 aggregate；之后只保留为 `late_after_terminal` 诊断。
  3. MP 拥有 OS child；Ray 拥有 actor/run-ref；external Executor只拥有当前进程 Worker，跨 rank owner 必须上移到 torchrun supervisor。
  4. global identity 必须使用 `RANK`；external launcher 中各进程相同的 `rpc_rank=0` 不可用于 expected-set。
  5. adapter 无法确认 gone/reaped 时，containment 也必须保持 unknown，并 poison 可能被旧 generation 触碰的共享资源。
- 直接测试事实：Ray V2 TP=2 shutdown 测试只验证 actor RPC 失败与 MQ 引用清空；worker-death 测试只验证 callback/is_failed；torchrun examples 验证 TP/PP/DP/EP 正常输出一致性，不覆盖单 rank hang、late ack、旧 generation 或 reap failure。
- 新知识债：实际 `ShutdownEvent` schema、独立 durable sideband、有界覆盖策略、MP KILL 后 join、Ray state confirmation、torchrun supervisor adapter、Python/Rust wire golden、collector crash recovery 与真实 CUDA/NCCL hang。
- 下一章：**ShutdownEvent 走哪条线——独立 sideband、bounded backpressure、Python/Rust wire golden 与 collector crash recovery。**

## 第 33 章课程账本增量

- 源码基线：[`1fd119de`](https://github.com/vllm-project/vllm/commit/1fd119def5a841ada882fa3f33919b96783f9d50)；该提交限制 chunked embedding 的 max-length padding，与本文 shutdown 路径无直接修改。
- 已覆盖文件：`vllm/v1/engine/core.py`、`engine/core_client.py`、`engine/utils.py`、`v1/utils.py`、`executor/multiproc_executor.py`、`distributed/kv_events.py`、`rust/src/engine-core-client/src/transport.rs`、`protocol/output.rs`、`tests/python_compat.py`、`tests/v1/executor/test_executor.py`、`tests/v1/test_serial_utils.py`。
- 已覆盖符号：`EngineCoreProc.run_engine_core/_send_engine_dead/process_output_sockets`、`BackgroundResources.validate_alive`、`CoreEngineProcManager.shutdown`、generic `shutdown`、`WorkerProc.shutdown`、Rust `run_output_loop`、Python/Rust output fixture、`ZmqEventPublisher`；`ShutdownEvent/ShutdownMailbox/DurableCollector` 为本文提出、尚未合入的接口。
- 新确认不变量：
  1. 当前 fatal sentinel 与普通输出同 socket 且先于 cleanup，clean shutdown 又无结构化 final；output path 不能作为 post-cleanup evidence channel。
  2. Worker response MQ 在真实 Worker cleanup 前关闭；sideband 必须由比 child 活得更久的 parent/supervisor 持有。
  3. progress 可按 `(generation, rank, owner)` latest-wins；terminal 必须有独立 slot，producer 不得因 telemetry 无限阻塞 teardown。
  4. child slot write、collector memory accept、WAL durable ACK 分属 L0/L1/L2；只有 L2 final 可进入 aggregate。
  5. replay 只接受 length/CRC 合法前缀并按 seq 幂等收敛；terminal checkpoint 后的 late event 不改写结果。
- 直接测试事实：MP fake-clock 只验证 grace→TERM；Rust sentinel test 只验证 sticky unhealthy；普通 EngineCoreOutputs 已有 Python/Rust 双向 fixture 模式；KV event publisher 提供 bounded/replay 参考但仅为进程内内存。当前没有 ShutdownEvent wire、mailbox concurrency、collector crash 或 disk-failure 测试。
- 新知识债：实际 schema/mailbox/WAL、CRC/torn-write repair、fsync/ACK 顺序、atomic terminal checkpoint、MP/Ray/torchrun adapter、KILL 后 join/reap、Python/Rust golden、ENOSPC 降级、敏感 detail 审计与真实 CUDA/NCCL hang。
- 下一章：**KILL 之后谁收尸——join/reap、PID reuse 与 Process Tree Containment Final。**

## 第 34 章课程账本增量

- 源码基线：[`95f4925c`](https://github.com/vllm-project/vllm/commit/95f4925c3a03df8cfcaa21633ccc9dd5b426c7a4)；该提交调整 ROCm modular-kernel 测试，与本文 shutdown 路径无直接修改。
- 已覆盖文件：`vllm/v1/engine/async_llm.py`、`engine/core_client.py`、`engine/core.py`、`engine/utils.py`、`v1/utils.py`、`executor/multiproc_executor.py`、`distributed/kv_events.py`、`v1/serial_utils.py`、`tests/v1/executor/test_executor.py`、`tests/v1/shutdown/test_forward_error.py`、`tests/distributed/test_kv_cache_events.py`。
- 已覆盖符号：`AsyncLLM.shutdown`、`MPClient.shutdown`、`CoreEngineProcManager.shutdown`、`CoreEngineProc.run_engine_core/_send_engine_dead`、`EngineCore.shutdown`、`MultiprocExecutor.shutdown/_ensure_worker_termination`、`ZmqEventPublisher`；`ShutdownWalFrame/ShutdownWalWriter/TerminalCheckpoint` 为本文提出、尚未合入的接口。
- 新确认不变量：
  1. `write()` 返回只形成 page-cache evidence；durable ACK 不得早于覆盖该 frame 的 WAL sync。
  2. recovery 只接受 length/CRC/schema 合法的连续前缀，并在首个坏 frame 停止；CRC 正确后仍需验证 generation/identity/seq/state transition。
  3. WAL sync 后 ACK 前的重发必须幂等；同 key/seq 不同 payload 是协议冲突，不能 last-write-wins。
  4. terminal checkpoint 必须引用已同步 `durable_end`，并经 temp sync、rename、directory sync 后才可发布和 freeze。
  5. durable session header 保存 frozen expected set；replay 不得把没出现过的 rank 从分母删除，也不得用 child reap 合成 device cleanup completed。
- 直接测试事实：Worker termination fake-clock 只验证 grace→TERM；forward-error E2E 验证 `EngineDeadError` 与显存回落；KV event 测试验证 hash/msgpack wire compatibility。当前没有 WAL、CRC/torn-write、atomic checkpoint、directory-fsync 或 crash-at-every-write 测试。
- 新知识债：实际 WAL/frame/checkpoint schema、stable reason taxonomy、short-write/EINTR、repair/rotation、ENOSPC/EIO 降级、MP/Ray/torchrun adapter、KILL 后 join/reap、Python/Rust golden 与真实 CUDA/NCCL hang。
- 下一章：**Durability 失败不能拖住 KILL——ENOSPC/EIO、Group Commit、Reserved Sync Budget 与 Containment Deadline。**

## 第 35 章课程账本增量

- 源码基线：[`729ebac4`](https://github.com/vllm-project/vllm/commit/729ebac4983e1510e035bc579142b0fc210a49a3)；相对第 34 章前进 141 个 commit，本文直接相关 shutdown 文件未变化。
- 已覆盖文件：`vllm/entrypoints/cli/serve.py`、`entrypoints/launchers/launcher.py`、`vllm/v1/engine/async_llm.py`、`engine/core_client.py`、`engine/utils.py`、`v1/utils.py`、`executor/multiproc_executor.py`、`distributed/kv_events.py`、`tests/v1/executor/test_executor.py`、`tests/v1/engine/test_startup_watch_processes.py`、`tests/v1/shutdown/test_forward_error.py`。
- 已覆盖符号：`serve.run_server` 的 `shutdown_by/to_timeout`、API server `handle_shutdown`、`AsyncLLM.shutdown`、`MPClient.shutdown`、`CoreEngineProcManager.shutdown`、`get_engine_process_shutdown_timeout`、`v1.utils.shutdown`、`MultiprocExecutor.shutdown/_ensure_worker_termination`、`ZmqEventPublisher.shutdown`；`ShutdownBudget/DurabilityState` 为建议接口。
- 新确认不变量：durability 不得阻塞或续期 containment；ACK 只覆盖 successful sync prefix；`sync_cutoff` 必须给 TERM/KILL/reap 留 reserve；durability 与 containment verdict 正交。
- 直接测试事实：fake-clock 仅覆盖 grace→TERM；process-timeout 测试覆盖 ROCm cleanup grace 与 remaining-budget 不重开；forward-error E2E 验证错误传播和显存阈值。当前没有 ENOSPC/EIO、blocked fsync、group commit 或 KILL→reap 测试。
- 新知识债：独立 collector、stable reason taxonomy、short-write/EINTR、preallocation/rotation、group-commit benchmark、MP/Ray/torchrun adapter、KILL 后 join/reap、Python/Rust golden 与真实 CUDA/NCCL hang×disk-failure E2E。
- 下一章：**KILL 之后谁收尸——join/reap、PID reuse 与 Process Tree Containment Final。**

## 第 36 章课程账本增量

- 源码基线：[`a7fda4c8`](https://github.com/vllm-project/vllm/commit/a7fda4c88bfc421d31e33acc5e01e86ebe467ad8)；相对第 35 章前进 22 个 commit，本文直接相关 process shutdown 文件未变化。
- 已覆盖文件：`vllm/utils/system_utils.py`、`vllm/v1/utils.py`、`vllm/v1/executor/multiproc_executor.py`、`vllm/entrypoints/launchers/dp_supervisor.py`、`tests/v1/executor/test_executor.py`、`tests/entrypoints/launchers/test_shutdown.py`、`tests/entrypoints/launchers/test_dp_supervisor.py`、`tests/v1/fault_tolerance/test_fault_tolerance_e2e.py`。
- 已覆盖符号：`kill_process_tree`、`shutdown/_shutdown_subprocesses`、`_SubprocessWrapper`、`MultiprocExecutor._ensure_worker_termination/shutdown`、`WorkerProc.make_worker_process`、`DPSupervisor._shutdown_children`、`_join_processes_with_timeout`；`ProcessFinal` 为建议接口。
- 新确认不变量：signal、exit、reap 与 process-domain empty 是四级不同证据；KILL 后必须消费预留的 shared deadline；direct-child join 与 descendant containment 正交；裸 PID 不是 generation-safe identity。
- 直接测试事实：Worker fake-clock 测试只验证 grace→TERM；shutdown E2E 把 zombie 排除出 still-alive；DP supervisor 单测只验证 timeout 传递；fault-tolerance E2E 验证 Worker KILL 的故障检测。当前没有 KILL→join、zombie、fork race、PID reuse 或 descendant-domain empty 测试。
- 新知识债：实际 `ProcessFinal`、KILL 后 join/reap、pidfd/process group/cgroup ownership、subreaper、stable reason、MP/Ray/external adapter，以及真实 native hang×process-tree E2E。
- 下一章：**同一个 ProcessFinal，三种 Owner——MP、Ray 与 External Launcher 的 zombie-free adapter 和 golden matrix。**

## 第 37 章课程账本增量

- 源码基线：[`9b49f923`](https://github.com/vllm-project/vllm/commit/9b49f92344312c41ad61e05282c8e6a2d9bafb7f)；相对第 36 章前进 29 个 commit，本文直接相关 executor/launcher shutdown 文件未变化。
- 已覆盖文件：`vllm/v1/executor/abstract.py`、`multiproc_executor.py`、`ray_executor.py`、`ray_executor_v2.py`、`uniproc_executor.py`、`vllm/v1/engine/utils.py`、`vllm/v1/worker/worker_base.py`、`tests/distributed/test_ray_v2_executor.py`、`tests/distributed/test_torchrun_example.py`、`tests/v1/executor/test_executor.py`。
- 已覆盖符号：`Executor.get_class`、`WorkerProcHandle.proc`、`MultiprocExecutor.shutdown/_ensure_worker_termination`、`RayWorkerHandle.run_ref`、`RayExecutorV2.start_worker_monitor/shutdown`、`CoreEngineActorManager.shutdown`、`ExecutorWithExternalLauncher._distributed_args`、`UniProcExecutor.shutdown`、`WorkerWrapperBase.global_rank`；`MemberFinal/GroupFinal` 为建议接口。
- 新确认不变量：统一终态语义不能抹平 owner-specific evidence；MP parent、Ray runtime 与 external supervisor 分别拥有 direct child、actor process 和 rank group；external rank 只能发布 local cleanup；final 必须绑定 generation 与 owner token。
- 直接测试事实：MP fake-clock 只覆盖 grace→TERM；Ray V2 TP=2 shutdown 通过 `RayActorError` 验证 actor terminal；torchrun example 只验证配置、参数和输出跨 rank 一致；当前没有一套跨 backend shutdown golden。
- 新知识债：实际 schema、MP join、Ray state/restart generation、torchrun/Slurm/Kubernetes adapter、durable final、Python/Rust wire golden，以及 zombie、node loss、launcher crash、native hang 与 restart 联合 E2E。
- 下一章：**Owner 自己死了怎么办——manager、Ray control plane 与 external supervisor 的 takeover、generation fencing 和双重回收防护。**

## 第 38 章课程账本增量

- 源码基线：[`79468c20`](https://github.com/vllm-project/vllm/commit/79468c20ef23227d4e051f807e10fd54fb24e24f)；相对第 37 章前进 63 个 commit，本文直接相关 owner/shutdown 实现没有语义变化。
- 已覆盖文件：`vllm/v1/engine/core_client.py`、`engine/utils.py`、`v1/utils.py`、`v1/fault_tolerance/engine_core_sentinel.py`、`executor/uniproc_executor.py`、`tests/distributed/test_ray_v2_executor.py`、`tests/v1/fault_tolerance/test_fault_tolerance_e2e.py`、`tests/distributed/test_torchrun_example.py`。
- 已覆盖符号：`CoreEngineProcManager.__init__/shutdown/monitor_engine_liveness`、`CoreEngineActorManager.__init__/monitor_engine_liveness/shutdown`、`MPClient.shutdown`、`wait_for_completion_or_failure`、`EngineCoreSentinel.on_fault/retry`、`ExecutorWithExternalLauncher._distributed_args`；`OwnerLease/owner_epoch/member_token` 为建议接口。
- 新确认不变量：
  1. failure detector 只能把 owner 标为 suspect，不能授予 cleanup authority；takeover 必须由 durable CAS 产生单调 epoch。
  2. fencing 必须同时约束 destructive action 与 final acceptance；只过滤迟到 final 不能阻止旧 owner 误杀新 generation。
  3. MP direct-child reap 权不能从裸 PID 事后恢复；新 owner 若无 subreaper/supervisor evidence，只能发布 containment unknown。
  4. Ray actor handle/run-ref/placement-group 与 external launcher job/attempt 必须进入 member token；rank/PID 单独不足以跨 restart 标识成员。
  5. `EngineCoreSentinel.retry` 恢复的是存活 EngineCore 内的 UNHEALTHY 状态；executor DEAD、manager crash、control-plane loss 与 launcher restart 属于更高层 owner 问题。
- 直接测试事实：Ray V2 覆盖 actor death monitor 与正常 shutdown terminal；FT E2E 覆盖 alive EngineCore 的 UNHEALTHY retry、Worker KILL 后 victim DEAD 与 retry rejection；torchrun example 仅覆盖正常 SPMD 一致性。当前没有 manager/driver/launcher crash takeover、旧 epoch、registry partition 或 PID/rank reuse golden。
- 新知识债：实际 durable registry/schema、MP subreaper/process-group/cgroup、Ray stable actor/restart identity、launcher attempt adapter、destructive-action epoch enforcement、clock jump/partition/late GPU work，以及 crash-at-every-boundary E2E。
- 下一章：**Crash-at-every-boundary——create/register/kill/reap/final/checkpoint 的接管 Golden。**

## 第 39 章课程账本增量

- 源码基线：[`9ef37771`](https://github.com/vllm-project/vllm/commit/9ef37771beac1c1ce6a8b7ceae1f7ebeb6f51800)；相对第 38 章前进 116 个 commit，本文直接相关 shutdown/owner 路径没有改变结论的语义变化。
- 已覆盖文件：`vllm/v1/engine/utils.py`、`vllm/v1/utils.py`、`vllm/v1/executor/multiproc_executor.py`、`uniproc_executor.py`、`tests/v1/engine/test_startup_watch_processes.py`、`tests/v1/executor/test_executor.py`、`tests/v1/engine/test_core_engine_actor_manager.py`、`tests/entrypoints/launchers/test_shutdown.py`。
- 已覆盖符号：`CoreEngineProcManager.__init__/shutdown`、`v1.utils.shutdown`、`WorkerProcHandle.proc`、`MultiprocExecutor._ensure_worker_termination/shutdown`、`CoreEngineActorManager.shutdown`、`ExecutorWithExternalLauncher.shutdown`；`CreateIntent/OwnerLease/KillIntent/MemberFinal/GroupFinal` 与 failpoint/replay oracle 为建议接口。
- 新确认不变量：
  1. create 不等于 register；未注册的已创建 member 只能通过可发现 token 收敛，否则必须 quarantine。
  2. destructive action 必须 intent-before-action，并绑定 `MemberKey + owner_epoch + op_seq`；旧 epoch 或 token 不匹配的重放必须拒绝。
  3. terminal observed、direct reap、durable final、atomic checkpoint 分属不同证据层；同 operation id 冲突必须 fail closed。
  4. crash-at-every-boundary 需要确定性 failpoint 和 replay oracle；sleep-only E2E 只能校准 backend 事实，不能穷举 ACK-loss 窗口。
- 直接测试事实：EngineCore timeout 测试覆盖 finalizer 幂等与 timeout 选择；Worker fake-clock 测试覆盖 grace→TERM；shutdown E2E 把 zombie 排除出 still-alive；Ray actor manager 测试只走正常 cleanup。当前没有 create/register、KILL→reap、final/checkpoint、旧 epoch 或同 op 冲突注入。
- 新知识债：durable registry/CAS、register-before-create backend token、orphan discovery、MP/Ray/launcher failpoint adapter、KILL→join、Ray/launcher terminal oracle、WAL torn checkpoint、registry partition 与 late GPU work E2E。
- 下一章：**同一个 Golden，三种 Backend——MP、Ray 与 External Launcher 的 deterministic failpoint 与 replay oracle。**

## 第 40 章课程账本增量

- 源码基线：[`8a236460`](https://github.com/vllm-project/vllm/commit/8a2364605c0b0581ea5d0d3720cb1125b47abc6f)；该提交为 speculative draft-token RPC 补 execute-model timeout，未改变本文 shutdown/takeover 结论。
- 已覆盖文件：`vllm/v1/engine/utils.py`、`vllm/v1/utils.py`、`vllm/v1/executor/multiproc_executor.py`、`uniproc_executor.py`、`tests/v1/engine/test_startup_watch_processes.py`、`test_core_engine_actor_manager.py`、`tests/v1/executor/test_executor.py`、`tests/entrypoints/launchers/test_shutdown.py`、`tests/distributed/test_torchrun_example.py`。
- 已覆盖符号：`CoreEngineProcManager.shutdown`、通用 `shutdown`、`MultiprocExecutor._ensure_worker_termination`、`WorkerProcHandle`、`CoreEngineActorManager.monitor_engine_liveness/shutdown`、`ExecutorWithExternalLauncher._distributed_args/shutdown`；`GoldenHarness/RecoveryAdapter/BackendEvidence/ReplayDecision` 为建议接口。
- 新确认不变量：
  1. cross-backend parity 比较共享状态机、fencing 与 final verdict，但必须保留 `direct_reaped/actor_terminal/launcher_reaped` 三种 owner proof。
  2. deterministic failpoint 应位于 durable transition 与外部 action 的边界，由 step gate 放行，不能依赖 sleep 猜 ACK-loss 窗口。
  3. replay oracle 的最小输入是 durable journal、backend snapshot、member token 与 owner epoch；token/epoch 不匹配必须 fail closed。
  4. MP 的 direct-child reap、Ray control-plane terminal 与 launcher job-attempt terminal 不能互相代替；local rank cleanup 不能合成 group final。
- 直接测试事实：EngineCore timeout 测试覆盖 finalizer 幂等与 timeout 选择；MP fake-clock 只覆盖 grace→TERM；Ray actor manager 只走正常 cleanup；torchrun example 只验证正常跨 rank 一致；shutdown E2E 排除 zombie，不能证明 reap。当前没有三 backend 共用的 action-after-return crash、旧 epoch、同 op 冲突或 checkpoint replay golden。
- 新知识债：实际 durable registry/CAS/WAL、三类 RecoveryAdapter、MP KILL 后 join/subreaper/pidfd、Ray run-attempt state query、launcher job-attempt API、stable reason code、torn checkpoint、registry partition 与真实 native/GPU hang 校准。
- 下一章：**Registry 分区时谁有权 KILL——Linearizable CAS、Operation Lease 与 Split-brain Reconciliation。**

## 第 41 章课程账本增量

- 源码基线：[`eb0f2ca3`](https://github.com/vllm-project/vllm/commit/eb0f2ca37f65e496e8c67a7497e818c8a92bae46)；该提交为 Mooncake 增加 `CUSTOM_MEM_POOL` 支持，本文直接相关 owner/shutdown 路径没有改变结论的语义变化。
- 已覆盖文件：`vllm/entrypoints/launchers/api_server/entry.py`、`vllm/v1/engine/async_llm.py`、`engine/utils.py`、`v1/utils.py`、`utils/system_utils.py`、`v1/fault_tolerance/engine_core_sentinel.py`、`executor/uniproc_executor.py`、`tests/v1/fault_tolerance/test_fault_tolerance_e2e.py`、`tests/v1/executor/test_executor.py`、`tests/v1/engine/test_core_engine_actor_manager.py`。
- 已覆盖符号：`build_async_llm_client` teardown、`AsyncLLM.shutdown`、`CoreEngineProcManager.shutdown`、`_shutdown_subprocesses`、`kill_process_tree`、`CoreEngineActorManager.shutdown`、`EngineCoreSentinel.retry`；`OwnerLease/OperationLease/MemberKey` 与 split-brain reconciliation 为建议协议。
- 新确认不变量：
  1. suspicion 与 cleanup authority 必须分离；只有 linearizable CAS 可产生新 owner epoch。
  2. fencing 必须位于 destructive action 之前，并同时绑定 member generation；只拒绝旧 final 无法阻止误杀。
  3. operation lease 过期不等于 action 未发生；call 已开始后只能进入 `ACTION_UNKNOWN`，通过 backend query、同 op 重放或 quarantine 收敛。
  4. registry authority 与 backend token 缺一不可；裸 PID、可重用 rank 或缺 attempt 的 PG 仍有 target-reuse 风险。
  5. quorum 不可达时 destructive path fail closed，允许 liveness 降级，不允许本地缓存继续 KILL。
- 具体演算：DP=2，owner epoch `11→12`；B 通过 CAS 获得 `op8` 并终止 `M1/g3`，ACK 丢失后保持 `ACTION_UNKNOWN`。PID 随后复用于 `g4`，旧 owner A 的 epoch 11 action lease无效，不能再次按 PID KILL。
- 直接测试事实：FT E2E 覆盖 Worker KILL 后 UNHEALTHY/DEAD 与存活 Core retry；MP fake-clock 只覆盖 grace→TERM；Ray actor-manager test 只覆盖正常 cleanup。当前没有 registry partition、双 owner、lease expiry、ACK loss 或 PID/actor/job-attempt reuse golden。
- 新知识债：durable CAS/WAL、operation lease schema/clock、MP pidfd/subreaper/cgroup、Ray run-attempt query、launcher job-attempt adapter、stable reason code，以及 partition×clock jump×late GPU work E2E。
- 下一章：**分区恢复后怎么合并——Torn Lease、`ACTION_UNKNOWN`、Backend Query 与 Reconciliation Golden。**

## 第 43 章课程账本增量

- 源码基线：[`869278cb`](https://github.com/vllm-project/vllm/commit/869278cbb02fc04a5f10d2eaba2bb251939e1eab)；该最新提交调整 CI 报告年龄边界，与本文 Executor/liveness 路径无直接语义修改。直接相关已合入提交是 [`8a236460`](https://github.com/vllm-project/vllm/commit/8a2364605c0b0581ea5d0d3720cb1125b47abc6f)，它为 speculative draft-token readback 补上 execute-model timeout。
- 已覆盖文件：`vllm/envs.py`、`vllm/v1/executor/abstract.py`、`uniproc_executor.py`、`multiproc_executor.py`、`vllm/v1/engine/core.py`、`core_client.py`、`async_llm.py`、`vllm/v1/worker/gpu_model_runner.py`、`tests/v1/executor/test_multiproc_executor.py`、`tests/v1/shutdown/test_forward_error.py`、`tests/v1/fault_tolerance/test_fault_tolerance_e2e.py`、`tests/v1/engine/test_startup_watch_processes.py`。
- 已覆盖符号：`EngineCore.step`、`EngineCoreProc.run_engine_core/run_busy_loop/_send_engine_dead`、`Executor.execute_model/collective_rpc`、`UniProcExecutor.execute_model/collective_rpc/check_health`、`MultiprocExecutor.execute_model/collective_rpc/take_draft_token_ids`、`BackgroundResources.validate_alive`、`AsyncLLM.output_handler`、`OutputProcessor.propagate_error`；`StepLease/STEP_STARTED/STEP_COMPLETED` 为建议协议。
- 新确认不变量：
  1. process alive 不等于 step progress；每个 `(engine_generation, step_seq)` 必须匹配唯一 terminal，或由独立 supervisor 在 absolute deadline 后产生 fatal。
  2. TP=1 direct `run_method` 没有 response 边界；`collective_rpc(timeout=...)` 形参在 UniProc 路径未被消费，不能当成已有保护。
  3. 普通 heartbeat、last-token age 与 step terminal 是三种证据；前两者可告警，但不能自动续期 deadline、授权释放 KV 或接受迟到结果。
  4. deadline 必须从请求剩余预算扣除 fan-out/containment reserve，跨层只传 remaining；不同 backend 统一 verdict，不抹平 MQ timeout、actor attempt、launcher attempt 的证据差异。
  5. deadline 后的 old-generation completion 不得调用 `Scheduler.update_from_output`；device completion 未证实时只能 quarantine/reset，不能把 timeout 当成设备停止。
- 直接测试事实：forward-error E2E 对 TP=1/2 验证 Python exception 后三个 collectors 收到 `EngineDeadError`、新请求拒绝与显存回落；multiproc 单测验证 draft-token readback timeout；FT E2E 覆盖独立 Worker KILL；startup tests 覆盖进程死亡监控。当前没有 TP=1 alive withheld-response、supervisor StepLease、old-generation late output 或 TP=1/MP 共用 deadline oracle。
- 规划证据：已关闭且未合入的 [PR #45526](https://github.com/vllm-project/vllm/pull/45526) 设计 `/health/decode`，用 API-local admission/progress age 识别 stalled；它是可观测面，不是当前代码事实，也不提供 kill/fatal/fencing 权限。
- 新知识债：真实 StepLease wire/schema、parent watchdog、native-like failpoint、动态 workload budget、MP/Ray/launcher adapter、supervisor crash recovery、device reset/quarantine 与真实 CUDA/NCCL hang 校准。
- 下一章：**Heartbeat 之后谁动手——Supervisor Kill Authority、StepLease Generation 与 Late Completion Fencing。**

## 第 44 章课程账本增量

- 源码基线：[`09c47db1`](https://github.com/vllm-project/vllm/commit/09c47db1ca080793dc2351144cb39513fd7984ca)；该最新提交仅调整 XPU CI，与本文 Engine/Scheduler 路径无直接语义修改。直接相关历史实现是已合入 [PR #45357](https://github.com/vllm-project/vllm/pull/45357) / [`d467a2a7`](https://github.com/vllm-project/vllm/commit/d467a2a7f2f088dd360c7bef2f3cf5c59a1ffde8) 的 deferred block free。
- 已覆盖文件：`vllm/v1/engine/core.py`、`engine/utils.py`、`engine/core_client.py`、`engine/__init__.py`、`vllm/v1/utils.py`、`executor/uniproc_executor.py`、`executor/multiproc_executor.py`、`core/sched/scheduler.py`、`core/sched/output.py`、`outputs.py`、`worker/gpu_model_runner.py`、`tests/v1/core/test_deferred_block_free.py`、`tests/v1/executor/test_multiproc_executor.py`、`tests/v1/shutdown/test_forward_error.py`。
- 已覆盖符号：`CoreEngineProcManager.shutdown/monitor_engine_liveness`、通用 `shutdown`、`EngineCore.step`、`Scheduler.sched_step_seq/processed_step_seq/deferred_frees/update_from_output`、`Request.last_sched_seq`、`AsyncGPUModelRunnerOutput.get_output`、`ModelRunnerOutput`、`EngineCoreOutputs`；`StepToken/supervisor_epoch/member_token` 为建议协议。
- 新确认不变量：
  1. deadline expiry 是检测事实，不授予 KILL 权；只有当前 supervisor epoch 完成 fence CAS 后才能执行 destructive action。
  2. destructive action 必须绑定 exact member identity，不能用可复用 PID/rank；fence 必须先于 terminate/KILL。
  3. 旧 generation output 不得调用 `Scheduler.update_from_output`、推进 `processed_step_seq`、归还 deferred blocks 或进入 frontend collector。
  4. 当前 Scheduler fence 只证明同进程 FIFO 内最新可能写 block 的 step 已处理；其 seq 不在 output wire 中且 restart 后归零，不能充当 engine generation。
  5. 软件 output fence 与 device-memory reuse fence 正交；GPU/NIC completion 未证实时只能 quarantine 或等待可信 reset/context teardown。
- 具体演算：generation `g17` 的 step `s42` 调度三请求 `4+2+2=8` token，device 有效输入为 `input_ids int32[8]`、`positions int64[8]`；deadline CAS 到 FENCED 后 restart 为 `g18`，迟到 `(g17,s42)` 被双 gate 丢弃，不能将 in-flight 计数减 `4/2/2` 或释放旧 KV block。
- 直接测试事实：deferred-free CPU suite 用 33-token prompt、block size 16 验证 3 blocks 在最新 in-flight output 处理前不回 pool；MP 单测验证 draft-token readback timeout；forward-error E2E 验证 TP=1/2 的 exception fatal。当前没有 alive withheld response、supervisor CAS、restart late output、旧 generation block reuse 或真实 CUDA/NCCL late-write 测试。
- 新知识债：真实 StepToken wire/schema、parent watchdog、CAS/operation id、EngineCoreOutputs generation、Scheduler commit gate、MP/Ray/launcher adapter、supervisor crash recovery、generation-safe process identity、device reset/quarantine 与 native-hang E2E。
- 下一章：**KILL 了，GPU 就停了吗——Device Completion Witness、KV/Activation Quarantine 与 Reset Fence。**

## 第 45 章课程账本增量

- 源码基线：[`37d61740`](https://github.com/vllm-project/vllm/commit/37d6174096fd99a8d362c9f5b379f7ec59deedb8)；该最新提交增加 custom histogram buckets，与本文设备完成路径无语义修改。直接相关实现是已合入 [PR #45357](https://github.com/vllm-project/vllm/pull/45357) / [`d467a2a7`](https://github.com/vllm-project/vllm/commit/d467a2a7f2f088dd360c7bef2f3cf5c59a1ffde8) 的 deferred block free。
- 已覆盖文件：`vllm/v1/worker/gpu_model_runner.py`、`gpu_worker.py`、`worker_base.py`、`vllm/v1/executor/multiproc_executor.py`、`vllm/v1/core/sched/scheduler.py`、`kv_cache_manager.py`、`vllm/device_allocator/cumem.py`、`tests/v1/core/test_deferred_block_free.py`、`tests/v1/shutdown/test_forward_error.py`、`tests/utils.py`。
- 已覆盖符号：`AsyncGPUModelRunnerOutput.__init__/get_output`、`WorkerProc.enqueue_output`、`Scheduler.defer_block_free/sched_step_seq/processed_step_seq/_free_request_blocks/_drain_deferred_frees`、`GPUWorker.shutdown`、`GPUModelRunner.shutdown/_cleanup_profiling_kv_cache`、`CuMemAllocator.release_pools/_python_free_callback`；`DeviceWorkToken/DeviceCompletionWitness/ResetWitness` 为建议协议。
- 新确认不变量：
  1. process terminal、output commit、device completion 与 physical range reuse 是不同证据，不能互相越级。
  2. 正常 async output 的 copy-stream event 经 `WorkerProc.enqueue_output` 转成 MQ 可见性，可支撑同进程 FIFO fence；worker crash 后该 event 不可查询，不能成为 recovery witness。
  3. graceful shutdown 会 synchronize 后清 KV/workspace；KILL 绕过 Python cleanup，当前 parent 不持有 context reset/teardown proof。
  4. completion unknown 时，outstanding KV/activation/workspace ranges 只能 quarantine；同 generation completion 或覆盖相同 scope 的 authoritative reset 才能释放。
  5. NVML/AMDSMI used-bytes 回落是弱回收观测，缺 event/range/context generation/reset scope，不能代替 device witness。
- 具体演算：33-token prompt、`block_size=16` 使用 3 blocks；假设 32 层、8 KV heads、head size 128、FP16，则每 block 逻辑 K+V 约 2 MiB。旧 generation step 仍可能触碰 `B2` 时，新 generation 不得复用该 range，除非同代 completion 或 scoped reset 已证实。
- 直接测试事实：deferred-free CPU suite 验证 stop/abort/preempt 后 blocks 等最新 output；forward-error E2E 验证 TP=1/2 的 `EngineDeadError` 与显存阈值回落。当前没有真机 KILL×kernel/RDMA/graph/IPC late-write canary，也没有 reset scope/generation golden。
- 新知识债：真实 token/witness schema、backend query、context generation、range interval index、quarantine 水位与 admission、graph recapture、MPS/IPC/RDMA scope、crash-at-every-boundary 真机矩阵。
- 下一章：**Reset 到底重置了谁——Context Generation、Backend Reset Witness 与 Cross-backend Golden。**

## 下一批候选章节

1. 下一主线：账、Handle 和 Pool 对不上时信谁——Tri-source Reconciliation、Quarantine 与 Auditable Reclaim。
2. 恢复协议落地：durable `OwnerLease/KillIntent/MemberFinal` registry、MP/Ray/launcher `RecoveryAdapter` 与 reconciliation harness。
3. 输出性能回访：真实慢读 socket、collector bytes/age、logprobs 长输出和 per-request budget。
4. fan-in 回访：P>1×n>1 sampling streaming、单源异常/断连、admission rollback 与 task/KV 归零 E2E。
5. 错误协议回访：真实 ASGI late-error 的 status/body/metrics/usage 联合测试与客户端 retry contract。
6. Executor 回访：`TP>1 × PP>1` 故障注入、connector sideband 与 external launcher contract。
7. 协议专项回访：定义有界 backpressure，并建立 Python↔Rust 双向 golden fixtures。

## 第七篇知识图谱回顾

- 已打通：`LLM.generate → Renderer/InputProcessor → EngineCoreRequest wire → EngineCore queue/failure → Scheduler logical admission → KV physical admission/preemption → Worker device-state materialization`。
- 已闭合边界：用户请求已经能够被追踪为一次具体的 `input_ids/positions/block_tables/slot_mapping` 设备执行计划。
- 当前最大盲区：ModelRunner 输出何时成为 Scheduler 可提交 token；async/speculative progress 如何回滚；finished 状态如何同时释放 Scheduler registry、KV ownership 与 Worker slot。
- 后续路线调整：先完成返回事务，再进入 Attention metadata 和真实 KV cache tensor；暂不提前跳到 Sampling 或 CUDA Graph 优化。


## 第二次七章知识图谱回顾（第 08–14 章）

- 已打通：`ModelRunnerOutput commit/rollback → Attention KV write/read → Sampling → PP state convergence → TP×PP Executor DAG → distributed graph key → torch.compile partition/replay`。
- 已闭合：Scheduler 与设备执行的返回事务、跨 rank 控制/数据面、CUDA Graph key 和 FX mutation ordering 已能串成同一正确性协议。
- 当前最大盲区：内部 fail-stop、取消和 finished 状态如何穿过异步 Serving 协程，形成唯一且可观察的 HTTP/streaming 终态。
- 后续路线调整：进入 Serving；随后以跨层测试、性能与故障注入回收 graph、connector、backpressure 和 finish transaction 知识债。



## 第三次七章知识图谱回顾（第 15–21 章）

- 已打通：`disconnect/abort → KV deferred free`、`output coalescing → P×n fan-in → SSE terminal`、`timeout/exception → fatal evidence → EngineDeadError/health`。
- 已闭合：正常取消与 fatal failure 的资源语义已经分离；HTTP 终态、Engine admission health 和 forward progress 也不再混为同一不变量。
- 当前最大盲区：fatal-path 测试还不能同时证明所有 request collector、Scheduler registry、KV/connector refs、Worker/device context 随 Engine 退出归零；dump 也不是 durable snapshot。
- 后续路线调整：以 fault injection、structured diagnostics 和资源归零测试收束故障诊断阶段，再回访 connector、backpressure 与跨 backend parity。


## 第四次七章知识图谱回顾（第 22–28 章）

- 已打通：`fatal trigger → shutdown owner chain → cleanup fault isolation → five-layer census → completion_unknown → rank/generation report → parent-owned durable evidence`。
- 已闭合：进程退出、Host metadata 清零、device completion 与跨 rank aggregate 已被拆成不同证据；SIGKILL 后缺失 final 只能成为 abandoned/unknown。
- 当前最大盲区：`ShutdownProgress` 仍是设计，尚未从 Worker/ModelRunner 的 fence 与资源 census 实际聚合到 Executor/Core，也没有 MP/Ray/external launcher 的同构测试。
- 后续路线调整：先建立 schema、collector、Python/Rust golden 和跨 backend fault matrix，再回访 alive-but-stalled Worker、Connector 与真实 GPU/NCCL hang。


## 第五次七章知识图谱回顾（第 29–35 章）

- 已打通：`Worker device final → expected-rank aggregate → native hang escalation → cross-layer remaining budget → backend-specific containment → bounded sideband → WAL durable prefix → durability fail-open`。
- 已闭合：cleanup evidence、process isolation、durable ACK 与 terminal completeness 是四种不同证据；diagnostic failure 不得续期 containment。
- 当前最大盲区：`ShutdownEvent/ShutdownWAL` 仍是设计，MP Worker 的 `5s + 4s` 仍未接收顶层 remaining budget，KILL 后也没有显式 join/reap。
- 后续路线调整：先补 zombie-free terminal 与 MP/Ray/external launcher adapter，再做 Python/Rust golden、真实 CUDA/NCCL hang 和磁盘故障联合矩阵。

## 第六次七章知识图谱回顾（第 36–42 章）

- 已打通：`signal/exit/reap/containment evidence → backend owner adapter → owner takeover epoch → crash-at-every-boundary → cross-backend replay oracle → split-brain OperationLease → ACTION_UNKNOWN reconciliation`。
- 已闭合：destructive action 的 authority、target generation、动作提交、terminal observation、direct reap 与 durable final 已被拆成不同状态；lease expiry 与 backend absence 都不能越级成为 terminal。
- 当前最大盲区：`OwnerLease/KillIntent/MemberFinal`、WAL 与三类 `RecoveryAdapter` 仍是设计；当前 KILL 路径没有统一 post-action query/reap，也没有 PID/actor/job-attempt reuse 与 late GPU work 的 Golden。
- 后续路线调整：takeover 协议的推导链暂时闭合；下一章回到 alive-but-stalled Worker，建立 TP=1 progress heartbeat、withheld-response E2E 和跨 Executor deadline parity，再以这些真实故障信号校准未来 registry/adapters。


## 第 46 章课程账本增量

- 日期：2026-10-03
- 章节：**Reset 到底重置了谁：Context Generation、Backend Reset Witness 与 Cross-backend Golden**
- 源码基线：[`44198f57`](https://github.com/vllm-project/vllm/commit/44198f577fe5cfb4b02297bf6ff7235eb31d742b)
- 课程位置：`device completion unknown → context generation → backend reset witness → cross-backend golden`
- 新覆盖文件与符号：
  - `vllm/v1/engine/async_llm.py`：`AsyncLLM.shutdown`
  - `vllm/v1/engine/core.py`：`EngineCore.shutdown`
  - `vllm/v1/engine/core_client.py`：`EngineCoreClient.shutdown`、`MPClient.shutdown`
  - `vllm/v1/executor/abstract.py`：`Executor.shutdown`
  - `vllm/v1/executor/uniproc_executor.py`：`UniProcExecutor.shutdown`、`ExecutorWithExternalLauncher`
  - `vllm/v1/executor/multiproc_executor.py`：`_ensure_worker_termination`
  - `vllm/v1/executor/ray_executor.py`、`ray_executor_v2.py`：actor kill 与 monitor shutdown
  - `vllm/v1/worker/gpu_worker.py`：`GPUWorker.shutdown`
  - `vllm/v1/worker/gpu_model_runner.py`：`GPUModelRunner.shutdown`、`_cleanup_profiling_kv_cache`
  - `vllm/distributed/parallel_state.py`：`cleanup_dist_env_and_memory`
  - `tests/v1/shutdown/test_delete.py`、`test_forward_error.py`、`tests/utils.py`
- 新确认不变量：
  - 进程/actor terminal、allocator 显存下降与 device/context generation 失效是不同证据。
  - `ResetWitness` 必须绑定 backend、authority、owner attempt、rank、device/context、scope、from/to generation 与 terminal evidence。
  - TP group 只有在所有可能 writer 的 member witness 收敛后才可恢复 group admission；partial-rank reset 必须 fail closed。
  - software generation 自增不能替代执行 fence。
- 代码/测试事实：
  - 正常 GPU model-runner cleanup 会 synchronize、解绑 KV cache；ROCm 会显式清 captured graph 并再次同步。
  - MP 的 KILL 路径与 Ray 的 `ray.kill` 路径都没有返回结构化 device reset witness。
  - shutdown E2E 以 GPU used-memory 阈值为 oracle，未验证 generation、scope 或 late write。
- 建议协议（非当前实现）：`ContextToken`、`ResetWitness`、`GroupResetFinal` 与 `QUIESCENT / RESET_FENCED / QUARANTINED / CONFLICT` verdict。
- 新知识债：backend reset/query adapter、scope taxonomy、durable witness/CAS、partial-rank convergence、cross-backend golden、RDMA/native late-write canary。
- 下一章：**Reset 以后 Graph 还能 replay 吗——Graph Context Generation、Recapture Fence 与 Address Rebinding Golden。**

## 第 47 章课程账本增量

- 日期：2026-10-05
- 章节：**Reset 以后 Graph 还能 replay 吗：地址代际、Recapture Fence 与 Rebinding Golden**
- 源码基线：[`13881005`](https://github.com/vllm-project/vllm/commit/138810056093301f4881050fcf2b1786939da387)；直接相关变化为 [PR #59160](https://github.com/vllm-project/vllm/pull/59160) / [`5e56e9af`](https://github.com/vllm-project/vllm/commit/5e56e9af2aaede223a5f723cba88fa35999ac813) 的 Sleep Mode cuMem graph pool。
- 课程位置：`ResetWitness → graph/address generation → preserve-or-recapture → replay admission`
- 新覆盖文件与符号：
  - `vllm/v1/worker/gpu/cudagraph_utils.py`：`BatchExecutionDescriptor`、`CudaGraphManager.capture/dispatch/run_fullgraph/release_graphs`、`profile_cudagraph_memory`
  - `vllm/v1/worker/gpu/model_runner.py`：`GPUModelRunner.capture_model/needs_cudagraph_capture`
  - `vllm/compilation/cuda_graph.py`、`breakable_cudagraph.py`：wrapper entry、debug address check、clear/replay
  - `vllm/compilation/cudagraph_pool.py`、`vllm/device_allocator/cumem.py`：`capture_pool`、`cudagraph_pool`
  - `vllm/distributed/elastic_ep/elastic_execute.py`：`_release_cuda_graphs/warm_and_capture`
  - `vllm/v1/worker/workspace.py`：`lock_workspace/unlock_workspace`
  - `tests/v1/worker/test_gpu_model_runner_v2.py`、`test_gpu_model_runner_v2_cudagraph_profiling.py`、`tests/basic_correctness/memory/cumem/test_cumem.py`、`tests/basic_correctness/memory/sleep_mode/test_sleep_mode.py`
- 新确认不变量：
  1. descriptor 是 shape compatibility key，不是 graph lifetime 或 context-generation certificate。
  2. captured graph 绑定 input、KV、workspace、pool 及 stream/communicator address；地址改变前必须关闭旧 replay admission。
  3. Elastic EP 使用 `release → unlock/grow → warmup/capture → lock` 重新绑定；Sleep Mode 只有在 graph pool 与 virtual mapping 原址恢复、同一 context/graph executable 保留时才可直接 replay。
  4. `data_ptr()` 相等不能排除 ABA；context generation 改变后旧 graph 必须永久失效。
  5. TP/PP 只在所有相关 rank 的 graph/communicator generation 收敛后才能恢复 group admission。
- 具体演算：FULL decode `8 requests × 1 token`，`input_ids int32[8]`、`positions int64[8]`、`slot_mapping int64[8]`；generation `g17` 捕获 `{I17,P17,S17,W17,K17}`，Elastic EP 把 workspace 换为 `W18` 时必须 recapture，即使新 VA 数值恰好等于旧值也不能消除 ABA。
- 直接测试事实：workspace-lock 单测证明 captured static buffer 不得 resize；profiling suite 验证 throwaway graph 必须清除；cuMem 单测验证 level 1/2 graph-pool pointer mapping 原址恢复后 replay 正确；Sleep Mode E2E 覆盖 FULL/PIECEWISE/breakable 与 TP=2 custom all-reduce。
- 新知识债：统一 `GraphGenerationToken/RecaptureFinal`、完整 address inventory、per-key manifest、partial capture rollback、TP/PP atomic publish、ABA/context-reset negative test、partial wake 与 eager fallback SLO。
- 下一章：**Recapture 只成功一半怎么办——Per-key Manifest、TP Group Commit 与 Eager Fallback SLO。**

## 第 48 章课程账本增量

- 日期：2026-10-06
- 章节：**Recapture 只成功一半怎么办：Per-key Manifest、TP Group Commit 与 Eager Fallback**
- 源码基线：[`97bd8c74`](https://github.com/vllm-project/vllm/commit/97bd8c74ebf12c3d847fb59f24966a83bf6f6920)；直接相关架构证据为已合入 [PR #53934](https://github.com/vllm-project/vllm/pull/53934) 的 Elastic EP + Model Runner V2 支持，以及 [PR #59160](https://github.com/vllm-project/vllm/pull/59160) 的 graph-pool 生命周期。
- 课程位置：`GraphGenerationToken → partial recapture → per-key local final → TP group commit → graph/eager admission`
- 新覆盖文件与符号：
  - `vllm/v1/engine/core.py`：初始化阶段的 `model_executor.compile_or_warm_up_model`
  - `vllm/v1/executor/abstract.py`：`Executor.compile_or_warm_up_model`
  - `vllm/v1/executor/multiproc_executor.py`：`MultiprocExecutor.collective_rpc`
  - `vllm/v1/worker/gpu_worker.py`：`GPUWorker.compile_or_warm_up_model`
  - `vllm/v1/worker/gpu/model_runner.py`：V2 `GPUModelRunner.capture_model/execute_model`
  - `vllm/v1/worker/gpu/cudagraph_utils.py`：`CudaGraphManager.capture/dispatch/run_fullgraph/release_graphs`
  - `vllm/v1/worker/gpu/dp_utils.py`：`dispatch_cg_and_sync_dp/sync_cudagraph_and_dp_padding`
  - `vllm/distributed/elastic_ep/elastic_execute.py`：`_release_cuda_graphs/warm_and_capture`
  - `tests/v1/cudagraph/test_cudagraph_dispatch.py`、`tests/v1/worker/test_gpu_ubatch_slicing.py`、`tests/v1/worker/test_gpu_model_runner_v2.py`
- 新确认不变量：
  1. `graphs[descriptor]` 是 worker-local capture 结果，`_graphs_captured` 是该 worker 的整批 replay 闸门；二者都不是 TP group-ready 证据。
  2. 当前 manager 只在全部 descriptor 成功后打开 `_graphs_captured`，所以部分 entry 不会被 dispatch；但异常不会自动清空已插入 entry，同一实例直接重试可能命中重复 descriptor assert。
  3. `collective_rpc` 能把 worker exception 传播到调用者，却没有 `rank × descriptor` manifest 或原子 group publish。
  4. per-key replay 必须绑定相同 worker attempt、graph generation、descriptor 和 address fingerprint，并在 expected ranks 全部 LOCAL_READY 后 group commit。
  5. DP 运行时的“任一 rank eager → 全组 eager”证明 mode 需要共识，但不能充当 TP recapture commit。
- 具体演算：TP=2、K8/K16 两个 FULL decode key；rank 0 两 key ready，rank 1 只有 K16 ready。安全 verdict 只能开放 K16，K8 保持 eager/failed；rank 0 的 K8 本地成功不能单独授权 replay。
- 直接测试事实：wrapper suite 验证 capture/replay/unknown-key bypass，DP ubatch suite 验证任一 rank 不满足 split 时全组 eager，workspace-lock 单测验证 capture 后禁止 resize；当前没有 V2 manager partial rollback、TP partial-rank commit、stale final、capture collective hang 或 eager fallback SLO 测试。
- 建议协议（非当前实现）：`GraphKeyFinal`、`GraphManifest`、expected-set freeze、per-key `GROUP_READY` CAS、generation fence 和失败 key eager policy。
- 新知识债：真实 manifest schema、capture rollback、TP/PP commit transport、owner crash WAL、stale-final reconciliation、rank hang deadline、per-key HBM 计量和 fallback p99/TPOT 基准。
- 下一章：**Manifest 写了一半，Owner 崩了——Recapture WAL、Idempotent Publish 与 Stale-final Reconciliation。**

## 第 49 章课程账本增量

- 日期：2026-10-07
- 章节：**Manifest 写了一半，Owner 崩了：Recapture WAL、幂等发布与迟到 Final 对账**
- 源码基线：[`db6e3cd8`](https://github.com/vllm-project/vllm/commit/db6e3cd8c4f9b84c39fe3c44fab0b1d3117f758b)；相对第 48 章前进 69 个提交。直接相关变化是已合入 [PR #59532](https://github.com/vllm-project/vllm/pull/59532) / [`eb2901b7`](https://github.com/vllm-project/vllm/commit/eb2901b7356dd6782b7418ac071d3cf56ce018f7) 新增 inner decoder-replay CUDA Graph。
- 课程位置：`per-key manifest → durable intent/final → group CAS → live-handle validation → stale-final reconciliation`
- 新覆盖文件与符号：
  - `vllm/v1/engine/core.py`：`EngineCore` 初始化调用 `compile_or_warm_up_model`
  - `vllm/v1/executor/abstract.py`、`multiproc_executor.py`：`Executor.compile_or_warm_up_model`、`MultiprocExecutor.collective_rpc`
  - `vllm/v1/worker/gpu_worker.py`：`GPUWorker.compile_or_warm_up_model` 与 `CompilationTimes`
  - `vllm/v1/worker/gpu/model_runner.py`：`GPUModelRunner.capture_model` 的 model → inner → speculator 顺序
  - `vllm/v1/worker/gpu/cudagraph_utils.py`：`CudaGraphManager.capture/release_graphs/dispatch`
  - `vllm/models/deepseek_v41/nvidia/model_state.py`：`capture_inner_cudagraphs`
  - `vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py`：`DecoderReplayCudaGraphManager.capture_replay_graphs/run`
  - `tests/models/test_deepseek_v41_decoder_replay_layers.py`、`test_deepseek_v41_replay_batch.py`、`tests/v1/worker/test_gpu_model_runner_v2.py`
- 新确认不变量：
  1. capture success、`_graphs_captured` 与 RPC success 都是进程内事实，不能代替 durable group commit。
  2. WAL 只恢复 intent/final/commit 决策，不能序列化或复活 `torch.cuda.CUDAGraph`；发布还需要当前 worker/context 的 live-handle witness。
  3. inner decoder-replay graph 使同一 descriptor 可能属于不同 graph domain；manifest key 必须是 `(graph_domain, descriptor_hash)`。
  4. 建议顺序是 `intent durable → capture → final durable → group CAS → live activation`；CAS 后 activation 丢失可幂等补做，handle/context 丢失则必须新 generation recapture。
  5. stale final 必须同时经过 owner epoch、graph generation、worker attempt 与 address fingerprint fence；同 operation id 异 payload 必须 fail closed。
- 具体演算：TP=2、generation `g42`、K8 model FULL 与 R128 inner PIECEWISE；owner 在 K8 finals 齐全、CAS 前崩溃。新 owner 可幂等提交 K8，但只有两 rank live handle 仍匹配才可激活；R128 缺 final 保持 eager，旧 epoch 的迟到 final 不能补写。
- 直接测试事实：inner graph 数值测试验证 R4 capture、3 行 gather 与 eager 一致；DP 测试验证最大 300 行选择并统一 padding 到 R512；workspace 测试验证 capture 后锁地址。当前没有 WAL、owner crash、per-domain partial final、stale generation、commit/activation 窗口或 orphan graph 回收测试。
- 建议协议（非当前实现）：`RecaptureIntent`、`RankKeyFinal`、`GroupKeyCommit`、stable `capture_id`、payload hash、per-key CAS、live graph registry/query 与 deterministic crash failpoint。
- 新知识债：真实 schema、WAL frame/CRC/fsync、TP/PP transport、live registry、outer/inner/speculator rollback、owner election、per-domain HBM 计量、rank hang deadline、graph pool quarantine 与真机 crash golden。
- 下一章：**Rank 一直不回怎么办——Recapture Deadline、Eager-only Final 与 Orphan Graph 回收。**

## 第七次七章知识图谱回顾（第 43–49 章）

- 第 43–44 章：`StepLease` 把 alive-but-stalled worker 变成有 deadline 的事实，supervisor 通过 epoch-fenced authority 执行 kill。
- 第 45–46 章：KILL 后 device work 仍可能 completion unknown；只有 backend-scoped reset witness 才能推进 context generation。
- 第 47–49 章：context/address generation 决定旧 graph 是否可 replay；per-key TP commit 隔离 partial recapture；WAL/CAS 让 owner crash 后幂等恢复并拒绝 stale final。
- 路线调整：证据链已从“进程是否活着”推进到“哪一代地址上的哪个 graph key 可被哪些 rank 共同授权”。后续先补 deadline、eager-only 与 orphan 回收，再进入 graph-pool 物理容量和 recapture admission。

## 第 50 章课程账本增量

- 日期：2026-10-08
- 章节：**Rank 一直不回怎么办：Recapture Deadline、Eager-only Final 与 Orphan Graph 回收**
- 源码基线：[`9e3e37cb`](https://github.com/vllm-project/vllm/commit/9e3e37cb3c041fa3cb7dc578bca1fa0a004b715a)；相对第 49 章前进 61 个提交。当天合入的 [PR #56775](https://github.com/vllm-project/vllm/pull/56775) 调整的是 H200 CUDAGraph CI job 预算和选测范围，不是生产 recapture deadline。
- 课程位置：`Recapture WAL → absolute decision deadline → EAGER_ONLY final → late-final fence → orphan retirement`
- 新覆盖文件与符号：
  - `vllm/v1/engine/core.py`：初始化调用 `model_executor.compile_or_warm_up_model`
  - `vllm/v1/executor/abstract.py`：无 timeout 的 `Executor.compile_or_warm_up_model`
  - `vllm/v1/executor/multiproc_executor.py`：`collective_rpc` 的 monotonic absolute deadline、remaining MQ timeout 与顺序收集
  - `vllm/v1/worker/gpu/model_runner.py`：encoder → model → inner → speculator capture 顺序、workspace lock
  - `vllm/v1/worker/gpu/cudagraph_utils.py`：FULL `graphs[desc]`、PIECEWISE capture、`_graphs_captured` 与 coarse `release_graphs`
  - `vllm/compilation/breakable_cudagraph.py`：全进程 weak-set、`entries` 与 `clear_all_graphs`
  - `tests/v1/executor/test_multiproc_executor.py`、`tests/v1/worker/test_gpu_model_runner_v2.py`、DeepSeek-V4.1 inner graph/DP padding tests
- 新确认不变量：
  1. RPC timeout 只结束 caller 等待；它不等于 per-key group final，也不证明 device capture 已停止。
  2. 同 generation/key 的 `GRAPH_READY` 与 `EAGER_ONLY` 必须竞争一个 CAS；终态一旦提交，迟到 READY 只能对账与回收，不能重开 replay。
  3. orphan 是“本地 executable 存在但没有 group admission”的资源状态；`_graphs_captured=False` 不代表 graph pool 未占用。
  4. 安全回收顺序是 admission fence → replay lease drain → exact entry delete → reclaim witness；hung rank 只能由 process/context terminal/reset witness 收敛，否则容量继续 quarantine。
  5. deadline 由 recovery SLO、分层 capture P99、publish 与 safety budget推导；execute-model 300 秒、源码 5–20 秒注释和 CI 45 分钟都不能直接复用。
- 具体演算：TP=2、K8 model FULL 与 R128 inner PIECEWISE；K8 两 rank ready 后继续 replay，R128 在 r1 hang 时由 deadline CAS 为 `EAGER_ONLY`，r0 的 orphan 在 lease 归零后 retire，r1 的迟到 READY 只能触发本地清理。
- 直接测试事实：draft-token RPC timeout 单测覆盖 remaining budget；workspace-lock 测试覆盖静态地址；R4 数值与 DP R512 padding 测试覆盖 inner graph 的运行期正确性。当前没有 warmup timeout、deadline/READY race、late final、per-key retire、shared-pool reclaim 或 context reset golden；本地环境缺少 `pytest`，本章未声称重跑测试。
- 建议协议（非当前实现）：`RecaptureDecisionDeadline`、`GraphKeyFinal(GRAPH_READY/EAGER_ONLY)`、`LocalGraphLease`、replay refcount、reclaim/reset witness 与 fake-clock failpoint。
- 新知识债：真实 schema/transport/timer、per-key FULL/PIECEWISE retire、capture progress sideband、graph-pool capacity census、allocator reclaim witness、quarantine backpressure、recapture storm admission 与 TP 真机 hang/canary。
- 下一章：**Graph 删了，显存就回来了吗——Graph Pool Census、Reclaim Witness 与 Recapture Admission Backpressure。**

## 第 51 章课程账本增量

- 日期：2026-10-09
- 章节：**Graph 删了，显存就回来了吗：Pool Census、Reclaim Witness 与 Recapture Backpressure**
- 源码基线：[`4274ae95`](https://github.com/vllm-project/vllm/commit/4274ae956c7df16b07f6d68ba400e6321de1f47e)；相对第 50 章前进 86 个提交，graph pool、profiling 与 release 主路径未变。已合入 [PR #59160](https://github.com/vllm-project/vllm/pull/59160) 提供 cuMem graph pool sleep/offload；[PR #59368](https://github.com/vllm-project/vllm/pull/59368) 与 [PR #51590](https://github.com/vllm-project/vllm/pull/51590) 截至本基线仍开放，仅作计划/实验证据。
- 课程位置：`orphan retirement → graph-pool census → reclaim witness → recapture admission backpressure`
- 新覆盖文件与符号：
  - `vllm/v1/engine/core.py`、`vllm/v1/executor/abstract.py`：启动期 `determine_available_memory` 调用链
  - `vllm/v1/worker/gpu_worker.py`：`Worker.determine_available_memory/compile_or_warm_up_model` 的 graph estimate、KV budget 与 actual/estimated comparison
  - `vllm/v1/worker/gpu/model_runner.py`：`profile_cudagraph_memory/capture_model/shutdown`
  - `vllm/v1/worker/gpu/cudagraph_utils.py`：`profile_cudagraph_memory`、throwaway pool、FULL sample/extrapolation、`CudaGraphManager.release_graphs`
  - `vllm/compilation/cuda_graph.py`、`breakable_cudagraph.py`：entry→graph/capture→segments 引用链与 `clear_graphs`
  - `vllm/compilation/cudagraph_pool.py`、`vllm/platforms/interface.py`：`capture_pool/get_global_graph_pool`
  - `vllm/device_allocator/cumem.py`、`sleep_mode_backend.py`：`cudagraph` tag、physical unmap/remap、pool census 边界
  - `vllm/utils/mem_utils.py`：`memory_reserved`、`get_memory_info` 与 pluggable allocator 观测差异
  - profiling、cuMem pool 与 sleep-mode 直接测试；Elastic EP `_release_cuda_graphs`
- 新确认不变量：
  1. registry entry absence、`CUDAGraph`/capture tensors 失效、shared pool reusable bytes、allocator cached bytes 与 device free bytes 是不同状态。
  2. shared global pool 按跨 graph 峰值复用；per-key capture delta 不可加总，也不可在单 key 删除后原样返还。
  3. reclaim witness 必须绑定 worker attempt、context generation、pool id、domain/key、replay lease 和 allocator backend；未知只能 quarantine。
  4. cuMem sleep 释放 physical mapping 但保留 VA/内容以便恢复，是 offload witness，不是永久 retire witness。
  5. recapture 准入必须同时预算 active pool、orphan/quarantine、incremental capture peak、fragmentation 与 failure reserve。
- 具体演算：直接测试以 64 MiB 临时 KV 加两个 64 MiB graph 验证 throwaway pool teardown 后 `memory_reserved` 回到 baseline；shared-pool 教学例中 K8/K16 共用 96 MiB segment，删除 K8 的 device-free 增量仍为 0，直到最后 graph/tensor 引用归零且 allocator 真正 release segment 才增加 96 MiB。
- 直接测试事实：profiling suite 覆盖完整 throwaway cleanup、异常 teardown、wrapper pool 恢复和 speculator manager 丢弃；cuMem test 与 sleep E2E 覆盖原址 remap/replay、FULL/PIECEWISE/breakable/TP2；当前没有 `release_graphs()` 的直接测试或 per-key physical reclaim oracle。本地环境缺少 `pytest`，未声称重跑。
- 建议协议（非当前实现）：`GraphPoolCensus`、generation-bound `ReclaimWitness(RECLAIMED/REUSED_IN_POOL/QUARANTINED)` 与 `headroom >= incremental_capture_peak + failure_reserve` admission gate。
- 新知识债：pool-specific snapshot adapter、普通 allocator/cuMem 统一口径、per-key retire、replay refcount、fragmentation、TP group capacity aggregate、水位/backpressure、OOM 与 late-replay 真机 golden。
- 下一章：**Pool 有空间也不能全抓——Benefit-per-byte、Recapture Queue 与 Anti-thrashing。**


## 第 52 章课程账本增量

- 日期：2026-10-10
- 章节：**Pool 有空间也不能全抓：Benefit-per-byte、Recapture Queue 与 Anti-thrashing**
- 源码基线：[`7d1d8660`](https://github.com/vllm-project/vllm/commit/7d1d8660d620149bc4eadf795cbb80a1f884ddc2)；相对第 51 章前进 139 个提交。直接相关历史变化包括 [PR #48483](https://github.com/vllm-project/vllm/pull/48483) 对大 capture size 的 profiling KV 峰值收紧，以及 [PR #53682](https://github.com/vllm-project/vllm/pull/53682) 对 throwaway graph pool 的完整隔离。
- 课程位置：`reclaim witness → safe headroom → benefit-per-byte queue → hysteresis → stable graph set`
- 新覆盖文件与符号：
  - `vllm/config/vllm.py`：默认/显式 `cudagraph_capture_sizes` 的生成、裁剪、去重与分段步长
  - `vllm/config/compilation.py`：`post_init_cudagraph_sizes`、`max_cudagraph_capture_size` 契约
  - `vllm/v1/cudagraph_dispatcher.py`：`initialize_cudagraph_keys/get_capture_descs/dispatch`、padding map、FULL/PIECEWISE/eager 选择
  - `vllm/v1/worker/gpu_worker.py`：`compile_or_warm_up_model` 的 compile-only warmup 与 capture 入口
  - `vllm/v1/worker/gpu_model_runner.py`：`profile_cudagraph_memory/capture_model/_capture_cudagraphs`、shared-pool estimate 与 largest-first capture
  - `tests/v1/cudagraph/test_cudagraph_dispatch.py`：静态 key 数、mode、无匹配 eager fallback 与 largest-first order
- 新确认不变量：
  1. 默认 capture-size 规则提供 coverage；它不读取命中率、padding waste、capture p99 或 per-key memory，因而不是 workload-optimal scheduler。
  2. largest-first 只优化已选 graph 集合的 shared-pool 复用；它不能替代 candidate 的效用排序。
  3. 未命中 graph key 时 `dispatch()` 安全返回 `CUDAGraphMode.NONE`，因此 cold key 可以继续 eager，无需为正确性强制 capture。
  4. shared pool 中 candidate 的 charge 必须是 `peak(P∪{k})-peak(P)` 的条件边际峰值；standalone capture delta 不可直接加总。
  5. reservation 必须绑定 graph generation、pool census revision 与 expected ranks；任一变化都使 ticket 失效并重新评估。
  6. anti-thrashing 需要 enter/exit 双阈值、最短驻留、失败 cooldown、稳定 telemetry window 和有限 capture concurrency；具体阈值必须由实测 SLO/cost 校准。
- 具体演算：60 秒窗口内 K1/K8/K16 分别为 30,000/12,000/500 hits；扣除 padding 与 capture p99 后，教学 score 为 65/7/0 ms·MiB⁻¹。在 20 MiB headroom 与 4 MiB failure reserve 下，先提交 4 MiB 的 K1，再按新 census revision 重算并提交 12 MiB 的 K8；K16 保持 eager。
- 直接测试事实：dispatcher suite 验证 `[1,8]` 在 FULL/PIECEWISE/LoRA 组合下生成预期 key，size 8 命中、size 15 eager，以及 capture descriptors largest-first。当前没有运行期 recapture queue、条件边际 charge、hysteresis、reservation/OOM rollback、TP score/headroom divergence 或 capture-storm SLO 测试；本章未声称重跑 GPU 测试。
- 建议协议（非当前实现）：`RecaptureCandidate`、benefit-per-byte score、generation/census-bound reservation、逐 commit 重算、enter/exit hysteresis、min-residency、cooldown 与 group-ready publish。
- 新知识债：真实 candidate/ticket schema、per-key telemetry、条件 pool estimator、durable queue/owner、TP/PP 聚合、capture concurrency、replay refcount、fragmentation，以及 OOM/reset/late-final/traffic-oscillation 真机 Golden。
- 下一章：**Ticket 扣了显存，Owner 崩了——Durable Reservation、Takeover Reconciliation 与 Leak Recovery。**

## 第 53 章课程账本增量

- 日期：2026-10-11
- 章节：**Ticket 扣了显存，Owner 崩了：Durable Reservation、Takeover Reconciliation 与 Leak Recovery**
- 源码基线：[`276fbcff`](https://github.com/vllm-project/vllm/commit/276fbcff2717bd934cfa37c8a2e4c391f3e7237b)；相对第 52 章前进到最新默认分支。直接证据包括已合入 [PR #53682](https://github.com/vllm-project/vllm/pull/53682) 的 throwaway-pool 修复；[PR #59160](https://github.com/vllm-project/vllm/pull/59160) 仅作为开放设计/实验材料，不视为当前 main 能力。
- 课程位置：`utility winner → durable reservation → rank-local capture → owner crash → fenced reconciliation → commit 或 safe release`
- 新覆盖文件与符号：
  - `vllm/v1/engine/core.py`：启动期 `model_executor.compile_or_warm_up_model`
  - `vllm/v1/executor/abstract.py`：`Executor.compile_or_warm_up_model` 与 all-worker `collective_rpc`
  - `vllm/v1/worker/gpu_worker.py`：warmup、capture context 与 actual/estimated graph memory
  - `vllm/v1/worker/gpu_model_runner.py`：`capture_model/_warmup_and_capture/_capture_cudagraphs/profile_cudagraph_memory`
  - `vllm/compilation/cuda_graph.py`：`CUDAGraphEntry`、`CUDAGraphWrapper.__call__/clear_graphs`、input-address check 与 shared pool
  - `tests/v1/cudagraph/test_cudagraph_dispatch.py`、`tests/v1/worker/test_gpu_model_runner_v2_cudagraph_profiling.py`
- 新确认不变量：
  1. durable ticket 不能复活 process-local graph；worker attempt 死亡后旧 `LOCAL_DONE` 不得授权 replay。
  2. lease expiry 只转移 authority；budget 释放必须等待 generation/census-bound reclaim witness。
  3. coordinator-only crash 可查询存活 workers 后续跑；worker crash 必须 recapture/eager，二者不能共用恢复捷径。
  4. entry absence、handle loss、pool refcount、allocator reusable bytes 与 device-free bytes 是不同证据。
  5. dispatcher key 只在 all-rank group commit 后可见；旧 epoch 的迟到 final 只能诊断，不能发布。
- 具体演算：TP=2、K8、generation 43/census revision 17，每 rank reservation 12 MiB；rank0 local capture 后 owner 崩溃。epoch 7 接管者查询存活 rank0、续抓 rank1 后可 group commit；若 rank0 worker 已死，则进入 `EAGER_ONLY/RELEASE_PENDING`，直到 reset/census witness 后才返还额度。
- 直接测试事实：wrapper GPU 测试覆盖 capture→entry→replay 与 eager 一致、禁捕后 unseen key 报错；V2 profiling suite 覆盖 capture error teardown、counter 恢复、throwaway-pool redirect/restore 和物理释放。本章未重跑 GPU 测试。
- 建议协议（非当前实现）：`ReservationTicket`、owner epoch/lease、rank-local live witness、takeover query、terminal CAS、`RELEASE_PENDING` 与 fail-closed eager。
- 新知识债：真实 ticket/WAL schema、durable CAS backend、worker query API、pool revision/live-handle digest、V1/V2/encoder/speculator owner 统一、TP/PP expected-rank 变化、context reset witness、fragmentation 和 crash-at-every-boundary Golden。
- 下一章：**账、Handle 和 Pool 对不上时信谁——Tri-source Reconciliation、Quarantine 与 Auditable Reclaim。**

## 第 54 章课程账本增量

- 日期：2026-10-12
- 章节：**账、Handle 和 Pool 对不上时信谁：Tri-source Reconciliation、Quarantine 与 Auditable Reclaim**
- 源码基线：[`cc9b0f09`](https://github.com/vllm-project/vllm/commit/cc9b0f097d49abfa6fc94d1d773dca1cc2b9619c)，为本次研究时默认分支最新提交；最新提交修复 MiniMax CUDA IPC，与本章 graph/pool 主路径无直接改动。直接相关历史证据包括已合入 [PR #53682](https://github.com/vllm-project/vllm/pull/53682) 的 throwaway-pool 隔离，以及近期已合入 [PR #61046](https://github.com/vllm-project/vllm/pull/61046) 的 level-2 sleep draft-private weight 保留；后者不新增 graph recapture。
- 课程位置：`durable takeover → ledger/live-handle/pool tri-source reconciliation → dual verdict → quarantine → auditable reclaim`
- 新覆盖文件与符号：
  - `vllm/v1/cudagraph_dispatcher.py`：`CudagraphDispatcher.dispatch` 与 key-as-routing-intent 边界
  - `vllm/compilation/cuda_graph.py`：`CUDAGraphEntry`、`CUDAGraphWrapper.__call__/clear_all_graphs`、handle/address 的进程内生命周期
  - `vllm/compilation/cudagraph_pool.py`：global/cuMem pool 路由与 NCCL graph pool 绑定
  - `vllm/device_allocator/sleep_mode_backend.py`：backend lifecycle/capability flags、`CuMemBackend.suspend/resume`
  - `vllm/device_allocator/cumem.py`：`pointer_to_data`、`AllocationData.is_asleep`、`sleep/discard/wake_up/get_current_usage`
  - dispatcher、profiling teardown、sleep graph pool、selective wake 直接测试
- 新确认不变量：
  1. ledger、live handle 与 pool census 回答 authority、replayability、reclaimability 三种不同问题，不是多数投票。
  2. 恢复必须分别产生 `ReplayVerdict` 与 `CapacityVerdict`；`replay=false, capacity=reusable-in-pool` 是合法组合。
  3. dispatcher key 是路由意图，不是 graph 健康证据；worker attempt/context generation 变化使旧 handle witness 失效。
  4. `is_asleep=True`/mapped bytes 为 0 表示物理页暂时解除映射，不等于永久 retire；`get_current_usage` 还包含 asleep handles。
  5. shared pool 的单 key 删除不能按 standalone charge 返还 device-free budget；必须区分 registered、mapped、reusable-in-pool 与 device-free。
  6. 冲突或缺证据必须 quarantine + eager；reclaim 需 terminal CAS、dispatcher fence、lease drain、handle retirement 与同 revision allocator witness。
- 具体演算：TP=2、K8、generation 43/epoch 7、每 rank reservation 12 MiB；rank0 仍有 handle/2 条 replay lease，rank1 重启后无旧 entry但有 `is_asleep=True` 的 96 MiB shared-pool登记。组级 replay 立即降 eager；预算不返还，待 lease drain 与 retire 后按 pool witness 判为 `REUSED_IN_POOL` 或 physical reclaim，再以 generation 44 recapture。
- 直接测试事实：wrapper 测试覆盖 `BatchDescriptor(num_tokens=10)` 的 capture→entry→replay/eager 一致与 mode bypass；profiling suite 覆盖异常仍 teardown、清 graph、throwaway pool redirect/restore/release；sleep E2E 覆盖 FULL/PIECEWISE、breakable、TP1/TP2、level1/2 分阶段 wake；cuMem 测试明确 device-wide delta 有干扰、process-local mapped usage 精确。当前没有跨进程 tri-source reconciler、stale report、partial-rank reset、sleep×retire 或 auditable reclaim Golden；本章未声称重跑 GPU 测试。
- 建议协议（非当前实现）：`GraphLedgerRecord`、`LiveGraphReport`、`PoolCensus`、`ReplayVerdict`、`CapacityVerdict` 与 generation-bound `ReclaimRecord`。
- 新知识债：snapshot/RPC schema、dispatcher generation gate、replay lease、pool revision/per-key 条件边际归因、backend-neutral census、审计保留期、quarantine deadline、普通 allocator/cuMem 统一，以及 crash/sleep/reset 交叉 Golden。
- 下一章：**Quarantine 不能无限长——Deadline、Escalation 与最小故障域 Reset。**

## 第 55 章课程账本增量

- 日期：2026-10-13
- 章节：**Quarantine 不能无限长：Deadline、Escalation 与最小故障域 Reset**
- 源码基线：[`f47792af`](https://github.com/vllm-project/vllm/commit/f47792af7fba76eb8e8f6a564b35cfad316d39f2)，为研究时默认分支最新提交；相对起草基线 `98f72111` 只新增 ROCm MLA/DCP prefill 与 dummy weight dtype-aware 初始化相关文件，本文核对的 dispatcher、wrapper、allocator、worker、engine 与测试文件未变化。未合入 [PR #54553](https://github.com/vllm-project/vllm/pull/54553) 仅作为 fatal teardown 有界 fail-stop 的规划证据。
- 课程位置：`tri-source reconciliation → quarantine → evidence/capacity/service deadlines → scope-aware reset → fresh-generation reconciliation`
- 新覆盖文件与符号：
  - `vllm/v1/cudagraph_dispatcher.py`：`dispatch` 的 `NONE` fallback、FULL exact key 与 PIECEWISE relaxed key
  - `vllm/v1/worker/gpu_model_runner.py`：`force_eager` 与 forward-context dispatch 边界
  - `vllm/compilation/cuda_graph.py`：`clear_graphs/clear_all_graphs`、entry dictionary 与 global graph pool
  - `vllm/device_allocator/cumem.py`、`sleep_mode_backend.py`：tag-scoped discard、unmap、asleep/remap 与 communicator capability
  - `vllm/v1/worker/gpu_worker.py`：sleep/wake/discard 与 ROCm 5 秒 memory observation loop
  - `vllm/v1/engine/core.py`：`EngineCore.shutdown` 与 fatal finally teardown
  - dispatcher、profiling teardown、cuMem selective discard 与 sleep-mode graph-pool 测试
- 新确认不变量：
  1. deadline 只结束原地等待；没有 fresh witness 时 verdict 仍为 `UNKNOWN`，只能 query、drain、扩大 reset scope 或 fail-stop。
  2. `EAGER_ONLY` 是服务路径 verdict，不是容量回收证明；旧 reservation 在 handle/pool 证据闭合前继续占账。
  3. 安全顺序是 fence new replay → drain leases → retire handles → allocator/context action → fresh census。
  4. 当前公开 graph clear 是 wrapper/process-wide 逻辑清理，`discard("cudagraph")` 是 tag-wide unmap；都不是 per-key reclaim API。
  5. 单 rank context 重建会使 collective graph/communicator generation 失配；expected rank set 不能闭合时最小安全域上升到整个 TP replica。
  6. reset 成功后仍需 generation、rank handshake、lease=0 与 pool census 同 revision 对账，才能结束 quarantine。
- 具体演算：TP=2、K8、旧 generation43，每 rank reservation 12 MiB、合计24 MiB；rank0 仍有2条 replay lease，rank1已换 worker attempt。K8 先降 eager，lease drain 后只能按真实 WRAPPER scope 清 entry；96 MiB shared pool 无法 per-key 归因时扩大到 `cudagraph` tag/worker，rank generation 不一致时再扩大到 TP replica。只有 generation44 与 fresh census 全部闭合才结束旧 charge。
- 直接测试事实：dispatcher test 用 capture sizes `[1,8]` 验证 FULL/PIECEWISE/NONE 与 `valid_modes={NONE}`；wrapper test 用 `BatchDescriptor(num_tokens=10)` 验证 capture→replay/eager bypass；profiling suite 验证异常 teardown、clear 与 throwaway-pool 释放；cuMem/sleep tests 覆盖 tag selective discard、FULL/PIECEWISE/breakable、TP1/TP2 与分阶段 wake。当前没有 deadline controller、per-key retirement、partial-rank reset 或 supervisor restart Golden；本章未声称重跑 GPU 测试。
- 建议协议（非当前实现）：`QuarantineRecord`、`ResetAttempt`、三类 deadline、generation-bound lease 与 `KEY → WRAPPER → POOL/WORKER → REPLICA → ENGINE` 升级阶梯。
- 新知识债：真实 schema/store、timer wheel、capacity trend estimator、per-key pool attribution、worker/replica reset API、late-witness CAS、reset 二次崩溃、continuously escalating idempotency 与 crash×sleep×collective fault matrix。
- 下一章：**Reset 后不能立刻全量接流——Warmup Admission、Canary Replay 与自动 Rollback。**

## 第 56 章课程账本增量

- 日期：2026-10-15
- 章节：**Reset 后不能立刻全量接流：Warmup Admission、Canary Replay 与自动 Rollback**
- 源码基线：[`8530aed2`](https://github.com/vllm-project/vllm/commit/8530aed2b78a19eb00e242031c22bb78d615eea2)，为研究时默认分支最新提交；该提交删除 Medusa/MLP speculator 支持，与本章主路径无直接关系。直接相关的最新已合入证据是 [PR #61496](https://github.com/vllm-project/vllm/pull/61496) / [`9b5c6707`](https://github.com/vllm-project/vllm/commit/9b5c6707a3064db25e1045c1c47674b1885da54c)：修复 MRV2 DCP FULL graph 把无 context 的 host skip 分支烘入 graph。
- 课程位置：`fresh generation → isolated warmup → synthetic eager/graph oracle → bounded real canary → promotion 或 automatic rollback`
- 新覆盖文件与符号：
  - `vllm/v1/engine/core.py`：KV cache 初始化后的 startup warmup/capture barrier
  - `vllm/v1/executor/abstract.py`：`Executor.compile_or_warm_up_model` 的 all-worker RPC 与 max-rank compilation time
  - `vllm/v1/worker/gpu_worker.py`：`GPUWorker._compile_or_warm_up_model`、kernel/JIT warmup、capture context、JIT/sync monitor activation
  - `vllm/v1/worker/gpu_model_runner.py`、`vllm/v1/worker/gpu/cudagraph_utils.py`：MRV1/MRV2 capture、`lock_workspace`、`set_dcp_capture_context`、`dispatch_cg_and_sync_dp`
  - `vllm/v1/cudagraph_dispatcher.py`、`vllm/compilation/cuda_graph.py`：eager fallback、`CUDAGraphEntry`、capture/replay 与 input-address check
  - `tests/v1/cudagraph/test_cudagraph_dispatch.py`、`test_cudagraph_manager.py`、`tests/v1/worker/test_gpu_model_runner_v2.py`：eager/replay oracle、unseen-key bypass、DCP capture context 与 workspace-lock 时机
- 新确认不变量：
  1. startup barrier 中 all-worker capture 完成只证明 handle 建立；它不证明真实 metadata/KV 组合下的 replay 语义。
  2. capture success、synthetic correctness、real-traffic health、旧 generation reclaim 是四类证据；任何一类都不能越级授权另一类。
  3. synthetic eager 与 graph 路径必须使用隔离 KV slots 或可恢复 snapshot；否则第一次执行的 KV side effect 会污染 oracle。
  4. canary admission 必须绑定 key、generation、expected ranks、workspace/pool revision 与有限 replay lease；任一 rank 不同代则整组 eager。
  5. promotion 只扩大 routing 权；rollback 先 fence 新 replay、drain leases，再 retire handle。它不能撤销已经写入的 KV 或自动返还旧 reservation。
  6. canary 上限应由 `admission rate × worst-case detection window ≤ error budget` 推导；固定百分比不是通用安全阈值。
- 具体演算：TP=2、FULL K8、generation44；每 rank fresh headroom 64 MiB，capture peak 12 MiB、isolated canary peak 8 MiB、failure reserve 20 MiB，先验证 `64 ≥ 12+8+20`。若 DCP `cp_size=2, cp_interleave=1`，8 个 dummy requests 的 capture context 必须各为 2 tokens。教学策略每 step 最多准入 1 个 canary、最迟 2 steps 决策、错误预算 2 个请求；任一 digest/KV guard/rank generation 失败即 fence 44 并回 eager。
- 直接测试/实验事实：简单 MLP test 比较 `BatchDescriptor(num_tokens=10)` 的 eager/replay 输出；capture sizes `[1,2]` test 覆盖两个 key 的 capture/replay、size3 eager 与禁捕后 unseen key 报错；workspace tests 覆盖真实 capture 锁一次、无 graph/profile-only 不锁；#61496 单测以 8 requests、DCP2 验证 FULL context=2、非 FULL=0。PR 报告 Qwen3-235B TP8/DCP2 needle 0/9→9/9；DBO E2E 与接近 `max_model_len` 的 clamp 风险仍未覆盖。本章未重跑 GPU 测试。
- 建议协议（非当前实现）：`WarmupAdmission`、`CLOSED → WARMING → SYNTHETIC_OK → CANARY → PROMOTED`，以及 `ROLLBACK_PENDING → EAGER_ONLY → RETIRED`；generation-aware dispatcher、synthetic oracle schema 与 request checkpoint。
- 新知识债：真实 admission store/CAS、隔离 KV/request slot、logits/KV digest tolerance、canary quota/lease、partial-KV request recovery、TP/PP group promotion、DBO/DeepEP 与 max-context E2E、rollback 后再次 recapture 的 anti-thrashing。
- 下一章：**Promotion 后怎样持续证明健康——Sentinel Sampling、Drift Detection 与 Revalidation Trigger。**

## 第八次七章知识图谱回顾（第 50–56 章）

- 已打通：`bounded recapture final → orphan retirement → pool reclaim witness → benefit-per-byte admission → durable owner takeover → tri-source quarantine → scope-aware reset → staged readmission`。
- 已闭合：authority、replayability、reclaimability 与 admissibility 已拆成四个独立 verdict；eager fallback 保障恢复期服务，generation/lease/census 约束资源和信任边界。
- 当前最大盲区：这些协议仍主要是基于当前原语推导的设计；缺少跨 worker admission controller、KV-safe canary、partial-side-effect recovery 和 GPU/collective fault-injection Golden。
- 后续路线调整：从异常后的 staged readmission 转向正常运行中的低开销 sentinel 与 drift detection，再回到 serving readiness 如何消费 graph health。

## 第 57 章课程账本增量

- 日期：2026-10-16
- 章节：**Promotion 不是永久许可证：Sentinel Sampling、Drift Detection 与 Revalidation Trigger**
- 源码基线：[`a956a812`](https://github.com/vllm-project/vllm/commit/a956a8126e6bd184cb0a6b8f7318fe4717675c2f)，为研究时默认分支最新提交；最新提交的 MoE/DeepGEMM 变化与本文 graph health 主路径无直接关系。直接相关已合入反例仍为 [PR #61496](https://github.com/vllm-project/vllm/pull/61496) / [`9b5c6707`](https://github.com/vllm-project/vllm/commit/9b5c6707a3064db25e1045c1c47674b1885da54c)。
- 课程位置：`promotion → stratified sentinel → drift verdict → eager fence → isolated revalidation → promote/retire`
- 新覆盖文件与符号：
  - `vllm/v1/engine/core.py`：`EngineCore.step` 的 schedule→execute→sample→scheduler commit 链
  - `vllm/v1/worker/gpu_worker.py`：`GPUWorker.execute_model`
  - `vllm/v1/worker/gpu/model_runner.py`：`dispatch_cg_and_sync_dp`、FULL/PIECEWISE/eager 分流、`ExecuteModelState` 与 `sample_tokens`
  - `vllm/v1/worker/gpu/cudagraph_utils.py`：`CudaGraphManager.dispatch/run_fullgraph`、`ModelCudaGraphManager` persistent outputs
  - `vllm/compilation/cuda_graph.py`：`CUDAGraphStat/CUDAGraphLogging`、`CUDAGraphWrapper` input-address debug check
  - `vllm/v1/metrics/loggers.py`：interval 内 graph mode/padding/count 聚合
  - `tests/v1/cudagraph/test_cudagraph_dispatch.py`、`test_cudagraph_manager.py`
- 新确认不变量：
  1. `_graphs_captured`、descriptor compatibility、稳定地址与 replay 无异常都是执行/路由证据，不是语义正确性证明。
  2. promotion verdict 必须绑定 graph generation、code/model/backend/config/topology fingerprints、oracle schema、expected ranks 与 record revision；任一契约变化使旧证据 stale。
  3. `ModelCudaGraphManager.run_fullgraph` 返回 persistent output buffer 的切片 view；oracle 若跨下一次 replay 保留，必须先复制，否则观测会被覆盖。
  4. sentinel 双跑必须隔离 KV/Mamba state、RNG、connector 和 collective side effect，或从同一可信 checkpoint 恢复；只比较最终 token 不足。
  5. 直接 output mismatch 先 group-wide fence graph admission，再 revalidate；不能以多次观察或 rank 多数票继续 collective replay。
  6. 抽样按 descriptor 与关键 metadata regime 分层，频率由错误预算、检测窗口、shadow cost 与 graph 收益校准；仓库没有通用固定百分比。
  7. 现有 `CUDAGraphLogging` 提供命中/shape 分布的 denominator，不提供 correctness numerator 或 health state。
- 具体演算：TP=2、FULL K8、generation44；8 个 one-token decode，`hidden_states[8,4096]: bf16` 约64 KiB。sentinel 以隔离 KV 和固定 RNG 比较 graph/eager；rank0 request3 超 tolerance 即 CAS `PROMOTED→SUSPECT`，整组先 eager，drain lease 后按同 fingerprint 重验或 retire。演算 shape/dtype 不是 vLLM 默认值。
- 直接测试/实验事实：`test_capture_and_replay` 对 `SimpleMLP`/10 tokens 用 `assert_close` 比较单次 eager/replay；bypass test 以 capture sizes `[1,2]` 覆盖 unseen size3 eager；DCP test 以8 requests、DCP2验证 FULL context=2、非 FULL=0。#61496 报告 Qwen3-235B TP8/DCP2 needle 0/9→9/9。当前没有 promotion 后 drift、oracle view overwrite、side-effect isolation、rank disagreement、stale PASS、cold-key coverage 或 sentinel SLO 测试；本章未重跑 GPU 测试。
- 建议协议（非当前实现）：`GraphHealthRecord`、`SentinelPolicy`、`PROMOTED→SUSPECT→EAGER_ONLY→REVALIDATING→PROMOTED/RETIRED`、generation-bound replay lease 与 all-rank CAS verdict。
- 新知识债：真实 schema/store、hidden/logits oracle copy、KV/Mamba/RNG/connector snapshot、fingerprint 枚举、per-key coverage、tolerance/false-positive budget、同步/异步 sentinel SLO、revalidation queue 与 fault-injection Golden。
- 下一章：**Graph 局部降级时服务还算 Ready 吗——Serving Readiness、Degraded Capacity 与 Revalidation Backlog。**

## 第 58 章课程账本增量

- 日期：2026-10-17
- 章节：**Graph 局部降级时服务还算 Ready 吗：Serving Readiness、Degraded Capacity 与 Revalidation Backlog**
- 源码基线：[`f019e3e1`](https://github.com/vllm-project/vllm/commit/f019e3e1055424075b440dfe40198d5d45e1dfe1)，为研究时默认分支最新提交；该提交的 ROCm fusion 与本文链路无直接关系。直接相关进展为已合入 [PR #60398](https://github.com/vllm-project/vllm/pull/60398) / [`8733a21d`](https://github.com/vllm-project/vllm/commit/8733a21d5517d56fb7ef573b379eaeb7c08e1d03)。
- 课程位置：`graph health → graph/eager route → mixed-route capacity → readiness/admission → revalidation backlog`
- 新覆盖文件与符号：
  - `vllm/entrypoints/serve/instrumentator/health.py`：HTTP `/health` 的 200/503 边界
  - `vllm/v1/engine/async_llm.py`：`errored`、`check_health`、`check_admission`
  - `vllm/v1/executor/{abstract,multiproc_executor,uniproc_executor}.py` 与 `vllm/v1/worker/worker_base.py`：executor/worker health contract 与 timeout fatal path
  - `vllm/v1/core/sched/scheduler.py`：`max_num_active_reqs`、`make_stats`
  - `vllm/v1/metrics/stats.py`：`SchedulerStats`、`cudagraph_stats`
  - `tests/v1/engine/test_async_llm.py`、`tests/entrypoints/serve/instrumentator/test_basic.py`、`test_metrics.py`、`tests/v1/cudagraph/test_cudagraph_dispatch.py`
- 新确认不变量：
  1. 当前 `/health=200` 只证明未观察到 EngineCore fatal/output loop 停止，不证明 graph key 语义健康、设备进展或 SLO 容量。
  2. semantic readiness 与 capacity readiness 不同：局部 key 有 generation-valid eager route 时可保持 correctness，但不能沿用 graph baseline 的容量声明。
  3. `max_num_active_reqs`、queued request/token limits 是静态/近似 admission guard；当前不会因 K8 改走 eager 自动缩小。
  4. `SchedulerStats` 已暴露 running/waiting/deferred/KV 与可选 graph 使用统计，可作 capacity evidence；它没有 graph health、effective capacity 或 revalidation backlog verdict。
  5. DEGRADED 应先降权并收紧 admission；只有无安全路径，或减载后仍无法给出有界 SLO/恢复 reserve 时才 NOT_READY。
  6. graph-health、capacity snapshot、admission/LB 更新必须绑定同一 `capacity_revision` 或 CAS，避免旧容量证据为新 eager route 放大流量。
  7. revalidation backlog 必须按 GPU time、temporary bytes、age、traffic share 与 generation 计债，不能只计 job 数。
- 具体演算：K1/K8/K16 traffic mix=60/30/10%；graph service time=2/4/7 ms，K8 eager=10 ms。加权时间从 3.1 ms 升到 4.9 ms，同 batching 假设下归一化容量约 63%。K8 是 8 个 one-token decode，教学 shape `hidden_states[8,4096]: bf16`，payload 约 64 KiB；数值不是 vLLM 默认 benchmark。
- 直接测试/PR 事实：health 单测只覆盖 healthy、mock fatal 与恢复；HTTP basic test 只断言 200；dispatcher 用 capture sizes `[1,8]` 验证 size15→NONE 与 invalid FULL fallback；metrics test 固定检查 running/waiting/waiting_by_reason/KV。PR #60398 为 stuck `execute_dummy_batch` 增加 execute-model timeout，使“进程活着但无法前进”进入 fatal path；PR 作者报告参数化 6 tests passed。
- 建议协议（非当前实现）：`CapacitySnapshot`、`ReadinessVerdict(READY/DEGRADED/NOT_READY)`、`RevalidationJob`、`capacity_revision`、capacity-aware admission/LB 与 hysteresis。
- 新知识债：真实 schema/controller、per-key traffic share、mixed-route goodput estimator、动态 queue cap/LB weight、CAS/hysteresis、revalidation cost model、GPU/显存 reserve、TP/PP rank 一致性与多实例 fault-injection E2E。
- 下一章：**Revalidation Scheduling、Priority Aging 与 Recovery Budget。**

## 第 59 章课程账本增量

- 日期：2026-10-18
- 章节：**谁先修、修多久：Revalidation Scheduling、Priority Aging 与 Recovery Budget**
- 源码基线：[`9c778e9f`](https://github.com/vllm-project/vllm/commit/9c778e9ff8d0c78a241d7f530c441c2dc1d67533)，为研究时默认分支最新提交；该提交修复 EPLB/NIXL pending expert buffer copy 等待，与本文主路径无直接关系。直接相关已合入修复为 [`4d341ca8`](https://github.com/vllm-project/vllm/commit/4d341ca829d7fbad351b3a5a17d1405e63dc5bf2)，RFC [#51608](https://github.com/vllm-project/vllm/issues/51608) 只作规划证据。
- 课程位置：`EAGER_ONLY keys → immutable recovery jobs → eligibility/budget → utility + priority aging → isolated revalidation → capacity revision`
- 新覆盖文件与符号：
  - `vllm/v1/request.py`：`Request.priority/arrival_time/__lt__`
  - `vllm/v1/core/sched/request_queue.py`：`SchedulingPolicy`、`PriorityRequestQueue`、`create_request_queue`
  - `vllm/v1/core/sched/scheduler.py`：waiting admission、token/input budget、priority victim selection 与 cursor mutation
  - `vllm/config/scheduler.py`：`policy`、`max_num_batched_tokens`、`max_num_scheduled_tokens`、`max_num_active_seqs`
  - `tests/v1/core/test_scheduler.py`、`test_priority_scheduler_random.py` 与 commit `4d341ca8` 的 regression test
- 新确认不变量：
  1. 当前 priority 是静态整数排序；arrival time 只在同级破平局，没有跨 priority aging。
  2. 动态 aging 不能直接写入 heap comparator，应在 scheduling boundary 用 deadline bucket 或有界重排显式实现。
  3. revalidation 的 generation/rank/isolation eligibility 是 hard gate，排序和 deadline 无权越过。
  4. GPU time 与 temporary memory 必须分别守恒；deadline 只授予服务决策，不授予突破物理预算。
  5. RecoveryLease 到期不能证明在途 device work 已停止；停止/重做仍需 completion、drain 或 reset witness。
- 具体演算：1 秒窗口中 online 760 ms、safety reserve 120 ms，recovery GPU budget=120 ms；64 MiB headroom 扣 24 MiB failure reserve，temporary budget=40 MiB。K8/K1/K16 的 cost 分别为 40/15/90 ms、12/4/20 MiB；第一窗按 utility 选择 K8+K1，第二窗 K16 到 60 秒 deadline 后进入 mandatory bucket，但仍须满足 90 ms/20 MiB eligibility。
- 直接测试/commit 事实：basic/mixed/arrival tests 覆盖静态排序；block size16、6 blocks 的 preemption test 覆盖低优先级 victim；random blast 在两种容量配置、prefix cache 开关、spec tokens 三组下运行20,000 step并检查输出结构；`4d341ca8` 覆盖 victim 删除后的 cursor 修正。当前没有持续高优先流量下的 starvation upper bound、aging、recovery budget 或 serving SLO 联合测试；本章未声称重跑 GPU 测试。
- 建议协议（非当前实现）：`RevalidationJob`、`RecoveryLease`、`RecoveryBudget`、mandatory-deadline bucket、capacity-revision CAS 与 estimated/actual cost feedback。
- 新知识债：schema/store、cost estimator、动态 admission/LB、TP/PP lease、可抢占阶段、deadline/hysteresis 校准，以及 online-load×worker-crash×partial-rank fault matrix。
- 下一章：**Revalidation 执行到一半在线流量突增怎么办——Preemptible Recovery、Checkpoint 与 Safe Resume。**


## 第 60 章课程账本增量

- 日期：2026-10-19
- 章节：**执行到一半能停吗：Preemptible Revalidation、Stage Checkpoint 与 Safe Resume**
- 源码基线：[`689effee`](https://github.com/vllm-project/vllm/commit/689effee6d07bfeb0afe42d44046141657238c23)，为研究时默认分支最新提交；该提交修复 Triton MLA decode 的 int32 overflow 与 logits workspace 计账，与本文主路径无直接关系。直接相关的最新已合入证据是 [`36e0ae2d`](https://github.com/vllm-project/vllm/commit/36e0ae2df2882de8027bb484da9179c10646ccee)：为 DeepEP high-throughput DBO 跨 stream Tensor 增加 `record_stream` 生命周期保护。
- 课程位置：`RecoveryLease → stage submit → completion fence → stable snapshot → pause → validate-and-resume`
- 新覆盖文件与符号：
  - `vllm/compilation/cuda_graph.py`：`CUDAGraphWrapper.__call__`、input address check、offloader sync、`replay` 与 output weak refs
  - `vllm/compilation/breakable_cudagraph.py`：`BreakableCUDAGraphCapture.add_eager/replay` 的 graph/eager segmentation
  - `vllm/v1/worker/gpu/cudagraph_utils.py`：`store_capture_output` 与 persistent hidden/intermediate buffers
  - `vllm/v1/worker/gpu_model_runner.py`：`AsyncGPUModelRunnerOutput`、`async_copy_ready_event`、`get_output`、`execute_model_state/sample_tokens`
  - `vllm/v1/worker/gpu_worker.py`：non-blocking PP send handles 与下一轮 forward fence
  - `tests/v1/cudagraph/test_cudagraph_dispatch.py`、`test_breakable_cudagraph.py`
- 新确认不变量：
  1. 已提交 replay/copy/collective 只能进入 `CANCEL_REQUESTED` 并等待 completion/drain/reset；lease expiry 不返还物理资源。
  2. persistent output view 可被下一 replay 覆盖，跨 pause 必须复制或在 completion fence 后保存 digest。
  3. checkpoint 保存 intent、identity、receipt 与 snapshot reference，不保存 graph executable。
  4. safe resume 必须重新验证 graph/worker/context generation、fingerprint、expected ranks、capacity revision 和 reservation。
  5. breakable graph segment 不是天然抢占点；side-effect、ownership 与 all-rank fence 仍需显式证明。
- 具体演算：TP=2、FULL K16、hidden size4096、bf16，每 rank output 128 KiB。replay 10 ms 后负载突增，只撤销下一 stage；两 rank event 完成后 snapshot，再暂停 40 ms eager oracle。任一 rank worker attempt 变化则从更早安全点重做。
- 直接测试/commit 事实：dispatch test 用 `BatchDescriptor(num_tokens=10)` 验证 capture→replay 与 eager 数值等价；breakable test 在 replay 后显式 synchronize 并验证 graph/eager/graph 顺序；`36e0ae2d` 说明跨 stream allocator 生命周期必须用 `record_stream` 显式延长。当前没有 stage cancel、延迟 event/handle、partial-rank crash、output overwrite 或 duplicate commit 测试；本章未声称重跑 GPU 测试。
- 建议协议（非当前实现）：`RecoveryCheckpoint`、`StageReceipt`、`CANCEL_REQUESTED`、stable snapshot、group safe-resume 与 all-rank commit CAS。
- 新知识债：统一 completion receipt adapter、snapshot schema/store 与 placement、真实开销模型、load revision、worker reset resume policy、stream priority，以及在线流量×partial-rank crash×stale receipt fault matrix。
- 下一章：**迟到结果不能复活旧任务：Attempt Fencing、Stage Receipt 与 Exactly-once Promotion。**

## 第 61 章课程账本增量

- 日期：2026-10-20
- 章节：**迟到回执不能复活旧 Attempt：Stage Receipt、Generation Fence 与 Exactly-once Promotion**
- 源码基线：[`2296c12e`](https://github.com/vllm-project/vllm/commit/2296c12e47be87d44037d14e2a74028710c29f36)，为研究时默认分支最新提交；该提交只更新 DeepSeek-V4.1 部署文档，与本文主路径无直接关系。直接相关的最新已合入修复是 PR [#48245](https://github.com/vllm-project/vllm/pull/48245)，merge commit [`a0c092ee`](https://github.com/vllm-project/vllm/commit/a0c092ee72c0dcefbb3b3e74f97ac62d842e5f4b)。
- 课程位置：`stage completion → identity/generation fence → all-rank receipt aggregate → verdict → promotion CAS`
- 新覆盖文件与符号：
  - `vllm/v1/engine/core.py`：`EngineCore.step`、`step_with_batch_queue` 与 `(future, SchedulerOutput, exec_future)` 队列
  - `vllm/v1/executor/abstract.py`：`execute_model`、`sample_tokens` 的 collective RPC/return-rank 边界
  - `vllm/v1/core/sched/output.py`：`SchedulerOutput`
  - `vllm/v1/outputs.py`：`ModelRunnerOutput`
  - `vllm/v1/worker/gpu_model_runner.py`：`AsyncGPUModelRunnerOutput.get_output`、copy-stream event 与 device reference 生命周期
  - `vllm/v1/core/sched/scheduler.py`：`_preempt_request`、`update_from_output`、stale/in-flight output drain
  - `vllm/v1/core/sched/async_scheduler.py`：stale output 与 `num_output_placeholders` 隔离
  - `tests/v1/core/test_async_scheduler.py`、`tests/v1/engine/test_engine_core.py`
- 新确认不变量：
  1. 当前 batch queue 依靠同进程 FIFO 把 future 与 `SchedulerOutput` 配对；`ModelRunnerOutput` 本身没有 attempt/generation，因此该隐式 identity 不能直接跨 crash、pause 或 retry。
  2. completion 只证明某 stage 的 device work 可观察，不证明结果属于当前 attempt；接受前必须同时校验 job/attempt/stage、graph/worker/context generation、input digest、rank set 与 oracle schema。
  3. TP/PP 证据只能聚合同一 attempt、同一 generation、完整 expected-rank set；不同 attempt 的局部成功不得拼成 group success。
  4. 迟到旧 receipt 可以保留为诊断证据，但不得改变 current-attempt verdict、capacity revision 或 routing。
  5. exactly-once 应约束 promotion effect：执行和验证允许 at-least-once，唯一 publish 通过 `CAS(expected_attempt, expected_revision)` 实现。
- 具体演算：TP=2、K16、每 rank `bf16[16,4096]`，输出各 128 KiB。attempt 7 的 rank1 receipt 在 attempt 8 开始后迟到；即使数值 digest 正确，也因 attempt/generation fence 只能被记为 `STALE`。attempt 8 必须收齐 rank0+rank1 的同代 receipt 才可 promotion，不能用 rank0/a7 与 rank1/a8 拼接。
- 直接测试/PR 事实：async scheduler KV-pressure 测试用 PP=3、queue depth=4、8 个请求、prompt 8、max tokens 24，并覆盖 speculative tokens 0/3，断言 token exactly-once、顺序与 position 一致；EngineCore concurrent-batch 测试强制两个在途 batch 并验证 FIFO，还需 deepcopy 防止下一 batch 复用输出对象。PR #48245 修复 preemption 下 `num_output_placeholders` underflow。当前没有显式 attempt ID、跨进程 receipt store、partial-rank restart、旧 receipt 延迟注入或 promotion CAS fault-injection；本章未声称重跑 GPU 测试。
- 建议协议（非当前实现）：`StageReceipt`、`COMPLETED_LOCAL → DURABLE_ACCEPTED → GROUP_ELIGIBLE` 状态机、generation fence、all-rank aggregate 与 effect-level promotion CAS。
- 新知识债：receipt schema/store 与幂等键、持久化顺序和批量 fsync、TP/PP group digest、promotion record、旧 attempt 清理时机、snapshot reader tracking，以及 crash-after-CAS/before-ack 测试。
- 下一章：**旧 Attempt 的证据何时可删——Receipt Retention、Snapshot Reclamation 与 No-reader Fence。**

## 第 62 章课程账本增量

- 日期：2026-10-21
- 章节：**旧 Attempt 的证据何时可删：Receipt Retention、Snapshot Reclamation 与 No-reader Fence**
- 源码基线：[`532a7d19`](https://github.com/vllm-project/vllm/commit/532a7d19d2ae70b1fd9188d82620d26f028564fb)，为研究时默认分支最新提交；该提交只修正 KV connector tests 的 MyPy 错误，与本文主路径无直接改动。直接相关已合入证据仍包括 [PR #48245](https://github.com/vllm-project/vllm/pull/48245)。
- 课程位置：`promotion CAS → logical retirement → no-reader/no-writer proof → durable tombstone → idempotent snapshot reclaim`
- 新覆盖文件与符号：
  - `vllm/v1/engine/core.py`：`step_with_batch_queue` 的 `appendleft/pop` FIFO 与 tuple lifetime
  - `vllm/v1/worker/gpu_model_runner.py`：`AsyncGPUModelRunnerOutput`、copy-stream event、device reference release
  - `vllm/v1/request.py`、`vllm/v1/core/sched/{scheduler,async_scheduler}.py`：stale/in-flight share 的 drain/drop
  - `vllm/compilation/cuda_graph.py`：graph-pool output、weak refs 与 replay reuse
  - `tests/v1/engine/test_engine_core.py`、`tests/v1/core/test_async_scheduler.py`
- 新确认不变量：
  1. logical obsolete 只禁止旧 receipt 影响 verdict；它不授权物理删除。
  2. no-reader、no-old-writer 与 durable manifest absorption 是独立 proof，缺一则 retain/quarantine。
  3. reader epoch 必须严格越过 retirement revision；timeout 本身不能证明慢 reader 或旧 writer 已消失。
  4. async copy event 同步后才可释放对应 device references，但这仍不证明 host snapshot 无 reader。
  5. graph output weakref/Python GC 不等于 graph pool 或 allocator capacity 可回收；跨 replay 证据必须先稳定复制或取 digest。
  6. 安全删除顺序是 logical retire → drain readers → fence writers → tombstone CAS → idempotent object delete。
- 具体演算：TP=2、K16，每 rank `bf16[16,4096]` 为 128 KiB，两 rank snapshot 256 KiB；8 个未回收 attempt 的 payload 为 2 MiB。attempt8 在 revision42 promotion，但 revision41 reader 仍阻止 a7 删除；待最小 reader revision=43、两 rank writer completion/generation fence 闭合、refcount=0 且 manifest 已吸收 digest，才能 tombstone + delete。
- 直接测试/PR 事实：concurrent-batch 测试强制多 batch 在途并 deepcopy 可复用 output；async scheduler 测试用 PP=3、queue4、8 请求、prompt8/max24、spec0/3，验证带在途 output 的 preemption、token exactly-once 与 position 一致；reset-prefix-cache 测试覆盖 PP1/3、连续 reset、stale re-preempt 与最终 counter 归零。当前没有 reader lease、durable refcount、tombstone/object delete、partial-rank writer 或 crash-safe GC 测试；本章未重跑 GPU 测试。
- 建议协议（非当前实现）：`ReceiptRecord`、`SnapshotRef`、reader epoch/lease、writer generation、`RETAINED → LOGICALLY_OBSOLETE → READER_DRAINING → RECLAIMABLE → TOMBSTONED → DELETED`。
- 新知识债：真实 schema/store、reader crash revoke、GPU/collective writer receipt adapter、manifest/refcount CAS、对象存储 tombstone、snapshot/graph-pool charge 分离与 fault matrix。
- 下一章：**删除到一半崩溃怎么办——Receipt Tombstone、GC Manifest 与 Crash-safe Reclamation。**

## 第 63 章课程账本增量

- 日期：2026-10-22
- 章节：**Manifest 是提交点，删除不是提交点：Snapshot Tombstone 与 Crash-safe Reclamation**
- 源码基线：[`30aded62`](https://github.com/vllm-project/vllm/commit/30aded62d46dfcf52c815925a8acec5a8bebddc6)，为研究时默认分支最新提交；该提交修复 CPU offload pool 在 PP/spec-decode worker 间不一致，与本文 snapshot 主路径无直接改动。initialized snapshot 由 [PR #51360](https://github.com/vllm-project/vllm/pull/51360) 合入。
- 课程位置：`no-reader/no-writer proof → atomic manifest publish → durable tombstone → idempotent object delete → GC checkpoint`
- 新覆盖文件与符号：
  - `vllm/snapshot/controller.py`：`create_snapshot/restore_snapshot` 的 publish/rollback 与 restore 前校验链
  - `vllm/snapshot/manifest.py`：`SnapshotManifest`、`_write_json_atomic`、`write_manifest_atomic/read_manifest`、private-path contract
  - `vllm/snapshot/runtime.py`：`LocalSnapshotTools.publish` 的 artifact-dir/parent-dir fsync 边界
  - `vllm/snapshot/server.py`：atomic ready marker、one-token canary 与 release barrier
  - `docs/features/initialized_snapshots.md`、`tests/entrypoints/launchers/test_launch_cli.py`、PR #51360
- 新确认不变量：
  1. 当前 manifest 是 initialized snapshot 的可见性提交点；payload 文件存在不等于 artifact 已发布。
  2. atomic JSON visibility 与 multi-file power-loss durability 不同；官方文档明确说明 payload 未全部 flush，unclean shutdown 后应重建。
  3. crash-safe GC 先以 revision CAS 持久化 tombstone，再按 immutable object set 幂等删除；missing object 可视为 delete 已完成。
  4. cursor/progress ack 只优化重放；正确性由 manifest 可达性、tombstone 与 empty census 决定。
  5. 当前 initialized snapshot 没有 revalidation tombstone/GC，本文 GC 状态机是基于现有原语的建议协议。
- 具体演算：延续 TP=2、K16、每 rank `bf16[16,4096]`=128 KiB，两 rank 256 KiB。M42 引用 attempt7；M43 durable tombstone 后逐对象删除。CAS 前 crash 保留 M42；CAS 后、首删前或 mid-delete crash 都由 M43 重放；全删后、ack 前 crash 以 empty census 补 checkpoint。
- 直接测试/实验事实：failed dump test 断言 child abort 与 target 消失；identity mismatch 在 restore 前失败；strict manifest 参数化 unknown/schema/PID/CUDA holder/oracle；security test 覆盖 symlink/world-writable path；cache fingerprint round-trip；oracle mismatch cleanup。PR #51360 报告 H200 lifecycle acceptance 与特定 H100/Qwen3-32B 的 3-sample activation measurements。当前没有 fsync 间 crash、power-loss、tombstone、mid-delete、GC takeover 或 reader-lease test；本章未重跑 GPU/CRIU 测试。
- 建议协议（非当前实现）：`GCTombstone(snapshot_id, expected_revision, owner_generation, immutable_objects)`、manifest CAS、idempotent delete、empty census 与 `GCCheckpoint`。
- 新知识债：多 GC owner claim/fence、reader crash revoke、object-store conditional write、payload checksum/flush policy、tombstone compaction、delete rate limit 与 crash-at-every-boundary Golden。
- 下一章：**两个 GC Owner 都认为自己接管了怎么办——Claim Lease、Generation Fence 与 Audit Checkpoint。**

## 第九次七章知识图谱回顾（第 57–63 章）

- 已打通：`promotion → sentinel drift detection → degraded capacity → budgeted revalidation → safe checkpoint → fenced receipt → no-reader reclamation → crash-safe delete`。
- 已闭合：执行完成、路由生效、物理删除三类提交点已经拆开；前两者分别由 stage receipt 与 promotion CAS 证明，删除权由 no-reader/no-writer proof 加 durable tombstone 证明。
- 当前最大盲区：真实 revalidation controller/store 尚未合入；多 owner GC、跨 object store CAS、payload power-loss durability 与 tombstone compaction 仍缺实现和 deterministic fault harness。
- 后续路线调整：下一章先闭合 GC owner takeover/fencing，再研究 audit tail compaction 与长期证据成本。


## 第 64 章课程账本增量

- 日期：2026-10-23
- 章节：**两个 GC Owner 都认为自己接管了怎么办：Claim Lease、Generation Fence 与 Audit Checkpoint**
- 源码基线：[`432b1003`](https://github.com/vllm-project/vllm/commit/432b1003f8ea7c871750f27bc82815a7ad0252d5)，为研究时默认分支最新提交；该提交修复 MRV2 Triton validation 时机，与 snapshot 主路径无直接改动。从第 63 章基线前进 91 个提交，本文涉及的 controller/manifest/runtime/test blob 均未变化。initialized snapshot 仍由 [PR #51360](https://github.com/vllm-project/vllm/pull/51360) 提供。
- 课程位置：`durable tombstone → GC claim generation → idempotent delete replay → full-set empty census → fenced audit checkpoint/capacity release`
- 新覆盖文件与符号：
  - `vllm/entrypoints/cli/snapshot.py`：`SnapshotSubcommand.cmd/run_create`、`validate_create_args`
  - `vllm/snapshot/controller.py`：`create_snapshot` 的 target directory winner、publish/rollback 边界
  - `vllm/snapshot/manifest.py`：`SnapshotManifest`、`_write_json_atomic`、`write_manifest_atomic` 的 `O_EXCL/replace/fsync` single-assignment
  - `vllm/snapshot/runtime.py`：`LocalSnapshotTools.publish` 的 parent-dir durable boundary
  - `tests/entrypoints/launchers/test_launch_cli.py`：failed-dump rollback、strict manifest 与 private-path security
- 新确认不变量：
  1. 当前目录 `mkdir` 与 manifest single-assignment 只解决一次 create 的 winner，不提供 GC lease、takeover 或 resumable progress。
  2. claim expiry 只撤销旧 owner 的提交 authority，不证明旧 delete I/O 已停止。
  3. tombstone 对象若是 frozen、generation-scoped、immutable 且不可复用，多个 owner 重复 delete/missing 可以安全幂等；执行不必全局串行。
  4. late checkpoint、empty-census verdict、capacity release 与 compaction 必须按 current `owner_generation + tombstone_digest + expected_manifest_revision` 条件提交。
  5. cursor 只优化；最终完成必须重新验证 tombstone 完整集合。capacity receipt 以 `(snapshot_id,tombstone_digest)` 幂等，crash-after-CAS/before-ack 不得重复返还。
  6. key 可复用/共享或 list 非强一致时，必须增加 versioned conditional delete、refcount/reader fence 或物理隔离。
- 具体演算：TP=2、K16，每 rank `bf16[16,4096]` 为 128 KiB，加 4 KiB receipt，总 tombstone 260 KiB。A/g7 删除 rank0 后停顿；B/g8 接管。A/B 重复删除 immutable rank1 key 安全，但 A/g7 的 cursor/capacity checkpoint 被 CAS 拒绝。B 重扫完整集合为空后，唯一提交 revision44 与 260 KiB release receipt。
- 直接测试/实验事实：failed-dump test 证明单 owner rollback；manifest validation 和 private-path security 覆盖 fail-closed schema/symlink/permission。PR #51360 报告 82 个 snapshot tests 与 H200 lifecycle acceptance。当前没有 concurrent creator、GC claim、takeover、tombstone、duplicate/mid-delete、late checkpoint、capacity exactly-once 或 key-reuse test；本章未重跑 GPU/CRIU。
- 建议协议（非当前实现）：`GCClaim(snapshot_id,tombstone_digest,owner_generation,deadline,expected_manifest_revision)`、frozen object set、idempotent delete、full-set empty census、generation-fenced `AuditCheckpoint` 与 exactly-once capacity receipt。
- 新知识债：真实 claim/checkpoint schema/store、可信 lease clock、object version adapter、shared payload refcount、完整 census、capacity ledger，以及 late-owner/list-lag/crash-at-every-boundary deterministic Golden。
- 下一章：**Audit Tail 不能无限增长——Checkpoint Absorption、Tombstone Compaction 与 Reader-safe Cutoff。**

## 第 65 章课程账本增量

- 章节：Audit Tail 不能无限增长：Checkpoint Absorption、Tombstone Compaction 与 Reader-safe Cutoff。
- 源码基线：[`7dc44a00`](https://github.com/vllm-project/vllm/commit/7dc44a00161ace6f8ba7be2cc008f926e5a35fe2)。相对第 64 章基线前进 88 个提交，但 `vllm/snapshot` 相关文件无变更；当前 head 的 LoRA/MoE 修复与本章主题无关。
- 课程位置：`tombstone freeze → generation-fenced delete → audit append → immutable checkpoint → reader/writer frontier → segment GC`。
- 已覆盖文件：`vllm/snapshot/manifest.py`、`controller.py`、`runtime.py`、`server.py`、`docs/features/initialized_snapshots.md`、`tests/entrypoints/launchers/test_launch_cli.py`。
- 当前实现边界：`SnapshotManifest` 与 `manifest.json` 已提供 canonical JSON、file fsync、atomic replace 与 parent fsync；公开源码尚无 audit log、reader lease、checkpoint、segment GC 或 tombstone compaction 实现。
- 新确认不变量：checkpoint absorption 只优化新 reader 重放；physical deletion 还要等待 `R_min` 与 `W_closed`。安全删除边界为 `min(C_absorbed, R_min - 1, W_closed)`。
- 生命周期例：revision 43–48 完成 260 KiB tombstone 的双 owner takeover、幂等删除、empty census 与 exactly-once capacity receipt；reader 固定在 revision 44 时只能删至 43，退出或被有证据地 revoke 后才能删至 48。
- 测试事实：现有测试覆盖 failed dump 回滚、identity mismatch 的 restore 前拒绝、oracle mismatch cleanup 和 strict manifest validation；尚未覆盖 checkpoint publish crash、stalled reader、reader revoke、segment deletion 与 retired identity 拒绝。
- 建议协议：artifact manifest 保持 immutable；独立 control store 保存 immutable checkpoint、`CURRENT` 指针、reader lease、writer-closed watermark 与 retired identity。此协议是课程设计，不是当前 vLLM API。
- 新增知识债：checkpoint schema migration、hash chain、last-known-good selection、lease clock/revoke authority、segment 索引与跨 object-store 的 CAS/durability 语义。
- 下一章：Checkpoint 也会过期——Schema Migration、Hash Chain 与 Last-known-good Recovery Point。

## 第 66 章课程账本增量

- 日期：2026-10-25
- 章节：**Checkpoint 也会过期：Schema Migration、Hash Chain 与 Last-known-good Recovery Point**
- 源码基线：[`4e591657`](https://github.com/vllm-project/vllm/commit/4e591657157a021cab997f911d67f50c0d18a71e)，为研究时默认分支最新提交；相对第 65 章基线前进 25 个提交，`vllm/snapshot`、initialized-snapshot 文档和直接测试均未变化。最新 structured-output backend 弃用与本文主路径无直接关系；initialized snapshot 仍由 [PR #51360](https://github.com/vllm-project/vllm/pull/51360) 提供。
- 课程位置：`immutable checkpoint → schema/digest/chain/generation validation → LKG selection → retained-tail replay → migrated checkpoint publish`。
- 新覆盖文件与符号：
  - `vllm/snapshot/manifest.py`：`SnapshotManifest.schema_version: Literal[1]`、strict/frozen model、`_write_json_atomic`、`write_manifest_atomic/read_manifest`
  - `vllm/snapshot/controller.py`：`create_snapshot/restore_snapshot` 的 publish、restore 前 validation 与 oracle cleanup
  - `vllm/snapshot/runtime.py`：`make_manifest`、`LocalSnapshotTools.publish`
  - `docs/features/initialized_snapshots.md`：manifest fsync 与 captured payload durability 的明确边界
  - `tests/entrypoints/launchers/test_launch_cli.py`：failed dump、identity/oracle mismatch、strict schema 与 private-path security
- 新确认不变量：
  1. 当前 `Literal[1]` 是 V1 reader 的 fail-closed compatibility gate，不是 schema migrator。
  2. LKG 必须同时通过 recognized/migratable schema、payload digest、hash-chain continuity、current writer generation、state/tombstone/receipt commitment；最大 revision 或 hash-valid 单独都不充分。
  3. hash 证明 bytes，chain 证明历史链接，generation/CAS 证明提交 authority；旧 owner 可生成 hash-valid 但失权的 fork。
  4. 新 schema 的必填字段若不能从旧 checkpoint 唯一恢复，禁止填默认值；必须从 retained audit tail 纯函数 replay 后发布新 immutable checkpoint。
  5. `CURRENT` 只是寻址提示；若只保存当前 digest 且对象损坏，无法发现 predecessor，因此需 predecessor pointer 或 bounded `CURRENT/PREVIOUS` ring。
  6. successor 验证与 fallback window 闭合前，必须保留 predecessor 及其重放所需 segment；否则回退会因 tail gap 失去可证明性。
- 具体演算：TP=2、K16，每 rank `bf16[16,4096]` 为 128 KiB，两 rank加 4 KiB receipt 共 260 KiB。V2 新增 `receipt_set_digest`，V1 的聚合字节数不能唯一生成该集合，故以 revision43–48 audit replay 构造 `C48v2`。当 `CURRENT → C52v2` 但对象 digest 失败，回退到 `C48v2`，重放 49–52 后发布新 checkpoint；若这些 segment 已删则必须停止恢复。
- 直接测试事实：failed dump 回滚 target；identity mismatch 在 restore mutation 前拒绝；oracle mismatch cleanup 且不 complete；manifest 参数化拒绝 unknown field、布尔 schema、非法 boundary/PID/CUDA holder/oracle；private-path 拒绝 symlink 与不安全权限。当前没有 migrator、corrupt/missing CURRENT、stale fork、chain gap、fallback、receipt replay 或 segment-retention test；本章未重跑 GPU/CRIU。
- 建议协议（非当前实现）：content-addressed immutable checkpoint、`previous_checkpoint_digest`、generation-fenced `CURRENT` CAS、bounded fallback ring、pure migration/replay 与 `receipt_set_digest`。
- 新知识债：真实 checkpoint/store API、canonical encoding 跨语言约束、migrator registry、fallback depth/retention budget、object-store CAS/read-after-write、generation authority、receipt 重算成本与 crash-at-every-boundary harness。
- 下一章：**Recovery Replay 如何与迟到 writer 汇合——Redo/Undo Boundary、Compensation 与 Side-effect Reconciliation。**


## 第 67 章课程账本增量

- 日期：2026-10-26
- 章节：**Replay 不是回滚：KV Offload 的 Redo Boundary、迟到 Writer 与 Side-effect Reconciliation**
- 源码基线：[`a7407ab4`](https://github.com/vllm-project/vllm/commit/a7407ab44557802ca32a0ba2c2707362d7d21563)，为研究时默认分支最新提交；相对第 66 章基线前进 34 个提交。最新 head 的 pipeline-parallel benchmark 与本章无关，但期间合入的 KV Offload 修复直接构成本章证据。
- 课程位置：`preemption → request replay → store candidate re-enumeration → content-addressed publish → async completion/accounting`。
- 新覆盖文件与符号：
  - `vllm/v1/core/sched/scheduler.py`：`Scheduler._preempt_request`
  - `vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py`：`RequestGroupState.next_stored_chunk_idx`、`OffloadingConnectorScheduler.get_num_new_matched_tokens/_build_store_jobs`
  - `vllm/distributed/kv_transfer/kv_connector/v1/offloading/worker.py` 与 `offloading_connector.py`：store queue、transfer submit/completion
  - `vllm/v1/kv_offload/tiering/manager.py`：`TieringOffloadingManager.complete_store`
  - `vllm/v1/kv_offload/tiering/fs/manager.py`、`fs/io.py`、`csrc/fs_io.cpp`：path mapping、exclusive temp、atomic publish 与 final-path `EEXIST`
  - `tests/v1/kv_connector/unit/offloading_connector/test_scheduler.py`、`tests/v1/kv_offload/tiering/test_fs_tier.py`、`test_async_lookup.py`
- 直接相关合入：
  - [PR #63010](https://github.com/vllm-project/vllm/pull/63010) / [`6f514338`](https://github.com/vllm-project/vllm/commit/6f51433838b858a9cd0478b2ffee4d2c610a1712)：请求从 token 0 重启时同步重置 store cursor。
  - [PR #61390](https://github.com/vllm-project/vllm/pull/61390) / [`1757f672`](https://github.com/vllm-project/vllm/commit/1757f6720c3c1cc130a834b41f264ac22a782289)：另一 writer 已发布 content-addressed FS block 时把 publish race 视为成功且保留 winner。
  - [PR #63126](https://github.com/vllm-project/vllm/pull/63126) / [`503e4e16`](https://github.com/vllm-project/vllm/commit/503e4e16ad8d4c4b7b1290c9f2792af0ca622c47)：捕获 async lookup iterator 中途错误，失败 group 降级为 miss，健康 batch 继续。
- 新确认不变量：
  1. preemption 把计算 attempt 归零时，store enumeration cursor 必须一起归零；cursor 只能优化同一未中断 attempt。
  2. replay 从 request tokens、block hash、group index 等可重建输入重新枚举；是否需要实际写入由 manager/sink 去重。
  3. immutable content-addressed final object 允许 at-least-once redo；迟到 loser 只补偿自己的 temp，不能删除共享 winner。
  4. final-path publish race 的 `EEXIST` 只有在 key→bytes 与 namespace/config 唯一映射时才能视为成功；其他 I/O error 不可吞掉。
  5. 数据 effect 幂等不推出 completion/accounting exactly-once；`transfer_bytes`、event、backpressure 需要独立 receipt。
- 具体演算：`block_size=4`、`blocks_per_chunk=3`，24-token 请求先存 GPU blocks 0–5，decode 后存 6–8；preempt 后 cursor 从 3 归零。CPU hit 路径 reload 0–8 后存 9–11；miss 路径重算并重新 offer 0–8，再由 content-addressed sink 去重，最后存 9–11。
- 测试事实：PR #63010 覆盖 async scheduling × CPU hit/miss 并报告 609 passed、2 skipped；FS race test 证明 winner bytes 不被 loser 覆盖；PR #63126 报告 async lookup 文件 22 passed。本章未重跑 GPU 套件。当前未覆盖 crash-after-publish/before-ack、late completion、duplicate event、actual bytes、generation fence、temp orphan、corruption 与 power-loss durability。
- 当前实现边界：公开代码没有 durable redo/undo log、attempt generation、compensation log 或跨重启 receipt store；store failure 路径仍不是完整 recovery protocol。开放 [PR #63524](https://github.com/vllm-project/vllm/pull/63524) 提议只报告实际写入块数，尚未合入。
- 新知识债：durable transfer receipt、actual-byte accounting、completion dedup、backpressure reconciliation、crash-safe temp GC、publish durability/corruption verification、跨 engine generation fencing 与 crash-at-every-boundary Golden。
- 下一章：**数据 effect 幂等了，计账为什么还会错——Transfer Receipt、Actual Bytes 与 Backpressure Reconciliation。**


## 第 68 章课程账本增量

- 日期：2026-10-27
- 章节：**数据幂等了，计账为什么还会错：KV Offload 的 Actual Bytes 与 Backpressure Reconciliation**
- 源码基线：[`ed1a7307`](https://github.com/vllm-project/vllm/commit/ed1a7307950ab5e6593d25123579ed7ca998b350)，为研究时默认分支最新提交；最新 ROCm MXFP8 修复与本文链路无直接关系。开放 [PR #63524](https://github.com/vllm-project/vllm/pull/63524) 截至研究时仍未合入，文中严格作为计划/PR 测试事实。
- 课程位置：`public generation path → GPU→CPU store completion → CPU→FS cascade → JobResult.transfer_bytes → EMA backpressure → store admission`。
- 新覆盖文件与符号：
  - `vllm/distributed/kv_transfer/kv_connector/v1/offloading/{worker,scheduler}.py`：GPU→CPU `TransferResult.transfer_size`、worker completion count 与 `complete_store` 边界
  - `vllm/v1/kv_offload/tiering/base.py`：`TransferJob`、`JobResult`
  - `vllm/v1/kv_offload/tiering/manager.py`：`_process_finished_jobs`、`_update_backpressure`、primary pin release
  - `vllm/v1/kv_offload/tiering/fs/{manager,io}.py` 与 `csrc/fs_io.cpp`：store submit、存在性 no-op、publish race、job completion bytes
  - `vllm/v1/kv_offload/tiering/backpressure.py`：`BackpressureDetector.update`、`EMABackpressureDetector.on_store_completed`
  - `vllm/v1/kv_offload/tiering/metrics.py`：logical `WRITE_BYTES` 统计边界
  - `tests/v1/kv_offload/tiering/{test_fs_tier,test_backpressure}.py` 与 PR #63524 新测试
- 新确认不变量：
  1. store `success=True` 证明 requested keys 已满足，不证明每个 key 被本 job 物理写入。
  2. logical requested/satisfied bytes、physical FS written bytes 与 GPU↔CPU moved bytes 是三种不同 effect，必须分账。
  3. EMA 使用 `elapsed / physical MiB`；以 logical bytes 作分母会低估 s/MiB，使慢 tier 看起来更健康。
  4. 零物理 bytes 的成功 job 仍必须释放 primary pin并可产生 logical event，但不得形成带宽/延迟样本。
  5. actual count 必须由最终 publish writer 返回；提交前 existence filter 无法覆盖 filter 后的并发 winner。
  6. `num_written` 是当前 backpressure 的最小充分 receipt；跨 crash exactly-once apply 仍需 job/attempt generation、dedup 与 durable receipt。
- 具体演算：3 个 128 KiB block 中 2 个已存在，logical satisfied=384 KiB、physical written=128 KiB。6 ms job 用 logical 分母得到 0.016 s/MiB，用 actual 分母得到 0.048 s/MiB；三者全已存在时应成功并释放 pin，但不更新 EMA。数值为教学演算，不是仓库 benchmark。
- 测试事实：已合入 FS race test 证明 loser 成功且 winner bytes 不被覆盖；EMA test 以 16-byte fake block/回拨 submit time 验证 warmup 与 alpha 更新。PR #63524 新增 2→1→0 block bytes、filter 后并发 publish 与 zero-byte-ignore 测试，并由作者报告 tiering suite 588 passed、1 skipped；本章未重跑 GPU/FS 套件。
- 当前实现边界：`main` 仍报告 logical full bytes；PR #63524 未合入；Prometheus `WRITE_BYTES` 即便按 PR 仍为 logical bytes；没有 partial-failure written prefix、durable receipt、duplicate completion dedup 或 cross-crash reconciliation。
- 新知识债：receipt identity/generation、failure-prefix bytes、publish-after-ack-loss 对账、logical/physical metric 命名、completion exactly-once apply 与 crash-at-every-boundary Golden。
- 下一章：**一个 completion 到底只能算几次——Duplicate Completion、Attempt Fence 与 Exactly-once Backpressure Apply。**

## 第 69 章课程账本增量

- 日期：2026-10-28
- 章节：**一个 completion 到底只能算几次：KV Offload 的 Attempt Fence 与 Exactly-once Apply**
- 源码基线：[`ebaa8124`](https://github.com/vllm-project/vllm/commit/ebaa8124755b10b956dc0b69082d9a94c12285d6)，为研究时默认分支最新提交，相对第 68 章基线前进 105 个提交。期间直接相关的 [PR #63889](https://github.com/vllm-project/vllm/pull/63889) 已合入并优化 KVCR completion 开销/失败报告，但未改变 completion fence；[PR #63524](https://github.com/vllm-project/vllm/pull/63524) 仍 open、未合入。
- 课程位置：`GPU→CPU transfer → OffloadingWorkerMetadata.completed_jobs → scheduler pending_count/reset fence → TieringOffloadingManager.complete_store → secondary JobResult → _jobs.pop → metrics/pin/backpressure apply`。
- 新覆盖文件与符号：
  - `offloading/common.py`：`OffloadingWorkerMetadata.mark_completed/aggregate`
  - `offloading/worker.py`：`get_finished` 与 worker completion producer
  - `offloading/scheduler.py`：`_update_connector_output`、`pending_count`、`_stale_job_threshold`、`_reset_fence`、`_reset_cache`
  - `tiering/manager.py`：`_next_job_id/_register_job/_pop_job/_process_finished_jobs`、manager lock、`reset_cache`
  - `tiering/fs/{manager,thread_pool}.py`：finished queue 的单次入队/出队
  - `test_scheduler.py`、`test_tiering_offloading.py`：multi-worker quorum、late duplicate/reset fence、cascade refcount 与 reset drain
- 新确认不变量：
  1. worker plane 的 completion 是每 worker 一票、跨 worker 求和的 quorum；它不是 secondary job 的 dedup set。
  2. reset generation boundary 会把旧 completion 从数据 effect 降级为 flush ACK；只有 fence 清零才解除 promotion hold。
  3. secondary `_jobs.pop` 在正常契约下阻止第二次 apply，并用 assert 暴露 unknown/wrong-tier completion。
  4. `pop → metrics → pin release/promotion finalize → backpressure` 不是原子事务；pop 后异常会留下不可重放的 partial apply。
  5. manager lock 与 once-per-step poll gate 解决并发 applier，不解决 crash/restart 原子性。
  6. durable receipt 只在 completion 能跨 manager replacement redeliver 时成为必要；否则应先补内存状态与故障注入，避免无必要持久化。
- 具体演算：TP=3 时 scheduler job 17 由 `pending_count 3→2→0` 后只触发一次 cascade；secondary job 42 首次 `JobResult` 先 pop identity，再更新 metrics、释放三个 128 KiB block 的 pins并形成 EMA 样本。重复 42 在第二次 side effect 前 assert。若 reset 发生在 `pending_count=2`，后续两票只清空 `_reset_fence`，不再启动 cascade。
- 测试事实：已合入测试覆盖 3-worker quorum、reset 前 late duplicate 不得误清其他 fence、两个 secondary cascade completion 后 refcount 归零、reset 先 drain tiers 再清空 jobs。本章未重跑 GPU/FS 套件。
- 未覆盖风险：同一 secondary `JobResult` 重复、unknown/wrong-tier 的完整负向矩阵；pop 后各 effect 边界异常；跨进程 epoch/attempt redelivery；worker transfer failure recovery。
- 当前实现边界：当前进程内 producer 以 finished deque/list 的 destructive drain 形成 at-most-once contract；`_jobs.pop` 是易失消费 fence而非 durable commit。没有 redo/undo、`APPLYING/APPLIED` 状态或 durable receipt。
- 新知识债：partial-apply fault injection、effect 幂等化、secondary duplicate completion test、manager epoch/attempt identity、与 PR #63524 actual-byte receipt 联合验证。
- 下一章：**第 70 章知识图谱回顾——从 KV Admission 到 Publish、Receipt、Reset Fence 与 Backpressure。**



## 第 70 章课程账本增量

- 日期：2026-10-29
- 章节：**失败不等于 DMA 已停：KV Offload Promotion 的 Deferred Release Fence**
- 源码基线：[`36d4ef65`](https://github.com/vllm-project/vllm/commit/36d4ef654a83e227216b0c0b55cf4041d96b1675)，为研究时默认分支最新提交；相对第 69 章基线前进 74 个提交。最新 head 是 CI cache 修改，与本文无直接关系；直接相关 [PR #63779](https://github.com/vllm-project/vllm/pull/63779) 已由 [`0beab6c2`](https://github.com/vllm-project/vllm/commit/0beab6c251e8046c0c6cf2fef114cd23b58cda74) 合入。
- 课程位置：`Scheduler lookup → secondary promotion → failed JobResult → logical MISS → deferred physical release → fresh recompute/store`。
- 新覆盖文件与符号：
  - `vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py`：`get_num_new_matched_tokens/_lookup`
  - `vllm/v1/kv_offload/tiering/base.py`：`JobResult.deferred_release`
  - `vllm/v1/kv_offload/tiering/manager.py`：`defer_write_release/release_deferred_write/_complete_promotion/_complete_deferred_releases/reset_cache`
  - `vllm/v1/kv_offload/tiering/metrics.py`、`spec.py`：deferred chunk gauge 与 hold histogram
  - `tests/v1/kv_offload/tiering/test_tiering_offloading.py`：deferred、partial success、fresh chunk、preset event、非法 pending 与 reset drain
- 新确认不变量：
  1. failed promotion 的逻辑 outcome 与 old writer 的 memory-safe witness 是两个提交点；前者授权重算，后者才授权地址复用。
  2. deferred key 从 policy 消失后 lookup 必须 MISS，但旧 chunk 仍保持 write-pending、离开 free list；同 key 恢复必须获得 fresh chunk。
  3. release event 是单调、release-only 的 handle，不是第二个 `JobResult`；它不能反转已提交的失败 outcome。
  4. event 可跨线程 set，allocator mutation 只在 manager polling path执行；reset 必须等待 tier drain 并重新验证 deferred state 为空。
- 具体演算：三个 `bf16[16,4096]` chunk 各 128 KiB。K0 成功，K1/K2 失败并隔离旧 IDs 13/14，共临时占用 256 KiB；K1 重算写 fresh ID 15。release event 到达后才归还 13/14，迟到 writer 因此不会污染 fresh owner。
- 测试/PR 事实：直接测试覆盖失败立即 MISS 但 chunk 仍 held、fresh re-store、partial success、event 预置、非法 pending 断言与 reset drain。PR 作者报告 tiering suite 594 passed/12 skipped、CPU manager/region 120 passed；本章未重跑 GPU/P2P E2E。
- 当前实现边界：core API、metrics 与 tests 已合入；默认分支没有真实 in-tree tier 生产 `deferred_release`，P2P AbortAck/断连接入仍是 PR 中的 follow-up 规划。
- 新知识债：真实 producer、永久 unset event、session/process generation、disconnect/reset witness、bounded quarantine、capacity backpressure、source-side cascade retention 与 crash-at-every-boundary harness。
- 下一章：**Event 永远不 set 怎么办——Bounded Quarantine、Session Generation 与 Capacity Recovery。**

## 第十次七章知识图谱回顾（第 64–70 章）

- 第 64–66 章拆开 GC owner authority、audit evidence 与 checkpoint recovery：generation 决定谁能提交，hash/chain 决定证据是否完整，reader/writer frontier 决定何时可删。
- 第 67 章把数据 publish 收敛为 content-addressed at-least-once redo；第 68 章证明 logical satisfied bytes、physical written bytes 与 moved bytes 必须分账。
- 第 69 章建立 worker quorum、reset fence 与 secondary `_jobs.pop` 的两级 completion identity；第 70 章再拆开 failed outcome 与 address reuse witness。
- 当前闭合链：`owner authority → immutable evidence → redo-safe data effect → actual accounting → completion apply → no-more-write reuse fence`。
- 路线调整：下一组章节先解决 deferred quarantine 的 liveness、session generation 与 capacity recovery，再回到 partial-apply 原子性、真实 P2P/OBJ fault matrix 和性能量化。

## 第 71 章课程账本增量

- 日期：2026-10-30
- 章节：**超时不是释放证明：P2P AbortAck 与 Session-close Release**
- 源码基线：[`83bae492`](https://github.com/vllm-project/vllm/commit/83bae4923f65a7508ba600fbfcecb8022577df1b)，为研究时默认分支最新提交；head 的 mypy CI 修复与本文无直接关系。直接相关 [PR #64256](https://github.com/vllm-project/vllm/pull/64256) / [`16777da3`](https://github.com/vllm-project/vllm/commit/16777da3475084eda04813c98cfef4365d5dcb58) 与 [PR #64251](https://github.com/vllm-project/vllm/pull/64251) / [`491067f4`](https://github.com/vllm-project/vllm/commit/491067f445306bcb974984cce7cdf6c111364465) 均于 2026-10-29 合入。
- 课程位置：`Scheduler lookup → P2P promotion → load timeout → immediate logical failure → deferred primary chunk → AbortAck/TransferDone/session close → physical release`。
- 新覆盖文件与符号：
  - `offloading/scheduler.py`：`get_num_new_matched_tokens`
  - `tiering/manager.py`：`lookup/_initiate_promotion/_flush_pending_promotions/_complete_promotion/_complete_deferred_releases`
  - `p2p/manager.py`：`submit_load/_poll_once/_reap_dead_sessions/drain_jobs`
  - `p2p/session/client.py`：`_InboundLoadState/LoadResult/_abort_load/collect_results/on_transfer_done/on_abort_ack/close`
  - `p2p/session/session.py`：`_escalate_abort_ack_timeout/_disconnect/close`
  - `p2p/session/protocol.py`：`FetchMsg/AbortFetchMsg/AbortAckMsg/ROUND_SEQ`
  - `test_manager.py`、`test_sessions.py` 的 timeout/deferred-release/session-close 直接测试
- 新确认不变量：
  1. 10/30 秒 load deadline 只授权立即失败与 local recompute；目标 chunk 仍不可复用。
  2. `AbortAck`、late `TransferDone` 或实现选定的 session-close boundary 设置同一单调 event，不产生第二个 job outcome。
  3. 5 秒 missed-ack deadline 触发 peer disconnect，不能直接 `event.set()`；未知状态不能被 timer 洗成安全。
  4. event 可由 session/poll 路径 set，primary allocator mutation仍只由 tiering manager 在锁域内执行。
  5. `ROUND_SEQ` 是 request-round identity，不是 connection epoch。
- 具体演算：两块 16-token KV，教学 shape 为单层 `bf16[2,16,8,128]`、每块 64 KiB。timeout 后旧 chunk 13/14 保持 deferred，fresh 15/16 接收重算；ack/close 后才归还 13/14，峰值临时占用 4 块。
- 测试事实：真实 `TieringOffloadingManager + CPUPrimaryTier + P2PSession` 测试验证 timeout 后 job 移除、lookup MISS、deferred count=1、free count不变，注入 `AbortAck` 后 count归零/free+1；session tests 验证 missed ack 不产生第二结果、disconnect 后 close 才设置 event。PR 作者报告 CPU suites 408/426 passed；本文未重跑 GPU/NIXL E2E。
- 当前实现边界：代码已闭合真实 P2P producer 与 session-close liveness path；但 PR #64256 与 Issue #63602 仍把 NIXL teardown 是否 fence stalled remote WRITE 标为开放验证，故不能把 close 当成已被硬件实验证明的充分 witness。
- 新知识债：显式 connection generation、跨重连 late message、真实 NIXL fault injection、poll-thread stall 与 reset 上界、大规模 quarantine admission、process-crash event recovery，以及 `protocol.py` Abort Flow 文档漂移。
- 下一章：**重连后怎样拒绝旧消息——P2P Round Sequence、Connection Epoch 与 Late Control Message Fence。**



## 第 72 章课程账本增量

- 日期：2026-10-31
- 章节：**ROUND_SEQ 不是连接代数：P2P 重连的 Late Control Message Fence**
- 源码基线：[`17550580`](https://github.com/vllm-project/vllm/commit/17550580e932f15e772185847382d3ae4211f5ec)，为研究时默认分支最新提交；相对第 71 章基线前进 97 个提交，本文涉及的 P2P protocol/client/session/manager、ZMQ transport 与直接测试均未变化。故障目标性质见 [Issue #63602](https://github.com/vllm-project/vllm/issues/63602)。
- 课程位置：`deferred release → session close → transport reconnect → late-message identity → connection epoch fence`。
- 新覆盖文件与符号：
  - `p2p/session/client.py`：`_ClientRequestState.round_seq`、`_InboundLoadState.release`、`request_blocks/on_transfer_done/on_abort_ack/close`
  - `p2p/session/protocol.py`：`ConnectMsg/ConnectAckMsg/TransferDoneMsg/AbortAckMsg` 的当前 wire identity
  - `p2p/session/session.py`：`attach_connection/_dispatch/close`
  - `p2p/manager.py`：`_get_or_create_session/_accept_new_peers/_reap_dead_sessions`
  - `p2p/control/zmq.py`：`ZmqConnection`、`ZmqTransport.connect/poll/_open_connection/_recv_router`
  - `test_sessions.py/test_manager.py/test_zmq_transport.py`：round、late terminal、clean reconnect 与 dead-registration 测试
- 新确认不变量：
  1. `ROUND_SEQ` 隔离同一 `P2PSession` 的多轮 fetch；新 session 的 client state 重新从 0 开始，故它不是 connection generation。
  2. 当前 session reap、dead-connection sweep 与等待 TCP disconnect 能收缩重连窗口，但稳定 DEALER identity/`peer_id` 不能让 payload 自证属于哪次连接。
  3. release authority 必须同时满足 `same_connection_epoch ∧ same_request ∧ same_round ∧ current_owner`；任何一项缺失都不得 set deferred-release event。
  4. epoch 校验必须早于 role state 的 `pop`/mutation；stale epoch 应 drop+metric，malformed/future epoch 才是协议错误。
  5. 本地 counter 会在进程重启后复用；安全 epoch 应为随机 session nonce 或 `(boot_uuid, local_counter)`。
- 具体演算：旧 session E41 的 `AbortAck(req-X, round=0)` 延迟；新 E42 的首轮仍为 round 0，并持有两个 64 KiB fresh chunk。仅以 `(req-X,0)` 匹配可能把旧终态应用到新 load；若消息携带 E41，E42 在 dispatch 前即可拒绝。
- 测试事实：现有测试验证 round 0 completion、失败 outcome 与 ack-release 分离、同 session late `TransferDone` 幂等、等待旧 TCP disconnect 后建立新 session，以及 sweep dead registration 后首消息不丢。transport test 明确把 poll 中死亡/heartbeat 未发现窗口列为未覆盖；没有跨重连旧 `AbortAck/TransferDone/ConnectAck/LookupResp`、request+round 重用、process restart nonce 或 stale-flood test。
- 当前实现边界：main 没有 `connection_epoch` wire 字段或 retired-generation fence；本文的 128-bit nonce、ack echo、全 control-message epoch 与复合 identity 是建议协议，不是已合入 API。
- 新知识债：wire version/兼容升级、boot nonce、所有消息 epoch 覆盖、retired epoch observability、真实 ZMQ heartbeat race、NIXL peer-generation invalidation 与跨进程 restart fault injection。
- 下一章：**进程重启后谁证明旧 RDMA 已失权——Boot Nonce、Peer-generation Fence 与 Deferred-resource Census。**


## 第 73 章课程账本增量

- 日期：2026-11-01
- 章节：**进程重启后谁证明旧 RDMA 已失权：Peer Generation、Retired Transfer Census 与 Boot Nonce**
- 源码基线：[`3a90cc6f`](https://github.com/vllm-project/vllm/commit/3a90cc6fd0504b52bf47d58e8d70cff4b03f2c19)，为研究时默认分支最新提交；相对第 72 章基线前进 40 个提交，但 compare 未改动本文涉及的 P2P tiering 文件。
- 课程位置：`session teardown → registration generation → retired WRITE census → source pin/native handle retention → process-restart reuse fence`。
- 新覆盖文件与符号：
  - `p2p/data/base.py`：`DataTransport` 的二维 memoryview、`write_blocks/poll/cancel/force_release_retired` 契约
  - `p2p/data/nixl.py`：`_peer_gen/_begin_registration/_publish_peer`、`_Inflight.retired`、`_deferred_remote`、`remove_remote_peer/poll_retired`
  - `p2p/session/server.py`：`ServerRole.close` 的 `cancel(wait)` 与 retained job 返回
  - `p2p/manager.py`：`_retained/_retain/_poll_retained/_retained_peer/_reap_dead_sessions/drain_jobs`
  - `test_data_transport.py/test_manager.py/test_sessions.py`：registration supersession、retired transfer、source pin 与同 peer reconnect 的直接测试
- 新确认不变量：
  1. `_peer_gen` 只在同一活进程内为异步 registration publish 提供 CAS fence，不是跨 boot epoch。
  2. `_retained + _Inflight.retired + _deferred_remote` 分别保留 source job、transfer handle 与旧 registration，直到 NIXL terminal。
  3. `NIXL_ERR_NOT_FOUND` 不能证明 WRITE 已停止；当前代码只把明确 terminal state 或 `NIXL_ERR_REMOTE_DISCONNECT` 当作 release evidence。
  4. process crash 会丢失所有 in-memory generation/census；安全复用必须取得 backend generation fence receipt，或隔离旧 backing。
  5. 30 秒 retained cap 与 3 秒 shutdown drain 是 availability policy；超时后的 force/immediate release 不是 safety proof。
- 具体演算：source region 为 `memoryview[1024, 64 KiB]`，job 41 的 blocks 3/7 写向 peer blocks 11/12；tid 9 在 session close 时为 `PROC`，因此 pin、handle、old dlist/agent 都继续保留。若 40 ms 后 `DONE`，当前实现安全释放；若 owner 在此时 `SIGKILL`，新进程没有旧 tid census，也没有已合入的 teardown receipt。
- 测试事实：unit/mock NIXL 测试已覆盖迟到 registration worker 被 generation 丢弃、`PROC/PEND` 保留、`NOT_FOUND` 非 terminal、shared job 等最后一个 retained tid、同 peer 重连阻塞与 30 秒 force-release；尚无真实 RDMA WRITE 跨 owner crash/restart、same-VA reuse 或 backend fence receipt E2E。
- 当前实现边界：[PR #64250](https://github.com/vllm-project/vllm/pull/64250) 已合入 source-side retention；[Issue #63602](https://github.com/vllm-project/vllm/issues/63602) 仍要求 terminal 或 verified generation fence。[PR #61667](https://github.com/vllm-project/vllm/pull/61667) 的 consumer quarantine 与 [PR #64819](https://github.com/vllm-project/vllm/pull/64819) 的 registration-failure disconnect 截至研究时均不是 main 的 restart-safe boot fence。
- 新知识债：显式 wire boot id、backend generation teardown contract、跨重启 census/region quarantine、same-VA 与 wedged-WRITE fault injection、节点 reset receipt、forced-release 风险观测，以及 consumer destination slot 的 restart-safe ownership。
- 下一章：**写入目标端的块何时能重用——Consumer Slot Quarantine、Late Terminal 与 Restart-safe Destination Ownership。**


## 第 74 章课程账本增量

- 日期：2026-11-02
- 章节：**Session Close 不是复用凭证：Consumer Slot Quarantine 的对称缺口**
- 源码基线：[`ea836290`](https://github.com/vllm-project/vllm/commit/ea836290a7166f7d5b8efb1ae6ef1e2b2faa8b56)，为研究时默认分支最新提交；相对第 73 章基线前进 [11 个提交](https://github.com/vllm-project/vllm/compare/3a90cc6fd0504b52bf47d58e8d70cff4b03f2c19...ea836290a7166f7d5b8efb1ae6ef1e2b2faa8b56)，P2P client/session/manager 未变化。
- 课程位置：`remote promotion → primary destination slot → load timeout → logical MISS + physical quarantine → late terminal/session close → address reuse authority`。
- 新覆盖文件与符号：
  - `vllm/v1/kv_offload/base.py`：`BlockIDsLoadStoreSpec` 的 `np.int32` chunk ids
  - `cpu/shared_offload_region.py`：`create_kv_memoryview` 的 `[num_chunks, row_stride_bytes]` CPU byte region
  - `tiering/base.py`：`JobResult.deferred_release`
  - `tiering/manager.py`：`CPUPrimaryTierOffloadingManager.defer_write_release/release_deferred_write`、`_DeferredRelease`、`_complete_promotion/_complete_deferred_releases`
  - `p2p/session/client.py`：`_InboundLoadState.release`、`_abort_load/on_transfer_done/on_abort_ack/collect_results/close`
  - `p2p/manager.py`：`submit_load/get_finished_jobs/_poll_once/_reap_dead_sessions/drain_jobs`
  - `test_manager.py/test_sessions.py/test_tiering_offloading.py`：timeout hold、ack release、fresh-id restore 与 close release
- 新确认不变量：
  1. failed promotion 的 logical outcome 与 destination address reuse 是两个提交点；前者授权 fallback，后者要求 no-more-write witness。
  2. quarantine 必须同时做到 key 从 policy 消失、old chunk 不入 free list；同 key 恢复只能分配 fresh chunk。
  3. matching `AbortAck/TransferDone` 只释放旧 slot，不产生第二个 job outcome，也不能把已 fallback 的失败改回成功。
  4. allocator mutation只在 manager lock/polling path；network/session 只能单调 set release event。
  5. source-side retained WRITE 可跨 session teardown 生存，因此 consumer `ClientRole.close() → event.set()` 不是自足的 physical terminal proof。
  6. process restart 会丢失 event、`_DeferredRelease` 与 allocator quarantine；安全复用需要 boot identity 加 verified backend generation fence，或隔离旧 backing。
- 具体演算：consumer region 为 `memoryview[32, 65536]`。K0/K1 使用 old ids 13/14；PD timeout 后两 key 立即 MISS，但 128 KiB old slots 继续 held。local recompute 使用 fresh ids 15/16，旧+新共占 256 KiB；ack 到达才归还 13/14。若 missed ack 后仅因 close 归还，而 source 仍保留 `PROC` WRITE，则 reuse authority 与 writer census 矛盾。
- 测试事实：真实 manager/session 单测覆盖 timeout 后 job pop、MISS、deferred count=1、free count不变，注入 ack 后 free+1；tiering test 覆盖 fresh-id restore；session test明确把 missed ack 后的 event release 放在 `close()`。这些证明当前 policy，不证明 close 的 RDMA safety。
- PR/Issue 边界：[PR #63779](https://github.com/vllm-project/vllm/pull/63779) 与 [PR #64256](https://github.com/vllm-project/vllm/pull/64256) 已合入单 outcome + release event；[PR #61667](https://github.com/vllm-project/vllm/pull/61667) 的 close 后持续 quarantine/`memory_safe` 方向截至研究时仍 open；[Issue #61532](https://github.com/vllm-project/vllm/issues/61532) 提供了 UCX/TCP late-write evidence，但不是 RDMA/serving E2E。
- 新知识债：close 后持久 quarantine、never-sent Fetch handoff identity、buffered terminal drain、boot id/backend fence receipt、crash 后 census/region recovery、capacity admission、reset/shutdown rejection 与真实 RDMA same-address fault injection。
- 下一章：**隔离块把缓存吃满时怎么办——Quarantine Capacity Budget、Admission Backpressure 与可观测恢复。**


## 第 75 章课程账本增量

- 日期：2026-11-03
- 章节：**隔离块把缓存吃满时怎么办：Quarantine Capacity 与 MISS Backpressure**
- 源码基线：[`8cf12773`](https://github.com/vllm-project/vllm/commit/8cf1277362aef963a71cf6860c28387acf6ecb90)，为研究时默认分支最新提交；相对第 74 章基线前进 [93 个提交](https://github.com/vllm-project/vllm/compare/ea836290a7166f7d5b8efb1ae6ef1e2b2faa8b56...8cf1277362aef963a71cf6860c28387acf6ecb90)。相关实现未变，直接测试增加 P2P lifecycle E2E。
- 课程位置：`consumer quarantine → primary capacity census → promotion admission failure → MISS/recompute → release recovery`。
- 新覆盖文件与符号：
  - `cpu/manager.py`：`_get_num_free_chunks/_allocate_chunks/prepare_store`、`_num_evictable_cache_chunks/_num_write_pending_chunks/_free_list`
  - `tiering/manager.py`：`defer_write_release/release_deferred_write/lookup/_initiate_promotion/_complete_deferred_releases`
  - `tiering/base.py/metrics.py`：deferred count/hold、active primary write 与 promotion allocation-failure metrics
  - `test_manager.py/test_metrics.py/test_p2p_lifecycle_e2e.py`：timeout hold、allocator full、metric 与 request-id reuse 证据
- 新确认不变量：
  1. deferred chunk 已从 policy 删除但仍在 physical pool；它既不可 lookup/evict，也不可加入 free list。
  2. deferred 继续计入 `_num_write_pending_chunks`，所以 CPU cache write usage不会因逻辑失败而提前下降。
  3. allocator 只接受 unallocated、free 或完整可驱逐 idle chunk；候选不足时 batch 原子返回 `None`。
  4. secondary `HIT` 若无法取得 primary destination，当前 main 增加 allocation-failure counter 并返回 `MISS`，以重算换取 liveness。
  5. admission budget只能拒绝新 promotion；任何 watermark/deadline 都不能授权复用未知 writer 的旧地址。
- 具体演算：8 个 64 KiB chunk，共 512 KiB；3 个 ready pinned、2 个 normal pending、2 个 deferred、1 个 free。G promotion 消耗最后 free，H promotion 因 free=0/evictable=0 返回 `None` 并降级为 `MISS`；ack 后 poll 才让 deferred--/free+1。
- 测试事实：4-chunk P2P 单测验证 timeout 后 deferred=1 且 free 不增，`AbortAck` 后 deferred=0/free+1；CPU manager tests 验证 pinned/full 时分配失败；metrics test验证 allocation-failure counter；新增 SmolLM2 lifecycle E2E验证取消后的迟到失败不毒化复用 request id。尚无“大量 deferred 耗尽 primary → remote HIT 降级 MISS → local recompute → release 恢复”的联合测试。
- 当前实现边界：main 没有显式 quarantine reserve、高低水位或结构化失败原因；[PR #61667](https://github.com/vllm-project/vllm/pull/61667) 的 close 后持续 quarantine 与 1 GiB NIXL/UCX stall 为开放 PR/作者实验，不是 main 保证。
- 新知识债：quarantine-specific admission reason、headroom 标定、active/deferred/CPU usage dashboard、capacity-exhaustion E2E、restart-safe census、backend generation fence receipt 与真实 RDMA same-address canary。
- 下一章：**Reset 不能消灭旧 WRITE：Drain Contract、Rejected Reset 与 Backing Retention。**

## 第 76 章课程账本增量

- 日期：2026-11-04
- 章节：**Reset 返回 True 以后谁还能写？Drain Contract、Worker Fence 与 Backing Retention**
- 源码基线：[`d3fb7166`](https://github.com/vllm-project/vllm/commit/d3fb7166e0ac9db82158129face12ae28209757a)，为研究时默认分支最新提交；相对第 75 章基线前进 [121 个提交](https://github.com/vllm-project/vllm/compare/8cf1277362aef963a71cf6860c28387acf6ecb90...d3fb7166e0ac9db82158129face12ae28209757a)。其中 [commit `14aefcd4`](https://github.com/vllm-project/vllm/commit/14aefcd4f907ff91cb29b9e80bd9c6a5568944bb) 已合入 reset promotion fence。
- 课程位置：`public reset → secondary tier drain → primary metadata reset → worker stale-report fence → promotion reopen`。
- 新覆盖文件与符号：
  - `vllm/entrypoints/llm.py`、`vllm/v1/engine/llm_engine.py`、`vllm/v1/engine/core.py`、`vllm/v1/core/sched/scheduler.py`：`reset_prefix_cache(reset_connector=True)`
  - `offloading_connector.py`、`offloading/scheduler.py`：`reset_cache/_reset_cache/_reset_fence/_stale_job_threshold/has_pending_push_work/_update_connector_output`
  - `tiering/manager.py`：`reset_cache/_promotions_held/on_reset_flushed/shutdown/_shutdown_tiers`
  - `tiering/p2p/manager.py`：`drain_jobs/_poll_retained/shutdown/_drain_inflight_for_shutdown`
  - `tiering/p2p/session/client.py`：`ClientRole.close` 的 deferred-release event 行为
  - `test_scheduler.py/test_tiering_offloading.py/test_manager.py/test_offloading_connector.py`：fence、idle progress、重复 report、retained drain 与公开入口测试
- 新确认不变量：
  1. secondary tier I/O 与 executor worker GPU↔CPU copy 是两个 writer 域；`drain_jobs()` 只覆盖前者。
  2. manager reset 在 secondary drain、finished-result 消费且 `_jobs/_deferred_releases` 为空后才 reset primary metadata。
  3. reset 可返回 `True` 而 `_reset_fence` 仍非空；此时 `_promotions_held` 令 secondary-only lookup 返回 `MISS`，不是 `RETRY`。
  4. `_reset_fence[job_id]=pending_count` 是 per-job/per-worker AND fence；错误 job 的重复 report 不能提前解锁。
  5. `has_pending_push_work()` 在 idle engine 上继续产生空 step，确保 flush 下发、worker reports 回收、最终调用 `on_reset_flushed()`。
  6. tier shutdown 抛错时 primary mmap 不 cleanup；P2P 3 秒后 immediate cancel 与 retained 30 秒 cap 是 availability policy，代码未给出跨 backend generation 的物理 fence receipt。
- 具体演算：primary 为 `memoryview[4, 65536]`。旧 `job_id=41` 尚欠两个 worker reports，目标 chunk 2；reset 后 `_reset_fence={41:2}` 且 promotion held。secondary-only key K 先降级 `MISS`；两份精确 report 依次把 fence 降到 1、0，最后才允许 K promotion，避免旧 DMA 覆盖 K。
- 测试事实：真实 scheduler + tiering/example tier 测试验证 reset 返回后仍保持 engine stepping、精确 `jobs_to_flush`、held lookup 为 MISS、reports 齐全后恢复；重复旧 report 不解锁；连续两次 reset 不丢 flush；P2P manager 测试验证 retained transfer 到第三次 poll terminal 前 drain 不返回。PR 报告的 LLM/GPU 回归验证 idle engine 恢复，但没有真实硬件 same-chunk late-DMA race。
- 当前实现边界：main 已合入 [PR #62929](https://github.com/vllm-project/vllm/pull/62929) 的 worker fence；[PR #61667](https://github.com/vllm-project/vllm/pull/61667) 的 close 后持续 quarantine 与 rejected reset 截至研究时仍 open；[PR #62933](https://github.com/vllm-project/vllm/pull/62933) 的 multi-node region mirror 也仍 open，不能当作 main 保证。
- 新知识债：P2P close 后持久 quarantine、结构化 `REJECTED_BUSY`、boot id、持久 writer census、backend teardown receipt、shutdown immediate-cancel 语义、same-address RDMA fault injection 与 backing-generation metrics。
- 下一章：**跨节点 Worker 直接写 Head Region：Region Mirror 的 Job Fence、Timeout 与 Generation Ownership。**

## 第 77 章课程账本增量

- 日期：2026-11-05
- 章节：**跨节点 Worker 直写 Head Region：Region Mirror 的 Job Fence、Timeout 与 Generation Ownership**
- 源码基线：[`46f36fa2`](https://github.com/vllm-project/vllm/commit/46f36fa294559d080edc61a09e5b57826218a2bf)，为研究时默认分支最新提交；相对第 76 章基线前进 [110 个提交](https://github.com/vllm-project/vllm/compare/d3fb7166e0ac9db82158129face12ae28209757a...46f36fa294559d080edc61a09e5b57826218a2bf)，但本章直接涉及的 main 文件没有变化。
- 课程位置：`multi-node fail-closed → mirror topology → Head/remote registration → slot-addressed NIXL WRITE/READ → per-worker quorum → terminal report / unknown-completion fail-stop`。
- 新覆盖文件与符号：
  - main：`vllm/v1/kv_offload/tiering/spec.py::_reject_workers_across_nodes`、`OffloadingConnectorWorker.register_kv_caches`、`TieringOffloadingSpec.create_worker`，以及 `tests/v1/kv_offload/test_factory.py::test_tiering_spec_rejects_secondary_tiers_across_nodes`。
  - open PR #62933：`MirrorTopology`、`SlotLayout`、`RegionMirrorHead`、`RegionMirrorClient`、`RegionMirrorWorker`、`CopyPlanner`、`TensorRows`、`_Copy`、`slot_planners/attach_region_mirror`。
- 新确认不变量：
  1. 当前 main 在 secondary tiers 配置下对跨节点 TP/PP/PCP fail-closed；Region Mirror 尚未合入，不能写成 main 能力。
  2. 一个 Head CPU row 由所有 worker 的不相交 slots 组成；完整性仍由 Scheduler 的 per-worker `pending_count` AND quorum 授权。
  3. 远端 worker 的 NIXL `DONE/ERR` 是 terminal receipt，可生成 `TransferResult`；timeout 或非 terminal 异常只能进入 `COMPLETION_UNKNOWN` 并 fail-stop。
  4. unknown WRITE 可能晚到已复用 Head chunk，unknown READ 可能覆盖已复用 GPU block；因此 timeout 不是地址复用 witness。
  5. 活进程内保留 transfer/registration 可阻止误复用，但 owner 被杀后内存态 `_stuck` 与 handle census 消失，仍需跨进程 mirror generation。
- 具体演算：两节点 TP=2，4 个 chunk；每 rank slot 64 KiB，row stride 128 KiB，`job_id=41` 的 `pending_count=2`。rank 0 本地写第一票，rank 1 将 GPU block 以 `NIXL WRITE` 写入 `head_base + 3×131072 + 65536` 后给第二票。只有两票齐全，secondary tier 才能读取完整 128 KiB row；timeout 不得先释放 chunk 3。
- 测试事实：main 测试只证明 TP/PP/PCP 任一跨节点时拒绝，且无 secondary tier 时不查询；PR 测试覆盖 remote-slot write、GPU-block read、slot address、registration remap、terminal report、失败/卡死 transfer、load 优先、约 256 MiB 分段、layout mismatch 与 shutdown。PR 作者报告的 DGX Spark 带宽及 64k/200k 恢复属于实验事实，不是 main CI 契约。
- 当前实现边界：截至研究时 [PR #62933](https://github.com/vllm-project/vllm/pull/62933) 仍 open、未合入；候选实现排除 DP、external multi-engine world group、canonical/replicated layout、KVCR 与异构 KV geometry，并依赖 NIXL/UCX。
- 新知识债：PR 合入/API 漂移、真 GPUDirect RDMA 性能、Head 聚合带宽与公平性、Head/remote process kill、registration revoke receipt、boot/mirror generation、stuck transfer 节点 reset、same-address late-WRITE 故障注入、跨重启 physical writer census、DP/异构 geometry。
- 下一章：**Head Region Owner 崩溃后谁撤销旧 WRITE——Mirror Generation、Remote Registration Revoke 与 Rebuild Census。**

## 第 78 章课程账本增量

- 日期：2026-11-06
- 章节：**Head Region Owner 崩溃后谁撤销旧 WRITE：Mirror Generation、Registration Revoke 与 Rebuild Census**
- 源码基线：[`70455184`](https://github.com/vllm-project/vllm/commit/7045518494fdf62472947e38fdbe9367ecbd1b71)，为研究时默认分支最新提交；相对第 77 章基线前进 [103 个提交](https://github.com/vllm-project/vllm/compare/46f36fa294559d080edc61a09e5b57826218a2bf...7045518494fdf62472947e38fdbe9367ecbd1b71)，本章直接涉及的 main 文件未变化。开放 [PR #62933](https://github.com/vllm-project/vllm/pull/62933) 仍未合入，候选 head 仍为 [`79be207e`](https://github.com/javieratomic/vllm/commit/79be207ed311c8f05e20c63872f7e40df7e3ccc6)。
- 课程位置：`main fail-closed → Head owner crash → freeze/quarantine → generation claim → no-old-writer witness → fresh backing → expected-rank rebuild census → activation`。
- 新覆盖文件与符号：
  - main：`vllm/v1/kv_offload/cpu/shared_offload_region.py::_wait_for_file_size/SharedOffloadRegion.__init__/cleanup`、`vllm/v1/kv_offload/tiering/spec.py::TieringOffloadingSpec.create_worker/_reject_workers_across_nodes`。
  - open PR #62933：`MirrorTopology`、`RegionMirrorHead.__init__/shutdown`、`RegionMirrorClient.unregister_kv_caches/restore_kv_caches/shutdown`、`RegionMirrorWorker.shutdown`、`attach_region_mirror`。
- 新确认不变量：
  1. 当前 main 仍在 CPU region 分配前拒绝 multi-node secondary tiers；Region Mirror 与在线恢复都不是 main 能力。
  2. `generation` 只能拒绝旧 report/control state，不能撤回已经下发到 NIC 的 WRITE；destination page 复用需要可验证的 registration revoke/reset witness，或永久隔离旧页。
  3. fresh pathname、fresh agent metadata、fresh process 与不同 virtual address 均不是单独充分条件；充分条件是旧 writer 物理失权或旧 physical destination 永不复用。
  4. `SharedOffloadRegion` joiner 只验证 file size，不验证 generation/boot/inode；native buffer仍导出时 cleanup主动保留 mapping，直接证明地址复用与 writer生命周期耦合。
  5. 新 generation 激活前必须收齐 expected-rank census，区分 last submitted/terminal/unknown job，并为每个可见 chunk给出 durable source或重算来源。
- 具体演算：两节点 TP=2，4 个 chunk；每 rank slot 64 KiB、row stride 128 KiB。generation 7 的 `job_id=41` 对 chunk 3 已有 rank 0 terminal，rank 1 NIXL WRITE unknown；Head owner crash 后，generation 8 不能因同名 512 KiB backing 或新 agent注册成功就复用 chunk 3。必须先冻结/隔离 generation 7，获取 no-old-writer witness，创建不同 region identity，收齐 ranks `{0,1}` census；job 41 未达两票，不能从旧 RAM bytes publish，只能由已 durable secondary entry恢复或重算。
- 测试事实：main 的 barrier+unlink SIGKILL 测试只证明该构造方式不泄漏 pathname，不含 NIXL writer；PR 的 clean unregister/restore与 stuck transfer 测试证明受控 remap和进程内 fail-stop，不覆盖 Head kill、同 engine ID重启、inode/address复用、旧 WRITE跨 generation迟到或 backend revoke receipt。
- 建议测试：在 `initialize_xfer/transfer/check/release/deregister` 各边界杀 Head；注入 same-address late WRITE、旧/重复 report、missing-rank census和 revoke error；没有 no-old-writer witness时必须 fail-stop或保留旧页，不能激活新 generation。
- 新知识债：NIXL/UCX remote crash与 deregistration completion契约、durable generation store/supervisor、两代 region峰值内存、真实 GDR late-DMA注入、DP/异构 PP geometry、PR合入/API漂移。
- 下一章：**Generation 已切换但旧 Report 迟到怎么办——Job Sequence、Late Completion Fence 与 Scheduler Quorum Rebuild。**

## 第 79 章课程账本增量

- 日期：2026-11-07
- 章节：**Generation 已切换但旧 Report 迟到怎么办：Job Sequence、Late Completion Fence 与 Scheduler Quorum Rebuild**
- 源码基线：[`8176238c`](https://github.com/vllm-project/vllm/commit/8176238c97f982ddc266e8bacb2aca9e11926af7)，为研究时默认分支最新提交；相对第 78 章基线前进 [103 个提交](https://github.com/vllm-project/vllm/compare/7045518494fdf62472947e38fdbe9367ecbd1b71...8176238c97f982ddc266e8bacb2aca9e11926af7)，本章直接分析的 completion/quorum/reset-fence 文件未发生语义变化。开放 [PR #62933](https://github.com/vllm-project/vllm/pull/62933) 仍未合入，候选实现的 `TransferResult` 仍只有整数 `job_id`。
- 课程位置：`worker terminal → TransferResult(job_id) → per-worker metadata → anonymous count aggregate → pending_count/reset fence → generation-aware rank quorum rebuild`。
- 新覆盖文件与符号：
  - `vllm/v1/kv_offload/base.py::TransferResult/OffloadingWorker.get_finished/wait`。
  - `offloading/common.py::OffloadingWorkerMetadata.mark_completed/aggregate`、`offloading/worker.py::OffloadingConnectorWorker.get_finished/build_connector_worker_meta`。
  - `offloading/scheduler.py::TransferJobStatus/SchedulerOffloadConfig.num_workers/_generate_job_id/_update_connector_output/_reset_cache/has_pending_push_work`。
  - `tiering/manager.py::reset_cache/on_reset_flushed/lookup`，以及直接测试 `test_cache_reset_holds_promotions_until_flushed_jobs_report/test_cache_reset_fence_ignores_reports_of_other_jobs`。
- 新确认不变量：
  1. 当前 `_job_counter` 仅在单 Scheduler进程内单调；重启后从 0 开始，不能区分旧/新 generation同号 job。
  2. `completed_jobs: dict[int,int]` 聚合后只保留票数，不保留 worker rank；它只在固定 worker set、每 rank每 job至多 drain一次的正常路径中等价于 quorum。
  3. `_stale_job_threshold + _reset_fence` 正确隔离同进程 reset前后的 effect，并在欠票归零前保持 promotion held；它不是 durable restart ledger。
  4. 跨重启最小逻辑 identity 至少为 `(generation, job_seq, worker_rank)`，同 rank同结果重复必须幂等，冲突结果或未来 generation必须 fail closed。
  5. report quorum只证明软件终态；destination page复用仍需物理 `no-old-writer` witness。receipt generation与 writer revoke不可互相替代。
- 具体演算：两节点 TP=2、每 rank slot 64 KiB、row 128 KiB。generation 7/job 41已有 rank 0 terminal、rank 1 WRITE unknown；Scheduler重启到 generation 8 后，旧 rank 1 report不能计入新 `(8,0)`。rank 0 对 `(8,0)` 重放两次仍只算一票，只有 rank 1 的当前代 receipt到达才闭合 `{0,1}`；旧 `(7,41,1)` 只允许关闭 retired fence，且必须绑定旧 destination identity。
- 测试事实：main 测试覆盖 reset后 idle stepping、promotion held、精确 job fence、其他旧 job迟到重复票、无 in-flight reset、重复 reset与超时 warning；没有覆盖进程重启、job-id ABA、同 rank重复/冲突票、future generation、rank census或物理 writer revoke。PR #62933 的 terminal/stuck transfer测试也未覆盖跨 boot identity。
- 建议协议/测试：`JobKey=(engine_boot_id|mirror_generation, job_seq)`；receipt携带 `worker_rank/attempt/outcome/destination_identity/terminal_epoch`；job record持久化 expected/completed/failed rank set。故障注入覆盖 submit、单 rank terminal、aggregate、reset-fence转移和 Scheduler crash，oracle要求旧代不改当前 quorum、重复 rank不增票、缺 rank不完成、冲突 fail-stop、无 writer witness不复用 row。
- 新知识债：durable ledger/WAL schema与批量 fsync、generation authority、rank census RPC、topology变化、unknown transfer quarantine、retired-generation watermark/compaction、NIXL/UCX重启后 terminal/revoke契约及真机 same-address late-WRITE。
- 下一章：**Job Ledger 不能无限增长——Unknown Transfer Quarantine、Retired Generation Watermark 与 Crash-safe Compaction。**

## 第 80 章课程账本增量

- 日期：2026-11-08
- 章节：**Job Ledger 不能无限增长：Unknown Transfer Quarantine、Retired Generation Watermark 与 Crash-safe Compaction**
- 源码基线：[`fd8f3f39`](https://github.com/vllm-project/vllm/commit/fd8f3f398e0b720f58a682edf2888549cea71451)，为研究时默认分支最新提交；相对第 79 章基线前进 [34 个提交](https://github.com/vllm-project/vllm/compare/8176238c97f982ddc266e8bacb2aca9e11926af7...fd8f3f398e0b720f58a682edf2888549cea71451)。直接涉及的 offloading Scheduler、metadata、tiering manager 与测试均未变化。开放 [PR #62933](https://github.com/vllm-project/vllm/pull/62933) 仍未合入。
- 课程位置：`public reset → in-memory reset fence → generation-aware durable ledger → unknown quarantine → vector watermark → immutable snapshot/manifest CAS → reader-safe segment GC`。
- 新覆盖文件与符号：
  - `vllm/entrypoints/llm.py`、`vllm/v1/engine/llm_engine.py`、`vllm/v1/engine/core.py`、`vllm/v1/core/sched/scheduler.py`：public `reset_prefix_cache(reset_connector=True)` 到 connector reset。
  - `offloading/scheduler.py`：`TransferJobStatus/_generate_job_id/_reset_cache/_update_connector_output/_RESET_FENCE_WARN_S/has_pending_push_work`。
  - `offloading/common.py`：`OffloadingWorkerMetadata.mark_completed/aggregate`。
  - `tiering/manager.py`：`reset_cache/on_reset_flushed/_promotions_held` 与 CPU-primary deferred-release约束。
  - `test_scheduler.py`：promotion hold、精确旧 job fence、无 in-flight reset、连续 reset 与 60 秒 warning。
- 新确认不变量：
  1. compaction只减少历史证据成本，不能创造 `no-old-writer` witness或释放危险 destination。
  2. unknown job可退出热日志的前提，是完整进入持久 quarantine snapshot：含 generation/job/rank、destination identity、closure predicate和capacity charge。
  3. 安全 cutoff 是 receipt、effect、physical与reader frontiers的交集；按 region/reset domain分片可减少无关 head-of-line blocking，但不能拆开共享 writer domain。
  4. immutable snapshot与manifest durable后，以 generation-aware `CURRENT` CAS作为提交点；旧 segment删除是可重试GC，不是提交点。
  5. `active + quarantined + rebuild + reserved_headroom <= physical_capacity`；若 unknown产生率长期高于关闭率，只能backpressure/fail-stop，不能靠TTL删除。
- 具体演算：两节点TP=2、每 rank slot 64 KiB、row 128 KiB。generation 7/job 41对row 3只有rank 0 terminal、rank 1 unknown；job 42两rank terminal且effect durable。cutoff 42的snapshot吸收job 42，并将job 41转换为带128 KiB charge的quarantine entry；只有覆盖generation 7/rank 1/旧registration与destination `D7/row3` 的reset/revoke receipt到达后，allocator才可释放row。
- 测试事实：main测试证明同进程reset后promotion held、精确report归零、其他旧job重复票不误清fence、60秒只warning不自动释放；未覆盖进程重启、durable ledger、snapshot/manifest、unknown quarantine、watermark、capacity联合测试或backend revoke receipt。PR #62933的terminal/stuck transfer测试仍只属候选PR证据。
- 建议故障矩阵：在receipt append、effect durable、snapshot write/fsync、manifest fsync、`CURRENT` CAS、segment delete各边界崩溃；恢复oracle要求unknown不释放row、重复rank不增票、冲突fail-stop、旧代不改新代、只选digest链完整的最高manifest。另需4-row容量测试和真实NIXL/UCX same-address late-WRITE注入。
- 当前实现边界：main没有 durable Job Ledger、quarantine registry、retired-generation watermark或compactor；本文协议均为基于当前不变量的建议设计。
- 新知识债：backend reset/revoke certificate字段与authority、registration scope、quarantine closure rate与admission、snapshot schema迁移、group-commit/fsync成本、真机remote crash与late-DMA。
- 下一章：**Unknown Transfer 什么时候能离开 Quarantine——Backend Reset Certificate、Registration Revoke 与 Capacity Release。**

## 第十一次七章知识图谱回顾（第 71–77 章，补记）

- 第 71–74 章把 timeout、session close、connection epoch和process restart逐层拆开：控制连接结束不能证明remote writer物理失权，consumer slot必须按destination隔离。
- 第 75 章把隔离转成capacity census、MISS/backpressure；第 76 章把reset返回与worker fence排空分开；第 77 章把同一不变量扩展到跨节点Region Mirror的per-rank slot和unknown-completion fail-stop。
- 当前闭合链：`timeout → terminal/release分离 → epoch拒旧 → restart census → slot quarantine → capacity admission → reset fence → cross-node quorum`。
- 路线调整：第 78–80 章已补上generation rebuild、rank-attributed receipt与crash-safe compaction；下一组先定义backend revoke/reset certificate如何关闭quarantine，再量化恢复吞吐和长期容量债务。

## 第 81 章课程账本增量

- 日期：2026-11-09
- 章节：**Unknown Transfer 什么时候能离开 Quarantine：Backend Reset Certificate、Registration Revoke 与 Capacity Release**
- 源码基线：[`3b33a845`](https://github.com/vllm-project/vllm/commit/3b33a845c6733a50aafae933c10ac0be0f18be93)，为研究时默认分支最新提交；相对第 80 章基线前进 [32 个提交](https://github.com/vllm-project/vllm/compare/fd8f3f398e0b720f58a682edf2888549cea71451...3b33a845c6733a50aafae933c10ac0be0f18be93)。直接相关的 offloading Scheduler、tiering manager 与 NIXL registration 代码未变化；开放 [PR #62933](https://github.com/vllm-project/vllm/pull/62933) 仍未合入。
- 课程位置：`public reset → in-memory reset fence → durable unknown quarantine → backend reset/MR revoke certificate → scope verification → allocator capacity CAS`。
- 新覆盖文件与符号：
  - `vllm/v1/core/sched/scheduler.py`：`reset_prefix_cache/reset_connector_cache` 的返回值语义。
  - `offloading/scheduler.py`：`TransferJobStatus/_reset_cache/_stale_job_threshold/_reset_fence/_update_connector_output/has_pending_push_work`。
  - `tiering/manager.py`：`reset_cache/on_reset_flushed/_promotions_held`。
  - `nixl/base_worker.py`：`register_kv_caches/unregister_kv_caches/restore_kv_caches/_cleanup_remote_engine/_finish_shutdown`。
  - `nixl/base_scheduler.py`、`pull_scheduler.py`、`pull_worker.py`、`metadata.py`：`_registration_generation/remote_registration_generation/set_xfer_handshake_metadata/_read_blocks_for_req`。
  - `test_nixl_connector.py`、`test_offloading_connector.py`：sleep/wake registration 幂等、payload-change generation、idle-engine reset fence 与 promotion release。
- 新确认不变量：
  1. reset success、process restart 与新 registration generation 都不是旧 writer 的物理终止证据；freshness 与 termination 必须分开。
  2. quarantine closure certificate 必须 scope 到 backend/transport domain、旧 registration generation、worker rank、不可 ABA 的 region identity 及 job frontier/set，并声明 `NO_OLD_WRITER`。
  3. certificate 只授权验证，不直接 free；allocator ledger 必须以 `(certificate_id, charge_id, region_id)` CAS 幂等应用 release。
  4. address/length 不足以标识 destination；必须加入 allocation generation 或 nonce。scope 不完整、issuer epoch 回退、identity 不匹配均继续 quarantine。
  5. backend 无细粒度 revoke receipt 时，可退化为有强作用域的完整 transport-domain reset；TTL 不能替代 witness。
- 具体演算：TP=2、每 rank slot 64 KiB、row 128 KiB。generation 7/job 41/rank 1 unknown 对应 `charge_id=q-7-41` 和 `region_id=(alloc_gen=22, reg_gen=7, row=3, nonce=9f...)`。generation 8 publish 只触发新请求 re-handshake；只有覆盖旧 rank/region/job 的 revoke/reset certificate durable 后，allocator 才以 `QUARANTINED→RELEASED` CAS 释放 128 KiB。stale/partial certificate、相同地址的新 nonce及重复 replay都不得重复减容量。
- 测试事实：main 测试验证连续两次 unregister/restore 的幂等、remote agents 清理、payload `old,old,new` 只在变化时递增 generation，以及 reset 时 promotion held 到最后一票 worker report；没有验证真实 NIXL deregister 与在途 RDMA 的 happens-before，也没有 crash 后 durable certificate、partial scope、ABA、重复 release 或多 rank 部分 revoke。PR #62933 的 stuck transfer 选择 engine stop，只是候选 PR 证据。
- 当前实现边界：main 已有进程内 reset fence、NIXL deregister/re-register 与 generation-aware re-handshake；没有 durable quarantine ledger、backend reset/revoke certificate、certificate verifier、可查询 revoke receipt 或 allocator capacity CAS。
- 新知识债：NIXL/UCX 对 deregistration completion 的正式契约与真机 late-WRITE 故障注入；certificate issuer authority/epoch、domain reset 作用域、跨 rank certificate 聚合；allocator charge schema、release intent、WAL/fsync 与重放。
- 下一章：**Quarantine 关闭之后怎样不双重释放——Crash-safe Capacity Ledger、Release Intent 与 Allocator CAS。**

## 第 82 章课程账本增量

- 日期：2026-11-10
- 章节：**Quarantine 关闭后怎样不双重释放：Crash-safe Capacity Ledger、Release Intent 与 Allocator CAS**
- 源码基线：[`05caae03`](https://github.com/vllm-project/vllm/commit/05caae03c20f69436ff7ec23ded339ea104f1a01)，为研究时默认分支最新提交；相对第 81 章基线前进 [105 个提交](https://github.com/vllm-project/vllm/compare/3b33a845c6733a50aafae933c10ac0be0f18be93...05caae03c20f69436ff7ec23ded339ea104f1a01)。CPU manager、tiering manager/base、offloading reset fence 与主 deferred-release 测试文件 blob 未变化；`test_obj_tier.py` 有测试演进但不改变本章不变量。
- 课程位置：`public reset → in-memory reset fence → durable quarantine → scoped no-old-writer certificate → release intent → allocator CAS → capacity replay`。
- 新覆盖文件与符号：
  - `vllm/v1/kv_offload/cpu/manager.py::CPUOffloadingManager._get_num_free_chunks/_allocate_chunks/prepare_store/complete_store/reset_cache`。
  - `vllm/v1/kv_offload/tiering/base.py::JobResult.deferred_release/SecondaryTierManager.drain_jobs`。
  - `vllm/v1/kv_offload/tiering/manager.py::CPUPrimaryTierOffloadingManager.defer_write_release/release_deferred_write`、`TieringOffloadingManager._complete_promotion/_process_finished_jobs/_complete_deferred_releases/reset_cache`。
  - `tests/v1/kv_offload/tiering/test_tiering_offloading.py` 与 `test_obj_tier.py` 的 deferred release、fresh-chunk restore、partial failure、reset drain 与 cleanup retry 测试。
- 新确认不变量：
  1. event set、certificate durable与capacity returned是三个不同状态；前两者都不能代替allocator effect。
  2. `RELEASE_INTENT` 在allocator CAS完成前仍必须计入已占容量，防止“计划释放”被当作“已经可用”。
  3. 唯一线性化点是绑定 `region_id/allocation_generation/intent_id` 的幂等allocator CAS；`RELEASED` record是恢复与审计记录。
  4. 当前 `dict.pop → held.remove → pending-- → free.append` 跨 crash会产生leak或duplicate窗口；单纯调整pop顺序不能消除二者。
  5. allocator若不能durable查询applied intent，就不得重放free-list append；只能从non-released charges与physical census重建free set，未知slot继续quarantine。
  6. multi-rank row若是共同allocation unit，partial rank receipt只能作为内部进度，所有rank齐全前不能对外admission；若物理allocator确实按rank独立分配，才可拆成独立subcharge。
- 具体演算：TP=2、每 rank slot 64 KiB、row 128 KiB，`charge_id=q-7-41`、`chunk_ids=[12,13]`、`region_id=(alloc_gen=22,reg_gen=7,row=3,nonce=9f)`。certificate verified后先 durable `intent_id=r-900`，再由allocator对generation 22执行幂等release；两rank receipt齐全后slot generation推进到23并发布128 KiB free。若allocator apply后、`RELEASED`前crash，重放只得到`ALREADY_APPLIED`，不能第二次入free list。
- 测试事实：main测试证明失败key立即MISS但chunk保持held、event前重复poll不释放、restore使用fresh chunk、partial failure只hold失败项、already-set event同轮释放、drain后reset成功；obj-tier测试证明handle cleanup失败时结果保留并只完成一次。没有覆盖intent fsync、partial allocator apply、final-before-snapshot、duplicate intent/certificate、stale epoch、address ABA或跨restart free-list uniqueness。
- 当前实现边界：main没有durable capacity ledger、release intent、allocator applied-intent/tombstone查询或generation-fenced CAS；本章crash-safe协议是基于当前代码不变量的建议设计。
- 新知识债：NIXL/UCX revoke certificate正式契约；allocator authority与schema；multi-rank charge粒度；WAL group commit/compaction成本；crash-at-every-boundary及真机same-address late-RDMA测试。
- 下一章：**Quarantine Debt 何时必须升级——Age×Bytes Budget、Closure Rate 与 Admission Escalation。**

## 第 83 章课程账本增量

- 日期：2026-11-11
- 章节：**Quarantine Debt 何时必须升级：Age×Bytes、Closure Rate 与 Admission Escalation**
- 源码基线：[`c3cee35a`](https://github.com/vllm-project/vllm/commit/c3cee35ab85ccd1b9f2fb618927d4aa93183dd61)，为研究时默认分支最新提交；相对第 82 章基线前进 [72 个提交](https://github.com/vllm-project/vllm/compare/05caae03c20f69436ff7ec23ded339ea104f1a01...c3cee35ab85ccd1b9f2fb618927d4aa93183dd61)。CPU manager、tiering manager/metrics/spec、P2P client 与主 deferred-release 测试文件 blob 均未变化。
- 课程位置：`connector prefix lookup → secondary HIT/promotion → P2P timeout/AbortFetch → deferred-release debt → AbortAck/session close → primary free-list release → debt-aware admission`。
- 新覆盖文件与符号：
  - `offloading_connector.py::OffloadingConnector.get_num_new_matched_tokens` 与 `offloading/scheduler.py::OffloadingConnectorScheduler.get_num_new_matched_tokens/_lookup`。
  - `tiering/manager.py::lookup/_initiate_promotion/_complete_promotion/_process_finished_jobs/_complete_deferred_releases` 与 `_DeferredRelease`。
  - `cpu/manager.py::prepare_store/_get_num_free_chunks`，`tiering/metrics.py::on_release_deferred/on_deferred_release_done/on_promotion_allocation_failure/record_backpressure`。
  - `tiering/spec.py` 的 deferred gauge/hold histogram 语义，`tiering/backpressure.py::EMABackpressureDetector`，P2P client `_abort_load/abort_loads`。
  - `test_tiering_offloading.py` 的 held-until-event、fresh-chunk restore、partial failure、already-set event 与 reset drain 测试。
- 新确认不变量：
  1. deferred chunk 对 lookup 已是 MISS，但仍 write-pending、非 free、非 evictable；它会直接压缩下一次 promotion admission。
  2. deferred gauge 是当前量，hold histogram 只含已经关闭的样本；未关闭最老项不会进入 histogram，必须另报 live age/age×bytes。
  3. allocation-failure counter 是滞后信号；controller 应在 `T_exhaust` 进入恢复窗口或 safe headroom 小于 `max_batch + reserve` 时先停止新 promotion。
  4. `free + evictable` 受 protected keys 约束，只是潜在 headroom；保守 admission 必须使用 guaranteed free 或验证可驱逐集合。
  5. age、bytes 与 closure slope 只决定升级动作，不能替代 no-old-writer evidence；TTL 后 free 始终非法。
  6. secondary-store EMA backpressure 可减少新 cascade 压力，却不能关闭 P2P writer debt；两套控制环职责不同。
- 具体演算：16 chunks × 64 KiB。t=0 hold 3 块、t=4 hold 2 块；t=8 时 `Q=320 KiB`、`D=2048 KiB·s`、加权平均年龄 6.4s。10s 窗口内进入6块、关闭1块，净增长32 KiB/s；guaranteed free 256 KiB 时 `T_exhaust≈8s`。若 max promotion batch 3块、recovery reserve 2块，需要320 KiB，故应提前 StopPromotion 并返回MISS，而不是等 allocator 归零。
- 测试事实：main测试证明 event 前 free 减2且 gauge=2、hold histogram无样本；event 后 histogram计1、free/pending/table归零；相邻测试覆盖fresh chunk、partial failure、already-set event与reset drain。未覆盖 live age/bytes/rate 指标、per-peer attribution、hysteresis admission、恢复重开、真机 late-RDMA 与容量压力联合故障。
- 当前实现边界：main 已有 in-process deferred release、P2P load/AbortAck 超时升级、实时 chunk gauge、完成后 hold histogram、allocation-failure counter和secondary-store EMA backpressure；没有 age×bytes、closure-rate controller 或 debt-aware promotion admission。
- 新知识债：right-censored live-age观测；per-peer/tier charge；protected-eviction headroom；max-batch/reserve来源；窗口与hysteresis；backend fence与scoped reset authority；deterministic/真机 Golden。
- 下一章：**Per-peer Quarantine Controller 怎样可验证——Debt Attribution、Hysteresis 与 Deterministic Golden。**

## 第 84 章课程账本增量

- 日期：2026-11-12
- 章节：**Per-peer Quarantine Controller：Debt Attribution、Hysteresis 与 Deterministic Golden**
- 源码基线：[`3319c629`](https://github.com/vllm-project/vllm/commit/3319c629a148c8f7ce088445911d9db4119af134)，为研究时默认分支最新提交；相对第 83 章基线前进 [91 个提交](https://github.com/vllm-project/vllm/compare/c3cee35ab85ccd1b9f2fb618927d4aa93183dd61...3319c629a148c8f7ce088445911d9db4119af134)。P2P client/session/manager、tiering manager/metrics 与直接测试文件 blob 未变化。
- 课程位置：`P2P load timeout → deferred release → debt attribution → per-peer admission → hysteresis escalation → deterministic Golden`。
- 新覆盖文件与符号：
  - `tiering/base.py::TransferJob/JobResult.deferred_release`。
  - `p2p/session/client.py::_InboundLoadState/LoadResult/_abort_load/collect_results/close`。
  - `p2p/session/session.py::P2PSession.poll/close/abort_loads`。
  - `p2p/manager.py::_sessions/_data_plane_faults/_retained/_poll_once`。
  - `tiering/manager.py::_DeferredRelease/_complete_promotion/_complete_deferred_releases`，`tiering/metrics.py` deferred gauge/hold histogram。
  - `test_tiering_offloading.py`、`p2p/test_manager.py`、`p2p/test_sessions.py` 的 deferred-release、AbortAck timeout 与 exact-once 测试。
- 新确认不变量：
  1. 当前 `ClientRole` 知道 `peer_id/kv_request_id/round_seq`，但 `_poll_once` 构造 `JobResult` 时只保留 `job_id/success/Event`；consumer debt 在进入通用 tiering 层时失去 peer provenance。
  2. per-peer attribution 必须使用 `(peer_id, session_generation)`，否则重连产生 ABA；不可变 provenance 不应持有可变 `P2PSession` 引用。
  3. `sum(peer_debt.chunks) == held_chunks` 与 allocator 容量守恒必须同时成立；找不到 charge、集合不一致或负数均应 fail-stop。
  4. peer-local gate 必须叠加 global reserve；一次 admission 的检查与 chunk reservation 需要同一线性化点。
  5. entry 与 exit 使用不同水位，并要求 dwell/连续良好窗口；reset/disconnect 只能索取证据，不能授权 free。
  6. controller action 以单调 revision 幂等发出；慢动作锁外执行，旧 revision 回报不能覆盖新状态。
- 具体演算：16 chunks × 64 KiB、reserve 2块。A 两次 timeout 累积5块/320 KiB debt，free从10降到4，A进入 `STOP_PROMOTION`；B 1块请求仍满足 `requested+reserve<=free`，继续 admission。若 aggregate free低于reserve，再触发全局stop。
- 测试事实：main测试证明timeout后请求只失败一次、key立即MISS、chunk保持held，AbortAck/session close后才恰好释放一次；fake monotonic clock已用于单peer timeout测试。未覆盖双peer attribution、session-generation ABA、hysteresis、revision action、global+peer联合守恒和controller restart。
- 建议 Golden：fake clock + ordered actions；每步比较规范化 snapshot，验证物理/归因双守恒、no-evidence-no-release、旧代ack不关新债、exact-once、健康peer隔离和exit+dwell。
- 当前实现边界：main没有 `QuarantineCause`、per-peer debt map、hysteresis controller或对应Golden；本文控制器是从当前安全不变量推导的建议设计。Issue #63602 的GPU/故障记录是实验事实，不是main实现。
- 新知识债：session generation authority与持久化；protected/evictable guaranteed headroom；peer metrics label基数；controller crash recovery；backend no-old-writer certificate；NIXL/UCX late-WRITE、重连ABA与多peer压力测试。
- 下一章：**Guaranteed Headroom 怎样计算——Protected Keys、Evictable Set 与 Concurrent Promotion Admission。**

## 第十二次七章知识图谱回顾（第 78–84 章）

- 第 78–80 章把 mirror generation、rank receipt 与 unknown transfer 收敛为可压缩但不可丢证据的 quarantine ledger。
- 第 81–82 章把 backend revoke/reset certificate 接到 release intent 与 allocator CAS，明确 witness、intent、physical release 三个状态。
- 第 83–84 章量化 age×bytes/closure debt，再补 per-peer provenance、peer-local admission、global guard、hysteresis 与 deterministic oracle。
- 当前闭合链：`writer generation → terminal quorum → unknown quarantine → scoped revoke → allocator CAS → debt budget → peer isolation`。
- 路线调整：下一组先补 guaranteed headroom/protected eviction，再进入 backend fence 与跨进程恢复 Golden，保证 controller 的输入和恢复语义都可验证。

## 第 85 章课程账本增量

- 日期：2026-11-13
- 章节：**Guaranteed Headroom：Protected HITs 与 Concurrent Promotion Admission**
- 源码基线：[`c07d58dc`](https://github.com/vllm-project/vllm/commit/c07d58dc82d75f7d1a947b3264b460384ec3e18d)，为研究时默认分支最新提交；相对第 84 章基线前进 [91 个提交](https://github.com/vllm-project/vllm/compare/3319c629a148c8f7ce088445911d9db4119af134...c07d58dc82d75f7d1a947b3264b460384ec3e18d)。直接相关代码语义未改变；开放 [PR #63551](https://github.com/vllm-project/vllm/pull/63551) 尚未合入。
- 课程位置：`per-peer debt gate → primary HIT promise → protected evictable set → atomic promotion reservation → MISS/recompute`。
- 新覆盖文件与符号：
  - `vllm/v1/core/sched/scheduler.py::Scheduler.schedule/get_num_new_matched_tokens/update_state_after_alloc`。
  - `offloading_connector.py::OffloadingConnector.get_num_new_matched_tokens` 与 `offloading/scheduler.py::get_num_new_matched_tokens/update_state_after_alloc/build_connector_meta` 的 step-scoped manager region。
  - `tiering/manager.py::lookup/_initiate_promotion/on_schedule_end`。
  - `cpu/manager.py::prepare_load/complete_load/_prepare_store/_get_num_free_chunks/get_stats`。
  - `cpu/policies/base.py::ChunkStatus/CachePolicy.evict`、`cpu/policies/lru.py::evict/mark_evictable/mark_non_evictable`。
  - `test_manager.py::test_lru_batch_eviction_failure_is_atomic/test_evictable_cache_chunk_count`；PR #63551 的 `test_step_hit_protection.py` 仅作候选回归证据。
- 新确认不变量：
  1. primary lookup 返回 `HIT` 不等于 chunk 已 pin；main 在稍后的 `prepare_load` 才执行 `ref_cnt: 0→1`。
  2. step-scoped lock 阻止外部线程插入 eviction，却不能阻止同一临界区内后续 promotion 驱逐先前报告的 HIT。
  3. `_num_evictable_cache_chunks` 是必要条件的 O(1) 快速筛选；充分条件必须由 policy 在完整 protected union 上原子选择 victims。
  4. `H_guaranteed = |F| + |E \ (P_input ∪ P_step)| - A`；`W/R/Q` 已不在 `F/E`，不可重复扣减。
  5. 最强 admission certificate 是锁内实际返回的 victim/chunk reservation，而不是脱离 allocator 的瞬时 headroom 数字。
  6. 容量不足的安全语义是 promotion 返回失败、lookup 降级 `MISS` 并重算，不能牺牲已向 Scheduler 承诺的 HIT。
- 具体演算：6 chunks × 64 KiB；`E={A,B,C,D}`、`R={E}`、`W={F}`、无 free。当前 step 已报告 `A,B` 为 primary HIT，故 `P_step={A,B}`。两个 promotion `X,Y` 的 nominal headroom 是4，guaranteed headroom只有2，只能原子驱逐 `C,D`；第三个 promotion必须MISS/recompute。
- 测试事实：main 的 LRU 原子失败测试证明保护3/4 keys时无法驱逐2个且状态不变；evictable-count测试覆盖store、并发load、complete、eviction、failed store与reset。main未覆盖“primary HIT→secondary promotion→prepare_load”同一步顺序。PR #63551 新增保护最老HIT、全idle均被HIT时退化MISS、schedule end释放保护三条候选测试，但未合入。
- 当前实现边界：main已有step lock、ref-count pin、protected-input eviction、atomic failure和promotion allocation failure→MISS；没有step-level reported-HIT set或`extra_protected` API。PR #63551 是候选实现，不能当作当前代码事实。
- 新知识债：候选修复的异常路径/finally清理；reset与allocation generation fencing；ARC、多secondary、多request和batch fairness；protected-set大小/扫描成本；quarantine release如何原子加入guaranteed set；真实内存压力Golden。
- 下一章：**Backend Fence 如何把 Quarantine 容量重新并入 Guaranteed Headroom——Release Witness、Generation Fence 与 Recovery Golden。**


## 第 86 章课程账本增量

- 日期：2026-11-14
- 章节：**Backend Fence 后怎样恢复 Headroom：Release Witness、Generation Fence 与 Recovery Golden**
- 源码基线：[`555ae7d1`](https://github.com/vllm-project/vllm/commit/555ae7d1d1989dbf21abb6cee96d8f2cf810ff74)，为研究时默认分支最新提交；相对第 85 章基线前进 [103 个提交](https://github.com/vllm-project/vllm/compare/c07d58dc82d75f7d1a947b3264b460384ec3e18d...555ae7d1d1989dbf21abb6cee96d8f2cf810ff74)。直接相关 tiering/P2P 文件未改变；已合入 PR #63779/#64256 是 deferred-release 机制的历史证据，PR #63551 仍未合入。
- 课程位置：`P2P timeout → failed promotion → deferred release/Q → peer closure witness → primary free list/F → Guaranteed Headroom → next admission`。
- 新覆盖文件与符号：
  - `tiering/p2p/session/client.py::_InboundLoadState/LoadResult/_abort_load/abort_loads/on_transfer_done/on_abort_ack/collect_results/close`。
  - `tiering/manager.py::_DeferredRelease/_complete_promotion/_process_finished_jobs/_complete_deferred_releases`。
  - `CPUPrimaryTierOffloadingManager.defer_write_release/release_deferred_write/reset_cache`。
  - `test_tiering_offloading.py` 的 held-until-event、fresh-chunk restore、partial failure、reset drain 测试；`p2p/test_manager.py::test_timed_out_load_holds_chunks_until_abort_ack`。
- 新确认不变量：
  1. timeout/逻辑 MISS、writer closure、allocator capacity effect 是三个不同边界；只有最后一项能增加 Guaranteed Headroom。
  2. 当前 Event 是 in-process release witness：transport/session线程 set，manager poll 线程消费；free-list mutation不在transport线程执行。
  3. deferred key从policy删除但chunk保持write-pending，既不free也不evictable；同key重建必须获得fresh chunk。
  4. `release_deferred_write` 的 `held.remove → pending-- → free.append` 是当前容量重入点；重复release在held set处失败，不能静默双重append。
  5. AbortAck、TransferDone与session close能关闭当前session的writer；Event不携带durable backend/session/allocation generation，不能独立支撑进程重启后的ABA-safe replay。
  6. 跨恢复的最小充分机制是scoped `NO_OLD_WRITER` witness + allocation-generation/nonce校验 + idempotent allocator CAS；CAS成功才允许 `Q→F`。
- 具体演算：6 chunks ×64 KiB；`E={A,B}`、`P_step={A}`、`Q={C,D}`、`W={E}`、`F={F}`，初始 `H_g=2`。job 41超时后C/D仍在Q；完整Event被manager消费后两块进入F，`H_g=4`。跨崩溃协议下，stale generation 11 witness不得释放generation 12同地址allocation；partial scope只释放allocator独立建模的subcharge。
- 测试事实：main测试证明2-key failure后MISS/held=2/free减2，重复poll不释放，Event后held/pending归零且free恢复；fresh restore不复用held ID；3-key partial failure只hold两个失败项；4-chunk P2P集成测试中PD timeout后held=1且free不增，注入AbortAck后free精确加1。
- Recovery Golden：fake allocator在`WITNESS_DURABLE/CAS_APPLIED/RELEASED_DURABLE`边界逐点崩溃并重放；oracle检查capacity守恒、free ID唯一、stale/duplicate witness不增free、partial scope仍held。当前main没有这组跨restart测试。
- 当前实现边界：main已有进程内Event gate、AbortAck timeout→disconnect、session close release、deferred gauge/hold histogram与reset drain断言；没有durable release witness、generation-fenced allocator CAS、applied-intent查询或recovery ledger。
- 新知识债：backend `NO_OLD_WRITER` 正式契约与issuer authority；multi-rank/subcharge粒度；WAL/fsync与compaction；真实NIXL/UCX late-WRITE、address ABA、restart fault injection；Recovery Golden落地。
- 下一章：**Capacity Revision 怎样防止释放后被双重预订——Waiter Queue、Lost Wakeup 与 Fair Retry Golden。**


## 第 87 章课程账本增量

- 日期：2026-11-15
- 章节：**Primary Tier 满了为何直接 MISS：Capacity Revision、Lost Wakeup 与公平重试**
- 源码基线：[`a16bfee1`](https://github.com/vllm-project/vllm/commit/a16bfee11b92f1809628a8bd1f4bd70cdcb9b576)，为研究时默认分支最新提交；相对第 86 章基线前进 [46 个提交](https://github.com/vllm-project/vllm/compare/555ae7d1d1989dbf21abb6cee96d8f2cf810ff74...a16bfee11b92f1809628a8bd1f4bd70cdcb9b576)。直接相关 CPU/tiering/offloading Scheduler 文件未变化；已合入 PR #63779/#64256 只作 deferred-release 历史证据。
- 课程位置：`deferred release → free-list re-entry → secondary HIT → primary real reservation → MISS/recompute → optional revisioned retry`。
- 新覆盖文件与符号：
  - `offloading/scheduler.py::OffloadingConnectorScheduler._acquire_step/_release_step/get_num_new_matched_tokens/_maximal_prefix_lookup/build_connector_meta`。
  - `tiering/manager.py::TieringOffloadingManager.lookup/_initiate_promotion/_complete_deferred_releases` 与 `CPUPrimaryTierOffloadingManager.release_deferred_write`。
  - `cpu/manager.py::CPUOffloadingManager._get_num_free_chunks/_prepare_store/_allocate_chunks/_free_chunk`。
  - `test_manager.py::test_lru_batch_eviction_failure_is_atomic/TestARCPolicy.test_batch_eviction_failure_is_atomic`；`test_tiering_offloading.py::test_deferred_release_misses_but_holds_chunks_until_released`。
- 新确认不变量：
  1. main 没有 capacity waiter；primary promotion allocation 失败直接变为 `MISS`，所以不存在已承诺的 wakeup。
  2. capacity observation 不是 ownership；同进程唯一提交点是 manager lock 内完整 victim-set 与具体 chunk-id reservation。
  3. release 只增加 pool 供给，不定向唤醒或赋予公平次序；下一次成功的 `free_list.pop` 才确定 consumer。
  4. 未来等待协议必须 observe–subscribe–recheck revision，wake 后重新 reserve；revision 不可替代 allocator ownership。
  5. FIFO 保证与 slot 利用率冲突；任何 bypass 都要 bounded/aged，并覆盖 abort、already-reserved 与 retry 幂等。
- 具体演算：4 chunks ×64 KiB，A read-pinned、B evictable、C deferred-held、D write-pending。X 需要2块时 `free=0, evictable=1`，整次 promotion 返回 `None` 且不部分驱逐 B；C release 后 Y 需要1块并在锁内 pop C，随后 Z 不可再次取得 C。X 没有 waiter，已走重算。
- 测试事实：LRU/ARC 原子失败测试证明 victim 不足时 cache state 不部分变化；deferred-release 测试证明 Event 前 free 不增、重复 poll 不释放、Event 后 free 精确恢复。main 未专门覆盖 primary-full secondary HIT→MISS、两个 contender、lost wakeup、waiter cancellation 或 fairness，因为相应等待机制不存在。
- 当前实现边界：step-scoped `threading.Lock` 只提供进程内串行化；跨进程 crash recovery 仍需第 86 章的 generation-fenced allocator CAS。Capacity Revision、waiter queue 与 Fair Retry Golden 是基于现有不变量的建议，不是代码事实或已合入计划。
- 新知识债：allocation-failure attribution；recompute token/FLOP/P99 成本；wait-vs-recompute 阈值；promotion-full 专项回归与 race test；ticket cancel、bounded bypass、跨进程 revision authority 和 crash recovery。
- 下一章：**Promotion MISS 到底有多贵——Allocation-failure Attribution、Recompute Cost 与 Wait-or-Recompute Golden。**


## 第 88 章课程账本增量

- 日期：2026-11-16
- 章节：**Promotion MISS 到底重算多少：Token Debt 与 Wait-or-Recompute Golden**
- 源码基线：[`1bf414e9`](https://github.com/vllm-project/vllm/commit/1bf414e97acf7563297726531f702cdbea6b2921)，为研究时默认分支最新提交；相对第 87 章基线前进 [27 个提交](https://github.com/vllm-project/vllm/compare/a16bfee11b92f1809628a8bd1f4bd70cdcb9b576...1bf414e97acf7563297726531f702cdbea6b2921)。直接分析的 CPU/tiering/offloading/core Scheduler 与 metrics 文件没有语义变化；开放 PR #60128/#67052 均未合入。
- 课程位置：`secondary HIT → primary allocation failure → first MISS → actual boundary → Scheduler num_new_tokens → multi-step recompute debt → wait-or-recompute Golden`。
- 新覆盖文件与符号：
  - `offloading_connector.py::OffloadingConnector.get_num_new_matched_tokens/_max_loadable_tokens`。
  - `offloading/scheduler.py::OffloadingConnectorScheduler.get_num_new_matched_tokens/_lookup_complete_chunks/_maximal_prefix_lookup`。
  - `tiering/manager.py::TieringOffloadingManager.lookup/_initiate_promotion`。
  - `cpu/manager.py::CPUOffloadingManager._prepare_store/_allocate_chunks`；`tiering/metrics.py::on_promotion_allocation_failure/_observe_promotion_latency`。
  - `vllm/v1/core/sched/scheduler.py::Scheduler.schedule` 的 local/external boundary 合并、`num_new_tokens` 与 budget clipping。
  - `test_metrics.py::test_tiering_metrics_tracker_records_promotion_allocation_failures`、`test_tiering_offloading.py::test_partial_lookup`、`test_scheduler.py::test_scheduler_reports_allocation_failure`。
- 新确认不变量：
  1. allocation failure 发生在 promotion `TransferJob` 创建前，没有 copy、job latency 或失败 key 的 primary slot；`kv_load_failure_policy` 不参与。
  2. `_maximal_prefix_lookup` 在首个 `MISS` 停止，失败点后的 secondary keys 不再推进 resume boundary；Core 把实际 boundary 后缀变成普通 prefill work。
  3. failure counter 是 attempt count，不含 request/group/chunk position、actual boundary 或后续 scheduled tokens；promotion latency histogram也看不到无 job 的失败。
  4. 精确债务为 `ΔN = oracle_boundary - actual_boundary`；actual `num_new_tokens` 还包含即使全命中也必须计算的尾 token，二者不能混同。
  5. 反事实扫描必须无副作用；继续正常 lookup会启动更多 promotion并污染容量。没有 oracle 时只能报告 actual recompute与上界。
  6. wait-or-recompute阈值必须比较请求完成时间与GPU竞争外部性，并按模型、硬件、prompt、并发和tier分桶校准。
- 具体演算：`tokens_per_chunk=4`、21-token request；local prefix 4 token，后两块 primary HIT到 boundary 12；token 12–15 的 secondary HIT因 primary full变成MISS，token 16–19虽在secondary也未继续扫描。actual `num_new_tokens=21-12=9`，oracle full hit只需1 token，故allocation-failure debt为8 token；若step token budget=4，代价跨至少3个step。
- 测试事实：metrics tracker测试只证明一次hook导出counter=1；partial lookup测试证明5 keys中只存前3时连续hit为3；connector scheduler allocation测试证明4-token store offer失败在运行/完成step各计一次。三者没有串成promotion-full→MISS→Core recompute Golden，也未验证无job/无latency sample与输出parity。
- PR/实验边界：开放 PR #60128 提议FS tier lazy primary allocation并给出性能实验；开放 PR #67052 提议promotion落地后的outcome指标。二者都不是当前main事实，也不提供allocation-failure反事实token debt。
- 新知识债：side-effect-free `peek` 语义/成本/一致性；attribution trace schema与守恒；cause-tagged token/GPU-time；双请求race、跨step Golden与输出parity；wait threshold实验矩阵；PR #60128/#67052最终状态/API漂移。
- 下一章：**反事实 Prefix 怎样测而不改变现实——Side-effect-free Peek、Attribution Trace 与 Cost Golden。**

## 第 89 章课程账本增量

- 日期：2026-11-17
- 章节：**反事实 Prefix 怎样测而不改变现实：Side-effect-free Peek 与 Attribution Trace**
- 源码基线：[`3ea7fcdc`](https://github.com/vllm-project/vllm/commit/3ea7fcdc98380289bb496de0ffff24a2746c9c77)，为研究时默认分支最新提交；相对第 88 章基线前进 [116 个提交](https://github.com/vllm-project/vllm/compare/1bf414e97acf7563297726531f702cdbea6b2921...3ea7fcdc98380289bb496de0ffff24a2746c9c77)。`tiering/manager.py`、`tiering/async_lookup.py` 与 connector 入口未改变；[`33ca7f41`](https://github.com/vllm-project/vllm/commit/33ca7f415b23346a8601ac6dc46297dafcfd9f64) 新增 `async_init` readiness gate，形成独立的 `OFFLOADING_DISABLED` 归因原因，但没有增加 peek。
- 课程位置：`actual boundary → normal lookup side effects → isolated async peek → lower/upper observed boundary → cause-tagged cross-step token charge`。
- 新覆盖文件与符号：
  - `vllm/v1/kv_offload/base.py::OffloadKey/ReqContext/LookupResult/OffloadingManager.lookup`。
  - `tiering/manager.py::TieringOffloadingManager.lookup/_initiate_promotion`。
  - `tiering/async_lookup.py::LookupState/LookupPhase/AsyncLookupManager.lookup/flush/drain_results/cleanup/_worker`。
  - `tiering/fs/manager.py::FsAsyncLookupManager.batch_lookup/FileSystemTierManager.lookup/on_schedule_end/on_request_finished`。
  - `offloading/scheduler.py::_maximal_prefix_lookup/get_num_new_matched_tokens` 与 Core `Scheduler.schedule` 的 boundary/token interval。
  - `test_async_lookup.py` 的 phase、dedup、shared cleanup、stale generation、iterator failure；`test_tiering_offloading.py::test_partial_lookup`。
- 新确认不变量：
  1. normal manager lookup 是 ownership-producing 操作，不是 observational query；secondary HIT 可分配 primary slot、触发 eviction/promotion、pending job 与指标。
  2. existence probe 也有 request-owned async lifecycle；直接调用 FS lookup 会污染正常 `LookupState/_req_keys`，直接同步调用 backend probe会阻塞 scheduler。
  3. counterfactual verdict 至少为 `PRESENT/ABSENT/UNKNOWN`；backend error 在 production 可 fail-closed 为 MISS，在 cost attribution 中必须保留 unknown interval。
  4. observer 不得改变 allocator、policy、jobs、normal metrics、request scheduling 或 SchedulerOutput；结果只用于诊断，不能授予 KV ownership。
  5. 精确跨 step charge 为 scheduled interval 与 `[actual_boundary, observed_boundary)` 的交集；unknown suffix 只能输出 debt lower/upper bound。
  6. request id 只进入有界 trace，不进入 Prometheus label；聚合维度保持低基数。
- 具体演算：21-token request、4 tokens/chunk，actual boundary=12；peek 得到 K3/K4=`PRESENT/PRESENT` 时 observed boundary=20，三步 `[12,16),[16,20),[20,21)` 分别 charge 4/4/0，总 debt=8。若 K4=`UNKNOWN`，只能报告 `debt∈[4,8]`。
- 测试事实：现有 async lookup 测试证明 phase lifecycle、same-key dedup、shared request cleanup、stale result fencing，以及 iterator failure→MISS 的 production 语义；partial lookup 测试只证明连续 prefix。main 没有 peek purity、tri-state interval、cross-step cost conservation 或 observer-noninterference Golden。
- PR/实验边界：开放 [PR #60128](https://github.com/vllm-project/vllm/pull/60128) 与 [PR #67052](https://github.com/vllm-project/vllm/pull/67052) 截至 2026-11-17 均未合入；前者改变 lazy primary allocation，后者观测 promotion 落地后的 outcome，均不提供 allocation-failure counterfactual peek。
- 新知识债：跨 tier consistency/revision、observer sampling/QPS budget、trace codec/TTL、abort/late-result closing、P2P/FS race、GPU-time join与真机 overhead。
- 下一章：**从 Token Debt 到 GPU Time——Cause-tagged Step Interval、Padding 分摊与 Cost Conservation Golden。**

## 第 90 章课程账本增量

- 日期：2026-11-18
- 章节：**Token Debt 不能直接乘毫秒：共享 Batch 的 Padding 与 GPU Time 守恒**
- 源码基线：[`a2915755`](https://github.com/vllm-project/vllm/commit/a2915755bf1dcaf80623e36d079713bfb190c1e7)，为研究时默认分支最新提交；相对第 89 章基线前进 [91 个提交](https://github.com/vllm-project/vllm/compare/3ea7fcdc98380289bb496de0ffff24a2746c9c77...a2915755bf1dcaf80623e36d079713bfb190c1e7)。Scheduler、ModelRunner、CUDA Graph dispatch 与 timing collector 生产路径没有语义变化；最新 reload 参数修复与本章无关。
- 课程位置：`cause-tagged step interval → Scheduler logical tokens → CUDA Graph padding → batch GPU Event → conservation ledger → paired replay`。
- 新覆盖文件与符号：
  - `vllm/v1/engine/core.py::EngineCore.step`。
  - `vllm/v1/core/sched/output.py::SchedulerOutput.num_scheduled_tokens/total_num_scheduled_tokens` 与 `scheduler.py::Scheduler.schedule/_update_after_schedule/update_from_output`。
  - `vllm/v1/worker/gpu/input_batch.py::InputBuffers/InputBatch`，`model_runner.py::GPUModelRunner.execute_model/prepare_inputs/dispatch_cg_and_sync_dp`。
  - `cudagraph_utils.py::BatchExecutionDescriptor/CUDAGraphManager.dispatch/make_cudagraph_stats`，`dp_utils.py::DPSyncState`。
  - `async_utils.py::StepTimingCollector/StepTimingSample`，`spec_decode/adaptive_verification.py::batches_to_profile/set_initial_cost_curves`。
  - `test_cudagraph_manager.py`、`test_gpu_model_runner_v2.py`、`test_adaptive_verification.py` 的 padding、DP dummy、cost-curve 与 compact-batch 测试。
- 新确认不变量：
  1. logical work `L = sum(SchedulerOutput.num_scheduled_tokens.values())`；它只覆盖真实 request，不包含 graph/DP padding。
  2. execution shape `P = BatchExecutionDescriptor.num_tokens >= L`；padding 改变 buffer/graph shape，但不推进 request 的 computed token。
  3. `StepTimingSample.forward_ms` 是共享 batch 的 GPU Event 时间，当前 schema 没有 request/cause identity。
  4. `InputBatch.num_scheduled_tokens` 在 adaptive verification 下可为 upper bound；归因必须使用实际 compact 后 token 数或标记样本不完整。
  5. `cause + padding + residual == T_batch` 可作为诊断守恒 Golden；执行位置线性分摊不是边际因果估计。
  6. 真正的 `marginal_gpu_time` 需要 paired replay 固定其余 request、context、rank 与 graph policy，并显式处理 graph bucket cliff。
- 具体演算：5 个 uniform decode 请求各3 token，`L=15`；现有 CUDA Graph 测试证明 FULL graph descriptor 可为 `P=18`、6 padded requests。若A的cause debt为2 token、演算用 `T=0.90 ms`，则独立padding bucket为0.15 ms、cause diagnostic account为0.10 ms、residual为0.65 ms，严格守恒；0.10 ms不等于修复后的可节省时间。
- 测试事实：main测试覆盖5×3 uniform decode的15→18 FULL padding、非uniform 15→16 PIECEWISE padding、DP dummy shape、prompt-tail graph bound、profile sample进入cost curve以及compact batch token守恒。没有测试per-request/per-cause GPU time、padding独立分摊、cause overlap、DP多rank event聚合或shape-preserving paired replay。
- PR边界：开放 [PR #62960](https://github.com/vllm-project/vllm/pull/62960) 提议把adaptive-verification单一成本曲线拆成token/context/slot等因素并处理graph cliff；截至本章仍未合入，不能当作main事实。
- 新知识债：稳定step-id/timing join；cause冲突优先级；DP/PP event聚合；MoE/context/request-slot非线性；paired replay harness；真机event overhead与bucket cliff；PR #62960最终状态/API漂移。
- 下一章：**Cost Conservation Golden 怎样做成真——Paired Replay、Graph Bucket Cliff 与 Multi-rank Timing Join。**



## 第 91 章课程账本增量

- 日期：2026-11-19
- 章节：**Cost Conservation Golden 的 Join 契约：Graph Bucket 与多 Rank Timing**
- 源码基线：[`79897d9f`](https://github.com/vllm-project/vllm/commit/79897d9f47cfe9727749a79253c5b220e71acb39)，为研究时默认分支最新提交；相对第 90 章基线前进 [118 个提交](https://github.com/vllm-project/vllm/compare/a2915755bf1dcaf80623e36d079713bfb190c1e7...79897d9f47cfe9727749a79253c5b220e71acb39)。直接分析的 Scheduler output、GPU ModelRunner、CUDA Graph dispatch、DP sync 与 timing collector 文件没有语义变化；最新 CPU CI 自动分片提交与本题无关。
- 课程位置：`cause-tagged interval → SchedulerOutput logical work → worker compaction → DP/graph descriptor → GPU Event → fail-closed join → paired replay`。
- 新覆盖文件与符号：
  - `vllm/entrypoints/llm.py::LLM.generate`、`entrypoints/common/offline.py::_run_engine`、`v1/engine/llm_engine.py::LLMEngine.step` 与 `v1/engine/core.py::EngineCore.step`。
  - `v1/core/sched/output.py::SchedulerOutput` 与其 `num_scheduled_tokens/total_num_scheduled_tokens/iteration_details`。
  - `v1/worker/gpu/model_runner.py::GPUModelRunner.execute_model/profile_adaptive_verification`。
  - `v1/worker/gpu/dp_utils.py::sync_cudagraph_and_dp_padding/dispatch_cg_and_sync_dp/DPSyncState`。
  - `v1/worker/gpu/cudagraph_utils.py::BatchExecutionDescriptor/CudaGraphManager.dispatch`。
  - `v1/worker/gpu/async_utils.py::StepTimingCollector/StepTimingEvents/StepTimingSample` 与 `spec_decode/adaptive_verification.py::batches_to_profile/set_initial_cost_curves`。
  - `test_cudagraph_manager.py::test_uniform_decode_pads_up_to_full_graph`、`test_gpu_dp_utils.py::test_skip_drafts_requires_all_ranks/test_dispatch_dp1_returns_no_sync`、`test_adaptive_verification.py::test_profiled_batches_seed_cost_curves_via_consumer/test_compact_batch_preserves_totals_and_bounds/test_tp_ranks_agree_on_batch_layout`。
- 新确认不变量：
  1. main 能独立产生 logical work、actual/graph-padded execution shape 与 warmup GPU Event sample，但三者没有共同的稳定 step/rank identity。
  2. `StepTimingCollector` 只在 `collect()` 内激活；当前用途是 adaptive-verification 启动期 profiling，不是每个线上 step 的审计日志。
  3. DP coordination 使用 `[7, dp_size]`、`torch.int32`、CPU tensor 协调 token/mode/uniform/max-query/ubatch/request/skip-drafts；它达成 shape/control-flow agreement，不产生 per-rank timing quorum。
  4. `BatchExecutionDescriptor` 是离散 graphability 状态；logical/actual/padded token 即使数值相等也不能省略 descriptor identity。
  5. 没有 timing sample 的 step 必须标记 evidence incomplete，不能按0ms入账；generation、attempt或live-rank membership不一致时也必须 fail-closed。
  6. 守恒 Golden 检查同一 closed record 内 cause+padding+residual；因果 Golden 需要 paired replay。若 descriptor 改变，必须单列 `GRAPH_BUCKET_TRANSITION`。
  7. 对同步 DP，per-rank Event 用于定位 straggler；以 live-rank max 作为服务延迟是设计推断，不是 main 已实现聚合规则。设备时间总和与关键路径最大值语义不同。
- 具体演算：现有测试证明5个uniform decode请求×3 tokens产生 `L=15`，FULL descriptor为18 tokens/6 requests。另设DP rank0/1的mixed logical tokens为15/9，协调元数据取max=15并共同选择PIECEWISE 16；本地Event若为0.80/0.92ms，提议的同步关键路径候选为0.92ms，但main没有把两条Event与Scheduler step、rank membership和descriptor join。
- 测试事实：graph测试验证15→18 FULL和15→16 PIECEWISE；DP测试以本地4 tokens、对端8 tokens验证skip-drafts必须全rank同意，单rank无sync；adaptive测试用8/1024及1536/2048/4096 synthetic samples验证cost curves，并验证`[3,3,40]` compact总数与行边界。没有测试把SchedulerOutput、descriptor、rank和Event串成端到端Cost Golden。
- PR/实验边界：开放 [PR #62960](https://github.com/vllm-project/vllm/pull/62960) 提议拆分token/context/slot曲线、恢复capture-limit graph cliff并给出paired benchmark；截至2026-11-19仍未合入，不能当作main接口事实。
- 新建议（非main事实）：`StepCostKey=(engine_generation,scheduler_step,dp_rank,pp_rank,attempt)`；Schedule/Execute/Timing三阶段记录；只有预期phase/rank齐全才close，常态只导出低基数join指标，抽样保留bounded trace。
- 新知识债：跨进程wire schema；FT live-rank revision；PP stage timing；bounded collector/TTL/Event异步回收；paired replay fixture；RNG/KV/context/MoE/co-batch/rank/graph policy冻结；真机bucket cliff与event overhead；PR #62960最终状态。
- 下一章：**Paired Replay Fixture 怎样冻结反事实——Co-batch、Context、RNG、Rank 与 Graph Policy。**

## 第十三次七章知识图谱回顾（第 85–91 章）

- 第 85–87 章从 protected HIT、guaranteed headroom 推到 backend fence 后的 capacity re-entry，再确认 primary full 时 main 直接 MISS、没有 waiter ownership。
- 第 88–89 章把 MISS 变成反事实 prefix boundary 与跨 step token debt，并用 side-effect-free tri-state peek 隔离观测与 ownership。
- 第 90–91 章把 logical work、padded shape、batch Event 分账，再指出跨进程、多 rank 的 identity/quorum 是 Cost Golden 的前置条件。
- 当前闭合链：`capacity authority → promotion outcome → counterfactual boundary → conserved token interval → graph/DP execution shape → joinable timing evidence`。
- 路线调整：下一组先完成 paired replay 的冻结与输出等价 Golden，再补 PP/MoE timing 和低开销线上采样，避免把诊断分摊误当因果优化收益。

## 第 92 章课程账本增量

- 日期：2026-11-20
- 章节：**Paired Replay Fixture——冻结 Token Path 与 Exact Batch**
- 源码基线：[`07e4d6b9`](https://github.com/vllm-project/vllm/commit/07e4d6b957f70075b132b7e0c05c649dcbd0d4b7)，为研究时默认分支最新提交；相对第 91 章基线前进 [120 个提交](https://github.com/vllm-project/vllm/compare/79897d9f47cfe9727749a79253c5b220e71acb39...07e4d6b957f70075b132b7e0c05c649dcbd0d4b7)。本文直接分析的 Trace Replay、forward benchmark、sampling 与对应测试文件在该区间无变化；最新提交是 torch.compile 测试 CI 状态清理，与本题无关。
- 课程位置：`fail-closed timing join → freeze counterfactual input → paired replay fixture → output/state equivalence Golden`。
- 前置依赖：第 90 章的 logical/actual/padded work 分账；第 91 章的 generation/step/rank/attempt join、graph descriptor 与 per-rank timing 语义。
- 新覆盖文件与符号：
  - `vllm/sampling_params.py::SamplingParams.trace_decode_token_ids`。
  - `vllm/v1/engine/input_processor.py::InputProcessor._validate_params/_normalize_trace_replay_params` 与 `EngineCoreRequest` 跨进程承载。
  - `vllm/v1/worker/gpu/sample/trace_replay.py::TraceReplayState/add_request/apply_staged_writes`，`sample/sampler.py::Sampler.__call__`。
  - `vllm/benchmarks/forward/shapes.py::BenchRequest/BenchCase`、`batch.py::BenchBatch/build_batch`、`capture.py::ForwardBench`、`main.py::run_case`。
  - `model_runner.py::GPUModelRunner._dummy_run/profile_adaptive_verification` 与 `spec_decode/adaptive_verification.py::batches_to_profile/set_initial_cost_curves`，用来划清 synthetic shape profiling 与真实 paired fixture 的边界。
  - `test_gpu_trace_replay.py`、`test_forward_cli.py`、`test_batch_invariance.py` 的 trace slot/step、exact batch/block、graph determinism 与 co-batch 数值不变量。
- 新确认不变量：
  1. Trace Replay 先保留当前 logits 的真实采样语义，再覆盖 sampled token，并为 forced token 计算真实 logprob；它冻结 token path，不冻结 co-batch、KV、rank 或 graph route。
  2. `TraceReplayState.trace_token_ids` 为 `[max_num_reqs,max_model_len] int32` UVA-backed staged tensor，`trace_len` 为 `[max_num_reqs] int32`；request slot 是复用单元，必须随 slot mapping/version 校验。
  3. forward benchmark 的 `BenchBatch` 固定 request 顺序、query/KV 长度、token ids、spec tokens 与不重叠 block ranges；one-shot graph 只重放同一 exact batch，并在每次 replay 前恢复 mutable state views。
  4. forward benchmark 绕过真实 Scheduler 并排除 CPU step overhead；它可隔离 device forward/sampling/drafter，不能单独证明 admission/prefix/scheduling 策略收益。
  5. `_dummy_run` 与 adaptive-verification cost curve 是 synthetic shape profiling，不携带真实 request/co-batch/KV identity，不能替代 paired replay。
  6. paired delta 只有在 logical request、mutable KV/state、execution topology/live ranks 与 graph descriptor 四层 manifest 全部一致时才可归因；任何 mismatch/evidence incomplete 都必须 fail-closed。
  7. 固定 seed 不能抵抗控制流分支导致的 RNG 消耗变化，也不能冻结 context/topology；完整 device snapshot 虽强但会增加复制、显存和 graph/address 污染，较合理折中是结构化 manifest 加最小 mutated-state snapshot。
- 具体演算：`mix=16,2*1@65`、`seed=7`、`kv_len_jitter=0` 产生一个16-token prefill和两个1-token decode，后两者各有64个已计算 context，总 scheduled tokens 为18。B/C trace 为 `[101,102]`/`[201,202]`；baseline/candidate 必须共享 request 顺序、token、KV block/content、routing、live ranks 与 graph descriptor，才可计算 `ΔT_i=T_candidate(i)-T_base(i)`。
- 测试事实：Trace Replay 测试验证两请求不同 prompt length 的逐 step forced token、trace 结束/空 trace不改写以及 `idx_mapping`；forward测试验证186 scheduled tokens、block不重叠、block不足报错、jitter可重复、graph/eager一致；batch-invariance测试验证同请求独跑与随机 co-batch 的 token/logprob模式。没有测试把真实 `SchedulerOutput`、KV内容、trace/RNG、live ranks和serving graph policy锁成同一端到端 fixture。
- 事实/推断边界：当前 main 没有 `PairedReplayFixture` 类型或统一 manifest API；四层 manifest、AB/BA顺序、最小KV/state snapshot和fail-closed mismatch均为基于现有能力与缺口的设计推断，不是已合入计划。
- 新知识债：真实 SchedulerOutput capture/replay wire schema；KV/Mamba/stateful cache digest与最小snapshot；MoE routing与spec draft state；FT live-rank revision；PP stage timing；fixture租约、超时与Event安全回收；capture/restore污染测量。
- 下一章：**Paired Replay Golden 的等价判定——Token、Logprob、KV/State Digest 与 Fail-closed Mismatch。**

## 第 93 章课程账本增量

- 日期：2026-11-21
- 章节：**Paired Replay Golden——Token、Logprob 与 KV/State Digest**
- 源码基线：[`2f170a0f`](https://github.com/vllm-project/vllm/commit/2f170a0fed20fd84dfcf6da2a3a8188a32f67e4e)，为研究时默认分支最新提交；相对第 92 章基线前进 [118 个提交](https://github.com/vllm-project/vllm/compare/07e4d6b957f70075b132b7e0c05c649dcbd0d4b7...2f170a0fed20fd84dfcf6da2a3a8188a32f67e4e)。本文直接分析的 Trace Replay、Sampler/logprob、AsyncOutput、batch-invariance 与 KV 写入测试文件在该区间无变化；最新 DSv4.1 draft model MoE flag 修复与本题无关。
- 课程位置：`paired fixture → token/logprob observable → logical KV/state digest → fail-closed equivalence → paired timing transaction`。
- 前置依赖：第 91 章的 identity/rank/timing join；第 92 章的 token path、exact batch、KV/context 与 graph policy 冻结。
- 新覆盖文件与符号：
  - `sample/sampler.py::Sampler.__call__`、`sample/logprob.py::compute_topk_scores/LogprobsTensors` 与 `sample/output.py::SamplerOutput`。
  - `async_utils.py::AsyncOutput.__init__/get_output`、`outputs.py::ModelRunnerOutput/LogprobsLists`。
  - `scheduler.py::Scheduler.update_from_output`、`engine/logprobs.py::LogprobsProcessor.update_from_output/_update_sample_logprobs`。
  - `triton_reshape_and_cache_flash.py::triton_reshape_and_cache_flash` 与 `tests/kernels/attention/test_cache.py`。
  - `test_gpu_trace_replay.py`、`test_logprobs.py::test_trace_replay_with_spec_decode`、`test_batch_invariance.py::test_logprobs_bitwise_batch_invariance_bs1_vs_bsN`。
- 新确认不变量：
  1. Trace Replay 在正常 sampling 后覆盖 token，再用未修改的 logits 为 forced token 计算 score/rank；selected token 位于 logprob row 第一列。
  2. `LogprobsTensors` 的 score 是 FP32，token IDs/selected rank 与变长请求边界必须随 request/step 一起提交；静态 buffer 尾部不能进入 Host Golden。
  3. 物理 block/slot、free/padding 区域与 allocator 顺序不是状态语义身份；KV digest 必须按 layer/request/logical token/K|V canonicalize，并纳入 dtype 与量化解释元数据。
  4. batch-invariant 支持配置可要求 logprob bitwise equal；其它配置的容差必须来自预声明 error budget，不能事后套用 spec/non-spec 测试阈值。
  5. digest 必须在 write completion fence 后、buffer reuse 前采集，并绑定 engine generation、step、rank、state schema；缺 rank 或缺 adapter 都是 `EVIDENCE_INCOMPLETE`。
  6. 只有配置证据、exact token、数值输出与 logical live state 全部相等，paired timing 才可接受；token-only 相同不能排除 logits 漂移或潜伏 state corruption。
- 具体演算：A/B prompt 长度 5/8，trace `[100,101]`/`[200,201]`，step 1 必须输出 `[[101],[201]] int64`；`logprobs=2` 时每行宽 3。8 KV heads、head size 128、BF16 的一个新 token 每层 K+V 逻辑载荷为 4096 bytes，两请求为 8192 bytes/层；不同物理 slot 应归并到相同 logical ordering 后再 digest。
- 测试事实：Trace Replay 单测覆盖逐 step overwrite、空/结束 trace、idx mapping 与 slot reuse；Qwen3-0.6B spec/non-spec E2E 对三条 32-token trace 断言 token exact，并以 `rel_tol=5e-2, abs_tol=2.5e-1` 比较 forced-token logprob；batch-invariance 对 32 prompts、16 outputs、`logprobs=5` 用 `torch.equal` 验证 bitwise；KV tests 覆盖 NHD/HND、auto/FP8 和 slots `[0,5,16,31]` 的目标/未触碰区域。没有测试把真实 SchedulerOutput、输出 Golden 与 canonical live-state digest 串成跨层 oracle。
- PR/规划边界：已合入 [PR #46701](https://github.com/vllm-project/vllm/pull/46701) 是 Trace Replay 历史来源；[Issue #27433](https://github.com/vllm-project/vllm/issues/27433) 持续跟踪 batch invariance。统一 Golden、digest adapter 与 mismatch taxonomy 是本文建议，不是当前 main API 或已确认计划。
- 新知识债：Golden wire/schema；canonical digest kernel；量化/Mamba/encoder/spec adapter；rank quorum；corruption/collision/version Golden；validation overhead、stream/event fence 与 graph pollution；数值 error-budget 校准。
- 下一章：**Paired Replay 的测量事务——AB/BA 顺序、Warmup、Validation Pass 与 Timing 污染隔离。**



## 第 94 章课程账本增量

- 日期：2026-11-22
- 章节：**Paired Replay 测量事务——AB/BA、Warmup 与 Timing 隔离**
- 源码基线：[`8c17e469`](https://github.com/vllm-project/vllm/commit/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1)，为研究时默认分支最新提交；相对第 93 章基线前进 [25 个提交](https://github.com/vllm-project/vllm/compare/2f170a0fed20fd84dfcf6da2a3a8188a32f67e4e...8c17e4692a7cf393e3d1dacf6404fa4d48d993a1)。本文直接分析的 `vllm/benchmarks/forward` 与 `tests/benchmarks/test_forward_cli.py` 在该区间无变化；最新 SM120 小矩阵 GEMM 优化与本题无关。
- 课程位置：`frozen fixture → untimed Golden → per-variant warmup → AB/BA paired Event → rank critical path → evidence commit`。
- 前置依赖：第 92 章的 exact batch/最小 mutable-state snapshot；第 93 章的 token、logprob 与 canonical logical KV/state Golden。
- 新覆盖文件与符号：
  - `vllm/benchmarks/forward/main.py::main/run_case`。
  - `batch.py::BenchBatch/build_batch`。
  - `capture.py::ForwardBench.run/_forward/_capture_and_time/_warmup/_time/_compare/check_sampled`。
  - `profile.py::profile_graph/summarize`。
  - `tests/benchmarks/test_forward_cli.py::test_bench_forward/test_bench_forward_drafter/test_bench_forward_pipeline`。
  - 已合入 [PR #66483](https://github.com/vllm-project/vllm/pull/66483)，作为 sampler 进入 timing scope 与 100-replay 验证的历史证据。
- 新确认不变量：
  1. 当前 exact-batch CLI 的两次 `execute_model` 分别用于 eager warmup 与 capture；capture 前另做 eager repeat/reference，capture 后验证 hidden graph/eager、determinism、finite。
  2. 每次 graph replay 内先 restore 显式 `state_views`，多 rank 再 rendezvous，然后才记录 start Event；restore duration、rank skew 和 Host launch gap 不进入 `latency_us`。
  3. restore 时间在 Event 外不等于无污染：同 stream copy 仍可能改变 cache/带宽热态，A/B 的 restore schema、字节数和顺序必须一致。
  4. `_warmup` 至少运行 `max(iters, floor(1s/per_replay))` 次，并以 CPU-group MAX 对齐 count；`_time` 默认产生 20×5=100 个 Event 样本。
  5. 多 rank 当前对每个同 index sample执行 device-group MAX，再计算统计；paired 服务指标必须先按同一 replay identity 收敛 rank critical path，再做 `B-A`。
  6. profiler 在 timing 后运行，不污染已提交的 Event；当前 hidden/sampler局部检查仍不等价于第 93 章的完整 request/token/logprob/KV-state Golden。
  7. 当前 main 没有双 graph AB/BA harness。建议事务 `Capture → Validate → Warm → Measure → Commit` 是设计推断；任一 Golden、rank、generation、graph descriptor 或 restore schema mismatch 均 fail closed。
- 具体演算：`mix=16,2*1@65`、`kv_len_jitter=0` 产生3 requests/18 scheduled tokens；5个 sample block、每块20次。顺序交替 AB/BA，对同 pair 先取 live-rank关键路径，再计算 `δ_i=T_B(i)-T_A(i)`；保存 raw pair/order/rank/manifest，而非只相减两个总体 median。
- 测试事实：主 CLI 测试用 decode/prefill/mix、`iters=3,samples=2` 断言 latency非零、finite、graph deterministic、sampler token合法与profile产物；drafter测试覆盖 MTP/EAGLE3/DSpark/DFlash 与 timing scope；PP=2测试验证每rank 8样本及stage timeline median。没有测试创建 A/B 两张 graph、执行 AB/BA、把完整 Golden 放在 untimed pass，或证明 validation kernel 不在 Event 区间。
- 事实/建议边界：`sample_spread_pct > 0.5` 是当前代码的 warning，不是跨模型/硬件的正确性阈值；`PairRecord`、完整 manifest、paired delta distribution 与状态枚举（PASS/NO_EQUIVALENCE/EVIDENCE_INCOMPLETE/GRAPH_BUCKET_TRANSITION）均为本文建议，不是已合入 API 或已确认计划。
- 新知识债：双 graph地址/allocator隔离；restore copy的cache污染；validation→warmup fence；Golden digest adapter/collision；动态频率与外部tenant；PP stage overlap/bubble；异步NCCL error；弹性rank revision；raw evidence保存与统计校准。
- 下一章：**PP Paired Timing——Stage Overlap、Bubble 与 Critical-path Golden。**

## 第 95 章课程账本增量

- 日期：2026-11-23
- 章节：**PP Paired Timing——Stage Timeline、Bubble 与 Microbatch Critical Path**
- 源码基线：[`edccd1e3`](https://github.com/vllm-project/vllm/commit/edccd1e39ede897504babb9a50aa8bba26089bbb)，为研究时默认分支最新提交；相对第 94 章基线前进 [18 个提交](https://github.com/vllm-project/vllm/compare/8c17e4692a7cf393e3d1dacf6404fa4d48d993a1...edccd1e39ede897504babb9a50aa8bba26089bbb)。直接分析的 `vllm/benchmarks/forward/*` 与 `tests/benchmarks/test_forward_cli.py` 在该区间未变化；最新 recipe/model提交与本题无关。
- 课程位置：`exact BenchBatch → PP stage eager reference → reset/stage graph → P2P microbatch stream → correlated GPU timeline → first/last critical path → paired evidence（待下章）`。
- 前置依赖：第 92 章的 exact batch/state snapshot；第 93 章的 request-level Golden；第 94 章的 AB/BA、untimed validation 与 paired device timing事务。
- 新覆盖文件与符号：
  - `docs/benchmarking/cli.md` 的 exact-batch/steady-state PP forward定位。
  - `main.py::_make_engine_args/run_case/main` 的 `ForwardPipelineExecutor` 与 `PipelineBench` 选择。
  - `pipeline.py::ForwardPipelineExecutor`、`PipelineClock.__init__/timestamp`、`PipelineBench.run/_prepare_stage/_restore/_capture_stage/_stream`。
  - `capture.py::ForwardBench._make_forward` 的 last-stage sampling 与 non-last-stage auxiliary hidden relay。
  - `test_forward_cli.py::test_bench_forward_pipeline`；已合入 [PR #63616](https://github.com/vllm-project/vllm/pull/63616)。
- 新确认不变量：
  1. PP benchmark不使用普通 `ForwardBench._time` 的 rank-local Event MAX；每个 stage捕获独立 graph，再以真实 recv/graph/send串流相同 microbatch。
  2. `ForwardPipelineExecutor.execute_model` 故意报错；benchmark由每个 external-launcher进程中的 `PipelineBench` 直接驱动 runner。
  3. local start/end Event只圈 stage graph，不圈 reset/recv/send；full traversal由 first-stage earliest start 到 last-stage latest end形成，因此包含暴露的中间 transfer/wait/bubble。
  4. 跨设备 Event不可直接相减；`PipelineClock` 用 CPU ping-pong offset、Host/GPU anchor和前后线性插值映射到 rank-0 monotonic clock，并保存 uncertainty。
  5. 每个 DP replica先取其 first/last TP ranks 的 `max(end)-min(start)`，再对 replica取 MAX；这是服务 critical path，不是 stage sum或local bottleneck。
  6. `margin=4*PP`，总流转数为 `iters*samples+2*margin`；按相同 microbatch索引裁两端，排除 fill/drain。
  7. stage compute `E[s,m]-S[s,m]`、inter-stage gap `S[s,m]-E[s-1,m]`、same-stage bubble `S[s,m]-E[s,m-1]` 与 full traversal/throughput interval是不同证据。
  8. 小负 gap可能来自 clock uncertainty，不能静默 clamp；A/B差值与 uncertainty同量级时，当前证据不足以归因。
  9. stage-local eager equality是必要证据，但不替代 token/logprob/logical KV-state的 request-level Golden。
- 具体演算：PP=2、`prefill=8*128`、`iters=4`、`samples=2`；1024 scheduled tokens，`margin=8`，每 stage实际流过24个 microbatch、保留中间8个。示例 stage0 `100→160 µs`、stage1 `175→245 µs`，compute为60/70 µs、gap为15 µs、full traversal为145 µs；既不是130 µs的stage sum，也不是70 µs的local max。
- 测试事实：2-GPU CLI测试断言 PP rank 0/1、仅末 stage采样、finite、所有 stage output相对 eager的 relative RMS=0、profile含 NCCL、每 rank 8个样本，并从 first/last timeline重算 median。PR #63616的4节点×4 GB200历史验证覆盖PP2/PP4与8192 query tokens，报告100个测量 microbatch、bench/serving差异≤0.35%、clock uncertainty约0.18～0.21 ms；这不是当前CI的普适保证。
- 设计建议边界：`PairKey=(fixture_digest, graph_descriptor, live_rank_revision, dp_replica, microbatch_id, variant, order)`、stage gap/bubble派生表与 `PairEvidence` commit均为本文建议，不是当前 main API。
- 新知识债：显式 microbatch/pair identity；cross-node clock drift与uncertainty gate；PP>2、PP+TP/DP/EP topology Golden；request-level Golden；P2P timeout/partial-rank故障；A/B graph地址、run order和raw timeline持久化。
- 下一章：**PP PairEvidence——把 microbatch identity、clock calibration、stage timeline、Golden 与 abort reason提交为同一证据事务。**

## 第 96 章课程账本增量

- 日期：2026-11-24
- 章节：**PP PairEvidence——Microbatch、Clock Calibration 与 Abort 的证据事务**
- 源码基线：[`66e8914f`](https://github.com/vllm-project/vllm/commit/66e8914fc93c1b49f27fda3da33b6f1126d37a37)，为研究时默认分支最新提交；相对第 95 章基线前进 [69 个提交](https://github.com/vllm-project/vllm/compare/edccd1e39ede897504babb9a50aa8bba26089bbb...66e8914fc93c1b49f27fda3da33b6f1126d37a37)。直接分析的 `pipeline.py`、`capture.py`、`main.py` 与 `test_forward_cli.py` 未变化；benchmarking 文档新增内容与本题无关，最新 HiSparse page reclaim 修复也不改变 PP benchmark。
- 课程位置：`exact BenchBatch/state snapshot → PP eager/capture/stream → correlated raw timeline → Golden/rank/calibration join → terminal PairEvidence → partial-rank reconciliation（待下章）`。
- 前置依赖：第 92 章的 exact batch；第 93 章的 token/logprob/KV-state Golden；第 94 章的 AB/BA事务；第 95 章的 PP critical path 与 clock uncertainty。
- 新覆盖文件与符号：
  - `vllm/benchmarks/forward/pipeline.py::PipelineClock::{__init__,timestamp}`、`PipelineBench::{run,_prepare_stage,_capture_stage,_restore,_stream}`。
  - `capture.py::_compare/check_sampled/write_input_ids`。
  - `main.py::run_case/main` 的 `BenchBatch` ownership、两次 result gather 与最终 JSON 写入。
  - `tests/benchmarks/test_forward_cli.py::test_bench_forward_pipeline`；历史合入 [PR #63616](https://github.com/vllm-project/vllm/pull/63616)。
- 新确认不变量：
  1. 当前 `pipeline_timeline` 只保存 stage、dp_rank、start/end arrays 与合成 uncertainty；microbatch identity 隐含在所有 rank 同步推进的数组位置。
  2. `latency_us.samples_us` 已裁掉 margin，而 raw timeline 保留全部 `count+2*margin` 项；steady index 0 对应 raw ordinal `margin`，不能跨这两个坐标系直接连接。
  3. `PipelineClock` 以最小 RTT CPU ping-pong、Host-bracketed GPU anchor 与前后线性插值建立共同时间轴；当前没有保存 trial/offset/anchor width 的版本化 transcript。
  4. `graph_vs_eager`、`pipeline_vs_eager`、`finite`、sampler/drafter check 是结果字段，不是统一 accept gate；CLI 可能写出带 mismatch/false 的 JSON。
  5. `_stream()` 内 timeline gather 与 `main()` 的 rank-result gather 职责不同：前者构造每个 rank 可重算的 aggregate latency，后者把 rank-local evidence 写入 `ranks[]`。
  6. Event 只圈 stage graph；first→last critical path 包含暴露的 transfer/wait，但 `next_start-prev_end` 不是纯通信时间。
  7. 任一 rank 异常会使 collective/CLI 失败，当前没有 per-case `ABORTED` record；最终 `output_json` 只在所有 case 成功后写入。
  8. 建议的 PairEvidence 必须绑定 fixture/config/topology revision、raw ordinal、attempt/variant/order、calibration、expected ranks、raw events、Golden 和 terminal state；缺失或 mismatch 不得进入 paired 统计。
- 具体演算：PP=2、`prefill=8*128`、`iters=4`、`samples=2`，每个 microbatch 1024 scheduled tokens，margin=8，两个 stage 各保存 24 对 Event 并保留 raw ordinal 8～15。示例 A ordinal 10 为 stage0 `100→160 µs`、stage1 `175→245 µs`，critical path 145 µs；B 为 134 µs，delta=-11 µs。若 Golden、fixture、topology 或 clock evidence 不一致，delta 必须拒绝；gap 也只能解释为 transfer+wait+误差的合成。
- 测试事实：2-GPU 测试验证 PP rank 0/1、仅末 stage sampling、finite、每 rank 8 个样本、pipeline/eager relative RMS=0，并从 raw first/last arrays 和 margin 重算 median。没有测试覆盖 rank 在第 k 个 microbatch 退出、timeout abort record、duplicate/missing ordinal、Golden mismatch 阻止 timing、AB/BA pair、PP>2+TP/DP quorum 或 atomic per-case commit。
- 事实/建议边界：当前 main 没有 `PairEvidence` 类型、calibration transcript、topology revision 或 terminal taxonomy；`PREPARED/CAPTURED/VALIDATED/MEASURED/SEALED/ABORTED` 与 join key 均为本文建议，不是已合入接口或确认计划。
- 新知识债：版本化 PairEvidence wire/schema；comparator/error-budget manifest；request-level Golden；calibration digest；rank/topology revision；collective timeout owner；atomic per-case record；bounded raw-event retention；PP>2 与跨节点故障注入。
- 下一章：**PP Partial-rank Failure——Collective Timeout、Topology Revision 与 PairEvidence 的 Fail-closed Reconciliation。**

## 第 97 章课程账本增量

- 日期：2026-11-25
- 章节：**PP Partial-rank Failure——Timeout、Topology Revision 与证据收敛**
- 源码基线：[`b3bad87e`](https://github.com/vllm-project/vllm/commit/b3bad87eb137c6d2fedda152ff2d3e3df3a32952)，为研究时默认分支最新提交；相对第 96 章基线前进 [95 个提交](https://github.com/vllm-project/vllm/compare/66e8914fc93c1b49f27fda3da33b6f1126d37a37...b3bad87eb137c6d2fedda152ff2d3e3df3a32952)。直接研究的 `pipeline.py`、`main.py`、`test_forward_cli.py`、`ParallelConfig`、`GroupCoordinator` 与 timeout helper 在该区间无语义变化；最新 CuTeDSL GEMM epilogue store提交与本题无关。
- 课程位置：`PairEvidence → partial-rank failure → device/CPU timeout → fixed topology revision → rank terminal reconciliation → AttemptFinal persistence（待下章）`。
- 前置依赖：第 95 章的 PP critical path；第 96 章的 microbatch identity、clock calibration、Golden 与 terminal PairEvidence。
- 新覆盖文件与符号：
  - `vllm/benchmarks/forward/pipeline.py::PipelineClock::{__init__,timestamp}`、`PipelineBench::{run,_prepare_stage,_capture_stage,_stream}` 的 CPU clock、barrier、device P2P 与 timeline gather failure domains。
  - `vllm/benchmarks/forward/main.py::{run_case,main}` 的 cleanup、rank-result gather、内存 `results` 与最终整文件 `json.dump` 边界。
  - `vllm/config/parallel.py::ParallelConfig::{distributed_timeout_seconds,cpu_distributed_timeout_seconds,effective_cpu_distributed_timeout}`。
  - `vllm/distributed/parallel_state.py::GroupCoordinator` 与 `vllm/distributed/utils.py::{get_distributed_timeout_or_none,get_cpu_distributed_timeout_or_none,cpu_all_reduce_}`。
  - `tests/benchmarks/test_forward_cli.py::test_bench_forward_pipeline`、`tests/distributed/test_cpu_all_reduce.py::test_cpu_all_reduce_timeout`；历史合入 PR [#63616](https://github.com/vllm-project/vllm/pull/63616)、[#45159](https://github.com/vllm-project/vllm/pull/45159)、[#42968](https://github.com/vllm-project/vllm/pull/42968)、[#63016](https://github.com/vllm-project/vllm/pull/63016)。
- 新确认不变量：
  1. PP rank持有独占模型 stage；partial failure后不能缩小membership续跑同一case，除非重新建立完整模型fixture，而那已经是新实验。
  2. `_stream()` 同时依赖 device P2P与CPU barrier/clock/gather；两个timeout分别约束局部等待，但都不是per-case terminal owner。
  3. timeout只证明观察者未按时得到完成，不证明peer device work已停止；旧graph/state属于completion unknown。
  4. rank-local `COMPLETE`不等于case完成；只有同一attempt/topology revision的expected ranks全部 `COMPLETE`才允许seal latency。
  5. 未完成后置 `PipelineClock`/gather的CUDA Event没有共同时间轴；不能用已有前缀样本计算median。
  6. rank restart会改变process-group、clock anchor、graph/address generation；即使global rank相同也必须新建attempt并从ordinal 0完整重跑。
  7. rank 0可以聚合成功结果，但不能作为唯一故障owner；reconciliation必须位于不依赖故障collective的外部harness/sideband。
  8. `ABORTED`必须保存expected/observed ranks、首因、派生timeout、last progress与partial evidence refs；统计字段缺省，不能填0/NaN。
- 具体演算：PP=2、`prefill=8*128`、1024 scheduled tokens/microbatch、`iters=4,samples=2,margin=8`，计划24个raw ordinal。rank 1在ordinal 10接收后graph失败，rank 0可能在ordinal 11的`isend.wait()`超时；两者未完成后置clock/gather，故0～10的Event也不能形成前缀median。owner封存rank1 `FAILED`、rank0 `TIMED_OUT`，case=`ABORTED`；restart后attempt+1完整重跑24次。
- 测试事实：2-GPU pipeline测试只覆盖成功路径，并以`subprocess.run(timeout=600)`限制整条测试命令；CPU all-reduce测试只证明1秒p2p wait在3秒内抛错。没有ordinal级stage故障、device P2P/clock/gather分点timeout、rank 0失败、首因保留、missing-rank synthesis、stale output fence或restart-generation Golden。
- 事实/建议边界：当前main没有`RankTerminal/AttemptFinal/topology_revision`或外部reconciler；rank-local immutable terminal、synthesized `MISSING`、三层deadline关系、atomic case final与full-rerun policy均为本文建议，不是已合入API。
- 新知识债：terminal wire/schema；独立sideband；atomic per-case commit；首因与cleanup error chain；device completion containment；stale output fencing；PP>2+TP/DP故障矩阵；fault injection；跨节点timeout校准。
- 下一章：**PP AttemptFinal 的持久化——Rank-local Terminal、Atomic Case Commit 与 Crash Replay。**

## 第 98 章课程账本增量

- 日期：2026-11-26
- 章节：**PP AttemptFinal——原子 Case Commit 与 Crash Replay**
- 源码基线：[`ed686cce`](https://github.com/vllm-project/vllm/commit/ed686ccec527b48de4c8a67927184933886f062a)，为研究时默认分支最新提交；相对第 97 章基线前进 [82 个提交](https://github.com/vllm-project/vllm/compare/b3bad87eb137c6d2fedda152ff2d3e3df3a32952...ed686ccec527b48de4c8a67927184933886f062a)。直接研究的 `main.py`、`pipeline.py` 与 `test_forward_cli.py` 未发生语义变化；最新 HiSparse/NIXL host KV 修复与本题无关。
- 课程位置：`rank-local terminal → external reconciliation → AttemptFinal → atomic per-case record → crash replay → rebuildable aggregate → sideband mailbox（待下章）`。
- 前置依赖：第 92 章的 exact batch/state snapshot；第 93 章的 request-level Golden；第 94 章的 AB/BA transaction；第 95 章的 PP critical path；第 96 章的 PairEvidence；第 97 章的 partial-rank fail-closed reconciliation。
- 新覆盖文件与符号：
  - `vllm/benchmarks/forward/main.py::run_case` 的 `bench.run`、fixture check、`finally` cleanup 与 primary/cleanup exception 链。
  - `main.py::main` 的内存 `results`、CPU-group `all_gather_object`、rank-0 row synthesis 与最终 whole-file `open(..., "w") + json.dump`。
  - `vllm/benchmarks/forward/pipeline.py::PipelineBench.run/_stream` 的 monkey-patch restore、capture/stream/profile 与无 durable terminal 边界。
  - `tests/benchmarks/test_forward_cli.py::test_bench_forward_pipeline`；历史合入 [PR #63616](https://github.com/vllm-project/vllm/pull/63616)。
- 新确认不变量：
  1. 当前 `output_json` 是所有 case 全成功后的聚合快照，不是 per-case transaction log；最终 open 前 crash 会保留 stale old file，dump 中 crash 可留下 truncated JSON。
  2. rank-local `COMPLETE`、rank-0 `results.append`、result gather 与 `json.dump` 开始都不是 durable commit；建议的线性化点是特定 attempt identity 的 canonical `AttemptFinal` 原子发布并达到约定 durability。
  3. `RankTerminal` 必须不可变并保存 `first_cause`；cleanup error 只能作为派生错误，不能因 Python `finally` 再抛异常而替换首因。
  4. `AttemptFinal` identity 至少绑定 experiment/case/attempt/topology revision；同 global rank restart 不等价于同 process-group/graph generation。
  5. 只有同 attempt/revision 的全部 expected ranks 为 `COMPLETE` 才能 `SEALED`；任一 `FAILED/TIMED_OUT/MISSING` 均为 `ABORTED`，且 latency 字段缺省。
  6. per-case record 同 identity+同 digest 是幂等 duplicate；同 identity+不同 digest 是 conflict，必须 quarantine/fail closed，不能 last-writer-wins。
  7. 已发布 final 永不原地重开；late terminal 只作为证据，retry 必须 attempt+1，并完整重跑所有 raw ordinal。
  8. 推荐写入序列为 canonical serialize→same-dir temp→flush/file fsync→atomic publish→parent-dir fsync；rename 的原子可见性不等于断电 durability。
  9. crash 在 temp durable 前、temp fsync 后 rename 前、rename 后 dir fsync 前、final 后 aggregate 前具有不同恢复语义；最后一种只需重建 aggregate，不重跑 kernel。
  10. aggregate JSON 是 derived view；其丢失、stale 或重建不改变 immutable per-case finals 的结论。
- 具体演算：PP=2，case A=`prefill=8*128`，1024 scheduled tokens/microbatch，`iters=4,samples=2,margin=8`，每 stage 流过 24 个 raw ordinal。A/attempt0 两 rank 均 `COMPLETE` 并 `SEALED`；case B=`decode=8*1@512`，rank1 ordinal10 `FAILED`、rank0 `TIMED_OUT`，故 B/attempt0=`ABORTED`、无 median。若 final 发布后 aggregate 前 crash，restart 直接恢复 A/B finals；B retry 使用 attempt1/new topology revision，完整重跑 24 次，不拼 attempt0 前缀。
- 测试事实：2-GPU pipeline CLI 测试验证 subprocess 成功、单 row、PP ranks `[0,1]`、finite、last-stage sampler、NCCL profile、每 rank 8 样本，并从 first/last timeline 重算 median；只覆盖全成功 snapshot。没有 stale-output、primary+cleanup double failure、rank-local terminal、missing rank、duplicate/conflict、各 write/fsync/rename crash point、aggregate replay 或 retry-generation fence。
- 事实/建议边界：当前代码没有 `RankTerminal`、`AttemptFinal`、canonical digest、per-case atomic writer、CAS/manifest 或 replay scanner；文中的 schema、状态、线性化点与写入协议均为基于当前失败语义的设计建议，不是已合入 API 或确认计划。
- 七篇知识图谱回顾（第 92–98 章）：`exact fixture → request Golden → AB/BA timing transaction → PP stage critical path → PairEvidence → partial-rank fail-closed reconciliation → durable AttemptFinal`。后续路线调整为 sideband terminal transport→直接 fault/crash matrix→跨节点 clock/timeout 校准。
- 新知识债：terminal wire/schema；sideband mailbox owner/认证/backpressure；missing-rank synthesis；CAS/manifest；目标文件系统断电 durability；raw evidence retention；PP>2+TP/DP/EP 故障矩阵；device completion containment；跨节点 fault injection。
- 下一章：**PP AttemptFinal 的侧带传输——不依赖故障 collective 的 RankTerminal Mailbox 与 Missing-rank Synthesis。**

## 第 99 章课程账本增量

- 日期：2026-11-27
- 章节：**PP RankTerminal Sideband——Mailbox 与 Missing-rank Synthesis**
- 源码基线：[`3aad861c`](https://github.com/vllm-project/vllm/commit/3aad861c8dcd5101b865bb846615a5f9425b426d)，为研究时默认分支最新提交；相对第 98 章基线前进 [76 个提交](https://github.com/vllm-project/vllm/compare/ed686ccec527b48de4c8a67927184933886f062a...3aad861c8dcd5101b865bb846615a5f9425b426d)。直接研究的 forward benchmark、multiprocess executor 与相关测试在区间内没有语义变化；最新 renderer、QSA、NIXL 变更与本题无关。
- 课程位置：`rank-local result → failure-independent sideband → RankTerminal slots → missing-rank synthesis → AttemptFinal → fault matrix（待下章）`。
- 前置依赖：第 97 章的 partial-rank fail-closed reconciliation；第 98 章的不可变 AttemptFinal、原子 per-case commit 与 crash replay。
- 新覆盖文件与符号：
  - `vllm/entrypoints/cli/benchmark/forward.py::BenchmarkForwardSubcommand`：公开 `vllm bench forward` 入口。
  - `vllm/benchmarks/forward/main.py::{_setup_env,_make_engine_args,run_case,main}`：关闭 V1 multiprocessing、external launcher、per-rank result、CPU-group gather 与 output JSON。
  - `vllm/benchmarks/forward/pipeline.py::{ForwardPipelineExecutor.collective_rpc,PipelineClock,PipelineBench.run/_stream}`：local RPC、CPU collective、clock calibration 与 PP stream。
  - `vllm/v1/executor/multiproc_executor.py::{start_worker_monitor,WorkerProc.make_worker_process,monitor_death_pipe}`：MessageQueue、proc sentinel、death pipe 与 failure callback。
  - `tests/benchmarks/test_forward_cli.py::test_bench_forward_pipeline` 与 `tests/v1/executor/test_executor.py`：成功 PP timeline、shutdown deadline、response MQ failure 对齐。
- 新确认不变量：
  1. CPU backend 不等于 failure-independent；`world.cpu_group` 与 PP data plane 共享 membership，缺一 rank 时不能作为权威故障 sideband。
  2. expected rank set 必须由 attempt 开始前的 `AttemptSpec` 固定；不能由实际到达的 terminal 反推 membership。
  3. rank-authored `COMPLETE/FAILED/TIMED_OUT` 与 observer-authored process exit、EOF、launcher timeout 是不同证据层。
  4. deadline 前无合法 terminal 的 expected slot 只能合成 `MISSING`；exit code 可作 observer evidence，但不能替 rank 编造 first cause。
  5. `MessageQueue` 传业务响应，`proc.sentinel` 观察 child death，`death pipe` 让 child 观察 parent death；三者方向、语义和所有权不同。
  6. terminal identity 至少绑定 experiment/case/attempt/topology revision/rank/expected-ranks digest；同 identity 同 digest 幂等，不同 digest 冲突。
  7. terminal 与 sentinel 到达有竞态；顺序不得改变最终 slot。AttemptFinal 发布后 late terminal 只作诊断，retry 使用新 attempt。
  8. sideband 不传 activation、CUDA Event 或逐 replay 样本，不进入 latency estimator；其目标是故障可判定性，不是性能优化。
- 具体演算：PP=4，`decode=8*1@512`，`iters=4,samples=2,margin=8`，每 rank 计划 24 个 ordinal。rank0 发布 TIMED_OUT、rank1 FAILED、rank3 COMPLETE；rank2 被 SIGKILL 且只留下 exit=-9 observer evidence。deadline 后 rank2 合成为 MISSING，AttemptFinal=ABORTED，无 median。
- 测试事实：2-GPU forward CLI 测试只覆盖全成功 gather/timeline；executor 测试覆盖 shutdown deadline 和显式 worker failure payload，但没有直接覆盖 monitor sentinel/failure callback、terminal/sentinel 乱序、missing synthesis、mailbox partition、coordinator replay 或混合 topology identity。
- 事实/建议边界：当前代码没有 `AttemptSpec/RankTerminal/RankTerminalMailbox` 或外部 reconciler；本文 schema、deadline synthesis 与 sideband ownership 是由现有 collective failure boundary 和 executor monitor 模式推导的建议协议，不是已合入 API 或确认计划。
- 新知识债：跨节点 terminal wire；mailbox coordinator durability/认证/backpressure；terminal/sentinel race；live-but-hung rank；fault injection；PP+TP/DP/EP rank identity。
- 下一章：**PP Fault Matrix——Calibration、P2P、Replay、Gather 与 Terminal Publish 的分点注入。**


## 第 100 章课程账本增量

- 日期：2026-11-28
- 章节：**PP Fault Matrix——五个注入点如何收敛到唯一 AttemptFinal**
- 源码基线：[`e5515106`](https://github.com/vllm-project/vllm/commit/e5515106efc2cbdd51c84a5428062c6b5db90566)，为研究时默认分支最新提交；相对第 99 章基线前进 [77 个提交](https://github.com/vllm-project/vllm/compare/3aad861c8dcd5101b865bb846615a5f9425b426d...e5515106efc2cbdd51c84a5428062c6b5db90566)。直接研究的 forward benchmark、pipeline/CPU timeout 测试在该区间没有语义变化；最新 ROCm、kernel 与 CI 变更与本题无关。
- 课程位置：`failure-independent sideband → calibration/P2P/replay/gather/publish fault points → unique AttemptFinal → cross-node deadline budget（待下章）`。
- 前置依赖：第 96 章的 raw ordinal/clock/Golden PairEvidence；第 97 章的 partial-rank fail-closed；第 98 章的 durable AttemptFinal；第 99 章的 sideband mailbox 与 missing-rank synthesis。
- 新覆盖文件与符号：
  - `vllm/entrypoints/cli/benchmark/forward.py::BenchmarkForwardSubcommand.cmd` 的公开入口。
  - `vllm/benchmarks/forward/main.py::{run_case,main}` 的 BenchBatch/fixture cleanup、rank result gather 与 whole-file JSON 边界。
  - `vllm/benchmarks/forward/pipeline.py::PipelineClock::{__init__,timestamp}`、`PipelineBench::{run,_prepare_stage,_capture_stage,_restore,_stream}` 的五个 failure ownership 边界。
  - `vllm/config/parallel.py::ParallelConfig::{distributed_timeout_seconds,cpu_distributed_timeout_seconds,effective_cpu_distributed_timeout}` 与 `vllm/distributed/parallel_state.py::GroupCoordinator` 的 device/CPU group timeout 配置。
  - `vllm/distributed/utils.py::cpu_all_reduce_`、`tests/distributed/test_cpu_all_reduce.py::test_cpu_all_reduce_timeout`、`tests/v1/fault_tolerance/test_fault_tolerance_e2e.py::{_kill_worker_process,_wait_for_engines}`。
- 新确认不变量：
  1. fault matrix 按 calibration、P2P、replay、gather、durable publish 的所有权边界选点，不按异常名称穷举。
  2. 未完成后置 calibration 的 CUDA Event 没有共同时间轴；未完成 timeline gather 的 local arrays 不是 case latency；未完成 result gather 的 rank dict 不是 case final。
  3. `reset_graph.replay → irecv.wait → graph.replay → isend.wait → synchronize` 使真实 async device error 可能晚于根因暴露；terminal只能保存 first-observed boundary 与原始异常，不能凭 host stack断言 failing kernel。
  4. PP=2、`prefill=8*128`、`iters=4,samples=2,margin=8` 实际产生24个raw ordinal，只保留8～15；ordinal 10失败后0～9只能作partial evidence，禁止前缀median。
  5. terminal durable accept 是 publish 的线性化点：accept前进程消失且无terminal只能合成 `MISSING`；accept后的immutable `COMPLETE` 可在进程退出后继续参加all-expected-ranks判定。
  6. 建议 action 分层为 `raise`（exception/cleanup）、`sleep or skip`（timeout）、`os._exit`（missing）；illegal kernel/GPU reset/SIGKILL 属于独立破坏性integration tier。
  7. failed attempt 不生成latency；sideband承载terminal和evidence refs，不替代timeline/result payload gather。
  8. outer deadline必须大于backend collective deadline、sideband reconciliation和cleanup之和；当前CLI测试600秒subprocess timeout只是harness保险丝，不是per-case deadline。
- 测试事实：2-GPU pipeline测试只验证全成功路径、8个steady samples和raw Event重算median；CPU all-reduce timeout测试让peer五秒不参加并验证一秒wait在三秒内失败；DP/EP fault-tolerance测试有worker SIGKILL与DEAD/UNHEALTHY收敛，但没有PP raw ordinal和五点归因。当前没有可执行 `FaultPlan`、timeline/result gather缺员、async device fault、terminal publish前后或primary+cleanup双异常测试。
- 事实/建议边界：前四个注入边界来自当前代码；`FaultPlan`、`RankTerminal publish`、sideband reconciler、durable accept与预期final均为基于既有failure semantics的建议测试协议，不是已合入API或确认计划。
- 新知识债：可执行test-only FaultPlan；五点fault suite；真实device async fault containment；terminal/sentinel race；PP>2与TP/DP混合identity；跨节点timeout测量与budget。
- 下一章：**PP Deadline Budget——NCCL、Gloo、Launcher 与 Sideband 的跨节点超时层级。**

## 第 101 章课程账本增量

- 日期：2026-11-30
- 章节：**PP Deadline Budget——NCCL、Gloo、RPC 与 Launcher 如何排序**
- 源码基线：[`6d779a4f`](https://github.com/vllm-project/vllm/commit/6d779a4ff1f8d1e5dd4c7990bb8c314f40b9cba5)，为研究时默认分支最新提交；相对第 100 章基线前进 [34 个提交](https://github.com/vllm-project/vllm/compare/e5515106efc2cbdd51c84a5428062c6b5db90566...6d779a4ff1f8d1e5dd4c7990bb8c314f40b9cba5)。区间内 `vllm/config/parallel.py` 有 4 行变更、`tests/test_config.py` 有新增测试；本章按最新文件重新核对 timeout、executor、FT 与 benchmark 语义。
- 课程位置：`五点 fault matrix → inner failure detection → RPC propagation → recovery decision → launcher containment → deadline propagation（待下章）`。
- 前置依赖：第 97 章的 partial-rank fail-closed；第 98 章的 durable AttemptFinal；第 99 章的 failure-independent sideband；第 100 章的五个 fault ownership 边界。
- 新覆盖文件与符号：
  - `vllm/config/parallel.py::ParallelConfig::{distributed_timeout_seconds,cpu_distributed_timeout_seconds,effective_cpu_distributed_timeout}`。
  - `vllm/distributed/parallel_state.py::{_create_subgroups_split_group,GroupCoordinator.__init__,make_sibling_device_group}` 与 `vllm/distributed/utils.py::{get_distributed_timeout_or_none,get_cpu_distributed_timeout_or_none,cpu_all_reduce_,set_gloo_backend_timeout}`。
  - `vllm/v1/worker/gpu_worker.py::GPUWorker.init_device`、`vllm/v1/executor/multiproc_executor.py::{execute_model,sample_tokens,execute_dummy_batch,take_draft_token_ids,collective_rpc}`。
  - `vllm/config/fault_tolerance.py::FaultToleranceConfig.engine_recovery_timeout_sec`、`vllm/v1/fault_tolerance/engine_core_sentinel.py::{activate_cpu_group_timeouts,_query_mask}`。
  - `tests/distributed/test_cpu_all_reduce.py::test_cpu_all_reduce_timeout`、`tests/v1/executor/test_multiproc_executor.py::test_model_rpc_uses_execute_model_timeout`、`tests/test_config.py::test_dp_group_uses_configured_timeout_without_current_config`、`tests/v1/fault_tolerance/test_fault_tolerance_e2e.py`、`tests/benchmarks/test_forward_cli.py`；历史合入 [PR #45159](https://github.com/vllm-project/vllm/pull/45159)，开放提案 [PR #67293](https://github.com/vllm-project/vllm/pull/67293)。
- 新确认不变量：
  1. `distributed_timeout_seconds` 与 `cpu_distributed_timeout_seconds` 分别约束 device 与 CPU ProcessGroup；默认分别沿用 PyTorch NCCL 600 秒与 Gloo 1800 秒。
  2. FT 启动期 `effective_cpu_distributed_timeout` 暂为 `None`，steady state 后由 sentinel 更新既有 Gloo backend 与 coordinator cache；配置值不等于当下有效值。
  3. backend timeout 只证明观察者未按时得到完成，不证明 device work 已停止；RPC timeout 也不能重写首因。
  4. `MultiprocExecutor.collective_rpc` 为一次 RPC 建立 monotonic absolute deadline，各 response dequeue 只使用 remaining time，避免 worker 数乘以 timeout。
  5. `cpu_all_reduce_` 的显式 timeout 作用于每次 P2P wait；多 hop 总墙钟可能大于单个 timeout，不能与 shared RPC deadline 等同。
  6. 当前独立默认值可能形成 `recovery 120s < RPC 300s < NCCL 600s < Gloo 1800s` 的反序；正确预算需满足 `inner detect + publish + reconcile + cleanup reserve < outer containment`。
  7. 75 秒 fault-detection deadline 只来自特定 NIXL DP/EP E2E 测试的 `30 + 30 + 15 margin`，不是通用生产公式。
  8. launcher timeout 是最外层 containment fuse，不是 backend、per-case terminal 或 first-cause owner。
- 测试事实：CPU all-reduce 测试让 peer 睡 5 秒并要求 1 秒 wait 在 3 秒内失败；executor 测试把 env 设为 7 秒并验证 remaining timeout 与方法名异常；NIXL EP E2E 使用 30 秒 CPU timeout、75 秒 detection、20 秒 scale-down 与 120 秒 recovery guard；forward CLI 的 600 秒仅约束整条子进程命令。未覆盖各层同时临界到期、PP raw ordinal 与 FT 联合、startup→steady-state 切换失败、late response/stale device work 以及统一反序校验。
- 事实/建议边界：当前 main 已有独立 timeout 与 FT 激活生命周期，但没有统一 deadline propagation 或跨层偏序校验；PR #67293 仍为开放 warning 提案，不能当作已合入行为。本文的 strict owner ordering、cleanup reserve 与 first-cause terminal 字段属于基于代码和测试的设计推论。
- 新知识债：absolute deadline 的跨 API 传播；ProcessGroup 静态 timeout 与 per-call remaining budget 的桥接；publish/reconcile/cleanup reserve 实测；NCCL async error 后 device fence；PP+TP+DP/EP 联合故障；跨节点 P99.9 校准；反序配置的 warning/fail-fast 策略。
- 下一章：**PP Deadline Propagation——Absolute Deadline、Remaining Budget 与 Cleanup Reserve。**

## 第 102 章课程账本增量

- 日期：2026-12-01
- 章节：**PP Deadline Propagation，如何跨层传递剩余预算**
- 源码基线：[`08c86d27`](https://github.com/vllm-project/vllm/commit/08c86d27333cce0d8ac73c587e562394bf1ae0be)，研究时默认分支最新提交。
- 课程位置：第 101 章分层 timeout 顺序 → 每次阻塞扣减 remaining → evidence/cleanup reserve → device generation fence。
- 新覆盖符号：[`EngineCore.step/_wait_for_output`](https://github.com/vllm-project/vllm/blob/08c86d27333cce0d8ac73c587e562394bf1ae0be/vllm/v1/engine/core.py#L710-L754)、[`MultiprocExecutor.collective_rpc`](https://github.com/vllm-project/vllm/blob/08c86d27333cce0d8ac73c587e562394bf1ae0be/vllm/v1/executor/multiproc_executor.py#L431-L534)、[`FutureWrapper.result/poll`](https://github.com/vllm-project/vllm/blob/08c86d27333cce0d8ac73c587e562394bf1ae0be/vllm/v1/executor/multiproc_executor.py#L93-L147)、[`MessageQueue.dequeue/recv`](https://github.com/vllm-project/vllm/blob/08c86d27333cce0d8ac73c587e562394bf1ae0be/vllm/distributed/device_communicators/shm_broadcast.py#L1018-L1057)、[`cpu_all_reduce_`](https://github.com/vllm-project/vllm/blob/08c86d27333cce0d8ac73c587e562394bf1ae0be/vllm/distributed/utils.py#L75-L140)、[`EngineCoreSentinel._query_mask`](https://github.com/vllm-project/vllm/blob/08c86d27333cce0d8ac73c587e562394bf1ae0be/vllm/v1/fault_tolerance/engine_core_sentinel.py#L296-L307)。
- 已确认不变量：RPC deadline 在 leader 单调时钟域内创建，由响应闭包持有，多个 queue 读取重新计算 remaining；不随广播传到 worker；enqueue 未绑定该 deadline，overflow 读取会复用相对时长；`timeout=0` 不必拒绝已就绪数据；`sample_tokens` 与 FT query 启动独立 RPC；CPU P2P 使用 per-wait timeout，device timeout 不证明设备停止。
- 测试证据：单响应替身的 7 秒预算及命名超时，双 rank Gloo 单次失联，forward CLI 子进程 timeout。多响应/overflow 共用 budget、late acceptance、跨节点与设备收容是建议验证项，并未实测。
- 下一章：**PP Device Generation Fence：超时后如何隔离旧结果与未确认停止的设备写入。**

## 第 103 章课程账本增量

- 日期：2026-12-02
- 章节：**PP Device Generation Fence——超时后如何隔离旧结果与设备写入**
- 源码基线：[`24e6c762`](https://github.com/vllm-project/vllm/commit/24e6c762001615ae2f48512cdaf56869c166aab7)，为研究时默认分支最新提交；相对第 102 章基线前进 [23 个提交](https://github.com/vllm-project/vllm/compare/08c86d27333cce0d8ac73c587e562394bf1ae0be...24e6c762001615ae2f48512cdaf56869c166aab7)。直接研究的 executor、FT sentinel、KV block pool 与相关测试在该区间没有语义变化。
- 课程位置：`absolute deadline 停止等待 → Engine admission fence → 污染 KV 失效 → device quiescence → state cleanup → recovery vote → generation fault Golden（待下章）`。
- 前置依赖：第 97 章的 partial-rank fail-closed；第 100 章的五点 fault matrix；第 101 章的 timeout 层级；第 102 章的 absolute deadline 与 cleanup reserve。
- 新覆盖文件与符号：
  - `vllm/entrypoints/serve/fault_tolerance/api_router.py::{apply_fault_tolerance,_run_fault_recovery}`、`vllm/v1/engine/{async_llm,core_client,core}.py`：公开 FT API 到 EngineCore utility wire。
  - `vllm/v1/fault_tolerance/engine_core_sentinel.py::{on_fault,_clear_contaminated_blocks,_prepare_round,_recover_and_vote,_drain_batch_queue}`：停步、KV 污染清理、恢复轮命名、旧 future drain 与全体 vote。
  - `vllm/v1/worker/sentinel/gpu_worker_sentinel.py::WorkerSentinel::{retry,_clean_worker_state,scale_down}`：cleanup 前的 `torch.accelerator.synchronize()`、request state 清理与通信组重建。
  - `vllm/v1/executor/multiproc_executor.py::{collective_rpc,FutureWrapper,WorkerProc._execute_worker_rpc,enqueue_output}` 与 `shm_broadcast.py::MessageQueue`：无 rpc-id/generation 的 FIFO request/response。
  - `vllm/v1/core/{kv_cache_manager,block_pool}.py::evict_blocks`：先移除 cache hash、引用归零后才物理复用。
  - `tests/v1/executor/test_executor.py::test_ft_rpc_failure_keeps_next_rpc_responses_aligned`、`tests/v1/fault_tolerance/test_fault_tolerance_e2e.py::test_injected_fault_retry_recovers_all_ranks`、`tests/v1/fault_tolerance/test_engine_core_sentinel.py`。
- 新确认不变量：
  1. host future timeout 只停止等待，不能证明 device work 停止或资源可复用。
  2. FT retry 的 admission fence 由 `resumed.clear()` 与 Engine 停步形成；恢复全票提交前不得发新 model step。
  3. recompute 策略保守驱逐 in-flight token 覆盖的 KV block hash，并 preempt running request；`ref_cnt > 0` 的 block 不会立即进入 free queue。
  4. `WorkerSentinel.retry` 在清 request state/buffer/通信组之前先执行 `torch.accelerator.synchronize()`；成功返回是当前 device-quiescence 见证。
  5. device synchronize 失败或挂起时，公开代码不能证明旧 writer 已停止；安全策略只能失败、quarantine 或销毁并重建 context。
  6. `recovery_round` 用同一 `request_id` 命名恢复协调 key，但普通 RPC payload/response 与 KV/workspace ownership 没有显式 generation。
  7. FIFO response alignment 只在旧 RPC 的每 rank response 均已产生并被消费时成立；单纯 deadline 后迟到 reply 不能从现有 `(status, output)` 自证身份。
  8. generation-tagged response、per-resource lease 与 quarantine release 是本文建议协议，不是已合入行为。
- 具体演算：PP/DP 两 rank、block size=16，请求已提交 token 0–31，generation 7 调度 8 个 token 32–39 并可能部分写 block 2。Engine 停步、驱逐污染 hash、preempt；Worker 全设备同步成功后清状态并重建 group；全体 vote 后 generation 8 重算 32–39。建议旧 generation 7 回包只作诊断，不推进 generation 8 future。
- 测试事实：executor 单测验证完整失败轮从每 rank queue 各消费一个 response 后下一 RPC 仍对齐；NIXL EP 真机 E2E 在 rank 1 的 `sync_cudagraph_and_dp_padding` 原函数返回后抛错，要求恢复流恰好 100 个 content chunk、无异常、单一 length 终态，并维持 GSM8K accuracy。未覆盖 late reply、device/NCCL late write、同步挂死/报错、KV/workspace generation lease 与 quarantine release。
- 事实/建议边界：当前代码已实现停步、污染失效、全设备同步、cleanup 与 recovery vote；`(generation,rpc_seq)`、resource release witness 和隔离诊断队列属于基于现有 failure semantics 的建议，不是已合入 API 或公开计划。
- 新知识债：late response identity；KV/workspace/connector buffer generation lease；同步失败的 context teardown；PP+TP/DP/EP 真机注入；恢复投票与 stale device write 的联合 Golden。
- 下一章：**PP Generation Fence 的真机故障 Golden——Late Reply、Stale KV、Stream Resume 与 Quarantine Release。**



## 第 104 章课程账本增量

- 日期：2026-12-04
- 章节：**FT Retry Golden——100-token Stream Resume 证明了什么**
- 源码基线：[`c74eab17`](https://github.com/vllm-project/vllm/commit/c74eab17f1fdf681ee4e02c640779a677470b200)，为研究时默认分支最新提交；相对第 103 章基线前进 [183 个提交](https://github.com/vllm-project/vllm/compare/24e6c762001615ae2f48512cdaf56869c166aab7...c74eab17f1fdf681ee4e02c640779a677470b200)。直接研究的 E2E、恢复状态机、Worker fence、KV 驱逐、executor/sentinel 单测相对中间复核点 `93434eb7` 均 byte-identical。
- 文章：[FT Retry Golden——100-token Stream Resume 证明了什么]({{ '/articles/vllm-ft-retry-golden-stream-resume-proof-boundary/' | relative_url }})。
- 课程位置：阶段 9“测试、性能与故障诊断”；承接第 103 章的 generation fence，审计一个已合入真机 Golden 的 failpoint、oracle 与证明边界，不扩写新的恢复协议。
- 前置依赖：第 101 章的多层 deadline；第 102 章的 absolute budget；第 103 章的 Engine admission fence、dirty KV eviction、device synchronize 与 all-rank recovery vote。
- 完整调用链：`OpenAI completion stream → 首个非空 chunk → collective_rpc arm → rank 1 post-DP-sync exception → EngineCoreSentinel.on_fault → clear contaminated KV hashes → preempt running requests → POST retry(same round_id) → WorkerSentinel.retry/device synchronize → group rebuild → all-rank MIN vote → stable-prefix recompute → 100-chunk completion`。
- 新覆盖文件与符号：
  - [`tests/v1/fault_tolerance/test_fault_tolerance_e2e.py::test_injected_fault_retry_recovers_all_ranks`](https://github.com/vllm-project/vllm/blob/c74eab17f1fdf681ee4e02c640779a677470b200/tests/v1/fault_tolerance/test_fault_tolerance_e2e.py)：NIXL EP 2-GPU failpoint、stream consumer、100-chunk/length oracle 与 GSM8K probe。
  - [`EngineCoreSentinel::{on_fault,_clear_contaminated_blocks,_drain_batch_queue,_recover_and_vote,_mark_healthy}`](https://github.com/vllm-project/vllm/blob/c74eab17f1fdf681ee4e02c640779a677470b200/vllm/v1/fault_tolerance/engine_core_sentinel.py)：停步、污染失效、preempt、KV connector output drain 与恢复提交。
  - [`WorkerSentinel::retry`](https://github.com/vllm-project/vllm/blob/c74eab17f1fdf681ee4e02c640779a677470b200/vllm/v1/worker/sentinel/gpu_worker_sentinel.py)：`torch.accelerator.synchronize()` 成功后才清 Worker/NIXL/EP 状态并重建 group。
  - [`KVCacheManager.evict_blocks`](https://github.com/vllm-project/vllm/blob/c74eab17f1fdf681ee4e02c640779a677470b200/vllm/v1/core/kv_cache_manager.py)、[`BlockPool.evict_blocks`](https://github.com/vllm-project/vllm/blob/c74eab17f1fdf681ee4e02c640779a677470b200/vllm/v1/core/block_pool.py)：先取消 dirty block 的 prefix-cache 可命中性，引用仍非零时不立即复用。
  - [`test_ft_rpc_failure_keeps_next_rpc_responses_aligned`](https://github.com/vllm-project/vllm/blob/c74eab17f1fdf681ee4e02c640779a677470b200/tests/v1/executor/test_executor.py) 与 [sentinel drain tests](https://github.com/vllm-project/vllm/blob/c74eab17f1fdf681ee4e02c640779a677470b200/tests/v1/fault_tolerance/test_engine_core_sentinel.py)。
- 关键对象生命周期：同一 `Request` 从 `RUNNING → FENCED → PREEMPTED → RECOMPUTING → RUNNING → FINISHED`；已接受 `output_token_ids` 保留，失败 step 的 `num_in_flight_tokens` 和 stale outputs 清零，KV 从 prompt + 已接受输出的稳定历史重建。
- 接口契约：`on_fault` 无 tensor 输出并独占 Scheduler 状态；Worker retry 在各进程独立执行并以 device synchronize 成功作为 cleanup 前置；recovery vote 使用 shape `[1]`、`int32` CPU tensor并以 `MIN==1` 提交；stream 测试持有 Python chunk list，不观测 token ID。
- 具体演算：prompt 24 token + 已接受输出 12 token形成 36-token 稳定历史；一次乐观调度 8 token使 `num_computed_tokens=44`、`num_in_flight_tokens=8`。block size 16 时 dirty token 36–43 落入 block 2；hash 先驱逐、请求再 preempt，恢复后从 36-token 历史重算。
- 新确认不变量：
  1. 注入点在原 `sync_cudagraph_and_dp_padding` 返回后抛 Python exception，不模拟仍在执行的 device writer。
  2. faulted 时 consumer 仍存活且无 exception；retry 后线程结束、100 个非空 text chunk、唯一 `length` 终态，是直接测试事实。
  3. chunk count 不等于 token-ID trace；“一次重复 + 一次遗漏”理论上可保持计数，因此 exactly-once 未被证明。
  4. dirty KV 先移除 hash 再随 preempt 释放引用；测试没有 block poison/canary，故“不再读取”是代码结构证据，不是直接反事实观测。
  5. executor 单测把旧/新 reply 预装进 FIFO，证明完整消费后的对齐，不是旧 reply 在下一 RPC 已开始后才到达。
  6. synchronize 成功路径证明 cleanup 顺序；没有 synchronize 失败/挂起 failpoint，也没有 quarantine release witness。
- 性能与替代：recompute 用重复 FLOPs 与恢复延迟换取简单的稳定前缀不变量；全设备 synchronize 牺牲并发换取清晰 quiescence。更强 Golden 可选无故障 token-ID trace 对比、KV poison canary、generation-tagged response/resource lease，成本依次落在确定性约束、设备侵入和热路径协议状态。
- 测试事实：2 GPU、DP+EP、NIXL、eager、`Qwen/Qwen3-30B-A3B`；fault detection budget 由 30 秒 Gloo、30 秒 NIXL 与 margin 组成，deadline 75 秒；stream `max_tokens=100`、`temperature=0`、`ignore_eos=true`；故障前后各 256 道 5-shot GSM8K，绝对 accuracy 至少 0.8，恢复后相对下降不超过 0.08。
- 事实/推断边界：代码与测试直接证明 stream liveness、固定 chunk count、终态和恢复后服务精度；stale KV 未读、late reply 隔离和 quarantine 安全释放仍是由实现顺序支持的推断或待实现建议，不是当前 Golden 的直接事实。
- 新知识债：无故障/恢复 token-ID digest 对照；真正跨轮 late reply failpoint；KV poison/canary；synchronize failure/context teardown/quarantine；PP/TP/async scheduling/CUDA Graph/多节点覆盖。
- 七篇回顾：本章编号 104，不触发；下一次在第 105 章正常新内容后追加。
- 下一章：**Generation-tagged RPC Reply——`(generation, rpc_seq)` 如何让 Late Reply 不能对齐到新 Future。**

## 第 105 章课程账本增量

- 日期：2026-12-05
- 章节：**Generation-tagged RPC Reply——Drain-then-raise 的边界与 Late Reply Fence**
- 源码基线：[`77b6d4ea`](https://github.com/vllm-project/vllm/commit/77b6d4ea221378f0c5e7e10ea70360bb25aaa6fc)，为研究时默认分支最新提交；相对第 104 章基线前进 [91 个提交](https://github.com/vllm-project/vllm/compare/c74eab17f1fdf681ee4e02c640779a677470b200...77b6d4ea221378f0c5e7e10ea70360bb25aaa6fc)，直接研究文件在区间内无语义变化。
- 文章：[Generation-tagged RPC Reply——Drain-then-raise 的边界与 Late Reply Fence]({{ '/articles/vllm-generation-tagged-rpc-reply-late-response-fence/' | relative_url }})。
- 课程位置：阶段 9“测试、性能与故障诊断”；承接第 103 章 generation fence 和第 104 章 stream resume Golden，补齐 inner Worker reply identity 的协议缺口。
- 前置依赖：第 101–102 章的 absolute deadline/cleanup reserve；第 103 章的 Engine/Worker quiescence fence；第 104 章对 late reply 未覆盖的证明边界。
- 完整调用链：`POST /v1/fault_tolerance/apply → AsyncMPClient utility call_id → EngineCoreSentinel.retry/_recover_and_vote → MultiprocExecutor.collective_rpc → broadcast MQ → WorkerProc._execute_worker_rpc/enqueue_output → per-rank response MQ → FutureWrapper oldest-first drain → recovery vote`。
- 新覆盖文件与符号：
  - [`core_client.py::{_call_utility_async,_process_utility_output}`](https://github.com/vllm-project/vllm/blob/77b6d4ea221378f0c5e7e10ea70360bb25aaa6fc/vllm/v1/engine/core_client.py)：外层 `call_id → utility_results Future` 显式 demux。
  - [`multiproc_executor.py::{FutureWrapper,collective_rpc,WorkerProc._execute_worker_rpc,enqueue_output}`](https://github.com/vllm-project/vllm/blob/77b6d4ea221378f0c5e7e10ea70360bb25aaa6fc/vllm/v1/executor/multiproc_executor.py)：内层无 ID 的 FIFO request/response、oldest-first Future 与 drain-then-raise。
  - [`shm_broadcast.py::MessageQueue`](https://github.com/vllm-project/vllm/blob/77b6d4ea221378f0c5e7e10ea70360bb25aaa6fc/vllm/distributed/device_communicators/shm_broadcast.py)：local ring/ZMQ transport FIFO、`readable/spin_until_readable/dequeue`。
  - [`engine_core_sentinel.py::{retry,_recover_and_vote}`](https://github.com/vllm-project/vllm/blob/77b6d4ea221378f0c5e7e10ea70360bb25aaa6fc/vllm/v1/fault_tolerance/engine_core_sentinel.py)：恢复命令 dispatch、batch drain 与 shape `[1]` int32 CPU success vote。
  - [`test_executor.py::{test_ft_rpc_failure_keeps_next_rpc_responses_aligned,test_collective_rpc_worker_failure_merges_kv_output}`](https://github.com/vllm-project/vllm/blob/77b6d4ea221378f0c5e7e10ea70360bb25aaa6fc/tests/v1/executor/test_executor.py)。
- 新确认不变量：
  1. Engine utility wire 有显式 `call_id`，但该 ID 不进入 `MultiprocExecutor` 的 broadcast request 或 worker response。
  2. 活 Worker 一次只执行一个 RPC，per-rank response MQ 保持顺序；`FutureWrapper` 强制 host 先收最老 Future。
  3. FT drain-then-raise 在共同 deadline 内消费每个 rank 的一条旧 response 后，下一 RPC 才保持对齐。
  4. timeout 只使 Future terminal，不取消 Worker/device work，也不从 MQ 中删除未来才产生的旧 response。
  5. 当前 response tuple 只有 `(status,payload)`；无法从消息本身区分跨轮 late reply。
  6. `executor_epoch + rpc_seq + rank`、有界 demux、stale quarantine 与 conflict fail-closed 是本文推导的建议，不是当前代码或已合入计划。
- 具体演算：2 rank，`R(7,41)` 在 rank 0 于 0.2 秒失败，rank 1 超过 1.0 秒 deadline；Future 41 退休后开始 `R(8,42)`，rank 1 的旧 SUCCESS 于 1.1 秒先于新 reply 到达。无 tag 时 Future 42 会消费旧 payload；有 tag 时旧 reply只能进入隔离路径。
- 测试事实：现有 alignment test 以 2×3×2 参数组合覆盖 blocking/non-blocking、无 connector/EC/KV、第二 rank 成功/失败，共 12 组；fake MQ 在调用前已预装旧/新 response，证明完整 drain 后对齐，不证明 wall-clock late arrival。PR #56430 已合入；开放 PR #60290 增加 drain timeout/failed executor/rank attribution测试，但截至本章未合入，也未引入 tags。
- 性能与替代：当前策略零新 header/demux 状态，但 failure latency受最慢 rank/deadline约束；channel/process 重建隔离更强但恢复昂贵；tagged demux 增加固定元数据、整数比较和有界表，需微基准与 backlog cap。
- 新知识债：真实跨轮 late reply；epoch 创建与 sequence ABA；MQ 重建；KV/workspace/connector lease；device late writer；quarantine bytes/count/age 上限与 release witness。
- 七篇回顾：第 99–105 章已在正文串联 `rank terminal → fault matrix → absolute deadline → generation fence → stream resume → RPC identity`；路线调整为先做 CPU 可控 demux Golden，再扩展资源 lease 和真机 late-writer Golden。下一次回顾在第 112 章。
- 下一章：**RPC Reply Demux Golden——Duplicate、Conflict、Missing Rank 与 Bounded Quarantine**。
