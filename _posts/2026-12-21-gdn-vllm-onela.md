---
layout: post
title: "Gated DeltaNet (GDN) 推理演进：从 vLLM FullState、ReplaySSM 到 OneLA"
description: "结合 OneLA 论文与 vLLM 源码，梳理 GDN 从线性注意力到门控增量更新的演进，拆解 vLLM FullState 与 ReplaySSM 实现，以及 OneLA 面向大 Beam 生成式推荐的解码优化架构。"
date: 2026-12-21
category: "生成式推荐"
tags: [GDN, vLLM, ReplaySSM, OneLA, Beam Search, 生成式推荐]
reading_time: "约 10 分钟"
math: true
mermaid: true
---

在长上下文推理（例如生成式推荐 GR 中 1K–5K+ 的用户历史行为序列）场景下，线性注意力（Linear Attention）及其代表架构 **Gated DeltaNet (GDN)** 正被越来越多地引入到前沿大模型（如 Qwen3.5 等混合架构）与工业推荐系统中。

本文面向 AI Infra 工程师，结合 **OneLA** 论文（*OneLA: Scaling Linear-Attention Decoding to Large Beams in Generative Recommendation*）与 **vLLM** 现有源码，系统梳理 **GDN 算子演进 → vLLM 现有两种实现（FullState / ReplaySSM）→ OneLA 大 Beam 解码架构** 的底层逻辑与工程取舍。

---

## 一、GDN 的演进：为什么需要它，以及 Infra 视角下的瓶颈

### 1.1 从 Softmax Attention 到 Gated DeltaNet

标准 Softmax Attention 在长序列下同时面临 $O(L^2)$ 计算复杂度与 $O(L)$ KV Cache 显存增长的压力。线性注意力家族通过将历史信息压缩进一个固定大小的循环状态矩阵 $S_t \in \mathbb{R}^{d_v \times d_k}$，把单步解码复杂度降至 $O(1)$：

```mermaid
flowchart LR
    A["Softmax Attention<br/>KV Cache: O(L)<br/>Compute: O(L²)"] -->|"去掉 Softmax<br/>压缩为固定状态矩阵 S"| B["Linear Attention<br/>S_t = S_{t-1} + v_t k_t^T<br/>痛点: 纯累加无遗忘, 记忆饱和"]
    B -->|"引入衰减门控 α_t"| C["Mamba2 / GLA<br/>S_t = α_t S_{t-1} + v_t k_t^T<br/>痛点: 只能整体衰减, 无法精准覆写"]
    B -->|"引入 Delta Rule 纠错"| D["DeltaNet<br/>S_t = S_{t-1} + β_t(v_t - S_{t-1}k_t)k_t^T<br/>特点: 先读旧值再按残差精准更新"]
    C --> E["Gated DeltaNet (GDN)<br/>衰减门控 α_t + 精准纠错 β_t"]
    D --> E
```

**GDN 的核心递推公式**（按 Head 独立计算）：

$$
S_t = \alpha_t S_{t-1} + \beta_t \left(v_t - \alpha_t S_{t-1} k_t\right) k_t^\top = \alpha_t S_{t-1} + \delta_t k_t^\top
$$

$$
o_t = S_t q_t
$$

其中各变量的物理含义如下：

- $\alpha_t \in (0, 1)$：**衰减门控（Decay Gate）**，决定历史记忆的保留比例；
- $\beta_t \in (0, 1)$：**写入门控（Correction Gate）**，控制新信息的更新步长；
- $\delta_t = \beta_t(v_t - \alpha_t S_{t-1} k_t) \in \mathbb{R}^{d_v}$：**净更新向量**，把“先用 $k_t$ 查询旧记忆、再按残差修正”的过程折叠为一个向量，使每一步状态演化变成**线性衰减 + 秩-1 增量更新（Rank-1 Update）**。

### 1.2 AI Infra 视角：GDN 的计算特征

从 Roofline 模型来看，GDN 在 Prefill 与 Decode 阶段呈现截然不同的硬件特征：

- **Prefill 阶段（Compute-Bound）**：利用 Chunkwise 并行算法（如 vLLM 中的 `chunk_gated_delta_rule`），把长序列切分为 64-token 的块，块内转化为矩阵乘法（GEMM），能够充分吃满 Tensor Core 算力。
- **Decode 阶段（极度 Memory-Bound）**：每生成一个 token，都需要从 HBM 读取完整的 $S_{t-1} \in \mathbb{R}^{d_v \times d_k}$，做向量-矩阵乘与秩-1 更新，再将完整的 $S_t$ 写回 HBM。算术强度（Arithmetic Intensity）极低，**性能瓶颈几乎完全卡在 HBM 带宽与状态显存容量上**。

---

## 二、GDN 在 vLLM 上的实现：FullState 与 ReplaySSM

在 vLLM 代码库中，GDN 的核心层与 Attention Backend 实现位于：

- `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`
- `vllm/v1/attention/backends/gdn_attn.py`
- `vllm/third_party/flash_linear_attention/ops/fused_recurrent_replayssm.py`
- `vllm/model_executor/layers/mamba/ops/gdn_replayssm.py`
- `vllm/model_executor/layers/mamba/ops/replayssm_config.py`
- `vllm/v1/worker/replayssm_utils.py`

Decode 阶段支持两条执行路径：**FullState**（默认）与 **ReplaySSM**（`use_replayssm=True`）。

### 2.1 FullState 方案：每序列独占全量状态

**核心机制**：为每个活跃请求（或 Beam）在 Mamba KV Cache 中分配独立的物理槽位，持久化存储完整的 `ssm_state`（形状 `[HV, V, K]`）与 `conv_state`。

- **执行路径**：在 `qwen_gdn_linear_attn.py` 中，普通 Decode 直接调用 `fused_recurrent_gated_delta_rule_packed_decode`，每步对每个序列执行 **Read $S_{t-1}$ → Compute & Update → Write $S_t$**。
- **大 Beam Search 下的三大痛点**：
  1. **显存随 Beam 宽度 $W$ 线性爆炸**：线性注意力消除了序列长度 $L$ 的 KV Cache 增长，但大 Beam 引入了新维度，常驻状态显存达到 $\Theta(W \cdot H_V \cdot d_v \cdot d_k)$。
  2. **HBM 读写带宽放大**：每一步每个 Beam 都要完整读取并写回一次 $d_v \times d_k$ 矩阵。
  3. **物理状态与逻辑 Beam 强绑定**：Beam Search 每步都会进行全局 Top-K 剪枝、重排与一父多子分叉，导致必须频繁**拷贝或重排庞大的物理状态矩阵**。

### 2.2 ReplaySSM 方案：Checkpoint + 环形增量缓存 + 投影回放

**设计初衷**：在普通 Decode 中每步写回完整 $S_t$ 的 HBM 写带宽开销极大；在 Speculative Decoding（投机解码）Verify 阶段，为了支持回滚到任意被接受的 draft token，FullState 甚至要保存多个中间全量矩阵。

**核心思路**：**用少量片上计算换取 HBM 写回带宽与显存**。

1. **只持久化一份 Checkpoint 状态 $h_0$**：不每步改写并写回 $h_0$。
2. **环形缓冲区（Ring Buffer）追加轻量增量**：每步只向 `d_cache`（$\delta_j$）、`k_cache`（$k_j$）、`g_cache`（log-decay $g_j$）写入 $O(d_v + d_k)$ 的向量。
3. **利用线性性质，跳过矩阵重建**：经过 $n$ 步后的真实状态满足

$$
h_n = e^{G_{n-1}} h_0 + \sum_{j=0}^{n-1} e^{G_{n-1} - G_j} d_j k_j^\top
$$

在 Triton Kernel（`fused_recurrent_replayssm.py`）中，**绝不把 $h_n$ 拼回 $d_v \times d_k$ 矩阵**，而是直接右乘 $q_t$ 和 $k_t$，把矩阵乘法拆解为向量点积与加权累加：

$$
h_n q_t = e^{G_{n-1}} (h_0 q_t) + \sum_{j=0}^{n-1} \left(e^{G_{n-1} - G_j} d_j\right) (k_j^\top q_t)
$$

对应 `fused_recurrent_replayssm.py` 中的核心计算逻辑：

```python
# 1. 从 g_cache 计算累积衰减 b_replay_decay 与总衰减 b_total_decay
b_g_prefix = tl.cumsum(b_g_all, axis=0)
b_g_total = tl.sum(b_g_all, axis=0)
b_replay_decay = tl.where(cache_valid, tl.exp(b_g_total - b_g_prefix), 0.0)
b_total_decay = tl.exp(b_g_total)

# 2. 分 K-tile 累加 h0 @ q, h0 @ k 以及 k_cache @ q, k_cache @ k（不重建完整矩阵）
b_state_q += tl.sum(b_h0_c * q_cs[None, :], axis=1)
b_state_k += tl.sum(b_h0_c * k_c[None, :], axis=1)
b_cache_q += tl.sum(b_k_all_c * q_cs[None, :], axis=1)
b_cache_k += tl.sum(b_k_all_c * k_c[None, :], axis=1)

# 3. 合并历史增量投影，算出当前步更新向量 d_cur 与输出 b_o
b_state_q = b_state_q * b_total_decay + tl.sum(b_d_scaled * b_cache_q[None, :], axis=1)
b_state_k = b_state_k * b_total_decay + tl.sum(b_d_scaled * b_cache_k[None, :], axis=1)
b_d_cur = beta_val * (b_v - alpha_val * b_state_k)
b_o = alpha_val * b_state_q + b_d_cur * tl.sum(cur_kq)
```

4. **周期性 Flush**：当 Ring Buffer 满（`GDN_MAX_BUFFER_LEN = 32`，见 `replayssm_config.py`）或到达 Prefix Caching 块对齐边界时，才触发 `is_flush`，将 Ring Buffer 折叠回 $h_0$ 并写回 HBM。投机解码的 Verify 内核与 Ring Tracker（`ring_start`, `num_committed`）分别实现在 `gdn_replayssm.py` 和 `replayssm_utils.py`。

```mermaid
flowchart TD
    subgraph FullState["vLLM FullState（每步全量读写）"]
        FS1["Beam 0: 读 S_{t-1} -> 算 o_t -> 写全量 S_t"]
        FS2["Beam 1: 读 S_{t-1} -> 算 o_t -> 写全量 S_t"]
        FS3["Beam 分叉/重排: 物理拷贝全量状态矩阵"]
    end

    subgraph ReplaySSM["vLLM ReplaySSM（单请求 Checkpoint + Ring Buffer）"]
        RS1["每个 Beam 仍被视为独立请求"]
        RS2["各自加载 Checkpoint h_0 + 重算未对齐的 Prompt Tail ρ"]
        RS3["读 Ring Buffer (d, k, g) 做投影回放 -> 仅追加新行"]
        RS4["Ring 满 32 步或到达块边界: Flush 折叠回 h_0"]
    end
```

### 2.3 为什么 vLLM ReplaySSM 在生成式推荐（GR）下依然不够快？

OneLA 论文指出了 vLLM ReplaySSM 在大 Beam GR 场景下的三个结构性错配：

1. **没有显式区分“长共享 Prompt”与“短 Decode”**：ReplaySSM 只在对齐的 Prompt Block 边界落盘 Checkpoint。如果 Prompt 长度不是 Block Size 的整数倍，剩下的 **Prompt Tail $\rho$** 会被每个 Beam 在 Decode 时重复重算。
2. **把每个 Beam 当作独立请求**：即便 256 个 Beam 共享同一个 Prompt，每个 Beam 依然要**各自从 HBM 读一遍 Checkpoint 状态 $h_0$**，HBM 读取流量仍随 Beam 宽度 $W$ 线性膨胀。
3. **缺少动态 Beam 树的跨步零拷贝共享**：Beam Search 重排/分叉时，原生路径无法在不同逻辑 Beam 之间零拷贝共享历史增量记录。

---

## 三、OneLA 策略：面向大 Beam 生成式推荐的 GDN 解码架构

### 3.1 负载特征洞察

在生成式推荐（如 OneRec、OneReason）中，每个候选 Item 由极短的离散语义 ID（SID）序列表示，推理负载呈现极端的非对称性：

- **长共享 Prompt**（用户历史行为序列）：$L_{\text{prompt}} \sim 1000\text{–}5000$
- **极短生成后缀**（SID 长度）：$T \sim 3\text{–}7$
- **超大动态 Beam**：$W \sim 128\text{–}512$，满足 $L_{\text{prompt}} \gg T$ 且 $W \gg T$

基于此，OneLA 提炼出两大核心洞察：

1. **同一请求的所有 Beam 共享完全相同的 Prefill 终点状态 $S_{\text{ctx}}$**，分叉只发生在极短的 $T$ 步 Decode 中。
2. **Beam Selection 只改变“引用关系”，从不修改历史状态转移本身**——历史增量记录完全可以设计为 **Immutable & Append-only**。

### 3.2 核心组件一：Shared Context + Compact GTRs + Projection Replay

OneLA 在每个请求内**只存一份** Prefill 结束后的共享状态 $S_{\text{ctx}}$，每生成一个候选 token，只追加一条极小的 **GDN Transition Record (GTR)**：

$$
r_t = (\alpha_t, \delta_t, k_t)
$$

单步存储开销从 $O(d_v d_k)$ 骤降至 $O(d_v + d_k)$。

> **关键道理：为什么存 $\delta_t$ 而不是存 $(\beta_t, v_t)$？**
> 因为 $\delta_t = \beta_t(v_t - \alpha_t S_{t-1} k_t)$ 已经把对父状态 $S_{t-1}$ 的依赖计算完毕并固化了下来。如果只存 $(\beta_t, v_t)$，后续 Replay 时为了算出这一步的贡献，就必须先重建父矩阵 $S_{t-1}$ 再乘 $k_t$，彻底丧失了“免矩阵重建”的意义。

**Projection Replay（向量级投影回放）**：
在第 $t$ 步，GDN 与历史状态 $S_{t-1}$ 的交互仅限于两个向量投影：$u_q = S_{t-1} q_t$ 和 $u_k = S_{t-1} k_t$。OneLA 从共享状态 $S_{\text{ctx}}$ 出发，沿着该 Beam 的祖先链 $j = 0, \dots, t-1$ 直接在**向量空间**递推：

$$
u_q^{(-1)} = S_{\text{ctx}} q_t, \quad u_q^{(j)} = \alpha_j u_q^{(j-1)} + \delta_j \left(k_j^\top q_t\right)
$$

$$
u_k^{(-1)} = S_{\text{ctx}} k_t, \quad u_k^{(j)} = \alpha_j u_k^{(j-1)} + \delta_j \left(k_j^\top k_t\right)
$$

回放到 $j = t-1$ 后，直接一步算出当前步的新增量与输出：

$$
\delta_t = \beta_t \left(v_t - \alpha_t u_k^{(t-1)}\right), \quad o_t = \alpha_t u_q^{(t-1)} + \delta_t \left(k_t^\top q_t\right)
$$

全程只需要维护两个 $d_v$ 维向量累加器，**从头到尾不物化任何 $d_v \times d_k$ 中间矩阵**。

### 3.3 核心组件二：Dynamic Beam Ancestry Index（动态血缘索引）

为了应对 Beam Search 每步的剪枝、重排与一父多子分叉（Fan-out），OneLA 将**逻辑 Beam 演化**与**物理 GTR 存储**彻底解耦：

- **物理层**：新生成的 GTR 写入当前步的物理槽位后**永不移动、永不拷贝**（Append-only）。
- **逻辑层**：维护一张极小的二维整数索引表 $h_t(b, j)$，表示第 $t$ 步的逻辑 Beam $b$ 在第 $j$ 步的祖先 GTR 存放在哪个物理槽位。若 $\pi_t(b)$ 是 Beam $b$ 选中的父 Beam：

$$
h_t(b, j) = \begin{cases} h_{t-1}(\pi_t(b), j), & 0 \le j < t-1 \\ \pi_t(b), & j = t-1 \end{cases}
$$

这样一来：

- **剪枝** = 丢弃引用；
- **重排** = 改写索引行顺序；
- **分叉复制** = 仅复制几个 `int32` 索引，**零历史 GTR 数据拷贝**。

### 3.4 核心组件三：Fused Shared-Context Attention Kernel（片上融合算子）

数据结构省下的显存，必须通过 GPU Kernel 设计转化为真正的 HBM 带宽节省。OneLA 融合算子的核心思想是 **Cross-Beam Reuse（跨 Beam 复用 $S_{\text{ctx}}$）**：

```mermaid
flowchart LR
    HBM["HBM 显存<br/>S_ctx [d_v, d_k]（全请求仅 1 份）"] -->|"Load Once!<br/>按 B_V 行分块加载一次"| SRAM["Thread Block 片上存储<br/>S_ctx[B_V, d_k]"]

    subgraph Block["单个 GPU Thread Block（处理 B_V 行 × B_G 个 Beam）"]
        SRAM -->|"复用同一份 S_ctx"| B0["Beam Tile 0<br/>1. 算 u_q = S_ctx q_t, u_k = S_ctx k_t<br/>2. 查 Ancestry Index h_t(b, j) 取 GTR<br/>3. 片上向量 Projection Replay<br/>4. 算 o_t 与新 GTR r_t"]
        SRAM -->|"复用同一份 S_ctx"| B1["Beam Tile 1<br/>（同上，零额外 S_ctx 读取）"]
        SRAM -->|"复用同一份 S_ctx"| BG["Beam Tile B_G-1<br/>（同上）"]
    end

    B0 -->|"仅写回 o_t 和紧凑 r_t=(α,δ,k)"| OUT["HBM 显存<br/>Output + Append-only GTR Buffer"]
    B1 --> OUT
    BG --> OUT
```

**为什么这个 Kernel 能快一个数量级？**

1. **读端摊薄**：一个 Thread Block 只从 HBM 加载一次 $S_{\text{ctx}}[B_V, d_k]$ 到片上，供同 Block 内的 $B_G$ 个 Beam 共同完成初始投影，把最重的 HBM 状态读取成本直接除以 $B_G$。
2. **片上闭环**：Ancestry 查表、Projection Replay、当前步更新全部融合在单个 Kernel 内，中间投影向量全程驻留寄存器，不落 HBM。
3. **写端瘦身**：最后仅写回输出 $o_t$ 和 $O(d_v + d_k)$ 的 GTR，彻底消灭 $O(d_v d_k)$ 的大矩阵写回。

---

## 四、三种方案全景对比与性能收益

### 4.1 架构与复杂度对比

| 维度 | vLLM FullState | vLLM ReplaySSM | OneLA |
| :--- | :--- | :--- | :--- |
| **状态表示** | 每 Beam 独立完整 $S_t \in \mathbb{R}^{d_v \times d_k}$ | 每请求 Checkpoint $h_0$ + 环形缓存 $(d, k, g)$ | 全请求共享 1 份 $S_{\text{ctx}}$ + Append-only GTR $(\alpha, \delta, k)$ |
| **常驻显存复杂度** | $\Theta(W \cdot d_v d_k)$ | $\Theta(W \cdot (d_v d_k + L_{\text{ring}}(d_v + d_k)))$ | $\Theta(d_v d_k + W \cdot T (d_v + d_k))$ |
| **每步状态读 (HBM)** | $W$ 次全量 $S_{t-1}$ | $W$ 次 $h_0$ + Ring + Prompt Tail | $S_{\text{ctx}}$ 跨 Beam 复用 + 极小 GTR |
| **每步状态写 (HBM)** | $W$ 次全量 $S_t$ | 仅追加 $(d, k, g)$；Flush 时写 $h_0$ | 仅追加 $(\alpha, \delta, k)$，永不写回大矩阵 |
| **Beam 分叉/重排开销** | 物理拷贝全量状态矩阵 | 独立请求，难以跨 Beam 共享 | 仅更新轻量级 Ancestry Index，零数据拷贝 |
| **最适用场景** | 通用 LLM 单/小 Batch 解码 | 通用 LLM 长解码 + 投机解码 (Spec Decode) | **大 Beam、长共享前缀、短后缀**（如生成式推荐 GR） |

### 4.2 OneLA 实测收益

基于 **Qwen3.5-0.8B**（18 层 GDN + 6 层 Full Attention），在 $R=4$ 请求、$W=256/512$ Beam、Prompt 1K/5K、输出 $O=3\text{–}7$ tokens 的工业 GR 负载下：

- **端到端 Decode 加速**：相比 vLLM FullState / ReplaySSM 获得 **1.54× – 2.46×** 的全模型 Decode 加速。
- **算子级加速**：在 405 种几何配置下，中位数加速比达到 **40.5×**（vs vLLM FullState）和 **17.5×**（vs vLLM ReplaySSM），且与 FP32 FullState 相比最大绝对数值误差仅 $4.88 \times 10^{-4}$。
- **显存与带宽收益**（$R=4, W=512$）：
  - 常驻状态显存降低 **20.3× – 56.5×**（$O=7$ 至 $O=3$）；
  - 状态写回量降低 **127×**；
  - $O=3$ 时物理 DRAM 总流量降至 161 MiB，降低 **76.9×**（vs FullState）/ **39.9×**（vs ReplaySSM），**Arithmetic Intensity 跃升至 40.0 FLOP/byte（提升 45.6× / 20.6×）**。

---

## 五、总结

GDN 的数学本质是 **线性衰减 + 秩-1 增量更新**：

- **vLLM ReplaySSM** 抓住了“秩-1 更新可以用向量投影回放代替矩阵写回”的本质，有效解决了通用 LLM 解码与投机解码的 HBM 写带宽瓶颈；
- **OneLA** 则进一步挖掘了大 Beam 生成式推荐中 $L_{\text{prompt}} \gg T, W \gg T$ 的结构红利，把 **Checkpoint 提升为跨 Beam 共享的 $S_{\text{ctx}}$**、用 **Ancestry Index 解耦动态树与物理存储**、并用 **Shared-Context Fused Kernel 摊薄读取带宽**，从而把一个极度 Memory-Bound 的算子彻底解放了出来。

---

## 参考资料

1. Xiangrui Yang, Cheng Peng, et al. *OneLA: Scaling Linear-Attention Decoding to Large Beams in Generative Recommendation*. arXiv:2609.12399, 2026.
2. Songlin Yang, Jan Kautz, Ali Hatamizadeh. *Gated Delta Networks: Improving Mamba2 with Delta Rule*. ICLR 2025.
3. vLLM 源码实现：
   - `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`
   - `vllm/third_party/flash_linear_attention/ops/fused_recurrent_replayssm.py`
   - `vllm/model_executor/layers/mamba/ops/gdn_replayssm.py`
   - `vllm/model_executor/layers/mamba/ops/replayssm_config.py`
   - `vllm/v1/worker/replayssm_utils.py`
