---
layout: post
title: "Gated DeltaNet (GDN) 推理演进：从 vLLM FullState、ReplaySSM 到 OneLA"
description: "结合 OneLA 论文与 vLLM 源码，梳理 GDN 从线性注意力到门控增量更新的演进，拆解 vLLM FullState 与 ReplaySSM 实现，以及 OneLA 面向大 Beam 生成式推荐的解码优化架构。"
date: 2026-12-21
category: "生成式推荐"
tags: [GDN, vLLM, ReplaySSM, OneLA, Beam Search, 生成式推荐]
reading_time: "约 10 分钟"
math: true
---

在长上下文推理（例如生成式推荐 GR 中 1K–5K+ 的用户历史行为序列）场景下，线性注意力（Linear Attention）及其代表架构 **Gated DeltaNet (GDN)** 正被越来越多地引入到前沿大模型（如 Qwen3.5 等混合架构）与工业推荐系统中。

本文面向 AI Infra 工程师，结合 **OneLA** 论文（*OneLA: Scaling Linear-Attention Decoding to Large Beams in Generative Recommendation*）与 **vLLM** 现有源码，系统梳理 **GDN 算子演进 → vLLM 现有两种实现（FullState / ReplaySSM）→ OneLA 大 Beam 解码架构** 的底层逻辑与工程取舍。

---

## 一、GDN 的演进：为什么需要它，以及 Infra 视角下的瓶颈

### 1.1 从 Softmax Attention 到 Gated DeltaNet

标准 Softmax Attention 在长序列下同时面临 $O(L^2)$ 计算复杂度与 $O(L)$ KV Cache 显存增长的压力。线性注意力家族通过将历史信息压缩进一个固定大小的循环状态矩阵 $S_t \in \mathbb{R}^{d_v \times d_k}$，把单步解码复杂度降至 $O(1)$：

<figure style="margin: 28px 0; text-align: center;">
<svg viewBox="0 0 880 310" width="100%" style="max-width: 880px; height: auto; background: #fafaf8; border: 1px solid #e2e8f0; border-radius: 12px; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', sans-serif;" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <marker id="arr-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#64748b"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#0d7369"/>
    </marker>
  </defs>

  <!-- Title -->
  <text x="24" y="30" font-size="13" font-weight="700" fill="#173b50" letter-spacing="0.5">FIGURE 1 · 注意力机制向 GATED DELTANET (GDN) 的演进路径</text>
  <line x1="24" y1="42" x2="856" y2="42" stroke="#e2e8f0" stroke-width="1"/>

  <!-- Node 1: Softmax Attention -->
  <rect x="24" y="105" width="165" height="118" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>
  <rect x="24" y="105" width="165" height="26" rx="8" fill="#f1f5f9"/>
  <rect x="24" y="123" width="165" height="8" fill="#f1f5f9"/>
  <text x="106" y="123" text-anchor="middle" font-size="12" font-weight="700" fill="#1e293b">Softmax Attention</text>
  <text x="106" y="152" text-anchor="middle" font-size="11" fill="#475569">KV Cache: O(L)</text>
  <text x="106" y="170" text-anchor="middle" font-size="11" fill="#475569">Compute: O(L²)</text>
  <rect x="38" y="186" width="137" height="24" rx="4" fill="#fef2f2" stroke="#fecaca" stroke-width="0.8"/>
  <text x="106" y="202" text-anchor="middle" font-size="10.5" fill="#b91c1c">长序列显存与算力瓶颈</text>

  <!-- Arrow 1 -> 2 -->
  <line x1="189" y1="164" x2="225" y2="164" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr-slate)"/>
  <text x="207" y="154" text-anchor="middle" font-size="9.5" fill="#64748b">去 Softmax</text>

  <!-- Node 2: Linear Attention -->
  <rect x="232" y="105" width="172" height="118" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>
  <rect x="232" y="105" width="172" height="26" rx="8" fill="#f1f5f9"/>
  <rect x="232" y="123" width="172" height="8" fill="#f1f5f9"/>
  <text x="318" y="123" text-anchor="middle" font-size="12" font-weight="700" fill="#1e293b">Linear Attention</text>
  <text x="318" y="153" text-anchor="middle" font-size="11" font-family="ui-monospace, SFMono-Regular, monospace" fill="#0f172a">S_t = S_{t-1} + v_t k_tᵀ</text>
  <text x="318" y="172" text-anchor="middle" font-size="10.5" fill="#475569">固定状态矩阵 O(d_v · d_k)</text>
  <rect x="246" y="186" width="144" height="24" rx="4" fill="#fff7ed" stroke="#fed7aa" stroke-width="0.8"/>
  <text x="318" y="202" text-anchor="middle" font-size="10.5" fill="#c2410c">纯累加无遗忘，记忆易饱和</text>

  <!-- Branch arrows 2 -> 3a & 3b -->
  <path d="M 404 148 C 424 148, 422 104, 444 104" fill="none" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr-slate)"/>
  <path d="M 404 180 C 424 180, 422 224, 444 224" fill="none" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr-slate)"/>

  <!-- Node 3a: Mamba2 / GLA -->
  <rect x="452" y="60" width="184" height="88" rx="8" fill="#ffffff" stroke="#94a3b8" stroke-width="1.2"/>
  <text x="544" y="81" text-anchor="middle" font-size="12" font-weight="700" fill="#1e293b">Mamba2 / GLA</text>
  <text x="544" y="101" text-anchor="middle" font-size="10.8" font-family="ui-monospace, SFMono-Regular, monospace" fill="#0f172a">S_t = α_t S_{t-1} + v_t k_tᵀ</text>
  <text x="544" y="122" text-anchor="middle" font-size="10.5" fill="#475569">+ 衰减门控 α_t（整体遗忘）</text>
  <text x="544" y="137" text-anchor="middle" font-size="10" fill="#c2410c">无法针对特定 key 精准覆写</text>

  <!-- Node 3b: DeltaNet -->
  <rect x="452" y="178" width="184" height="96" rx="8" fill="#ffffff" stroke="#94a3b8" stroke-width="1.2"/>
  <text x="544" y="199" text-anchor="middle" font-size="12" font-weight="700" fill="#1e293b">DeltaNet</text>
  <text x="544" y="218" text-anchor="middle" font-size="10.2" font-family="ui-monospace, SFMono-Regular, monospace" fill="#0f172a">S_t = S_{t-1} + β_t(v_t - S_{t-1}k_t)k_tᵀ</text>
  <text x="544" y="239" text-anchor="middle" font-size="10.5" fill="#475569">+ Delta Rule 残差纠错</text>
  <text x="544" y="256" text-anchor="middle" font-size="10" fill="#c2410c">缺少全局衰减，长程记忆堆积</text>

  <!-- Merge arrows 3a & 3b -> 4 -->
  <path d="M 636 104 C 658 104, 654 148, 672 148" fill="none" stroke="#0d7369" stroke-width="1.6" marker-end="url(#arr-teal)"/>
  <path d="M 636 224 C 658 224, 654 180, 672 180" fill="none" stroke="#0d7369" stroke-width="1.6" marker-end="url(#arr-teal)"/>

  <!-- Node 4: GDN (Highlighted) -->
  <rect x="680" y="88" width="176" height="152" rx="10" fill="#eef8f6" stroke="#0d7369" stroke-width="2"/>
  <rect x="680" y="88" width="176" height="30" rx="10" fill="#0d7369"/>
  <rect x="680" y="108" width="176" height="10" fill="#0d7369"/>
  <text x="768" y="108" text-anchor="middle" font-size="12.5" font-weight="700" fill="#ffffff">Gated DeltaNet (GDN)</text>
  <text x="768" y="138" text-anchor="middle" font-size="11" font-weight="600" fill="#115c58">衰减门控 α_t + 精准纠错 β_t</text>
  <rect x="692" y="150" width="152" height="42" rx="6" fill="#ffffff" stroke="#99d5cc" stroke-width="1"/>
  <text x="768" y="167" text-anchor="middle" font-size="10.8" font-family="ui-monospace, SFMono-Regular, monospace" fill="#0f172a">S_t = α_t S_{t-1} + δ_t k_tᵀ</text>
  <text x="768" y="184" text-anchor="middle" font-size="10.2" font-family="ui-monospace, SFMono-Regular, monospace" fill="#0d7369">o_t = S_t q_t</text>
  <text x="768" y="212" text-anchor="middle" font-size="10.5" fill="#1e293b">本质：线性衰减 + 秩-1 增量更新</text>
  <text x="768" y="228" text-anchor="middle" font-size="10" fill="#475569">(为 ReplaySSM / OneLA 奠定基础)</text>
</svg>
<figcaption style="font-size: 13px; color: #64748b; margin-top: 8px;">图 1：从 Softmax Attention 到 Gated DeltaNet 的演进，核心是把历史压缩为“线性衰减 + 秩-1 更新”。</figcaption>
</figure>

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

<figure style="margin: 28px 0; text-align: center;">
<svg viewBox="0 0 880 360" width="100%" style="max-width: 880px; height: auto; background: #fafaf8; border: 1px solid #e2e8f0; border-radius: 12px; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', sans-serif;" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <marker id="arr2-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#c85a48"/>
    </marker>
    <marker id="arr2-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#b45309"/>
    </marker>
  </defs>

  <text x="24" y="30" font-size="13" font-weight="700" fill="#173b50" letter-spacing="0.5">FIGURE 2 · VLLM 现有两种 GDN DECODING 路径对比（大 BEAM 场景下的瓶颈）</text>
  <line x1="24" y1="42" x2="856" y2="42" stroke="#e2e8f0" stroke-width="1"/>

  <!-- Left Panel: vLLM FullState -->
  <rect x="24" y="58" width="404" height="280" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>
  <rect x="24" y="58" width="404" height="32" rx="10" fill="#fef2f2"/>
  <rect x="24" y="80" width="404" height="10" fill="#fef2f2"/>
  <text x="40" y="79" font-size="12.5" font-weight="700" fill="#991b1b">A. vLLM FullState（每 Beam 独占全量状态）</text>

  <!-- Beam 0 row -->
  <text x="40" y="118" font-size="11" font-weight="600" fill="#475569">Beam 0</text>
  <rect x="94" y="100" width="76" height="30" rx="5" fill="#fee2e2" stroke="#f87171" stroke-width="1"/>
  <text x="132" y="119" text-anchor="middle" font-size="10.5" font-weight="600" fill="#7f1d1d">读 S_{t-1}</text>
  <line x1="170" y1="115" x2="194" y2="115" stroke="#c85a48" stroke-width="1.3" marker-end="url(#arr2-red)"/>
  <rect x="200" y="100" width="90" height="30" rx="5" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>
  <text x="245" y="119" text-anchor="middle" font-size="10.5" fill="#334155">更新 & 算 o_t</text>
  <line x1="290" y1="115" x2="314" y2="115" stroke="#c85a48" stroke-width="1.3" marker-end="url(#arr2-red)"/>
  <rect x="320" y="100" width="92" height="30" rx="5" fill="#fee2e2" stroke="#f87171" stroke-width="1"/>
  <text x="366" y="119" text-anchor="middle" font-size="10.5" font-weight="600" fill="#7f1d1d">写全量 S_t</text>

  <!-- Beam 1 row -->
  <text x="40" y="160" font-size="11" font-weight="600" fill="#475569">Beam 1</text>
  <rect x="94" y="142" width="76" height="30" rx="5" fill="#fee2e2" stroke="#f87171" stroke-width="1"/>
  <text x="132" y="161" text-anchor="middle" font-size="10.5" font-weight="600" fill="#7f1d1d">读 S_{t-1}</text>
  <line x1="170" y1="157" x2="194" y2="157" stroke="#c85a48" stroke-width="1.3" marker-end="url(#arr2-red)"/>
  <rect x="200" y="142" width="90" height="30" rx="5" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>
  <text x="245" y="161" text-anchor="middle" font-size="10.5" fill="#334155">更新 & 算 o_t</text>
  <line x1="290" y1="157" x2="314" y2="157" stroke="#c85a48" stroke-width="1.3" marker-end="url(#arr2-red)"/>
  <rect x="320" y="142" width="92" height="30" rx="5" fill="#fee2e2" stroke="#f87171" stroke-width="1"/>
  <text x="366" y="161" text-anchor="middle" font-size="10.5" font-weight="600" fill="#7f1d1d">写全量 S_t</text>

  <!-- Dots -->
  <text x="245" y="192" text-anchor="middle" font-size="13" font-weight="700" fill="#94a3b8">⋮  × W 个并发 Beam (W = 256~512)</text>

  <!-- Bottleneck box -->
  <rect x="40" y="208" width="372" height="114" rx="8" fill="#fff5f5" stroke="#fecaca" stroke-width="1"/>
  <text x="54" y="229" font-size="11.5" font-weight="700" fill="#991b1b">核心痛点（极度 Memory-Bound）</text>
  <text x="54" y="250" font-size="11" fill="#475569">• 显存随 Beam 线性爆炸：Θ(W · d_v · d_k)</text>
  <text x="54" y="270" font-size="11" fill="#475569">• 每步读写 W 次完整矩阵，算术强度极低</text>
  <text x="54" y="290" font-size="11" fill="#475569">• Beam 分叉 / 重排：物理拷贝庞大的状态矩阵</text>
  <text x="54" y="310" font-size="10.5" fill="#991b1b" font-family="ui-monospace, SFMono-Regular, monospace">Kernel: fused_recurrent_gated_delta_rule_packed_decode</text>

  <!-- Right Panel: vLLM ReplaySSM -->
  <rect x="452" y="58" width="404" height="280" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>
  <rect x="452" y="58" width="404" height="32" rx="10" fill="#fffbeb"/>
  <rect x="452" y="80" width="404" height="10" fill="#fffbeb"/>
  <text x="468" y="79" font-size="12.5" font-weight="700" fill="#92400e">B. vLLM ReplaySSM（Checkpoint + 环形增量缓存）</text>

  <!-- ReplaySSM flow -->
  <rect x="468" y="102" width="96" height="42" rx="6" fill="#fef3c7" stroke="#f59e0b" stroke-width="1"/>
  <text x="516" y="120" text-anchor="middle" font-size="10.5" font-weight="700" fill="#78350f">Checkpoint h_0</text>
  <text x="516" y="135" text-anchor="middle" font-size="9.5" fill="#92400e">每 Beam 各自读取</text>

  <line x1="564" y1="123" x2="586" y2="123" stroke="#b45309" stroke-width="1.3" marker-end="url(#arr2-amber)"/>

  <rect x="592" y="102" width="118" height="42" rx="6" fill="#fff7ed" stroke="#fb923c" stroke-width="1"/>
  <text x="651" y="120" text-anchor="middle" font-size="10.5" font-weight="700" fill="#9a3412">重算 Prompt Tail ρ</text>
  <text x="651" y="135" text-anchor="middle" font-size="9.5" fill="#c2410c">未对齐块边界的尾部</text>

  <line x1="710" y1="123" x2="730" y2="123" stroke="#b45309" stroke-width="1.3" marker-end="url(#arr2-amber)"/>

  <rect x="736" y="102" width="104" height="42" rx="6" fill="#f0fdf4" stroke="#4ade80" stroke-width="1"/>
  <text x="788" y="120" text-anchor="middle" font-size="10.5" font-weight="700" fill="#166534">Ring Buffer</text>
  <text x="788" y="135" text-anchor="middle" font-size="9.5" fill="#15803d">追加 (d, k, g)</text>

  <!-- Flush bar -->
  <rect x="468" y="156" width="372" height="32" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="654" y="176" text-anchor="middle" font-size="10.5" fill="#334155">向量投影回放免矩阵重建；满 32 步（GDN_MAX_BUFFER_LEN）或块边界触发 Flush 写回 h_0</text>

  <!-- Limitation box -->
  <rect x="468" y="208" width="372" height="114" rx="8" fill="#fffbeb" stroke="#fde68a" stroke-width="1"/>
  <text x="482" y="229" font-size="11.5" font-weight="700" fill="#92400e">在生成式推荐（GR）大 Beam 下的结构性错配</text>
  <text x="482" y="250" font-size="11" fill="#475569">• 仍把每个 Beam 当独立请求：各自从 HBM 读一遍 h_0</text>
  <text x="482" y="270" font-size="11" fill="#475569">• 未区分共享 Prompt 与短 Decode：重复重算 Prompt Tail ρ</text>
  <text x="482" y="290" font-size="11" fill="#475569">• 缺少动态 Beam 树索引，无法跨 Beam 零拷贝共享历史</text>
  <text x="482" y="310" font-size="10.5" fill="#92400e" font-family="ui-monospace, SFMono-Regular, monospace">Kernel: fused_recurrent_gated_delta_rule_replayssm</text>
</svg>
<figcaption style="font-size: 13px; color: #64748b; margin-top: 8px;">图 2：vLLM FullState 与 ReplaySSM 架构对比。ReplaySSM 省去了每步大矩阵写回，但在大 Beam GR 场景下仍存在跨 Beam 重复读与尾部重算。</figcaption>
</figure>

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

<figure style="margin: 28px 0; text-align: center;">
<svg viewBox="0 0 880 390" width="100%" style="max-width: 880px; height: auto; background: #fafaf8; border: 1px solid #e2e8f0; border-radius: 12px; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', sans-serif;" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <marker id="arr3-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#0d7369"/>
    </marker>
    <marker id="arr3-navy" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#1e3a5f"/>
    </marker>
  </defs>

  <text x="24" y="30" font-size="13" font-weight="700" fill="#173b50" letter-spacing="0.5">FIGURE 3 · ONELA SHARED-CONTEXT 融合算子与动态血缘索引数据流</text>
  <line x1="24" y1="42" x2="856" y2="42" stroke="#e2e8f0" stroke-width="1"/>

  <!-- Left: HBM Read -->
  <rect x="24" y="64" width="164" height="246" rx="10" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="106" y="85" text-anchor="middle" font-size="11.5" font-weight="700" fill="#334155">HBM 显存（输入）</text>

  <rect x="36" y="100" width="140" height="66" rx="6" fill="#eef8f6" stroke="#0d7369" stroke-width="1.5"/>
  <text x="106" y="122" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0d7369">共享状态 S_ctx</text>
  <text x="106" y="140" text-anchor="middle" font-size="10" font-family="ui-monospace, SFMono-Regular, monospace" fill="#115c58">[d_v, d_k]</text>
  <text x="106" y="156" text-anchor="middle" font-size="9.5" fill="#475569">全请求仅存 1 份</text>

  <rect x="36" y="182" width="140" height="50" rx="6" fill="#f1f5f9" stroke="#94a3b8" stroke-width="1"/>
  <text x="106" y="202" text-anchor="middle" font-size="10.8" font-weight="700" fill="#1e3a5f">Ancestry Index</text>
  <text x="106" y="219" text-anchor="middle" font-size="10" font-family="ui-monospace, SFMono-Regular, monospace" fill="#475569">h_t(b, j) → 物理槽位</text>

  <rect x="36" y="244" width="140" height="52" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>
  <text x="106" y="264" text-anchor="middle" font-size="10.8" font-weight="700" fill="#334155">历史 GTR Pool</text>
  <text x="106" y="281" text-anchor="middle" font-size="10" font-family="ui-monospace, SFMono-Regular, monospace" fill="#64748b">r_j = (α_j, δ_j, k_j)</text>

  <!-- Arrow HBM -> SRAM -->
  <line x1="188" y1="133" x2="234" y2="133" stroke="#0d7369" stroke-width="2" marker-end="url(#arr3-teal)"/>
  <text x="211" y="122" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0d7369">Load Once</text>

  <line x1="188" y1="236" x2="234" y2="236" stroke="#1e3a5f" stroke-width="1.4" stroke-dasharray="4 2" marker-end="url(#arr3-navy)"/>
  <text x="211" y="226" text-anchor="middle" font-size="9.5" fill="#1e3a5f">按索引查</text>

  <!-- Center: GPU Thread Block (On-Chip) -->
  <rect x="242" y="58" width="422" height="258" rx="10" fill="#f4f9f8" stroke="#0d7369" stroke-width="1.8"/>
  <rect x="242" y="58" width="422" height="30" rx="10" fill="#0d7369"/>
  <rect x="242" y="78" width="422" height="10" fill="#0d7369"/>
  <text x="453" y="78" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">GPU Thread Block（片上 SRAM / 寄存器闭环 · 处理 B_V 行 × B_G 个 Beam）</text>

  <!-- On-chip SRAM S_ctx tile -->
  <rect x="258" y="100" width="390" height="38" rx="6" fill="#d6f0eb" stroke="#0d7369" stroke-width="1.2"/>
  <text x="453" y="117" text-anchor="middle" font-size="11" font-weight="700" fill="#115c58">片上共享缓存：S_ctx[B_V, d_k]（跨 B_G 个 Beam 复用，读取带宽直降 B_G 倍）</text>
  <text x="453" y="132" text-anchor="middle" font-size="10" fill="#0d7369">初始化向量投影：u_q = S_ctx · q_t ,  u_k = S_ctx · k_t</text>

  <!-- Arrows down to beam tiles -->
  <line x1="320" y1="138" x2="320" y2="158" stroke="#0d7369" stroke-width="1.4" marker-end="url(#arr3-teal)"/>
  <line x1="453" y1="138" x2="453" y2="158" stroke="#0d7369" stroke-width="1.4" marker-end="url(#arr3-teal)"/>
  <line x1="586" y1="138" x2="586" y2="158" stroke="#0d7369" stroke-width="1.4" marker-end="url(#arr3-teal)"/>

  <!-- Beam Tile 0 -->
  <rect x="258" y="164" width="122" height="138" rx="6" fill="#ffffff" stroke="#99d5cc" stroke-width="1.2"/>
  <text x="319" y="183" text-anchor="middle" font-size="11" font-weight="700" fill="#173b50">Beam Tile 0</text>
  <text x="319" y="203" text-anchor="middle" font-size="9.8" fill="#334155">1. 查 h_t(b, j) 取 r_j</text>
  <text x="319" y="222" text-anchor="middle" font-size="9.8" fill="#334155">2. 向量级回放 u_q, u_k</text>
  <text x="319" y="240" text-anchor="middle" font-size="9.5" fill="#0d7369">(不重建 d_v×d_k 矩阵)</text>
  <text x="319" y="261" text-anchor="middle" font-size="9.8" fill="#334155">3. 算输出 o_t</text>
  <text x="319" y="280" text-anchor="middle" font-size="9.8" fill="#334155">4. 算新增量 δ_t</text>

  <!-- Beam Tile 1 -->
  <rect x="392" y="164" width="122" height="138" rx="6" fill="#ffffff" stroke="#99d5cc" stroke-width="1.2"/>
  <text x="453" y="183" text-anchor="middle" font-size="11" font-weight="700" fill="#173b50">Beam Tile 1</text>
  <text x="453" y="203" text-anchor="middle" font-size="9.8" fill="#334155">复用同一份 S_ctx</text>
  <text x="453" y="222" text-anchor="middle" font-size="9.8" fill="#334155">零额外状态读取</text>
  <text x="453" y="245" text-anchor="middle" font-size="9.8" fill="#334155">独立片上回放</text>
  <text x="453" y="266" text-anchor="middle" font-size="9.8" fill="#0d7369">产出 o_t 与 r_t</text>

  <!-- Beam Tile BG-1 -->
  <rect x="526" y="164" width="122" height="138" rx="6" fill="#ffffff" stroke="#99d5cc" stroke-width="1.2"/>
  <text x="587" y="183" text-anchor="middle" font-size="11" font-weight="700" fill="#173b50">Beam Tile B_G-1</text>
  <text x="587" y="203" text-anchor="middle" font-size="9.8" fill="#334155">复用同一份 S_ctx</text>
  <text x="587" y="222" text-anchor="middle" font-size="9.8" fill="#334155">零额外状态读取</text>
  <text x="587" y="245" text-anchor="middle" font-size="9.8" fill="#334155">独立片上回放</text>
  <text x="587" y="266" text-anchor="middle" font-size="9.8" fill="#0d7369">产出 o_t 与 r_t</text>

  <!-- Arrow Block -> HBM Write -->
  <line x1="664" y1="190" x2="700" y2="190" stroke="#0d7369" stroke-width="2" marker-end="url(#arr3-teal)"/>

  <!-- Right: HBM Write -->
  <rect x="708" y="64" width="148" height="246" rx="10" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="782" y="85" text-anchor="middle" font-size="11.5" font-weight="700" fill="#334155">HBM 显存（写回）</text>

  <rect x="720" y="112" width="124" height="60" rx="6" fill="#f0fdf4" stroke="#4ade80" stroke-width="1.2"/>
  <text x="782" y="135" text-anchor="middle" font-size="11" font-weight="700" fill="#166534">Output o_t</text>
  <text x="782" y="154" text-anchor="middle" font-size="9.8" fill="#15803d">每 Beam 仅 1 向量</text>

  <rect x="720" y="192" width="124" height="96" rx="6" fill="#eef8f6" stroke="#0d7369" stroke-width="1.2"/>
  <text x="782" y="214" text-anchor="middle" font-size="11" font-weight="700" fill="#115c58">Append-only GTR</text>
  <text x="782" y="234" text-anchor="middle" font-size="10" font-family="ui-monospace, SFMono-Regular, monospace" fill="#0d7369">r_t = (α_t, δ_t, k_t)</text>
  <text x="782" y="254" text-anchor="middle" font-size="9.8" fill="#475569">仅 O(d_v + d_k)</text>
  <text x="782" y="272" text-anchor="middle" font-size="9.8" font-weight="700" fill="#0d7369">永不写回大矩阵!</text>

  <!-- Bottom Metric Badges -->
  <rect x="24" y="330" width="266" height="42" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>
  <text x="157" y="348" text-anchor="middle" font-size="10.5" fill="#64748b">状态写回流量下降</text>
  <text x="157" y="365" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0d7369">127× Reduction (vs FullState)</text>

  <rect x="307" y="330" width="266" height="42" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>
  <text x="440" y="348" text-anchor="middle" font-size="10.5" fill="#64748b">物理 DRAM 总流量下降 (O=3)</text>
  <text x="440" y="365" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0d7369">76.9× (FullState) / 39.9× (ReplaySSM)</text>

  <rect x="590" y="330" width="266" height="42" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>
  <text x="723" y="348" text-anchor="middle" font-size="10.5" fill="#64748b">算术强度跃升</text>
  <text x="723" y="365" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0d7369">40.0 FLOP/byte (提升 45.6×)</text>
</svg>
<figcaption style="font-size: 13px; color: #64748b; margin-top: 8px;">图 3：OneLA Shared-Context 融合算子。通过片上跨 Beam 复用 S_ctx、按血缘索引做向量回放并仅追加紧凑 GTR，彻底打破显存带宽瓶颈。</figcaption>
</figure>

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
