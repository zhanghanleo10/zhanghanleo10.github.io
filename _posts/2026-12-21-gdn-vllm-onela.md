---
layout: post
title: "OneLA 论文解读（Infra 视角 × 零基础吃透 LinearAttn）：结合 vLLM 与 Qwen3.5"
description: "从 Qwen3.5 的 GDN 递推与 vLLM 内核出发，用两轮 Beam Search 看 FullState、ReplaySSM 和 OneLA 如何管理状态，推导投影回放与祖先索引更新。"
date: 2026-12-21
category: "生成式推荐"
tags: [OneLA, GDN, Qwen3.5, vLLM, FullState, ReplaySSM, Beam Search, 生成式推荐]
reading_time: "约 25 分钟"
math: true
mermaid: true
---

> 论文：*OneLA: Scaling Linear-Attention Decoding to Large Beams in Generative Recommendation*（HKU × 快手，arXiv:2609.12399）
> **面向读者**：有 LLM 推理 / Infra 基础（熟悉 KV Cache、PagedAttention、Prefix Caching、HBM/SRAM、GEMV vs GEMM、Roofline），但**此前没接触过 Linear Attention / SSM / GDN**。
> 第 2～3 节讲 GDN 公式与 vLLM 的 Prefill、Decode 内核。第 4～6 节沿同一棵 Beam 树，比较 [FullState](#fullstate)、[ReplaySSM](#replayssm) 和 [OneLA](#onela)。

---

## 0. 全景速览：一句话抓住核心矛盾

同一段 Prompt 分出 512 条 Beam，最先要看的是这些 Beam 能共享哪些数据。

- **Full Attention** 追加新的 KV。多个 Beam 可以共享已有的完整缓存块，写入未满的尾块时可能需要复制。
- **GDN** 把历史压进一张固定大小的矩阵 $$S\in\mathbb{R}^{d_v\times d_k}$$。FullState 为每条活跃 Beam 保留自己的最新状态，序列变长不增加矩阵大小，Beam 数翻倍却会让状态容量翻倍。

| 方案 | 每个 Beam 存什么 | Beam 分叉 / 重排 | 单层状态容量（R=4, W=512, O=3） | 单层 DRAM 流量（O=3） | 核心算子算术强度 | GDN 延迟（O=3 / O=7） |
|---|---|---|---|---|---|---|
| **vLLM-FullState** | 各自 1 份完整 $$S$$（1 MiB/层） | 可重映射槽位，复制一份读写 2 MiB | ≈ 2051 MiB | ≈ 12.1 GiB | ≈ 0.88 FLOP/B | 3.00 / 10.9 ms |
| **vLLM-ReplaySSM** | 块边界 checkpoint + 独立重放 | 当新 request 从 checkpoint 重放 | 与 FullState 同量级 | ≈ 6.3 GiB | ≈ 1.94 FLOP/B | 1.20 / 4.06 ms |
| **OneLA** | **每请求一份 $$S_{ctx}$$，每条 Beam 每步约 8 KiB 的 GTR** | **只改祖先索引** | **36.3 MiB（56.5× ↓）** | **161 MiB（76.9× ↓）** | **40.0 FLOP/B（45.6× ↑）** | **0.0755 / 0.308 ms** |

**OneLA 让同一请求的所有 Beam 共用 Prompt 末尾的状态。** 每步只追加更新记录，分叉时[继承祖先索引](#beam-ancestry)，计算时[回放两个投影](#projection-replay)。

[![三种方案状态组织对比](/assets/images/gdn-vllm-onela/fig_state_layout.svg)](/assets/images/gdn-vllm-onela/fig_state_layout.svg)

*表中数据来自 [OneLA 论文图 8](https://arxiv.org/html/2609.12399v1#S4.SS4)。图示对应论文中的基线，FullState 的拷贝方式和 ReplaySSM 的前缀命中位置取决于实现。*

---

## 1. 背景：生成式推荐（GR）的大 Beam 负载特征

生成式推荐（OneRec、OneReason 等）把每个商品编码为一段很短的离散语义 ID（SID），例如 $$\mathbf{s}_i=(s_i^1,\dots,s_i^O)$$（输出长度 $$O=3\text{–}7$$，Decode 步数 $$T=O-1$$）。模型读入很长的用户历史行为 Prompt（$$L_{prompt} \approx 1\text{K–}10\text{K}$$），自回归生成 SID，再映射回商品。

和对话 LLM 不同，推荐系统一次要召回**几百个候选商品**，因此必须跑 **大 Beam Search**（$$W = 128\text{–}512$$）：每步把活跃 beam 在码本上展开，做全局 top-$$k$$ 截断。

```mermaid
flowchart LR
    P["长共享 Prompt x (用户行为序列, L=1K~10K)"] --> PF["Prefill 产出共享状态 S_ctx"]
    PF --> B0["Beam 0"]
    PF --> B1["Beam 1"]
    B0 --> C0["Child 0"]
    B0 --> C1["Child 1"]
    B0 --> C2["Child 2"]
    B1 --> C3["Child 3"]
    B1 -.->|"剪枝"| X["✗"]
```

记住这个负载的**三个极端不对称**：
1. **长共享前缀**：$$L_{prompt} \gg O$$（1K–5K vs 3–7），所有 beam 的绝大部分历史完全相同；
2. **超大宽度**：$$W \gg T$$（128–512 vs 2–6），beam 宽度成为比序列长度更可怕的扩展维度；
3. **每步动态重组**：全局 top-$$k$$ 导致每步都可能发生**重排（reorder）、扇出（fan-out，一父多子）、剪枝（prune）**。

---

## 2. 零基础吃透 GDN（Gated DeltaNet）与 Qwen3.5 架构

### 2.1 从 Softmax Attention 到 GDN：4 步演进直觉

如果你熟悉标准 Attention，只需 4 步就能完全看懂 GDN 在算什么：

#### ① 标准 Softmax Attention（你最熟悉的）

$$
o_t = \sum_{i=1}^{t} \frac{\exp(q_t^\top k_i)}{\sum_j \exp(q_t^\top k_j)}\, v_i
$$

因为有非线性 $$\exp(\cdot)$$，每次来新 $$q_t$$ 都必须把历史所有 $$k_1\dots k_t, v_1\dots v_t$$（KV Cache）重新扫一遍。计算 $$\mathcal{O}(L^2)$$，显存 $$\mathcal{O}(L)$$。

#### ② 朴素线性注意力（为什么要去掉 `exp` 和分母？）
如果去掉 $$\exp$$ 和分母，利用矩阵乘法结合律，把求和挪到 $$v_i k_i^\top$$ 里面：

$$
o_t = \sum_{i=1}^{t} v_i (k_i^\top q_t) = \Big(\underbrace{\sum_{i=1}^{t} v_i k_i^\top}_{S_t \in \mathbb{R}^{d_v \times d_k}}\Big)\, q_t \quad\Longrightarrow\quad S_t = S_{t-1} + v_t k_t^\top,\quad o_t = S_t q_t
$$

**为什么每来一个 token，只需多算一个外积？** 以第 4 个 token 为例，前三项已经算过了。

$$
S_4 = \underbrace{v_1 k_1^\top + v_2 k_2^\top + v_3 k_3^\top}_{S_3} + v_4 k_4^\top
$$

每一项只取决于对应 token 的 $$k_i$$ 和 $$v_i$$，与当前的 Query 无关。即使 $$q_3$$ 换成了 $$q_4$$，也能复用 $$S_3$$，只加上新 token 的外积 $$v_4 k_4^\top$$，再用 $$q_4$$ 读出 $$o_4 = S_4 q_4$$。

**从矩阵维度与 Infra 视角拆解，为什么必须去掉这两样东西？**

1. **去掉 `exp`：为了解锁“矩阵乘法结合律”，彻底消灭 $$L$$ 维度**
   - 设历史 $$K, V \in \mathbb{R}^{L \times d}$$，当前 $$q_t \in \mathbb{R}^{1 \times d}$$。
   - **有 `exp` 时**：$$o_t = \text{softmax}\big(\underbrace{q_t K^\top}_{1 \times L}\big)\, V$$。非线性的 `exp` 把 $$q_t$$ 和 $$K$$ 死死“焊”在一起，没法拆成有限维的 $$f(q_t)\cdot g(k_i)$$，因此必须在 $$q_t$$ 到来后重扫整个长度为 $$L$$ 的 KV Cache。
   - **去掉 `exp` 后**：括号可以从左边挪到右边——

     $$
     (q_t K^\top)\, V \;=\; q_t\, \underbrace{(K^\top V)}_{d \times d}
     $$

     这里用行向量写法，$$K^\top V$$ 就是上面 $$S_t$$ 的转置。推理时只需保留这个固定大小的 $$d \times d$$ 矩阵，无需逐个缓存历史 token 的 K 和 V。
   - 这也是 **“Linear（线性）”Attention** 名字的真正含义：并非整个模型没有非线性（FFN、Conv+SiLU、门控都是非线性的），而是去掉了套在 $$q^\top k$$ 外面的非线性 `exp`。

2. **去掉分母：为了数值稳定与算子简洁（由现代归一化层接管）**
   - 早期线性注意力（如 2020 年 *Transformers are RNNs*）其实保留了分母：$$o_t = \frac{S_t\, \phi(q_t)}{z_t^\top \phi(q_t)}$$，其中 $$z_t = \sum \phi(k_i) \in \mathbb{R}^d$$ 也是 $$\mathcal{O}(1)$$ 大小，不阻碍压缩。
   - 但现代线性注意力（RetNet、GLA、Mamba2、DeltaNet、GDN）几乎全部抛弃了显式分母，原因有三：
     - **防除零 / 数值爆炸**：有分母就必须强行约束 $$\phi(x) \ge 0$$（限制 $$q, k$$ 表达负相关），且引入衰减门后分母接近 0 时仍易梯度爆炸；
     - **已有更稳的替代品**：在 Qwen3.5 的 GDN 中，前面有 **$$q, k$$ 的 L2Norm**，中间有 **$$\alpha_t$$ 衰减与 Delta-Rule**，输出后有 **Gated RMSNorm**，共同接管了“控制输出尺度”的职责；
     - **Kernel 友好**：去掉除法后递推变成纯乘加线性代数，分块并行 Triton Kernel（`chunk_gated_delta_rule`）和 OneLA 投影回放都更干净高效。

3. **代价与局限**：
   - **失去 `exp` 的“赢家通吃”尖锐性**（精确检索/大海捞针变弱），且朴素加法**只写不擦**，序列一长记忆矩阵很快饱和糊成一团——这正是下面引入 $$\alpha_t$$ 遗忘门、$$\beta_t$$ Delta-Rule，以及 Qwen3.5 每隔 3 层插 1 层 FullAttn 的直接动因。

#### ③ 门控线性注意力（GLA / Mamba-2 思路：加入遗忘门 $$\alpha_t$$）

沿用上面的 4 个 token，记每次写入的外积为 $$M_i=v_i k_i^\top$$。朴素线性注意力只做累加，旧信息不会自动淡出。以 Mamba-2 的标量门控为例，每个头在写入前先把旧状态乘以 $$\alpha_t$$。

$$
S_t = \alpha_t S_{t-1} + v_t k_t^\top \qquad (0 < \alpha_t < 1)
$$

假设 $$S_0=0$$，每步都保留一半旧状态。把递推式展开到第 4 步，看看每一项还剩多少。

$$
S_4 = \tfrac18 M_1 + \tfrac14 M_2 + \tfrac12 M_3 + M_4
$$

第一项 $$M_1$$ 已经减半三次，刚写入的 $$M_4$$ 还没衰减。模型会根据当前输入调整 $$\alpha_t$$，但**同一步里，一个头的所有旧信息都乘同一个系数**。如果只想更新用户的兴趣，又想保留城市信息，怎么办？

#### ④ DeltaNet → Gated DeltaNet（GDN：为什么必须“先查旧值 → 算差值 → 再覆盖”？）

**为什么要算新旧值的差？** 假设要把鞋码从 42 改成 43，直接加 43 会得到 85。要用加法实现覆盖，只需加上差值 $$43-42=1$$。

先看不带遗忘门的 DeltaNet。用当前的 $$k_t$$ 查询旧状态，读出的 $$S_{t-1}k_t$$ 就是这里的“旧值”。上一个 token 的 $$v_{t-1}$$ 可能对应完全不同的 Key。

沿用外积更新，设要加的向量为 $$x$$。目标是**更新后用同一个 Key 查，恰好读出新值**，即 $$S_t k_t=v_t$$。由于 $$k_t$$ 已归一化，可以直接反推 $$x$$。

$$
\begin{aligned}
S_t &= S_{t-1} + x k_t^\top \\
v_t = S_t k_t &= S_{t-1} k_t + x \underbrace{(k_t^\top k_t)}_{1} \\
\Rightarrow\quad x &= \boxed{v_t - S_{t-1} k_t}
\end{aligned}
$$

**旧值已经正确时，差值为零，状态自然保持不变。** 如果只想修正一部分，就用 $$\beta_t$$ 控制写入比例。

$$
S_t = S_{t-1} + \beta_t (v_t - S_{t-1} k_t) k_t^\top
$$

再加回遗忘门，先把旧状态衰减到 $$\alpha_t S_{t-1}$$，再计算还差多少，就得到 **Gated DeltaNet（GDN，论文式 1）**。

$$
S_t = \alpha_t S_{t-1} + \underbrace{\beta_t \big(v_t - \alpha_t S_{t-1} k_t\big)}_{\delta_t}\, k_t^\top,\qquad o_t = S_t q_t
$$

**有了 Delta Rule，为什么还要衰减？** 假设用户从打篮球转向登山，代表篮球的 $$k_j$$ 与代表登山的 $$k_t$$ 正交。用 $$k_j$$ 读回更新后的状态，纠偏项恰好为零。

$$
S_t k_j = \alpha_t S_{t-1} k_j + \delta_t \underbrace{(k_t^\top k_j)}_{0}
= \alpha_t S_{t-1} k_j
$$

只要后续的 Key 都与 $$k_j$$ 正交，DeltaNet（$$\alpha_t=1$$）就会一直保留这条旧记忆。若每步取 $$\alpha_t=0.8$$，十步后它只剩原来的 $$0.8^{10}\approx 11\%$$。

**为什么算差值时，旧值也要乘 $$\alpha_t$$？** 因为更新从衰减后的读数 $$u=\alpha_t S_{t-1}k_t$$ 开始。用归一化的 $$k_t$$ 读回更新后的状态，可以验证这一点。

$$
\begin{aligned}
S_t k_t &= u + \beta_t (v_t-u)\underbrace{(k_t^\top k_t)}_{1} \\
        &= (1-\beta_t)u + \beta_t v_t
\end{aligned}
$$

以完全覆盖（$$\beta_t=1$$）为例，旧值从 10 衰减到 8，要写入 20，就得补上 $$20-8=12$$。如果仍按衰减前的 10 算差值，最终只能读出 $$8+(20-10)=18$$。

| 符号 | 维度（单头） | 含义（对照 KV Cache 理解） |
|---|---|---|
| $$S_{t-1}, S_t$$ | $$d_v \times d_k$$ | 固定大小的递归状态矩阵（替代随 $$L$$ 增长的 KV Cache） |
| $$q_t, k_t$$ | $$d_k$$ | Query（查询向量）、Key（写入地址/标签），均做过 L2Norm（$$\lVert k_t\rVert^2=1$$） |
| $$v_t$$ | $$d_v$$ | Value（希望写入的新内容） |
| $$\alpha_t \in (0,1)$$ | 标量 | 状态衰减/遗忘门（由 $$\exp(g_t)$$ 算得） |
| $$\beta_t \in (0,1)$$ | 标量 | Delta-Rule 写入强度/学习率（由 $$\sigma(b_t)$$ 算得） |
| $$S_{t-1} k_t$$ | $$d_v$$ | 用 $$k_t$$ 从衰减前的旧状态里“读出的旧值” |

**用一个 2×2 矩阵验证。** 假设第一列记录兴趣，第二列记录城市，对应两个正交的键 $$k_A=[1,0]^\top$$ 和 $$k_B=[0,1]^\top$$。现在要把兴趣从篮球 $$[10,0]^\top$$ 更新为做饭 $$[0,20]^\top$$。直接加新值会读出 $$[10,20]^\top$$。用 DeltaNet 更新，取 $$\beta_t=1$$，加上差值 $$[0,20]^\top-[10,0]^\top=[-10,20]^\top$$ 就能抵消原来的 10。

$$
S_3 =
\underbrace{\begin{bmatrix}10&0\\0&5\end{bmatrix}}_{S_2}
+ \begin{bmatrix}-10\\20\end{bmatrix}\begin{bmatrix}1&0\end{bmatrix}
= \begin{bmatrix}0&0\\20&5\end{bmatrix}
$$

城市这一列保持不变，因为 $$k_A^\top k_B=0$$。实际的 Key 未必正交，更新一个 Key 也可能影响其他 Key 的读数。从朴素线性注意力的展开式就能看出，旧值是按 Key 的相似度加权的结果。

$$
S_{t-1}k_t = \left(\sum_{i=1}^{t-1} v_i k_i^\top\right) k_t
= \sum_{i=1}^{t-1}v_i(k_i^\top k_t)
$$

**为什么说 $$\beta_t$$ 控制修正幅度？** 把 DeltaNet 的更新式右乘单位向量 $$k_t$$，就能看出读数从旧值向新值移动了多少。

$$
S_t k_t=(1-\beta_t)S_{t-1}k_t+\beta_t v_t
$$

例如 $$\beta_t=0.5$$ 时，鞋码的读数就从 42 变成 42.5。这个更新也等价于对误差 $$\mathcal{L}(S)=\tfrac12\lVert S k_t-v_t\rVert^2$$ 做一步梯度下降，步长为 $$\beta_t$$。

$$
\nabla_S\mathcal{L}(S_{t-1})=(S_{t-1}k_t-v_t)k_t^\top,\qquad
S_t=S_{t-1}-\beta_t\nabla_S\mathcal{L}(S_{t-1})
$$

**把 GDN 的差值展开**，先减去 $$k_t$$ 方向上部分旧值，再加上同一比例的新值。提取公因子，就得到后面分块计算用到的状态转移矩阵。

$$
\begin{aligned}
S_{\text{erased}} &= \alpha_t S_{t-1} - \beta_t (\alpha_t S_{t-1} k_t) k_t^\top \\
S_t &= S_{\text{erased}} + \beta_t v_t k_t^\top \\
    &= \alpha_t S_{t-1}(I-\beta_t k_t k_t^\top) + \beta_t v_t k_t^\top
\end{aligned}
$$

**历史演进脉络：为什么 2021 年就有 DeltaNet，直到 2025 年才火起来？（Infra 是关键分水岭）**

```mermaid
flowchart TD
    A["① 2020 Linear Transformer: S_t = S_{t-1} + v_t k_t^T (去 exp 消灭 L, 但只加不擦记忆差)"] --> B
    A --> C
    B["② 2021 DeltaNet (Schlag et al.): 引入 Householder 擦除 I - β k k^T (记忆强, 但转移矩阵稠密且每步变, 无法并行训练吃满 TensorCore, 冷落 3 年)"]
    C["③ 2023-2024 门控衰减派先火 (RetNet / GLA / Mamba-2): 标量/对角衰减易做分块 GEMM, 但不能精准覆写"]
    B -->|"2024 Infra 破局: WY 表示合并连续 Householder -> Chunkwise GEMM (NeurIPS 2024)"| D["④ 2025 Gated DeltaNet (ICLR 2025): 衰减门 α_t + 精准擦写 β_t 大一统 (强记忆 + 吃满 TensorCore)"]
    C --> D
    D --> E["⑤ 2025-2026 工业落地: Qwen3-Next / Qwen3.5 (3xGDN + 1xFullAttn) -> 大 Beam 推荐暴露 W 瓶颈 -> OneLA"]
    style D fill:#cdeedd,stroke:#1d7a4f
    style E fill:#dbe7f7,stroke:#3a5a8c
```

- **2021 → 2024 被卡 3 年的原因**：Mamba-2 / GLA 的状态转移只是标量/对角衰减 $$\alpha_t$$，容易写成并行扫描和分块 GEMM；而 DeltaNet 每步的状态转移矩阵 $$I - \beta_t k_t k_t^\top$$ 是**随时间变化的稠密矩阵**，当年只能按 token 串行循环，吃不满 GPU TensorCore，没法扩到大模型。
- **2024 年 WY 表示破局（NeurIPS 2024）**：FLA 库作者 Songlin Yang 等人引入数值线性代数里的 **WY Representation**，把一个 Chunk（如 64 个 token）内连乘的多个 Householder 变换合并成纯矩阵乘（GEMM）——这正是 vLLM Prefill 内核 **`chunk_gated_delta_rule`** 的底层来源！
- **2025 年大一统（ICLR 2025）**：把 Mamba-2 的全局衰减 $$\alpha_t$$ 和 DeltaNet 的精准擦写 $$\beta_t$$ 合体为 **Gated DeltaNet**，随后落地到 Qwen3-Next / Qwen3.5，并引出了大 Beam 推荐下的 **OneLA**。

**为什么算当前 token 只需要两个投影向量？** 把状态更新式代入 $$o_t=S_t q_t$$，先算点积 $$k_t^\top q_t$$，就能直接得到输出，无需构造新矩阵 $$S_t$$。

$$
\begin{aligned}
\delta_t &= \beta_t\big(v_t-\alpha_t\underbrace{(S_{t-1}k_t)}_{u_k}\big) \\
o_t &= (\alpha_t S_{t-1}+\delta_t k_t^\top)q_t \\
    &= \alpha_t\underbrace{(S_{t-1}q_t)}_{u_q}
       +\delta_t\underbrace{(k_t^\top q_t)}_{\text{标量}}
\end{aligned}
$$

这里的“投影”就是用旧状态矩阵乘一个向量。用 $$u_k$$ 算出纠偏量 $$\delta_t$$，再把 $$u_q$$ 乘以衰减系数，加上这次写入对查询的贡献，就得到了输出。**这两个向量只够算当前一步。** [第 6.3 节](#projection-replay)用第 3 个 token 演示 OneLA 如何从共享状态和更新记录算出本步的投影。

### 2.2 Qwen3.5-0.8B 宏观结构与 GDN 层完整数据流

论文端到端评测使用的是 **Qwen3.5-0.8B**（24 层混合架构，`full_attention_interval = 4`，即 **3 层 GDN + 1 层 FullAttn** 循环 6 次）：

```mermaid
flowchart TD
    E["Token Embedding (hidden=1024)"] --> G1
    subgraph REP["× 6 组（共 24 层）"]
        direction TB
        G1["Layer 4k+1: Gated DeltaNet + FFN"] --> G2["Layer 4k+2: Gated DeltaNet + FFN"]
        G2 --> G3["Layer 4k+3: Gated DeltaNet + FFN"]
        G3 --> A1["Layer 4k+4: FullAttn (Gated GQA) + FFN"]
    end
    A1 --> N["Final RMSNorm"] --> H["LM Head → SID logits"]
    style G1 fill:#cdeedd,stroke:#1d7a4f
    style G2 fill:#cdeedd,stroke:#1d7a4f
    style G3 fill:#cdeedd,stroke:#1d7a4f
    style A1 fill:#dbe7f7,stroke:#3a5a8c
```

#### 一个 token 如何走完单层 GDN？

以 0.8B 的单步 Decode 为例，输入 $$x_t$$ 是经过 RMSNorm 的 1024 维向量。从 [vLLM 的两组输入投影](https://github.com/vllm-project/vllm/blob/f2f9edcac30d128bc090a3c032e4ba125716a641/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1397-L1520) 出发，数据分三路。**只有 Q、K、V 经过短卷积**，$$a,b$$ 控制记忆更新，$$z$$ 直接送到输出端。

```mermaid
flowchart TD
    X["输入 x_t（1024）"] --> P1["in_proj_qkvz（8192）"]
    X --> P2["in_proj_ba（32）"]
    P1 -->|QKV 6144| CV["因果卷积（窗口 4）+ SiLU"]
    CV --> NQ["Q、K 做 L2Norm，Q 再除以 √128"]
    P2 --> GT["a → 衰减门 α，b → 更新门 β"]
    NQ -->|Q、K、V| REC["Delta Rule 更新状态，再用 Q 读取"]
    GT --> REC
    REC -->|输出 o| RN["逐头 RMSNorm × SiLU(z)"]
    P1 -->|z 2048| RN
    RN --> OP["拼接 16 个头，out_proj 从 2048 映射到 1024"]
    style REC fill:#fff3c4,stroke:#b08900
    style CV fill:#fde2c4,stroke:#b5651d
```

**先用 Key 纠偏，再用 Query 读出。** 对每个头，把更新后的 $$S_t$$ 代入 $$o_t=S_tq_t$$，就能看清历史和当前写入各贡献了多少。

$$
\begin{aligned}
\bar S_t &= \alpha_t S_{t-1}, \qquad \delta_t = \beta_t(v_t-\bar S_t k_t) \\
S_t &= \bar S_t+\delta_t k_t^\top \\
o_t &= S_t q_t = \underbrace{\bar S_t q_t}_{\text{历史贡献}}
       +\underbrace{\delta_t(k_t^\top q_t)}_{\text{本次写入的贡献}} \\
y_t &= \underbrace{\frac{\gamma\odot o_t}{\sqrt{\lVert o_t\rVert_2^2/128+\epsilon}}}_{\operatorname{RMSNorm}(o_t)}
       \odot\operatorname{SiLU}(z_t)
\end{aligned}
$$

其中 $$\gamma$$ 是 RMSNorm 的可学习权重。每个头的 $$\alpha_t,\beta_t$$ 都是标量，$$z_t$$ 有 128 个分量。把 $$z_t$$ 的某一维设为 0，只会关掉该维的输出，不影响写入 $$S_t$$ 的内容。

下面是 [FullState 单步递推](https://github.com/vllm-project/vllm/blob/f2f9edcac30d128bc090a3c032e4ba125716a641/vllm/third_party/flash_linear_attention/ops/fused_recurrent.py#L289-L341)的伪代码，省略批次、张量并行和精度转换。`conv_step` 包含 SiLU，并把最近 3 步的卷积前 QKV 留给下一步。[第 2.3 节](#23-两大前置算子详解causal-conv1d-与-fused_gdn_gating)展开卷积和门控计算。

```python
def gdn_step(x, conv, S):
    p, z = in_proj_qkvz(x).split([6144, 2048])
    b, a = in_proj_ba(x).chunk(2)
    p, conv = conv_step(p, conv, activation="silu")
    q, k, v = p.reshape(3, 16, 128)
    q, k = l2norm(q) / sqrt(128), l2norm(k)

    g = -exp(A_log) * softplus(a + dt_bias)
    alpha, beta = exp(g), sigmoid(b)
    S = alpha[:, None, None] * S              # [16, 128, 128]
    old = einsum("hvk,hk->hv", S, k)         # 每头读出 128 维旧值
    delta = beta[:, None] * (v - old)
    S = S + einsum("hv,hk->hvk", delta, k)
    o = einsum("hvk,hk->hv", S, q)
    y = rmsnorm(o) * silu(z.reshape(16, 128))
    return out_proj(y.flatten()), conv, S
```

返回的 1024 维输出与残差相加，再经 RMSNorm 进入 FFN。`conv` 和 `S` 留在本层，供下一个 token 使用。

| Qwen3.5-0.8B 关键参数 | GDN 层（18 层） | FullAttn 层（6 层） |
|---|---|---|
| Head 配置 | $$H_K = 16,\ H_V = 16,\ d_k = d_v = 128$$ | GQA：$$H_Q = 8,\ H_{KV} = 2,\ \text{head\_dim} = 256$$ |
| 局部短卷积 | `kernel_size = 4`（需存前 3 个 token，36 KiB/层） | 无 |
| 核心状态大小（每层） | **SSM State = $$16 \times 128 \times 128 \times 4\text{B} = 1\text{ MiB / beam}$$（FP32）** | **KV Cache = $$2 \times 2 \times 256 \times 2\text{B} = 2\text{ KiB / token}$$（BF16）** |

**两份缓存各自记住什么？**

| 维度 | 状态①：Conv State（短因果卷积状态） | 状态②：SSM State（Delta-Rule 递归状态 $$S_t$$） |
|---|---|---|
| **数据结构** | 长度为 `kernel_size - 1 = 3` 的 **FIFO 滑动窗口**，原样缓存最近 3 个 token 的卷积前 $$(q, k, v)$$ 向量 | $$H_V \times d_v \times d_k$$ 的 **关联记忆矩阵**（压缩了从第 1 个 token 到当前步的全部历史） |
| **核心作用** | **局部 n-gram 特征融合 + 隐式位置偏移（短程无损）** | **长程全局历史压缩与动态检索（长程有损）** |
| **精度与原因** | **BF16**：只存最近 3 步的原始输入，无跨步误差累积 | **FP32**：跨越几千步原地连乘累加，用 BF16 极易产生数值漂移和精度坍塌 |
| **显存体积（单层/beam）** | $$6144 \times 3 \times 2\text{ B} = \mathbf{36\text{ KiB}}$$（18 层 2048 beam 合计仅 ~1.3 GiB） | $$16 \times 128 \times 128 \times 4\text{ B} = \mathbf{1\text{ MiB}}$$（18 层 2048 beam 合计 **36 GiB**，差 **28 倍**） |
| **vLLM Decode 更新** | `causal_conv1d_update`：窗口左移 1 格、塞入新 token | `fused_recurrent_gated_delta_rule`：读整张 1 MiB 矩阵 → 递推更新 → 写回 1 MiB |

GDN 的 Q、K 不用 RoPE。处理相邻的“A → B”时，短卷积能让 B 的 Key 带上 A 的信息，帮助识别重复出现的局部模式。更早的历史由 $$S$$ 汇总。单层每个 Beam 的 $$S$$ 约为卷积缓存的 28 倍，FullState 每步还要读写整张矩阵，因此 OneLA 用共享状态和 GTR 回放来减少这部分读写。

#### 从 Qwen3.5-0.8B 到 35B-A3B，GVA 如何影响 OneLA？

两款模型都按 **3 层 GDN + 1 层 FullAttn** 循环。35B-A3B 把 Dense FFN 换成 MoE，每个 token 激活约 3B 参数。对 OneLA 来说，关键变化在 GDN 的头数。

| 文本解码器 | [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B#model-overview) | [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B#model-overview) |
|---|---|---|
| 总层数（GDN + FullAttn） | 24（18 + 6） | 40（30 + 10） |
| 隐藏维度 | 1024 | 2048 |
| 每层 FFN | Dense，中间维度 3584 | MoE，256 选 8 + 1 个共享专家，每个专家中间维度 512 |
| FullAttn 的 Q / KV 头数（每头 256 维） | 8 / 2 | 16 / 2 |
| GDN 的 QK / V 头数（每头 128 维） | 16 / 16 | **16 / 32** |
| 单层单 Beam 的完整 GDN 状态矩阵（FP32） | 1 MiB | 2 MiB |
| 单层单 Beam 每步的 GTR（估算） | 8,224 B | 12,352 B |

**为什么单层状态翻倍，每条记录只增约 50%？** 35B-A3B 的 GDN 采用 [Grouped Value Attention（GVA）](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py#L459-L465)，每两个 V 头共用一组 Q、K。每个 V 头都有独立的 $$S$$，所以状态矩阵从 16 张增至 32 张。[OneLA 的更新记录（GTR）](#onela-gtr)按 V 头保存 $$\alpha,\delta$$，按 K 头保存 $$k$$。三个字段都用 BF16 时，每条记录只需存 16 份 $$k$$，比按 V 头复制省 4 KiB。

$$
2\big[\underbrace{32(1+128)}_{\text{每个 V 头的 }\alpha,\delta}
+ \underbrace{16\times128}_{\text{共享的 }k}\big]
=12{,}352\ \text{B}
$$

**[投影回放](#projection-replay)时还能复用什么？** 对同一 Beam 的同一条历史记录，同组两个 V 头可以复用 $$k_j^\top q_t$$ 和 $$k_j^\top k_t$$ 两个点积结果。由于状态不同，两个头仍需各自更新投影向量 $$u_q,u_k$$。

容量估算忽略对齐和索引开销，点积复用取决于内核实现。[OneLA 论文的整模评测](https://arxiv.org/html/2609.12399v1#S4.SS1)仅覆盖 0.8B。

### 2.3 两大前置算子详解：Causal Conv1d 与 `fused_gdn_gating`

[![Causal Conv1d 与 fused_gdn_gating 计算示意图](/assets/images/gdn-vllm-onela/fig_conv1d_and_gating.svg)](/assets/images/gdn-vllm-onela/fig_conv1d_and_gating.svg)

*Causal Conv1d 与 fused_gdn_gating 计算示意图（点击可查看原尺寸 SVG）*

#### ① `Causal Conv1d`（因果一维深度卷积，Causal Depthwise Conv1d）
- **三个关键词**：**1D**（只沿序列时间维 $$t$$ 滑窗，`kernel_size = 4`）、**Causal**（只看 $$[t-3, t-2, t-1, t]$$，绝不偷看未来；序列开头缺位补 0）、**Depthwise**（`groups = D`，6144 个通道各自独立一套长度为 4 的权重，通道间互不交叉）。
- **逐通道计算**时，Qwen3.5 的卷积不带偏置。下式的 $$x_{t,c}$$ 表示卷积前 QKV 的第 $$c$$ 个通道。

  $$
  y_{t, c} = \text{SiLU}\!\Big(w_{c,0}\, x_{t-3, c} + w_{c,1}\, x_{t-2, c} + w_{c,2}\, x_{t-1, c} + w_{c,3}\, x_{t, c}\Big)
  $$

- **具体手算（对照上图左侧，缩成 2 通道）**：
  - Prefill 读完 $$t=0\dots 3$$（$$[1,10],[2,20],[3,30],[4,40]$$）后，只把最后 3 个**卷积前原始输入**落盘进 `conv_state` = $$\begin{bmatrix}2&3&4\\20&30&40\end{bmatrix}$$。
  - Decode 新来 $$x_4 = [5, 50]$$：通道 0 用窗口 `[2,3,4,5]` 与权重 `[0.1,0.2,0.3,0.4]` 做点积得 $$4.0 \xrightarrow{\text{SiLU}} 3.93$$；通道 1 独立用 `[20,30,40,50]` 与 `[0,0,0.5,0.5]` 得 $$45.0 \xrightarrow{\text{SiLU}} 45.0$$；同时 `conv_state` 左移一格更新为 $$\begin{bmatrix}3&4&5\\30&40&50\end{bmatrix}$$。

#### ② `fused_gdn_gating`（GDN 融合门控计算核）
- **计算公式（vLLM / Qwen3.5 实现）**：把 `in_proj_ba` 为每个 head 产出的原始实数 $$(a, b)$$ 映射成数值安全的对数衰减门 $$g$$ 和写入强度 $$\beta$$：

  $$
  g = -\exp(A_{\text{log}}) \cdot \text{softplus}(a + dt_{\text{bias}}) < 0, \qquad \beta = \sigma(b) \in (0, 1)
  $$

  - 后续递推中取 $$\alpha_t = \exp(g_t)$$，因为 $$g < 0$$，所以 **$$\alpha_t$$ 严格锁死在 $$(0, 1)$$ 内**（绝不会 $$>1$$ 导致状态爆炸）；先存对数形式 $$g$$ 还能让 Prefill 分块并行用对数前缀和 `cumsum(g)` 代替连乘，避免数值下溢。
- **数值直觉（设 $$A_{\text{log}}=0,\ dt_{\text{bias}}=0$$）**：
  - 普通延续词（$$a=-3, b=-2$$）$$\implies g=-0.049,\ \alpha \approx \mathbf{0.952},\ \beta \approx \mathbf{0.119}$$（旧记忆保留 95.2%，轻轻写入 11.9%）；
  - 话题突变（$$a=+2, b=+3$$）$$\implies g=-2.127,\ \alpha \approx \mathbf{0.119},\ \beta \approx \mathbf{0.953}$$（旧记忆瞬间清空 88%，强力覆写 95.3%）。
- **为什么要融合（`fused_`）**：原生 PyTorch 会把上面两行公式拆成 5～6 个零碎 CUDA Kernel（`add → softplus → exp → neg → mul → sigmoid`），每步伴随多次 CPU Kernel Launch 与中间张量 HBM 往返（18 层就是近 100 次 Launch）；vLLM 的 `fused_gdn_gating` 把它们压进 **1 个 Triton Kernel**，读一次 HBM、全部计算在片上寄存器内完成、只写回一次最终的 $$(g, \beta)$$。

---

## 3. GDN 在 vLLM 中是怎么计算的？

在 vLLM（V1 架构）中，Qwen3-Next / Qwen3.5 这类混合模型的执行分为 **存储管理（Hybrid KV Cache Manager）** 和 **双路径计算核（Prefill vs Decode）** 两块：

### 3.1 Prefill vs Decode：完全不同的计算形态（彻底讲透，不堆黑话）

Prefill 和 Decode 用同一条 GDN 更新公式。Prefill 可以把一整块 token 的计算合并成矩阵乘法（GEMM），常规 Decode 每条序列每步只有一个新 token，主要做矩阵乘向量（GEMV）。

[![vLLM 中 GDN 的 Prefill vs Decode 执行核对比](/assets/images/gdn-vllm-onela/fig_vllm_prefill_vs_decode.svg)](/assets/images/gdn-vllm-onela/fig_vllm_prefill_vs_decode.svg)

*点击查看原图。图中 Prefill 的状态按正文的 $$S^\top$$ 排列，Stage 4 更新状态时的 $$K_c$$ 已按每次写入到块尾的衰减加权。*

---

#### ① Prefill 阶段（`chunk_gated_delta_rule`）：怎么把“死串行”变成“大矩阵并行”？

Prefill 时，这一层可以提前算好整段 Prompt 的 $$Q,K,V,\alpha,\beta$$。每 64 个 token 组成一块（Chunk）。怎样让**块内所有 token 都只读同一个入口状态 $$S_0$$**？难点在于第 2 个 token 查到的旧值里，已经包含第 1 个 token 的写入。

##### 消掉了中间状态，为什么还得等上一个 token？

先令 $$\alpha_i=1$$。如果每个 token 都直接查 $$S_0$$，得到的初始纠偏量是 $$r_i=\beta_i(v_i-S_0k_i)$$。把 $$S_1=S_0+\delta_1k_1^\top$$ 代入第 2 步，看看它和真实纠偏量差多少。

$$
\begin{aligned}
\delta_1 &= r_1 \\
\delta_2 &= \beta_2\big(v_2-(S_0+\delta_1k_1^\top)k_2\big) \\
         &= r_2-\underbrace{\beta_2(k_1^\top k_2)}_{a}\delta_1
\end{aligned}
$$

中间状态 $$S_1$$ 消掉了，但 $$\delta_2$$ 还依赖 $$\delta_1$$。继续展开第 3 步，令 $$b=\beta_3(k_1^\top k_3)$$、$$c=\beta_3(k_2^\top k_3)$$，把前两步的结果都代进去。

$$
\begin{aligned}
\delta_3 &= r_3-b\delta_1-c\delta_2\\
         &= r_3-br_1-c(r_2-ar_1)\\
         &= r_3-cr_2+(ca-b)r_1
\end{aligned}
$$

**为什么是 $$ca-b$$？** 第 1 步的写入直接影响第 3 步，贡献 $$-b$$。它还会改变第 2 步的纠偏量，再由第 2 步影响第 3 步，贡献 $$(-c)(-a)=ca$$。两条路径合起来，第 3 步就能直接用 $$r_1,r_2,r_3$$ 算出结果。

把每个 token 的向量写成一行。矩阵 $$T$$ 的系数只依赖 Key 和 $$\beta$$，三个 $$r_i$$ 又能同时算出，所以一次矩阵乘法就能得到全部纠偏量。

$$
\underbrace{\begin{bmatrix}
\delta_1^\top\\\delta_2^\top\\\delta_3^\top
\end{bmatrix}}_{\Delta}
=
\underbrace{\begin{bmatrix}
1&0&0\\-a&1&0\\ca-b&-c&1
\end{bmatrix}}_{T}
\underbrace{\begin{bmatrix}
r_1^\top\\r_2^\top\\r_3^\top
\end{bmatrix}}_{R}
$$

##### 64 个 token 怎么一起算？U 和 W 从哪来？

推广到第 $$i$$ 步，把前面每次写入对当前读数的影响移到左边，就得到一个下三角方程组。

$$
\delta_i+\sum_{j<i}\underbrace{\beta_i(k_i^\top k_j)}_{A_{ij}}\delta_j=r_i
\quad\Longrightarrow\quad (I+A)\Delta=R
$$

令 $$B=\operatorname{diag}(\beta)$$。用 $$KK^\top$$ 一次算出块内所有 Key 的内积，只保留严格下三角，因为纠偏时只能读到之前的写入。

$$
A=\operatorname{tril}(BKK^\top,-1),\qquad T=(I+A)^{-1}
$$

求出 $$64\times64$$ 的矩阵 $$T$$，就完成了整块的代入消元。把 $$r_i$$ 按行写成 $$R=B(V-KS_0^\top)$$，再用分配律把入口状态单独提出来。

$$
\begin{aligned}
\Delta &= TR = TB(V-KS_0^\top)\\
       &= \underbrace{TBV}_{U}
          -\underbrace{TBK}_{W}S_0^\top
\end{aligned}
$$

这就是分块计算用到的 WY 表示。令 $$S_0=0$$，就能看出 **$$U$$ 是空状态下整块的纠偏量**。有历史记忆时，再用 **$$W$$ 算出每一行要扣除的历史贡献**。由于 $$U,W$$ 都与 $$S_0$$ 无关，各块可以并行预计算。等入口状态传来，用一次 `[64×128] × [128×128]` 的 GEMM 就能得到整块的 $$\Delta$$（图中的 $$V_{\text{new}}$$）。

##### 加回衰减，哪些计算还要串行？

令 $$p_i=\prod_{t=1}^{i}\alpha_t$$。到第 $$i$$ 步，入口记忆剩下 $$p_i$$ 倍，第 $$j$$ 步的写入剩下 $$D_{ij}=p_i/p_j$$ 倍（$$j\le i$$）。给 $$A_{ij}$$ 乘上 $$D_{ij}$$ 后重新求 $$T$$，同样可以把入口状态提出来。

$$
\Delta=\underbrace{TBV}_{U}
-\underbrace{TB\operatorname{diag}(p)K}_{W}S_0^\top
=U-WS_0^\top
$$

下面按图中 5 步写出 [vLLM 分块计算](https://github.com/vllm-project/vllm/blob/f2f9edcac30d128bc090a3c032e4ba125716a641/vllm/third_party/flash_linear_attention/ops/chunk.py#L39-L86)的单头伪代码。$$Q$$ 已按第 2.2 节缩放，`solve_tril(A)` 隐含单位对角线。

```python
for c in parallel(chunks):                  # ①–③ 各块独立预计算
    g = cumsum(c.log_alpha)
    c.p = exp(g)[:, None]
    c.D = causal_exp(g[:, None] - g[None, :])  # 下三角含对角取 exp，其余为 0
    b = c.beta[:, None]
    A = tril(b * c.D * (c.K @ c.K.T), -1)
    T = solve_tril(A)
    c.U = T @ (b * c.V)
    c.W = T @ (b * c.p * c.K)

S = S0
for c in chunks:                            # ④ 按块传递状态
    c.H = S
    c.delta = c.U - c.W @ c.H.T
    K_end = c.D[-1, :, None] * c.K          # 每次写入衰减到块尾
    S = c.p[-1] * c.H + c.delta.T @ K_end

for c in parallel(chunks):                  # ⑤ 各块并行读出，含当前写入
    local = c.D * (c.Q @ c.K.T)
    c.O = (c.p * c.Q) @ c.H.T + local @ c.delta
```

5,000 个 token 分成 79 块后，每个头的状态递推从 **5,000 步缩短到 79 步**。块内的多次外积求和合并为一次 `c.delta.T @ K_end`，不用构造中间状态矩阵。最后一行把输出拆成了**读取入口记忆 + 回放块内写入**。第 6 节的 OneLA 也用这个思路，从共享的 $$S_{\text{ctx}}$$ 读出历史，再回放各条 Beam 的短后缀。

---

<a id="-decode-阶段fused_recurrent_gated_delta_rule为什么一下子退化成纯搬运"></a>

#### ② Decode 时，`fused_recurrent_gated_delta_rule` 怎样更新状态？

常规自回归 Decode 每条 Beam 每步只有一个新 token。把上节的块长设为 $$C=1$$，就有 $$A=0,\ T=I$$，分块公式退化为单步递推。

$$
\begin{aligned}
\bar S &= \alpha_t S_{t-1}, & \delta_t &= \beta_t(v_t-\bar S k_t)\\
S_t &= \bar S+\delta_t k_t^\top, & o_t &= S_t q_t
\end{aligned}
$$

**为什么能按行并行？** 用 $$k_t$$ 查衰减后的第 $$i$$ 行，结合 $$v_t$$ 的第 $$i$$ 个分量就能算出 $$\delta_{t,i}$$。用它更新这一行，再与 $$q_t$$ 做点积得到 $$o_{t,i}$$。全程都用不到其他行。

[vLLM 的通用内核](https://github.com/vllm-project/vllm/blob/f2f9edcac30d128bc090a3c032e4ba125716a641/vllm/third_party/flash_linear_attention/ops/fused_recurrent.py#L111-L162)通过 `ssm_state_indices` 找到这条 Beam 的状态槽位。每个 Triton 程序处理一个头的若干行，例如把 $$128\times128$$ 的状态分成 4 片，每片 32 行。下例中 Q、K 已归一化，Q 已缩放，$$g=\ln\alpha_t$$。

```python
def decode_tile(S, q, k, v, g, beta, rows):
    H = exp(g) * S[rows]                  # 读一次旧状态切片并衰减
    delta = beta * (v[rows] - H @ k)      # 查旧值，算纠偏量
    H += delta[:, None] * k[None, :]      # 外积更新
    out = H @ q                           # 读出更新后的值
    S[rows] = H                           # 写回同一槽位
    return out
```

**融合后，两次点积和外积更新都复用片上的 `H`。** 中间结果不用写回显存，但下一步还要查询新状态，所以 FullState 仍需读一次旧矩阵、写一次新矩阵。[Qwen 的 packed 路径](https://github.com/vllm-project/vllm/blob/f2f9edcac30d128bc090a3c032e4ba125716a641/vllm/third_party/flash_linear_attention/ops/fused_recurrent.py#L306-L341)还融合了 QK 归一化和门控计算，状态读写量相同。

<a id="-一张表看懂为什么-prefill-飞快decode-却被-hbm-带宽锁死"></a>

#### ③ 增加 Beam 数，为什么仍受 HBM 带宽限制？

**算术强度就是每搬运 1 字节能做多少次浮点运算。** 这里仅统计核心递推的计算量和状态读写量。每行有 $$d_k$$ 个元素，一次点积需要 $$d_k$$ 次乘法和 $$d_k-1$$ 次加法。

$$
F_{\text{行}} =
\underbrace{d_k}_{\text{衰减}}+
\underbrace{2(2d_k-1)}_{\text{两次点积}}+
\underbrace{2}_{\text{纠偏}}+
\underbrace{2d_k}_{\text{外积累加}}
=7d_k
$$

每个状态元素平均做 7 次浮点运算，FP32 读、写各 4 B。把一个头的 $$d_v$$ 行合起来，算术强度为

$$
\mathrm{AI}_1=\frac{7d_vd_k}{(4+4)d_vd_k}
=\frac78=0.875\ \text{FLOP/B}
$$

**同样处理 64 个 token，为什么有时能复用状态，有时却不能？**

| 场景 | 计算方式 | 状态复用 |
|---|---|---|
| Prefill 的一个块 | 64 行一起乘入口状态（GEMM） | 64 个 token 共用一份入口状态 |
| FullState 的 64 条 Beam | 各自做矩阵乘向量（Batched GEMV） | 每条 Beam 读写自己的状态 |

一个请求有 $$W$$ 条 Beam，每层有 $$H_V$$ 个 Value 头。相对单条 Beam 的一个头，计算量和读写量同时放大 $$W H_V$$ 倍。

$$
\mathrm{AI}_W=
\frac{W H_V\cdot 7d_vd_k}{W H_V\cdot 8d_vd_k}
=\frac78\ \text{FLOP/B}
$$

**分子、分母里的 $$W$$ 约掉了。** 增加 Beam 数能提高并行度，但每份状态仍只服务一个 token。以 Qwen3.5-0.8B 为例，单层每条 Beam 读 1 MiB、写 1 MiB，512 条合计读写 1 GiB。

[H100 SXM](https://www.nvidia.com/en-us/data-center/h100/) 的 FP32 峰值为 67 TFLOP/s，HBM 带宽为 3.35 TB/s，计算与带宽的平衡点是 $$67/3.35=20$$ FLOP/B。当并行度足够、状态主要从 HBM 读写时，即使带宽跑满，也只能支撑约 $$3.35\times0.875\approx2.93$$ TFLOP/s 的递推计算，远低于 67 TFLOP/s。这时**带宽先于算力达到上限**。小批量还可能受启动延迟或并行度限制。

第 6 节的 OneLA 把多条 Beam 对同一份前缀状态的查询合并成 GEMM，让一次读取服务更多查询。

### 3.2 Hybrid KV Cache Manager 与 Beam Search 的冲突

同一个 Prompt 能复用到哪里，取决于两组缓存。Full Attention 需要前缀的 KV 块，GDN 需要对应位置的卷积状态和递推矩阵。vLLM 的 [Hybrid KV Cache Manager](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/) 要找到两组都能恢复的前缀。

[vLLM 的离线 Beam Search](https://github.com/vllm-project/vllm/blob/f2f9edcac30d128bc090a3c032e4ba125716a641/vllm/entrypoints/generate/beam_search/offline.py#L291-L303) 每轮把活跃 Beam 分别提交给引擎，生成一步，再统一选出下一轮。**即使能命中 Prompt 缓存，孩子如何继承父 Beam 刚刚算出的状态，仍是另一个问题。**

---

<a id="4-方案一vllm-fullstate--要做啥病灶在哪四笔账算清楚"></a>

<a id="fullstate"></a>

## 4. FullState 每条 Beam 保存一份最新状态

<a id="41-fullstate-到底要干啥全流程走一遍"></a>

### 4.1 共享了 Prompt，为什么还要这么多矩阵？

以宽度为 3 的 Beam Search 为例。为演示第三次 Decode，假设选出第三个 SID 后还要继续生成。Prefill 只做一次，根据同一份 logits 选出 A、B、C。此时只有一份 $$S_{\mathrm{ctx}}$$。第一次 Decode 把这三个 token 送进模型，按[第 3.1 节的伪代码](#-decode-时fused_recurrent_gated_delta_rule-怎样更新状态)分别计算

$$
\begin{aligned}
\delta_i &= \beta_i(v_i-\alpha_i S_{\mathrm{ctx}}k_i),\\
S_i &= \alpha_i S_{\mathrm{ctx}}+\delta_i k_i^\top,
\qquad i\in\{A,B,C\}.
\end{aligned}
$$

三个 token 的衰减和写入方向通常不同，得到的 $$S_A,S_B,S_C$$ 也不同。**FullState 只保留每条活跃 Beam 的最新矩阵**，下次直接接着算，无须回放历史，单条序列的状态大小与长度无关。

<a id="42-fullstate-有哪三大问题病灶分别出在哪里"></a>

### 4.2 分叉时能共用父状态吗？

假设 Top-3 留下了 `AX`、`AY`、`CT`。X 和 Y 都要从 $$S_A$$ 出发。若 X 先原地写成 $$S_{AX}$$，Y 再读这个槽，算出的就是 AXY。**可以共同读取父状态，两个孩子的更新要分开写。** 若要原地更新，可以先把 $$S_A$$ 复制到 B 腾出的槽位，也可以让孩子读同一个父槽、写不同的输出槽。单纯重排只需改映射。

<a id="43-四笔账逐项算清楚全部与论文实测严丝合缝"></a>

### 4.3 FullState 的显存、流量、算术强度与耗时

以 Qwen3.5-0.8B 为例，单层一条 Beam 的 FP32 递推状态占 $$M=16\times128^2\times4\ \mathrm{B}=1\ \mathrm{MiB}$$。取 $$R=4$$ 个请求、每个请求 $$W=512$$ 条 Beam，仅递推矩阵就占 $$RWM=2\ \mathrm{GiB}$$，18 层共 36 GiB。

每步读写 $$2RWM=4\ \mathrm{GiB}$$。生成 3 个 SID 时，Prefill 已选出第一个，只需两步 Decode。**若中间把所有状态复制到新槽位重排**，单层逻辑流量和算术强度为

$$
\begin{aligned}
\text{流量} &= \underbrace{2\times4}_{\text{两步递推}}+
\underbrace{4}_{\text{一次重排}}=12\ \mathrm{GiB},\\
\mathrm{AI} &= \frac{2\times7}{2\times8+8}
\approx 0.58\ \mathrm{FLOP/B}.
\end{aligned}
$$

<a id="第-4-笔账耗时账为什么单层就要-300-ms"></a>

[只算递推](#-一张表看懂为什么-prefill-飞快decode-却被-hbm-带宽锁死)为 0.875 FLOP/B。按 [H100 SXM 峰值](https://www.nvidia.com/en-us/data-center/h100/)，单步 3.76 GFLOPs 的计算下界约 0.056 ms，若 4 GiB 都经过 HBM，传输下界约 1.28 ms。实际流量取决于缓存命中和重排方案。能否少写几次整张矩阵？

---

<a id="5-方案二vllm-replayssm--做了啥优化省了什么四笔账拆穿剩余瓶颈"></a>

<a id="replayssm"></a>

## 5. ReplaySSM 把完整状态的写回推迟到窗口末尾

<a id="51-replayssm-到底在干啥两层原理--执行全流程"></a>

### 5.1 不写回最新矩阵，下一步怎么继续？

[ReplaySSM 的 GDN 标准解码算法](https://arxiv.org/html/2610.13778v1#A2.SS2)保存一份检查点 $$S_0$$，再缓存最近几步的记录 $$r_j=(\alpha_j,\delta_j,k_j)$$。沿着 `A → X` 展开两步就能看出，三元组足以恢复状态。

$$
\begin{aligned}
S_A &= \alpha_A S_0+\delta_A k_A^\top,\\
S_{AX} &= \alpha_X S_A+\delta_X k_X^\top\\
&= \alpha_X\alpha_A S_0
 +\alpha_X\delta_A k_A^\top+\delta_X k_X^\top.
\end{aligned}
$$

**为什么存纠偏量？** 算 A 时已经用当时的状态查过旧值，保存 $$\delta_A$$ 就能直接复用这次纠偏。恢复矩阵时只做衰减和外积累加，历史 token 的 QKV、FFN 和纠偏量都不用重算。下面用单头伪代码演示，`a` 表示当前的衰减系数。

```python
import numpy as np

def replay_step(S0, buf, k, q, v, a, beta, L):
    S = S0                              # 在片上恢复旧状态
    for g, d, key in buf:
        S = g * S + np.outer(d, key)
    delta = beta * (v - a * (S @ k))
    S = a * S + np.outer(delta, k)
    if len(buf) + 1 == L:
        return S @ q, S, []             # 满窗才写回完整状态
    buf.append((a, delta, k))
    return S @ q, S0, buf
```

<a id="52-对比-fullstatereplayssm-确实带来了什么提升"></a>

### 5.2 节省多少读写？

窗口长度为 $$L$$ 时，完整状态仍读 $$L$$ 次，写回从 $$L$$ 次降为 1 次。先忽略小记录的读写，流量比为

$$
\frac{(L+1)M}{2LM}=\frac12+\frac{1}{2L}.
$$

例如 $$L=4$$，前三步只追加记录，第四步合并写回，第五步从新检查点开始。完整矩阵流量从 8 MiB 降到 5 MiB。窗口越长，平均每步要回放的旧记录也越多，达到 $$(L-1)/2$$ 条。[论文附录 C.3](https://arxiv.org/html/2610.13778v1#A3.SS3) 还计入了记录本身的读写。

<a id="53-四笔账拆穿为什么-replayssm-依然比-onela-慢-15-倍"></a>

### 5.3 为什么大 Beam 下还会重复计算？

要区分**回放层内记录**和**重新处理未命中的 token**。[OneLA 论文图 2](https://arxiv.org/html/2609.12399v1#S2.SS3) 中的 vLLM-ReplaySSM 路径每轮创建独立请求，孩子没有直接继承父请求的回放历史。

例如 Prompt 有 5,000 个 token，若连续两轮都只能恢复到第 4,608 个，第一轮处理 A 要补算 392 个尾部 token 再算 A，第二轮处理 AX 又要算这 392 个 token、A 和 X。这个额外开销取决于缓存命中位置。即使尾部为零，各条 Beam 独立读取同一检查点也会浪费带宽。

---

<a id="54-小结replayssm-留下的四大病灶恰好一一指向-onela"></a>

<a id="6-方案三从-replayssm-一步步压缩到-onela逐式推导--全景拆解"></a>

<a id="onela"></a>

## 6. OneLA 如何让整棵 Beam 树共享历史？

ReplaySSM 已经能推迟整矩阵写回，它的[投机验证](https://arxiv.org/html/2610.13778v1#A2.SS3)也用到了投影。**OneLA 把整棵 Beam 树放在一起计算。分叉时只传递祖先索引，回放时只更新两个向量，多条 Beam 在片上共用同一块 Prompt 状态。**

<a id="61-压缩精准落盘-s_ctx--把-1-mib-状态改写成-8-kib-的-gtr压缩-1275"></a>

<a id="onela-gtr"></a>

### 6.1 保存一份共享状态，按步追加 GTR

在 Prompt 的最后一个 token 处保留只读的 $$S_{\mathrm{ctx}}$$，所有分支从这里开始，避免重复处理 Prompt 尾部。OneLA 把上节的三元组称为 **GTR（GDN Transition Record）**。每处理一个后缀 token，就在当前步的槽位追加一条 GTR，之后不再移动它。

以 0.8B 为例，若三个字段均用 BF16，一条记录占 $$16(1+128+128)\times2=8{,}224\ \mathrm{B}$$，约为 FullState 每次写回 1 MiB 的 1/127。不同头数的估算见[第 2.2 节](#从-qwen35-08b-到-35b-a3bgva-如何影响-onela)。

<a id="63-压缩动态祖先索引ancestry-index-gdn-版的-pagedattention-block-table"></a>

<a id="beam-ancestry"></a>

### 6.2 Beam 剪枝、分叉和重排时，祖先索引怎么更新？

仍用宽度 3 的例子。**先处理 A、B、C，写入各自的 GTR，再由 LM Head 给下一轮候选打分。** 假设三条路径的概率为 0.50、0.30、0.20。候选得分要算上父路径。例如 $$P(AX)=P(A)P(X\mid A)$$。下表列出排名前四的候选。

| 候选 | 累计概率 | 全局 Top-3 |
|---|---|---|
| AX | 0.50 × 0.50 = 0.25 | 保留 |
| AY | 0.50 × 0.30 = 0.15 | 保留 |
| CT | 0.20 × 0.60 = 0.12 | 保留 |
| BD | 0.30 × 0.20 = 0.06 | 剪掉 |

第一轮父槽位为 `[0, 0, 2]`，祖先表从三行空列表变成 `[[0], [0], [2]]`。**分叉**时 X、Y 都引用槽 0 的 A。**剪枝**后 B 的记录仍在槽 1，但没有孩子再读它。D 没有进入下一次前向，也就不会有 D 的记录。**重排**时 AY 占据下一轮的逻辑位置 1，旧记录不动。

再处理 X、Y、T，假设下一轮按分数选出 `AYM`、`AXN`、`AYP`。原来排第 2 的 AY 分出两个孩子，占据第 1 和第 3 名，CT 被剪掉，父槽位变为 `[1, 0, 1]`。

```mermaid
flowchart LR
    S["共享 Prompt"] --> A
    S --> B
    S --> C
    A --> AX
    A --> AY
    B -.-> BD["BD 剪掉"]
    C --> CT["CT 下一轮剪掉"]
    AY --> M["AYM · 第 1 名"]
    AX --> N["AXN · 第 2 名"]
    AY --> P["AYP · 第 3 名"]
    style BD stroke-dasharray:4 3
    style CT stroke-dasharray:4 3
```

物理记录池按步追加，表中每个字母代表一条 GTR。下面的行号和槽号都从 0 开始。

| `pool[j]` | 槽 0 | 槽 1 | 槽 2 |
|---|---|---|---|
| 第 1 步，`j=0` | A | B | C |
| 第 2 步，`j=1` | X | Y | T |

**祖先表的每一列对应记录池的一行。** `h[b, j]` 指出第 `b` 条 Beam 在历史第 `j` 步应读哪个槽。令 $$p_b$$ 为孩子 $$b$$ 的父槽位。取出父 Beam 的整行索引，再把 $$p_b$$ 追加到末尾（符号 $$\Vert$$ 表示拼接），即[论文式 5](https://arxiv.org/html/2609.12399v1#S3.SS3)。

$$
h_{\mathrm{new}}[b]=h_{\mathrm{old}}[p_b]\ \Vert\ [p_b]
$$

| 下一轮路径 | 父路径及槽位 | 继承的索引 | 新索引 | 处理新 token 前回放 |
|---|---|---|---|---|
| AYM | AY，槽 1 | `[0]` | `[0, 1]` | A → Y |
| AXN | AX，槽 0 | `[0]` | `[0, 0]` | A → X |
| AYP | AY，槽 1 | `[0]` | `[0, 1]` | A → Y |

新表里没有 CT 的行，历史 GTR 也无须搬动。初始 `h` 是形状为 `[W, 0]` 的整数表。对所有父路径和候选统一排名，代码用对数概率相加，省略结束符和长度惩罚。

```python
def beam_step(scores, logp, h):
    W, vocab = logp.shape
    total = (scores[:, None] + logp).ravel()
    idx = np.argsort(-total)[:W]        # 示意全局 Top-W
    parent, token = divmod(idx, vocab)
    new_h = np.column_stack((h[parent], parent))
    return total[idx], token, new_h
```

<a id="62-压缩投影回放projection-replay-把矩阵重放压缩成-2-个向量"></a>

<a id="projection-replay"></a>

### 6.3 投影回放怎样算出第三个 token M？

AYM 的索引 `[0, 1]` 指向 `pool[0]` 的 A 和 `pool[1]` 的 Y。计算 M 时只需从父状态读出 $$S_{AY}k_M$$ 和 $$S_{AY}q_M$$。令 $$x$$ 分别取当前 token 的 $$k_M,q_M$$，将每一步的更新式右乘 $$x$$，得到[投影回放公式](https://arxiv.org/html/2609.12399v1#S3.SS2)。

$$
\begin{aligned}
S_jx&=(\alpha_j S_{j-1}+\delta_j k_j^\top)x\\
&=\alpha_j(S_{j-1}x)+\delta_j\underbrace{(k_j^\top x)}_{\text{标量}}.
\end{aligned}
$$

例如 X 和 Y 都只回放 A。对 X 的 Key，$$S_A k_X=\alpha_A S_{\mathrm{ctx}}k_X+\delta_A(k_A^\top k_X)$$。换成 Y 就用 $$k_Y$$ 重新投影。若 $$k_A$$ 与 $$x$$ 正交，A 的新写入对这个方向贡献为零，旧投影仍要乘 $$\alpha_A$$。

回到第三步。沿 A、Y 回放时，始终固定 M 的方向 $$x$$。

$$
\begin{aligned}
u_0(x)&=S_{\mathrm{ctx}}x,\\
u_1(x)&=\alpha_A u_0(x)+\delta_A(k_A^\top x)=S_Ax,\\
u_2(x)&=\alpha_Y u_1(x)+\delta_Y(k_Y^\top x)=S_{AY}x.
\end{aligned}
$$

于是可以跳过 $$S_A,S_{AY},S_{AYM}$$ 三张矩阵，直接算出 M 的纠偏量和输出。

$$
\begin{aligned}
\delta_M&=\beta_M(v_M-\alpha_M u_2(k_M)),\\
o_M&=\alpha_M u_2(q_M)+\delta_M(k_M^\top q_M).
\end{aligned}
$$

最后把 $$r_M=(\alpha_M,\delta_M,k_M)$$ 写到第 3 步的槽 0。**M 和 P 共享 A、Y 的记录，但用各自的 Key 和 Query 回放，投影结果通常也不同。** 每条历史记录的回放从 $$O(d_vd_k)$$ 降为 $$O(d_v+d_k)$$，起点的两次矩阵投影仍要算。

<a id="64-压缩fused-shared-context-gpu-kernel--算术强度暴涨-456-的最后一击"></a>

### 6.4 多条 Beam 怎样复用一次状态读取？

把同组 Beam 的当前 Key 和 Query 按列拼起来，初始投影就能合成一次矩阵乘法。

$$
[U_k\;U_q]=S_{\mathrm{ctx}}[K\;Q].
$$

[OneLA 的融合内核](https://arxiv.org/html/2609.12399v1#S3.SS4)让一个线程块加载一次负责的状态行切片，在组内复用。例如组内有 32 条 Beam，这块数据就能同时服务 32 个 Key 和 32 个 Query。随后按索引读取祖先记录，在片上更新投影并计算输出，只写出结果和新记录。下面的单头伪代码中，`K`、`Q`、`V` 每列对应一条 Beam，`a`、`beta` 每条 Beam 各一个标量。`h.T` 的每一行指出同一历史步该读哪些槽。

```python
def onela_step(S_ctx, pool, h, K, Q, V, a, beta):
    U = S_ctx @ np.concatenate((K, Q), axis=1)
    uk, uq = np.split(U, 2, axis=1)
    for j, slots in enumerate(h.T):
        g, d, key = pool[j]
        g, d, key = g[slots], d[:, slots], key[:, slots]
        uk = g * uk + d * (key * K).sum(axis=0)
        uq = g * uq + d * (key * Q).sum(axis=0)
    delta = beta * (V - a * uk)
    out = a * uq + delta * (K * Q).sum(axis=0)
    pool.append((a, delta, K))          # 本步每个槽位只写一次
    return out
```

例如第三步的 `slots` 依次为 `[0, 0, 0]` 和 `[1, 0, 1]`。三列先一起读 A，再分别读 Y、X、Y。每轮在各 GDN 层执行 `onela_step`，整模前向结束后再执行一次 `beam_step`。所有层共用同一张祖先表，各层保留自己的 $$S_{\mathrm{ctx}}$$ 和 GTR。

<a id="65-三方案四笔账终极核对容量边界与实测结果"></a>

### 6.5 收益与适用范围

每个请求保留一份完整状态，每步追加 $$W$$ 条记录。设每条记录占 $$m$$ 字节，固定 Beam 宽度，忽略索引和对齐开销。单层总容量和每个请求的回放次数分别为

$$
\begin{aligned}
\text{容量}&\approx RM+RTWm,\\
\text{回放次数}&=W(0+1+\cdots+T-1)=\frac{WT(T-1)}2.
\end{aligned}
$$

这解释了为什么 OneLA 适合**大 Beam、短后缀**。生成 3 或 7 个 SID 只做 2 或 6 步 Decode，每条 Beam 累计只回放 1 或 15 条记录。若持续长文本生成，记录池线性增长，累计回放次数按步数平方增长。

[论文图 8](https://arxiv.org/html/2609.12399v1#S4.SS4) 中，$$R=4,W=512,O=3$$ 时，代入上式约为 36.1 MiB，单层实测为 **36.3 MiB**。相比 vLLM-ReplaySSM，实测 DRAM 流量从约 6.3 GiB 降到 161 MiB，状态处理耗时从 1.20 ms 降到 0.0755 ms，约快 **15.9 倍**。[整模实验](https://arxiv.org/html/2609.12399v1#S4.SS2) 用 $$W=256$$，相对 Controlled FullState 的累计 Decode 前向加速为 **1.54～2.46 倍**。Full Attention 和 FFN 仍需计算。

---

## 7. 深度剖析：最后一层（及每 4 层）的 FullAttn 有啥不一样？

在 Qwen3.5-0.8B 的 24 层里，按 `3 × GDN + 1 × FullAttn` 交替排布，**第 4、8、12、16、20、24 层（即最后一层）都是 FullAttn**。无论从**模型算法**还是**推理 Infra**来看，它和前面 18 层 GDN 都有本质差异。

### 7.1 算法/模型层面：为什么一定要隔 3 层插 1 层（尤其是最后一层）FullAttn？

1. **弥补线性注意力的“有损压缩”短板**：
   - GDN 把 5,000 个历史行为压缩进固定的 $$128\times 128$$ 矩阵里，本质是**有损压缩**——擅长平滑聚合全局用户兴趣，但在“精确回忆/大海捞针”（例如精确匹配用户 3000 步之前点击过的某个特定商品）上弱于 Softmax Attention。
   - 每隔 3 层插入 1 层 FullAttn，特别是**把第 24 层（送进 LM Head 前的最后一层）设成 FullAttn**，让模型在最终预测 SID 前，还能直接无损地回头精确检索整个长 Prompt 里的关键细节。
2. **Qwen3.5 的 FullAttn 自身也做了 4 项现代增强**（相比传统 Llama Attention）：
   - **GQA（8 Q heads / 2 KV heads，4:1）+ 大 `head_dim = 256`**：KV 头数压缩到仅 2 个（极度省 KV Cache），同时把 `head_dim` 从常见的 128 翻倍到 256，减少头数并提升现代 GPU TensorCore 利用率。
   - **Gated Attention（输出门控）**：`q_proj` 扩倍输出 `Q + gate`；做完标准 Softmax Attention 后，乘以 `sigmoid(gate)` 再过 `o_proj`。作用是消除“Attention Sink”和激活值尖刺，大幅提升训练与长序列推理稳定性。
   - **QK-Norm**：对 Q、K 分别做 RMSNorm 后再算 $$QK^\top$$，防止长上下文下 Softmax Logit 爆炸。
   - **Partial RoPE（25%）**：256 维里只有前 **64 维**施加旋转位置编码（MRoPE），后 **192 维**保持位置无关（NoPE），增强超长上下文外推能力。

### 7.2 Infra 层面：FullAttn vs GDN 在大 Beam 下的本质差异（核心！）

沿用 Qwen3.5-0.8B，取 $$R=4,W=512$$，Prompt 长度 5,000，输出 7 个 SID。下表按每条 Beam 预留 7 个后缀 KV 位置、实际执行 6 步 GDN Decode 估算，忽略分页填充。

| 对比维度 | FullAttn（6 层，含最后一层） | GDN 原生 FullState（18 层） | GDN + OneLA（18 层） |
|---|---|---|---|
| **状态形态** | **KV Cache（只追加、不可变）** | 递归矩阵 $$S$$（原地稠密覆写） | 共享 $$S_{ctx}$$ + **只追加 GTR** |
| **共享 Prompt 显存** | 5K × 2 KiB = **9.8 MiB / 请求 / 层**（4 请求共 **~39 MiB/层**，全 Beam 共享 1 份！） | 分叉并更新后，每个 Beam 存一份 1 MiB 的最新状态 | 1 MiB / 请求 / 层（4 请求仅 **4 MiB/层**，全 Beam 共享 1 份！） |
| **Beam 后缀显存** | 2048 beams × 7 tokens × 2 KiB ≈ **28 MiB / 层** | 已包含在 2048 × 1 MiB 里 | 2048 beams × 6 steps × 8 KiB ≈ **97 MiB / 层** |
| **单层总显存** | **仅 ~67 MiB / 层** | **2048 MiB（2 GiB）/ 层** | **101 MiB / 层** |
| **全模型合计显存** | 6 层合计 **~400 MiB** | 18 层合计 **36 GiB（大 90 倍！）** | 18 层合计 **~1.8 GiB** |
| **Beam 分叉 / 重排** | 完整 KV 块可共享 | 父槽可重映射，分支更新需分开写 | 更新祖先索引，历史 GTR 不移动 |
| **Decode 带宽瓶颈** | 512 个 Beam 重复读同一份 5K 共享 Prompt KV | 512 个 Beam 各自读+写 1 MiB 独立矩阵 | 线程块内跨 Beam 复用 $$S_{ctx}$$，还需读取祖先记录 |
| **对应的跨 Beam 加速技术** | **Cascade Attention / Shared-Prefix Attention / FlashInfer Cascade / xGR** | 不同状态分别做投影 | **OneLA Fused Shared-Context Kernel** |

[![FullAttn vs GDN 本质对比](/assets/images/gdn-vllm-onela/fig_fullattn_vs_gdn.svg)](/assets/images/gdn-vllm-onela/fig_fullattn_vs_gdn.svg)

*图中按共享完整 KV 块和复制 FullState 的方案示意。若读写槽分离，子分支也可直接读取同一份父状态。*

> **同样是共享 Prompt，两种层复用的内容不同。**
> 1. 上述配置下，6 层 Full Attention 共享前缀后合计约 400 MiB，18 层 GDN 的 FullState 则占 36 GiB。
> 2. 两类跨 Beam 优化都能让多条查询复用同一批数据。
>    - Full Attention 的 Cascade Attention 让多条查询共用前缀 KV，再合入各自的后缀结果。
>    - GDN 的 OneLA 在组内复用 $$S_{ctx}$$，再按祖先索引回放各自的后缀。
> 3. **整模前向还包括哪些计算？** OneLA 优化的是 GDN 的递推，Full Attention、FFN、LM Head 等仍有开销。图 6 与图 8 的 Beam 宽度和对照组也不同。

---

## 8. 总结与 vLLM 落地要点

### 8.1 一条线串起全文演进

```mermaid
flowchart LR
    A["FullState · 每条 Beam 一份最新状态"] -->|"推迟整矩阵写回"| B["ReplaySSM · 检查点和近期记录"]
    B -->|"共享 Prompt 状态"| C["OneLA · 分叉时继承祖先索引"]
    C --> D["按索引回放投影，在线程块内复用状态切片"]
    style A fill:#ffe0d6,stroke:#c0392b
    style B fill:#fde2c4,stroke:#b5651d
    style C fill:#cdeedd,stroke:#1d7a4f
    style D fill:#dbe7f7,stroke:#3a5a8c
```

### 8.2 如果要在 vLLM 里工程落地 OneLA，必须改哪几块？

1. **把 Beam Search 下沉到引擎内部（Native Beam Group）**：不能再在入口层把每个 beam 当独立 request，Scheduler 和 ModelRunner 必须原生感知“这一组 $$W$$ 个 beam 共享同一个 `S_ctx_slot`”。
2. **扩展 `MambaSpec` 状态池**：
   - `S_ctx` 池：`[num_requests, H_V, d_v, d_k]`（按本文矩阵方向，在 Prefill 结束时写入 FP32 状态）；
   - `GTR` 池：`[num_requests, T_max, W_max, H_V*(1+d_v) + H_K*d_k]`（BF16，若是 $$H_K < H_V$$ 的大尺寸 Qwen 模型，$$k_j$$ 按 $$H_K$$ 存，更省）；
   - `Ancestry Index`：`[num_requests, W_max, T_max]`（int32，Top-K 后从旧表读取父索引，写入新表）。
3. **补齐 Conv1d 状态的处理（论文未展开）**：Qwen3.5 的 GDN 层还有 `kernel=4` 的 Conv1d 状态（每层 36 KiB/beam，比 SSM 小 ~28 倍）。落地时要么直接按父索引 gather/拷贝这 36 KiB，要么把 pre-conv 的 token 向量也随 GTR 槽位一起按祖先索引回溯 3 步。
4. **配套 FullAttn 侧优化**：6 层 FullAttn 开启 Prefix Caching 并搭配 Cascade / Shared-Prefix Attention 内核（如 FlashInfer Cascade），避免 512 个 beam 在最后一层等 6 层 FullAttn 上重复读 5K Prompt KV，把端到端收益进一步拉满。
