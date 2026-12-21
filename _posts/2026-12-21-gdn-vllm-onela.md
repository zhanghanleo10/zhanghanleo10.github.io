---
layout: post
title: "OneLA 论文解读（Infra 视角 × 零基础吃透 LinearAttn）：结合 vLLM 与 Qwen3.5"
description: "面向具备 LLM 推理 / Infra 基础但初识 Linear Attention 的读者，结合 vLLM 与 Qwen3.5，彻底讲透 GDN 原理、Prefill/Decode 执行核、FullState 与 ReplaySSM 的四笔账、一步步压缩到 OneLA，以及最后一层 FullAttn 的本质区别。"
date: 2026-12-21
category: "生成式推荐"
tags: [OneLA, GDN, Qwen3.5, vLLM, FullState, ReplaySSM, Beam Search, 生成式推荐]
reading_time: "约 25 分钟"
math: true
mermaid: true
---

> 论文：*OneLA: Scaling Linear-Attention Decoding to Large Beams in Generative Recommendation*（HKU × 快手，arXiv:2609.12399）
> **面向读者**：有 LLM 推理 / Infra 基础（熟悉 KV Cache、PagedAttention、Prefix Caching、HBM/SRAM、GEMV vs GEMM、Roofline），但**此前没接触过 Linear Attention / SSM / GDN**。
> 本文会把 **GDN 原理 → vLLM 计算方式 → FullState 显存/算术强度手算 → ReplaySSM 优化与瓶颈 → 一步步压缩到 OneLA → 最后一层（及每 4 层）FullAttn 的本质区别** 全部讲透。

---

## 0. 全景速览：一句话抓住核心矛盾

如果你熟悉 Transformer 推理，先建立一个最核心的对照认知：

- **标准 Softmax Attention（FullAttn）** 的状态是 **KV Cache** —— **只追加、不可变（Append-Only）**。所以天然支持 PagedAttention 和 Prefix Caching：512 个 beam 共用同一份 prompt KV，分叉只需要改 Block Table 指针，零拷贝。
- **线性注意力（GDN）** 的状态是一张固定大小的矩阵 $$S \in \mathbb{R}^{d_v \times d_k}$$ —— **每步原地稠密覆写（In-Place Dense Overwrite）**。它消灭了“序列长度 $$L$$”的显存增长，但只要走出 1 步，不同 beam 的矩阵就彻底分道扬镳，没法共享，反而把 **beam 宽度 $$W$$** 变成了显存与带宽灾难。

| 方案 | 每个 Beam 存什么 | Beam 分叉 / 重排 | 单层状态容量（R=4, W=512, O=3） | 单层 DRAM 流量（O=3） | 算术强度 | GDN 延迟（O=3 / O=7） |
|---|---|---|---|---|---|---|
| **vLLM-FullState** | 各自 1 份完整 $$S$$（1 MiB/层） | 整矩阵拷贝（读+写 2 MiB） | ≈ 2051 MiB | ≈ 12.1 GiB | ≈ 0.88 FLOP/B | 3.00 / 10.9 ms |
| **vLLM-ReplaySSM** | 块边界 checkpoint + 独立重放 | 当新 request 从 checkpoint 重放 | 与 FullState 同量级 | ≈ 6.3 GiB | ≈ 1.94 FLOP/B | 1.20 / 4.06 ms |
| **OneLA** | **每请求 1 份 $$S_{ctx}$$ + 8 KiB/步的 GTR** | **只改几个 int32 祖先索引** | **36.3 MiB（56.5× ↓）** | **161 MiB（76.9× ↓）** | **40.0 FLOP/B（45.6× ↑）** | **0.0755 / 0.308 ms** |

**OneLA 干的事本质上只有一句话**：在“长共享 Prompt + 短生成后缀 + 大 Beam”的生成式推荐场景下，**把 GDN 的后缀部分改造成像 FullAttn KV Cache 一样的“共享前缀 + 只追加后缀 + Block Table 索引”，并把跨 Beam 的前缀投影合成一次 GEMM。**

[![三种方案状态组织对比](/assets/images/gdn-vllm-onela/fig_state_layout.svg)](/assets/images/gdn-vllm-onela/fig_state_layout.svg)

*三种方案状态组织对比（点击可查看原尺寸 SVG）*

---

## 1. 背景：生成式推荐（GR）的大 Beam 负载特征

生成式推荐（OneRec、OneReason 等）把每个商品编码为一段很短的离散语义 ID（SID），例如 $$\mathbf{s}_i=(s_i^1,\dots,s_i^T)$$（$$T \approx 3\text{–}7$$）。模型读入很长的用户历史行为 Prompt（$$L_{prompt} \approx 1\text{K–}10\text{K}$$），自回归生成 SID，再映射回商品。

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
1. **长共享前缀**：$$L_{prompt} \gg T$$（1K–5K vs 3–7），所有 beam 的绝大部分历史完全相同；
2. **超大宽度**：$$W \gg T$$（128–512 vs 3–7），beam 宽度成为比序列长度更可怕的扩展维度；
3. **每步动态重组**：全局 top-$$k$$ 导致每步都会发生**重排（reorder）、扇出（fan-out，一父多子）、剪枝（prune）**。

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

$$
S_t = \alpha_t S_{t-1} + v_t k_t^\top \qquad (\alpha_t \in (0, 1))
$$

- **进步**：每步先把旧记忆乘 $$\alpha_t$$ 整体淡化（衰减），给新信息腾空间。
- **缺陷**：**只能“一刀切”整体淡化，不能精准修改某条旧记忆**。如果同一个 key $$k_t$$ 对应的值变了，旧值还在里面干扰。

#### ④ DeltaNet → Gated DeltaNet（GDN：为什么必须“先查旧值 → 算差值 → 再覆盖”？）
DeltaNet 引入了经典关联记忆的 **Delta Rule**：写入新 $$(k_t, v_t)$$ 之前，先拿 $$k_t$$ 去查一下旧矩阵里已经存了什么（$$S_{t-1} k_t$$），算出差值（误差），再按学习率 $$\beta_t$$ 精准覆盖。再加上门控衰减 $$\alpha_t$$，就得到了 **Gated DeltaNet（GDN，论文式 1）**：

$$
S_t = \underbrace{\alpha_t S_{t-1}}_{\text{① 整体衰减旧状态}} + \underbrace{\beta_t \big(v_t - \alpha_t S_{t-1} k_t\big) k_t^\top}_{\text{② 查旧值→算差值→按学习率 }\beta_t\text{ 精准纠偏}},\qquad o_t = S_t q_t
$$

| 符号 | 维度（单头） | 含义（对照 KV Cache 理解） |
|---|---|---|
| $$S_{t-1}, S_t$$ | $$d_v \times d_k$$ | 固定大小的递归状态矩阵（替代随 $$L$$ 增长的 KV Cache） |
| $$q_t, k_t$$ | $$d_k$$ | Query（查询向量）、Key（写入地址/标签），均做过 L2Norm（$$\lVertk_t\rVert^2=1$$） |
| $$v_t$$ | $$d_v$$ | Value（希望写入的新内容） |
| $$\alpha_t \in (0,1)$$ | 标量 | 状态衰减/遗忘门（由 $$\exp(g_t)$$ 算得） |
| $$\beta_t \in (0,1)$$ | 标量 | Delta-Rule 写入强度/学习率（由 $$\sigma(b_t)$$ 算得） |
| $$S_{t-1} k_t$$ | $$d_v$$ | 用 $$k_t$$ 从衰减前的旧状态里“读出的旧值” |

**先搞懂基础：$$k_t$$ 是什么？为什么 $$S_{t-1} k_t$$ 表达的是“旧值”？**
- **$$k_t$$（Key）的含义**与标准 Attention 完全一致：代表当前 token 的 **“索引键 / 门牌号”**（$$v_t$$ 是要写入的内容，$$q_t$$ 是要查询的问题）。
- **为什么 $$S_{t-1} k_t$$ 是旧值？** 把历史状态 $$S_{t-1} = \sum_{i=1}^{t-1} v_i k_i^\top$$ 展开，再右乘 $$k_t$$：

  $$
  S_{t-1}\, k_t = \left(\sum_{i=1}^{t-1} v_i k_i^\top\right) k_t = \sum_{i=1}^{t-1} v_i\,\underbrace{(k_i^\top k_t)}_{\text{历史门牌号 } k_i \text{ 与当前 } k_t \text{ 的相似度}}
  $$

  - 若历史上第 $$j$$ 步存过同一个 Key（$$k_j = k_t$$，且做过 L2Norm），则 $$k_j^\top k_t = 1$$，旧内容 $$v_j$$ 被原样提取出来；
  - 若其他历史记录与 $$k_t$$ 正交（$$k_i^\top k_t = 0$$），则自动被过滤。
  - 因此，**“左乘 $$S$$”（算 $$S \cdot x$$）本质上就是拿 $$x$$ 当键去矩阵 $$S$$ 里做一次 `GET(key)` 查表！**
- **整个 GDN 公式就是一个标准的数据库 Read-Modify-Write（写前先读）**：

| 表达式 | Infra 伪代码类比 | 含义 |
|---|---|---|
| **$$S_{t-1}\, k_t$$** | `old_v = S.get(key=k_t)` | **写前先读**：拿即将写入的地址 $$k_t$$ 查旧表，看这个位置原来存着啥（旧值） |
| $$v_t - \alpha_t S_{t-1} k_t$$ | `delta = new_v - decay * old_v` | **算差值**：新值减去衰减后的旧值 |
| $$S_t = \alpha_t S_{t-1} + \beta_t \cdot \text{delta}\cdot k_t^\top$$ | `S.apply_delta(key=k_t, delta)` | **写回更新**：把差值加回 $$k_t$$ 对应位置，完成覆盖 |
| **$$o_t = S_t\, q_t$$** | `out = S.get(key=q_t)` | **正式查询**：更新完后，拿当前问题 $$q_t$$ 查新表，得到本层输出 |

**为什么必须多这一步“先查旧值、算差值”？一句话核心直觉：**
> 普通哈希表可以直接 `table[k] = new_v`（硬件覆写内存）；但在线性注意力里，所有 Key 都叠加压缩在同一张矩阵 $$S$$ 里，没有独立地址可覆写，唯一能做的只有矩阵加法 `S += Δ·kᵀ`（即 `+=`）。**想用 `+=` 实现“覆盖写 `=`”，数学上唯一办法就是 `旧值 += (新值 - 旧值)`——所以必须先拿 $$k_t$$ 把旧值 $$S_{t-1}k_t$$ 查出来！**

**用 2×2 迷你数字矩阵手算对比（一眼看懂）**：
设矩阵初始全 0，有两个正交键：**Key A（兴趣）** $$k_A = [1, 0]^\top$$（对应矩阵**第 1 列**），**Key B（城市）** $$k_B = [0, 1]^\top$$（对应矩阵**第 2 列**）：
1. 写入“兴趣 = 篮球 $$[10, 0]^\top$$”和“城市 = 北京 $$[0, 5]^\top$$”后，状态矩阵为：

   $$
   S_2 = \begin{bmatrix} 10 & 0 \\ 0 & 5 \end{bmatrix} \qquad (\text{查 Key A: } S_2 k_A = [10, 0]^\top,\ \text{查 Key B: } S_2 k_B = [0, 5]^\top)
   $$

2. **现在用户兴趣变了，要把 Key A 从“篮球 $$[10, 0]^\top$$”改成“做饭 $$[0, 20]^\top$$”**：
   - **❌ 老办法（直接加 $$S_3 = S_2 + v_{\text{做饭}} k_A^\top$$）**：

     $$
     S_3 = \begin{bmatrix} 10 & 0 \\ 0 & 5 \end{bmatrix} + \begin{bmatrix} 0 & 0 \\ 20 & 0 \end{bmatrix} = \begin{bmatrix} \mathbf{10} & 0 \\ \mathbf{20} & 5 \end{bmatrix} \implies S_3 k_A = \begin{bmatrix} \mathbf{10} \\ \mathbf{20} \end{bmatrix} = \text{篮球} + \text{做饭}
     $$

     旧的 `10` 没被擦掉，新旧直接混成一团！即使加全局衰减 $$\alpha=0.8$$，旧值仍残留（变成 `8`），还会误伤无辜的第 2 列“北京”（从 `5` 衰成 `4`）。
   - **✅ Delta-Rule（取 $$\beta = 1$$：先查旧值 $$S_2 k_A = [10, 0]^\top$$ → 算差值 $$[0,20]^\top - [10,0]^\top = [-10, +20]^\top$$ → 再加）**：

     $$
     S_3 = \begin{bmatrix} 10 & 0 \\ 0 & 5 \end{bmatrix} + \begin{bmatrix} -10 & 0 \\ +20 & 0 \end{bmatrix} = \begin{bmatrix} \mathbf{0} & 0 \\ \mathbf{20} & 5 \end{bmatrix} \implies S_3 k_A = \begin{bmatrix} 0 \\ 20 \end{bmatrix}\ (\text{纯做饭}),\quad S_3 k_B = \begin{bmatrix} 0 \\ 5 \end{bmatrix}\ (\text{北京无损})
     $$

   - 若 $$\beta_t \in (0, 1)$$，写完立刻用 $$k_t$$ 查询得到 $$S_t k_t = (1-\beta_t)(S_{t-1}k_t) + \beta_t v_t$$（滑动覆盖），且对正交的其他键 $$k_{\text{other}}$$ 完全零影响。

**顺便串联起三个关键设计细节**：
1. **为什么 $$\beta_t$$ 叫“学习率”？** 把状态矩阵 $$S$$ 看成单层网络参数，定义记忆误差 $$\mathcal{L}(S) = \frac{1}{2}\lVert S k_t - v_t\rVert^2$$，求梯度 $$\nabla_S \mathcal{L} = (S_{t-1}k_t - v_t)k_t^\top$$，做一步在线梯度下降 $$S_t = S_{t-1} - \beta_t \nabla_S \mathcal{L}$$ **一字不差就是 Delta-Rule**——GDN 推理时每读一个 token 都在对自己的状态矩阵做 1 步 Test-Time Training！
2. **为什么 $$k_t$$ 必须做 L2Norm？** 精准抵消旧值依赖 $$k_t^\top k_t = \lVert k_t\rVert^2 = 1$$；如果 $$\lVert k_t\rVert$$ 很大，$$(1 - \beta_t \lVert k_t\rVert^2)$$ 会失控导致连乘后状态矩阵数值爆炸。
3. **为什么既要 $$\alpha_t$$ 又要 $$\beta_t$$？** $$\beta_t$$ 是**局部精准覆盖（PUT）**，但碰不到早期写过、以后不再出现的“僵尸 Key”；$$\alpha_t$$ 是**全局自动老化（TTL/GC）**，统一衰减腾出矩阵容量。两者合体才让 GDN 的长序列记忆能力大幅跃升。

**从直觉到公式：3 步代数推出 DeltaNet / GDN**
把刚才 2×2 的“清掉第 1 列、写新值、保留第 2 列”推广到任意维度（$$\lVert k_t\rVert=1$$），核心工具是**投影矩阵 $$k_t k_t^\top$$**（右乘 $$S_{t-1}$$ 会精准抠出专门响应 $$k_t$$ 的分量，而把其他正交方向清零）：
1. **精准擦除**：减掉 $$k_t$$ 方向 $$\beta_t$$ 比例的旧值：

   $$
   S_{\text{erased}} = S_{t-1} - \beta_t\, S_{t-1}(k_t k_t^\top) = S_{t-1}\underbrace{\big(I - \beta_t k_t k_t^\top\big)}_{\text{广义 Householder 擦除矩阵}}
   $$

2. **写入新值**：往腾出来的 $$k_t$$ 方向填入 $$\beta_t$$ 比例的新值 $$v_t$$：

   $$
   S_t = S_{\text{erased}} + \beta_t\, v_t k_t^\top = S_{t-1} - \beta_t (S_{t-1} k_t) k_t^\top + \beta_t v_t k_t^\top
   $$

3. **提取公因子**，得到 DeltaNet 公式；在第一步前给旧矩阵整体打折 $$S_{t-1} \leftarrow \alpha_t S_{t-1}$$，即得 **Gated DeltaNet**：

   $$
   S_t = \alpha_t S_{t-1}\big(I - \beta_t k_t k_t^\top\big) + \beta_t v_t k_t^\top = \alpha_t S_{t-1} + \beta_t \big(v_t - \alpha_t S_{t-1} k_t\big) k_t^\top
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

> **核心要点**：**先盯紧这个结构伏笔（后面 OneLA 全部建立在这句话上）**：
> 看上面 GDN 的公式，无论 $$S_{t-1}$$ 这张矩阵有多大，当前 token $$t$$ 的计算**只在两个地方碰到了 $$S_{t-1}$$**——
> 1. $$S_{t-1} k_t$$（为了算纠偏量）
> 2. $$S_{t-1} q_t$$（把 $$S_t$$ 展开进 $$o_t = S_t q_t$$ 后就会出现）
>
> 换句话说，GDN 每步**只需要旧状态在 $$k_t$$ 和 $$q_t$$ 两个方向上的投影向量**，并不需要整张矩阵！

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

单层 **GDN** 内部数据流如下（注意它其实有**两份状态**）：

```mermaid
flowchart TD
    X["输入 hidden x_t (1024)"] --> P1["in_proj_qkvz → q, k, v, z(输出门)"]
    X --> P2["in_proj_ba → b, a"]
    P1 --> CV["Causal Conv1d (kernel=4) + SiLU 【状态① Conv State: 6144×3, BF16 仅 36 KiB】"]
    CV --> NQ["q, k 做 L2Norm (防止 Delta-rule 特征值爆炸)"]
    P2 --> GT["fused_gdn_gating α_t = exp(g_t), β_t = σ(b_t)"]
    NQ --> REC["⭐ Delta-Rule 递推 S_t = α_t S_{t-1} + β_t(v_t - α_t S_{t-1}k_t)k_tᵀ o_t = S_t q_t 【状态② SSM State: 16×128×128, FP32 占 1 MiB】"]
    GT --> REC
    REC --> RN["Gated RMSNorm (用 z 做门控)"]
    RN --> OP["out_proj → 输出 (1024)"]
    style REC fill:#fff3c4,stroke:#b08900
    style CV fill:#fde2c4,stroke:#b5651d
```

| Qwen3.5-0.8B 关键参数 | GDN 层（18 层） | FullAttn 层（6 层） |
|---|---|---|
| Head 配置 | $$H_K = 16,\ H_V = 16,\ d_k = d_v = 128$$ | GQA：$$H_Q = 8,\ H_{KV} = 2,\ \text{head\_dim} = 256$$ |
| 局部短卷积 | `kernel_size = 4`（需存前 3 个 token，36 KiB/层） | 无 |
| 核心状态大小（每层） | **SSM State = $$16 \times 128 \times 128 \times 4\text{B} = 1\text{ MiB / beam}$$（FP32）** | **KV Cache = $$2 \times 2 \times 256 \times 2\text{B} = 2\text{ KiB / token}$$（BF16）** |

**为什么一个 GDN 层需要维护“两类状态”（Conv State + SSM State），各自起什么作用？**

这两类状态对应 **“短期局部窗口”** 与 **“长期全局记忆”** 的明确分工：

| 维度 | 状态①：Conv State（短因果卷积状态） | 状态②：SSM State（Delta-Rule 递归状态 $$S_t$$） |
|---|---|---|
| **数据结构** | 长度为 `kernel_size - 1 = 3` 的 **FIFO 滑动窗口**，原样缓存最近 3 个 token 的卷积前 $$(q, k, v)$$ 向量 | $$H_V \times d_v \times d_k$$ 的 **关联记忆矩阵**（压缩了从第 1 个 token 到当前步的全部历史） |
| **核心作用** | **局部 n-gram 特征融合 + 隐式位置偏移（短程无损）** | **长程全局历史压缩与动态检索（长程有损）** |
| **精度与原因** | **BF16**：只存最近 3 步的原始输入，无跨步误差累积 | **FP32**：跨越几千步原地连乘累加，用 BF16 极易产生数值漂移和精度坍塌 |
| **显存体积（单层/beam）** | $$6144 \times 3 \times 2\text{ B} = \mathbf{36\text{ KiB}}$$（18 层 2048 beam 合计仅 ~1.3 GiB） | $$16 \times 128 \times 128 \times 4\text{ B} = \mathbf{1\text{ MiB}}$$（18 层 2048 beam 合计 **36 GiB**，差 **28 倍**） |
| **vLLM Decode 更新** | `causal_conv1d_update`：窗口左移 1 格、塞入新 token | `fused_recurrent_gated_delta_rule`：读整张 1 MiB 矩阵 → 递推更新 → 写回 1 MiB |

- **具体解释：为什么 GDN（以及 Mamba 系列）前面非要加一个 `kernel=4` 的短因果卷积？**
  1. **补齐“相邻位置感知”与 Induction Head（归纳头）能力**：标准 Attention 靠 RoPE 和精确的 $$q_t^\top k_{t-1}$$ 能轻松看清“紧挨着我的前 1～3 个 token 是什么”（比如词组、代码括号匹配，或经典的 *Induction* 模式：“前面出现过 `A → B`，现在又看到 `A` 就预测 `B`”——这要求把前一个 token `A` 的信息混进当前 `B` 的 key 里）。但 GDN **没有 RoPE**，每个 token 的 $$q_t, k_t, v_t$$ 只由单个 $$x_t$$ 投影而来，缺乏局部相邻上下文；加一个 `kernel=4` 的因果卷积后，当前 token 在进 Delta-Rule 之前先和前 3 个邻居做一次局部加权混合（提取 4-gram 局部特征），单层就能形成极强的局部匹配能力（学术界消融实验普遍证明，去掉这层短卷积会明显掉点）。
  2. **为什么必须单独存成 Conv State？** Prefill 时整段序列都在显存里，直接并行卷完即可；到了 Decode 阶段每步只来 1 个新 token，为了算出 `kernel=4` 的卷积结果，推理引擎必须为每条序列记住“前 3 步的输入”——这就是 **Conv State**。
- **Infra 视角为什么 OneLA 全力攻坚 SSM State？**
  - 从上表一眼可见：**SSM State 体积是 Conv State 的 28 倍**，且每步原地稠密覆写整张 1 MiB 矩阵，是把显存容量和 HBM 带宽彻底打穿的绝对主角；
  - 而 Conv State 不仅小（36 KiB），而且本身是只保存最近 3 步的滑动窗口，在工程落地时直接按父索引拷贝或回溯 3 步即可，几乎不构成主要瓶颈。

### 2.3 两大前置算子详解：Causal Conv1d 与 `fused_gdn_gating`

[![Causal Conv1d 与 fused_gdn_gating 计算示意图](/assets/images/gdn-vllm-onela/fig_conv1d_and_gating.svg)](/assets/images/gdn-vllm-onela/fig_conv1d_and_gating.svg)

*Causal Conv1d 与 fused_gdn_gating 计算示意图（点击可查看原尺寸 SVG）*

#### ① `Causal Conv1d`（因果一维深度卷积，Causal Depthwise Conv1d）
- **三个关键词**：**1D**（只沿序列时间维 $$t$$ 滑窗，`kernel_size = 4`）、**Causal**（只看 $$[t-3, t-2, t-1, t]$$，绝不偷看未来；序列开头缺位补 0）、**Depthwise**（`groups = D`，6144 个通道各自独立一套长度为 4 的权重，通道间互不交叉）。
- **逐通道公式**：每步仅 4 次 FMA 乘加 + 1 次 SiLU（无大矩阵乘）：

  $$
  y_{t, c} = \text{SiLU}\!\Big(w_{c,0}\, x_{t-3, c} + w_{c,1}\, x_{t-2, c} + w_{c,2}\, x_{t-1, c} + w_{c,3}\, x_{t, c} + \text{bias}_c\Big)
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

虽然 Prefill 和 Decode 算的是**同一个 GDN 公式**，但在 GPU 上跑起来完全是两个世界：
- **Prefill（读 Prompt）**：一次性给你 5,000 个 token，可以打包成大矩阵乘（**GEMM**），GPU 算力吃满，飞快；
- **Decode（逐字生成）**：每步每条序列只新来 1 个 token，只能做矩阵乘向量（**GEMV**），几乎全在搬运显存，极慢。

先看全景示意图，下面我们把图里每一步都用大白话掰开揉碎讲清楚：

[![vLLM 中 GDN 的 Prefill vs Decode 执行核对比](/assets/images/gdn-vllm-onela/fig_vllm_prefill_vs_decode.svg)](/assets/images/gdn-vllm-onela/fig_vllm_prefill_vs_decode.svg)

*vLLM 中 GDN 的 Prefill vs Decode 执行核对比（点击可查看原尺寸 SVG）*

---

#### ① Prefill 阶段（`chunk_gated_delta_rule`）：怎么把“死串行”变成“大矩阵并行”？

##### 先看核心难题：为什么不能直接按公式算？
GDN 公式表面上看是**强依赖、死串行**的：要算第 2 个 token 的纠偏量 $$\delta_2 = \beta_2(v_2 - S_1 k_2)$$，必须等第 1 个 token 把整张矩阵 $$S_1$$ 改完；算第 5,000 个必须等第 4,999 个改完。
如果老老实实串行循环 5,000 次，每次只用 1 个 token 去乘 128×128 矩阵（GEMV），GPU 上成百上千个 TensorCore 全在摸鱼，Prefill 会慢到没法用。

##### 破局的核心技巧：2 步手算，自己推出“分块解耦（WY 表示）”！
别被论文里的“WY 表示、Householder 变换”吓到，其实拿 **2 个连续 token** 展开两行，你一眼就能看出门道！

假设把每 64 个连续 token 划成一个小组（叫一个 **Chunk**），进入小组前的历史状态是 $$S_0$$（为了最直观，先忽略衰减 $$\alpha$$，只看前 2 步）：
- **第 1 步**：

  $$
  \delta_1 = \beta_1(v_1 - S_0 k_1), \qquad S_1 = S_0 + \delta_1 k_1^\top
  $$

  看：$$\delta_1$$ 只依赖小组入口的 $$S_0$$。
- **第 2 步**：原本要用到“第 1 步改完后的大矩阵 $$S_1$$”：$$\delta_2 = \beta_2(v_2 - S_1 k_2)$$。
  现在把 $$S_1 = S_0 + \delta_1 k_1^\top$$ **直接代进去展开**：

  $$
  \delta_2 = \beta_2\big(v_2 - (S_0 + \delta_1 k_1^\top) k_2\big) = \beta_2 v_2 - \beta_2 S_0 k_2 - \underbrace{\beta_2(k_1^\top k_2)}_{\text{1 个标量！}}\,\delta_1
  $$

**盯紧上面这行，奇迹发生了！**
1. **庞大的中间矩阵 $$S_1$$ 被彻底消掉了！** 第 2 步不再需要等第 1 步把 $$128\times 128$$ 矩阵 $$S_1$$ 算出来；
2. 移个项，把第 1 步和第 2 步写成二元一次方程组：

   $$
   \begin{cases}
   \delta_1 = \beta_1 v_1 - \beta_1 S_0 k_1 \\
   \delta_2 + \big[\beta_2(k_1^\top k_2)\big]\,\delta_1 = \beta_2 v_2 - \beta_2 S_0 k_2
   \end{cases}
   $$

   左边括号里的 $$\beta_2(k_1^\top k_2)$$ 物理含义非常直白：**“第 1 步刚往矩阵里写进去的东西，对第 2 步查旧值造成的干扰有多大”**！
3. **推广到 64 个 token 的 Chunk**：
   - 小组里 64 个 token 彼此之间的连锁干扰，构成一个很小的 **$$64\times 64$$ 下三角系数矩阵 $$A$$**（因为第 $$j$$ 步只能干扰它**后面**的第 $$i$$ 步，所以上三角全是 0）；
   - 给这个 64 元一次方程组**求个逆矩阵 $$T = (I+A)^{-1}$$**，就相当于**一口气把小组内 64 步错综复杂的“你依赖我、我依赖你”全部解开！**
   - 解开之后，小组中间的 63 张大矩阵 $$S_1, S_2, \dots, S_{63}$$ **统统不用算了**，整个小组 64 个 token 可以直接打包成一个 `[64 × 128]` 的大矩阵，一次性喂给 TensorCore 做 GEMM！

> 这就是所谓的 **WY 表示（WY Representation）**——名字听着玄乎，本质就是 **“提前解开块内 64 步的互相干扰方程组，把 63 个中间大矩阵全部消掉，让 64 个 token 合并成一次大矩阵乘”**。

##### 看懂了原理，再按顺序看 vLLM Prefill 的 5 个真实步骤（大白话对照）
假设 Prompt 长 5,000 token，按每组 64 个切成 **79 个小组（Chunk）**：

1. **第 1 步：算小组内的“累计打折表”（vLLM 算子：`chunk_local_cumsum`）**
   - 组内每个 token 都会把前面的记忆打个折（乘 $$\alpha_t$$），连乘 64 次既慢又容易小到精度丢失。
   - 前面 `fused_gdn_gating` 提前输出了对数 $$g_t = \ln \alpha_t$$，所以这里只要在每组内做**加法前缀和**（算完再取 $$\exp$$ 就是累计打折率）。**79 个小组同时并行算**，眨眼就完。

2. **第 2 步：算组内互相干扰 + 解 64 元方程组（`chunk_scaled_dot_kkt` + `solve_tril`）**
   - 先算每组内 64 个 Key 两两之间的相似度 $$K_c K_c^\top$$，得到刚才说的 $$64\times 64$$ 下三角“干扰表” $$A$$；
   - 再对 $$(I+A)$$ 求逆得到解耦矩阵 $$T = (I+A)^{-1}$$。因为只是 $$64\times 64$$ 的小矩阵，**79 组全部独立并行**，在 GPU 片上高速缓存里几微秒就解完。

3. **第 3 步：提前打包小组的“净输入”和“历史受影响系数”（`recompute_w_u_fwd`）**
   - 用刚解出来的 $$T$$，提前算出两个 `[64 × 128]` 的打包矩阵（全都是组内并行 GEMM）：
     - **$$U_c$$（组内纯新料）**：假设进入小组前脑子一片空白（$$S_0=0$$），这 64 步各自该写的净内容；
     - **$$W_c$$（历史影响权重）**：如果进入小组前带着历史记忆 $$S_{c-1}$$，它会对这 64 步造成多少影响。
   - **好处**：这一步完全不需要等前面小组算完，**79 组照样全部并行算完**！

4. **第 4 步：跨小组接力传状态（`chunk_gated_delta_rule_fwd_h`）**
   - 这是整个 Prefill 里**唯一需要按顺序“第 1 组 → 第 2 组 → … → 第 79 组”接力跑的步骤**。
   - 但接力次数从 **5,000 次暴降到了 79 次**！而且每接力 1 组，只需要做 **2 次大矩阵乘（GEMM）**：
     - ① 拿上一组传过来的历史矩阵 $$S_{c-1}$$，一口气扣掉它对本组 64 步的影响，得到本组 64 步**真正的净纠偏量**：$$V_{\text{new}} = U_c - W_c \cdot S_{c-1}$$（`[64×128] × [128×128]`，**1 份状态服务 64 个 token！**）；
     - ② 把这 64 步的净增量一次性打包加进状态矩阵，得到本组出口的新状态：$$S_c = \gamma_c S_{c-1} + K_c^\top \cdot V_{\text{new}}$$（`[128×64] × [64×128]`），传给下一组！
   - 跑到第 79 组结束，把最终的 $$S_{\text{final}}$$ 存进显存池，交给后面的 Decode 当起点。

5. **第 5 步：79 组再次全并行，算出每个 token 的最终输出（`chunk_fwd_o`）**
   - 到这里，每组的入口历史状态 $$S_{c-1}$$ 和组内 64 步的净纠偏量 $$V_{\text{new}}$$ 全都在手了！79 组一起开工，每个 token 的输出拆成**两笔大矩阵乘**相加：
     - **第一笔（查历史大盘）**：组内 64 个查询 $$Q_c$$ 一起乘入口状态 $$S_{c-1}$$（`[64×128] × [128×128]` GEMM）；
     - **第二笔（查组内新鲜记忆）**：组内 64 个查询 $$Q_c$$ 和组内前面几步的 Key、$$V_{\text{new}}$$ 做一次小型局部 Attention（`[64×64] × [64×128]` GEMM，长得和 FlashAttention 块内计算几乎一模一样！）。

> **深度提示**：**给后面 OneLA 埋一个“顿悟级”伏笔**：
> 请记住第 5 步这个拆分——**输出 = “查入口大状态 $$S$$” + “查后面这几步的净纠偏记录 $$V_{\text{new}}$$”**！
> 后面第 6 节你会看到：**OneLA 干的事本质上就是把 Prefill 的第 5 步搬到了大 Beam Decode 里**：把整个长 Prompt 当成一个已经算完的超大组（只留 1 份 $$S_{ctx}$$），把 3～7 个短 Decode 后缀当作“组内新鲜记忆”（只存每步的 $$\delta_t$$，其实就是这里的 $$V_{\text{new}}$$）！

---

#### ② Decode 阶段（`fused_recurrent_gated_delta_rule`）：为什么一下子退化成纯搬运？

##### 为什么不能继续用 Prefill 的分块法？
因为 Decode 是自回归的——必须把第 $$t$$ 个 token 算完、采样出字来，才知道第 $$t+1$$ 个 token 是什么。**每次执行，每条序列（或每条 Beam）手里永远只有 1 个新 token！** 凑不出 64 个 token，分块大法彻底失效，只能老老实实退回“1 步 1 步原地改矩阵”。

##### GPU 上具体是怎么跑的？（用“停车场 + 派工人”理解）
1. **全局状态显存池（像一座停车场）**：
   - vLLM 在 HBM 显存里预先划出一块大数组 `ssm_state_pool`，形状是 `[车位总数, 16 个头, 128, 128]`（FP32）。每个车位占 **1 MiB**，停着某条序列完整的状态矩阵。
2. **车位登记表（`ssm_state_indices`）**：
   - 一张简单的一维整数数组，记着“当前 batch 里第 `b` 条 Beam 的状态停在几号车位”（比如 Beam 0 在 5 号位，Beam 1 在 12 号位）。这就像 PagedAttention 的 Block Table，但**每条 Beam 只能独占 1 整块 1 MiB 车位，不能按 token 切片共享**。
3. **GPU 怎么派线程块干活（Triton 并行划分）**：
   - 128×128 的矩阵如果全塞给一个线程块可能寄存器不够，所以把 128 行再横向切成几小片（比如每片 $$B_V = 32$$ 行，共 4 片）。
   - GPU 同时派出 `4（切片） × 16（头） × W（Beam 数）` 个线程块。**每个线程块只管“某 1 条 Beam 的某 1 个头的一小片矩阵”**，彼此老死不相往来。
4. **单个线程块干的 5 件事**：
   - ① 读入当前这 **1 个 token** 的小向量 $$q_t, k_t, v_t, g_t, \beta_t$$；
   - ② 查登记表找到车位，从 HBM 搬出自己的旧矩阵切片 `S[B_V, 128]`，乘上衰减 $$\alpha_t = \exp(g_t)$$；
   - ③ **GEMV 查旧值**：拿 $$k_t$$ 乘切片算出旧值，进而得到纠偏量 $$\delta_t = \beta_t(v_t - S \cdot k_t)$$；
   - ④ **原地覆写**：把外积 $$\delta_t k_t^\top$$ 加到切片上，整张切片被改写；
   - ⑤ **GEMV 算输出**：拿 $$q_t$$ 乘切片得到输出 $$o_t$$；写出 $$o_t$$，然后**把改完的整块矩阵切片原路搬回 HBM 显存！**

---

#### ③ 一张表看懂：为什么 Prefill 飞快、Decode 却被 HBM 带宽锁死？

| 对比维度 | Prefill (`chunk_gated_delta_rule`) | Decode (`fused_recurrent_gated_delta_rule`) |
|---|---|---|
| **每次搬状态服务几个 token** | **64 个 token**（1 份状态搬进来被 64 个 token 摊薄） | **仅 1 个 token**（搬进 1 MiB + 搬出 1 MiB = 2 MiB，只算 1 个 token！） |
| **核心计算形态** | **大矩阵 × 大矩阵（GEMM）** | **矩阵 × 单个向量（GEMV）** |
| **硬件瓶颈** | **Compute-Bound**（TensorCore 跑满，极快） | **Memory-Bound**（AI ≈ 0.88 FLOP/B，98% 算力在干等显存！） |
| **大 Beam 下的惨状** | 长 Prompt 只需 Prefill 1 次 | 512 条 Beam 停在 512 个独立车位，**每步各自搬 2 MiB、互不复用** |
| **Conv1d 配套算子** | `causal_conv1d_fn`（整段滑窗 + 存最后 3 步） | `causal_conv1d_update`（读 36 KiB 窗口 + 左移 1 格写回） |

*(注：在 vLLM V1 连续批处理中，同一个 forward step 若同时混有 Prefill 和 Decode 请求，引擎会自动分流调用这两套内核；若开启 MTP 投机解码一次验证多个草稿 token，Decode 会走对应的 multi-token recurrent/verify 变体。)*

### 3.2 Hybrid KV Cache Manager 与 Beam Search 的冲突

vLLM V1 为了同时管理 FullAttn 和 GDN 两种异构层，引入了 `HybridKVCacheManager`：
1. **FullAttn 组（`FullAttentionSpec`）**：分页 KV Block，支持按 token 哈希做 Automatic Prefix Caching（APC）。
2. **GDN 组（`MambaSpec`）**：按 request 分配固定槽位存储 `(conv_state, ssm_state)`；为了和 FullAttn 共用统一页大小，往往需要放大 Attention 的 `block_size`。开启前缀缓存时使用 `--mamba-cache-mode align`，**只在完整 block 边界落状态 checkpoint**。
3. **入口层 `LLM.beam_search`**：vLLM 的 Beam Search 并非下沉在 C++/Scheduler 内部，而是在外层 Python 循环驱动——**每一步给每个候选 beam 组装一个 `max_tokens=1` 的独立 request 提交给引擎**，拿到 `2W` 个 logprobs 后在 Python 侧打分、做 top-$$k$$。

> **架构冲突**：**Infra 视角的根本冲突**：
> 引擎内核看到的不是“1 个请求带着 512 个共享前缀的 Beam”，而是 **“512 个互不相干的独立 Request”**。这直接导致了下面 FullState 和 ReplaySSM 的低效。

---

## 4. 方案一：vLLM-FullState —— 要做啥、病灶在哪、四笔账算清楚

**FullState 是最直觉、最“朴素”的做法**：既然 GDN 层要求每条序列自己维护一张状态矩阵 $$S$$，那在大 Beam Search 里，就老老实实**给每一条活着的 Beam 都分配一个独立的 1 MiB 完整状态槽位**。

先看全景拆解图，下面按 **“要做啥 → 有哪三大问题 → 四笔账逐项算清楚”** 彻底掰开：

[![vLLM-FullState 全流程拆解与三大病灶](/assets/images/gdn-vllm-onela/fig_fullstate_teardown.svg)](/assets/images/gdn-vllm-onela/fig_fullstate_teardown.svg)

*vLLM-FullState 全流程拆解与三大病灶（点击可查看原尺寸 SVG）*

---

### 4.1 FullState 到底要干啥？（全流程走一遍）

以论文的评测配置 **$$R=4$$ 个用户请求、每个请求 $$W=512$$ 条 Beam（全 Batch 共 $$2048$$ 条活跃 Beam）、生成 $$O=3$$ 个商品编号（即 Prefill 产出第 1 个编号 + $$T=2$$ 步 Decode）** 为例，单层 GDN 要按顺序干完这 4 件事：

1. **阶段 0（Prefill 收尾 → 首次扇出膨胀 512×）**：
   - Prefill 读完 5,000 token 用户历史，每个请求算出 1 份共享状态 $$S_{ctx}$$（1 MiB/请求，4 个请求共 4 MiB），同时挑出第 1 个编号的 512 个候选。
   - 为了进入 Decode，FullState 把每份 $$S_{ctx}$$ **复制展开到 512 个独立槽位**，显存瞬间从 4 MiB 膨胀到 **2 GiB**（每层）。
2. **阶段 1（Decode Step 1：2048 条 Beam 各自读、算、写）**：
   - 每条 Beam 通过 `ssm_state_indices` 找到自己的 1 MiB 槽位；
   - 从 HBM **读出 1 MiB 旧矩阵** → 片上做 1-token GEMV 算出输出 $$o_t$$ 并更新整张矩阵 → 把 **1 MiB 新矩阵原地写回 HBM**。
3. **阶段 2（全局 Top-K 选择 → 物理整矩阵大搬家！）**：
   - 全局打分选出下一轮存活的 512 条 Beam。由于推荐场景常出现**“一父多子（扇出）”和“乱序重排”**（例如上图：父 Beam 0 生出 3 个孩子、父 Beam 1 被淘汰、父 Beam 2 挪了位置）：
   - 因为状态矩阵已经被原地覆写，没法像 KV Cache 那样“多子共享父指针”，系统**必须调用显存拷贝（memcpy）把父 Beam 0 的 1 MiB 矩阵物理复印 3 份**到子槽位里！
4. **阶段 3（Decode Step 2：把阶段 1 再重复一遍）**：
   - 2048 条新 Beam 再次各自从 HBM 读 1 MiB → GEMV 递推 → 写回 1 MiB。

*(如果生成 $$O=7$$ 个编号，上面“Decode 读写 + 物理大搬家”的死循环就要重复 **6 轮**！)*

---

### 4.2 FullState 有哪三大问题？病灶分别出在哪里？

| 病灶 | 表现现象 | 真正根因（病灶位置） |
|---|---|---|
| **病灶①：显存容量冗余爆炸** | 0.8B 的小模型权重只有 **1.6 GiB**，但 18 层 GDN 状态竟吃掉 **36 GiB**（权重大小的 **22.5 倍**！） | **逻辑冗余**：2048 份 1 MiB 状态里，99.9% 的信息都是同一段 5,000 token 的 Prompt，只差最后 1~2 个生成的编号；但原地覆写逼迫每条 Beam 各自存一份完整拷贝 |
| **病灶②：每步“读 1 写 1”带宽黑洞** | GPU 超过 **98% 的算力都在空转**，耗时几乎 100% 花在等显存搬数据 | **计算形态错配（GEMV）**：每搬 2 MiB（读 1 + 写 1）状态矩阵，只服务 1 个 token 的极轻量运算，算术强度跌穿地板（仅 **0.88 FLOP/B**） |
| **病灶③：动态 Beam 树触发整矩阵大搬家** | 总流量里整整 **1/3 花在零计算的纯内存拷贝** | **逻辑与物理强绑定**：FullAttn 的 KV Cache 只追加，分叉只需改 Block Table 引用计数（零拷贝）；GDN 状态每步整块覆写，父子槽位强绑定，扇出/重排只能整块 `memcpy` |

---

### 4.3 四笔账逐项算清楚（全部与论文实测严丝合缝）

#### 第 1 笔账：显存账（$$R=4,\ W=512$$，Qwen3.5-0.8B 几何）
- **单层单 Beam**：$$H_V \times d_k \times d_v \times 4\text{ B (FP32)} = 16 \times 128 \times 128 \times 4\text{ B} = \mathbf{1\text{ MiB}}$$
- **单层 2048 Beams**：$$2048 \times 1\text{ MiB} = \mathbf{2048\text{ MiB} = 2\text{ GiB}}$$（论文 Fig.8(b) 实测：$$36.3\text{ MiB} \times 56.5 \approx \mathbf{2051\text{ MiB}}$$ ✅）
- **18 层 GDN 全模型合计**：$$18 \times 2\text{ GiB} = \mathbf{36\text{ GiB}}$$！
  - 横向对比震撼数字：Qwen3.5-0.8B 全部参数权重（BF16）才 **1.6 GiB**，6 层 FullAttn 共享 KV（5K Prompt + 后缀）才 **0.4 GiB** —— **18 层 GDN 状态一家独占了 36 GiB！**

#### 第 2 笔账：HBM 流量账（以论文 $$O=3$$，$$T=2$$ 步 Decode + 1 次步间重排拷贝为例）

| 阶段 | 操作明细（单层，2048 Beams） | 读取流量 | 写入流量 | 小计 |
|---|---|---|---|---|
| **Decode Step 1** | 2048 条 Beam 各读 1 MiB + 各写 1 MiB | 2048 MiB | 2048 MiB | **4096 MiB (4 GiB)** |
| **Step 1→2 重排拷贝** | Beam 扇出/重排整矩阵 `memcpy`（零计算！） | 2048 MiB | 2048 MiB | **4096 MiB (4 GiB)** |
| **Decode Step 2** | 2048 条 Beam 再各读 1 MiB + 各写 1 MiB | 2048 MiB | 2048 MiB | **4096 MiB (4 GiB)** |
| **单层合计（推算）** | | 6144 MiB | 6144 MiB | **12,288 MiB (12 GiB)** |
| **论文 Fig.8(c) 实测** | OneLA 161 MiB × 76.9 倍 | — | 逻辑写 ≈ 4102 MiB ✅ | **≈ 12,381 MiB (12.1 GiB) ✅** |

- **乘上 18 层 GDN 看看全模型搬了多少数据**：$$18 \times 12\text{ GiB} = \mathbf{216\text{ GiB}}$$！
  *(仅仅为了给 4 个用户请求生成 3 个商品编号，光 GDN 状态就搬运了 216 GiB 显存！如果生成 $$O=7$$ 个编号，6 步 Decode + 5 次搬家，单层流量飙升到 **44 GiB**，18 层合计狂搬近 **800 GiB**！)*

#### 第 3 笔账：计算量（FLOPs）与算术强度账（Roofline 定位）

看单层、单 Head、单 Beam、单步 Decode 到底做了多少次浮点运算（乘、加各算 1 FLOP）：

| 计算步骤 | 公式 | FLOPs | 物理意义 |
|---|---|---|---|
| ① 查旧值（GEMV） | $$S_{t-1} k_t$$ | $$2\, d_v d_k$$ | 矩阵乘向量，每元素 1 乘 1 加 |
| ② 算纠偏向量 | $$\delta_t = \beta_t (v_t - \alpha_t S_{t-1} k_t)$$ | $$\mathcal{O}(d_v)$$ | 仅 128 维向量运算，相比 $$d_v d_k = 16384$$ 可忽略 |
| ③ 更新整张矩阵 | $$S_t = \alpha_t S_{t-1} + \delta_t k_t^\top$$ | $$3\, d_v d_k$$ | 衰减乘 $$\alpha_t$$ + 外积乘 + 加法 |
| ④ 查输出（GEMV） | $$o_t = S_t q_t$$ | $$2\, d_v d_k$$ | 矩阵乘向量，每元素 1 乘 1 加 |
| **单步总计算量** | | **$$\approx 7\, d_v d_k$$ FLOPs** | 16 个头合计仅约 **1.84 MFLOPs / Beam** |

拿这个计算量除以 HBM 搬运字节数（FP32 = 4 Bytes/元素）：
- 单步算子本身访存 = 读 $$4\, d_v d_k$$ B + 写 $$4\, d_v d_k$$ B = **$$8\, d_v d_k$$ B**；
- 算上步间重排拷贝摊进来，平均每步访存高达 **$$12\, d_v d_k$$ B**；
- **算术强度（Arithmetic Intensity）**：

  $$
  \text{AI}_{\text{FullState}} = \frac{\text{FLOPs}}{\text{Bytes}} \approx \frac{7\, d_v d_k}{8\, d_v d_k} = \mathbf{0.875\text{ FLOP/B}}
  $$

  *(论文实测 OneLA 为 40.0 FLOP/B，是 FullState 的 45.6×，反推 **FullState 实测 = 0.88 FLOP/B**，与我们手算的 **0.875** 精确到小数点后两位！)*

#### 第 4 笔账：耗时账（为什么单层就要 3.00 ms？）
- 现代高端 GPU（如 H100）HBM 实际有效带宽约 2.5～3.0 TB/s，算力却高达几百 TFLOPS（Roofline 拐点在几十到几百 FLOP/B）。
- FullState 的 **0.88 FLOP/B** 死死趴在 Roofline 最左下角的 **HBM 带宽斜坡**上：
  - 搬运单层 12.1 GiB 数据，按有效带宽硬算就得 $$\sim 3\text{–}4\text{ ms}$$ —— 论文实测单层 GDN 状态路径耗时 **O=3 为 3.00 ms、O=7 为 10.9 ms**（18 层全模型光 GDN 状态就要 **54 ms ~ 196 ms**！）——**几乎 100% 的时间都在硬等显存搬运，计算单元闲置超过 98%！**

> **核心要点**：**小结（引出下一节的优化方向）**：
> FullState 的死穴归根结底就两点——**① 不该每步把 1 MiB 完整矩阵写回和拷贝；② 不该让 512 条 Beam 各自独立搬运 99.9% 内容相同的矩阵**。
> 下一节的 **ReplaySSM** 先尝试解决第 ① 点，而第 6 节的 **OneLA** 则把 ① 和 ② 彻底连根拔起。

---

## 5. 方案二：vLLM-ReplaySSM —— 做了啥优化、省了什么、四笔账拆穿剩余瓶颈

第 4 节看到 FullState 一半以上的流量都浪费在“每步写回 1 MiB 矩阵 + Beam 重排整块拷贝”上。**ReplaySSM 的核心思路很直接：拿“轻量重算（Replay）”换“整状态持久化写回和拷贝”！**

先看全景拆解图（与第 4 节同构排版，方便你直接对照），再把原理、收益和剩余的账一笔笔算清：

[![vLLM-ReplaySSM 全流程拆解与剩余瓶颈](/assets/images/gdn-vllm-onela/fig_replayssm_teardown.svg)](/assets/images/gdn-vllm-onela/fig_replayssm_teardown.svg)

*vLLM-ReplaySSM 全流程拆解与剩余瓶颈（点击可查看原尺寸 SVG）*

---

### 5.1 ReplaySSM 到底在干啥？（两层原理 + 执行全流程）

> **补充说明**：在 vLLM 生态与论文语境中，理解 **ReplaySSM** 要分清两层含义：
> 1. **通用 ReplaySSM 思想（Dao AI Lab × NVIDIA，已合入 vLLM 等主流引擎）**：针对常规单序列解码与投机解码。不再每走 1 步就把 1 MiB 状态写回 HBM，而是维护 **“1 个周期性 Checkpoint $$h_0$$ + 1 个小环形缓冲区（Ring Buffer）缓存最近几步输入”**。每步解码从 $$h_0$$ 出发在片上重放 Ring Buffer 算出当前输出，只把新输入追加进 Buffer，满 $$L$$ 步才 flush 更新一次 $$h_0$$——把高频写回砍掉大半，还能支持投机解码 $$O(1)$$ 指针回滚。
> 2. **vLLM 前缀缓存（`align` 模式）+ 原生 Beam Search 路径（论文 Section 2.3 & Fig. 2 评测的实际路径）**：把上述“不持久化整状态、从存档点重放”的机制套进大 Beam GR 解码里，具体走这 4 步：

1. **阶段 0（Prefill + 块边界存档，`--mamba-cache-mode align`）**：
   - vLLM 把长 Prompt 切成一个个固定大小的 Block（混合模型为了和 Mamba 页大小对齐，Block 往往被放大到数百 token）。
   - Prefill 时，**只在最后一个完整 Block 的边界**落盘 1 份状态存档 `Checkpoint S`（1 MiB/请求，存入 Prefix Cache）。
   - **埋下第 1 个坑**：Prompt 末尾凑不满一个完整 Block 的剩余部分（叫 **Prompt 尾巴 $$\rho$$**，平均约 `block_size / 2`）**没有存档**！
2. **阶段 1（Decode Step 1：2048 条 Beam 作为独立 Request 各自重放）**：
   - 每条 Beam 进引擎命中 Prefix Cache，各自从 HBM **读出 1 份 Checkpoint $$S$$（1 MiB）**；
   - 在工作态矩阵上，逐 token 重算 **`Prompt 尾巴 ρ` + `第 1 个 SID`**，产出当前 token 概率；
   - **关键优化**：算完**不再把新状态持久化写回 HBM**！
3. **阶段 2（全局 Top-K 选择：✅ 彻底省掉 4 GiB 物理大搬家！）**：
   - 因为没有持久化的 per-beam 状态槽位，Python 侧选出 Top-K 后只需要把新选中的 token 序列拼出来，**零 1 MiB 矩阵 `memcpy` 拷贝**！
   - **埋下第 2 个坑**：因为 vLLM 原生 Beam Search 下一步会把拼好的新序列当作**全新独立 Request** 提交给引擎，**上一步辛辛苦苦重放出来的状态全部丢弃！**
4. **阶段 3（Decode Step 2：推倒从头重放！）**：
   - 2048 条 Beam **再次各自从 HBM 读 1 遍同一个 Checkpoint $$S$$（又搬 2 GiB！）**；
   - 再次把 **`Prompt 尾巴 ρ`** 重算一遍，再重算 **`SID 1`**，最后才算 **`SID 2`**！越往后每步要重放的序列（$$\rho + t$$）越长！

---

### 5.2 对比 FullState：ReplaySSM 确实带来了什么提升？

在论文 Fig. 8（$$R=4,\ W=512$$，单层 GDN）中，靠着砍掉“高频整矩阵写回”和“Beam 重排大搬家”，ReplaySSM 相比 FullState 拿到了一笔实打实的收益：

| 指标（单层 GDN，R=4, W=512） | FullState | ReplaySSM | 相对 FullState 变化 |
|---|---|---|---|
| **O=3 DRAM 流量** | ≈ 12.1 GiB | **≈ 6.3 GiB** | **几乎腰斩（省 ~48%）** |
| **O=3 延迟** | 3.00 ms | **1.20 ms** | **快 2.5×** |
| **O=7 延迟** | 10.9 ms | **4.06 ms** | **快 2.7×** |
| **算术强度（AI）** | ≈ 0.88 FLOP/B | **≈ 1.94 FLOP/B** | **翻倍（2.2×）** |

*(为什么算术强度翻倍了？一方面砍掉写回和拷贝让总搬运 Bytes 减半，另一方面每读一次 Checkpoint 重放了 $$\rho+t$$ 个 token，分摊的计算量变多了。)*

---

### 5.3 四笔账拆穿：为什么 ReplaySSM 依然比 OneLA 慢 15 倍？

虽然比 FullState 快了 2.5 倍，但对比 OneLA（O=3 仅 **0.0755 ms、161 MiB 流量**），ReplaySSM 的 **1.20 ms 和 6.3 GiB 流量**依然慢了 **13～16 倍**！把账算细，问题立刻原形毕露：

#### 第 1 笔账：流量账（单层 O=3 论文实测 $$161\text{ MiB} \times 39.9 \approx \mathbf{6,424\text{ MiB} \approx 6.3\text{ GiB}}$$）
这 6.3 GiB 从哪来的？拆开看简直触目惊心：
- **Step 1 重复读 Checkpoint $$S$$**：2048 条 Beam 各自作为独立 Request 读 1 MiB = **2,048 MiB（2.0 GiB）**；
- **Step 2 再次重复读 Checkpoint $$S$$**：2048 条 Beam 再次各自读 1 MiB = **2,048 MiB（2.0 GiB）**；
- **工作态缓冲 / 重放读写开销**：约 **2.3 GiB**。
- **最荒诞的浪费**：4 个用户请求的存档 `Checkpoint S` 总共只有 **4 MiB**，仅仅 2 步解码下来，就被从 HBM **硬生生重复读了 1,024 遍（搬出 4,096 MiB）**，单这一项就占了总流量的 **64%**！乘上 18 层 GDN，全模型仍然要狂搬约 **113 GiB**！

#### 第 2 笔账：显存容量账（为什么 Fig.8(b) 里没省下显存？）
按理说 ReplaySSM 不持久化 per-beam 状态，显存应该很小才对，为什么论文 Fig.8(b) 里它的容量柱子依然和 FullState 差不多高（~2 GiB/层）？
- 因为在执行每一步时，2048 条 Beam 作为 2048 个并行的独立 Request 同时进引擎跑重放，引擎依然必须给每个活跃 Request **分配一个临时工作态槽位（1 MiB/beam）** 用来承载重放过程中的 $$d_v \times d_k$$ 矩阵！所以**峰值常驻/工作显存依然是 $$\Theta(W \cdot d_v d_k)$$**！

#### 第 3 笔账：计算账（白白重算的 Token 数量）
对比每步每条 Beam 真正需要跑多少个 token 的矩阵级递推：

$$
\underbrace{W \times 1}_{\text{FullState：每 Beam 只算 1 个新 token}} \quad \text{vs} \quad \underbrace{W \times (\rho + t)}_{\text{ReplaySSM：每 Beam 都要从头重算尾巴 } \rho \text{ + 已生成 } t \text{ 个 token！}}
$$

假设块大小是 256、尾巴 $$\rho = 100$$，ReplaySSM 相当于**每步把计算量放大了 100 倍**，而且是每步每条 Beam 都在重算完全相同的 100 个 Prompt 尾巴 token！*(更糟的是，在完整模型里，如果全注意力层的前缀缓存也按完整 Block 命中，这 $$\rho$$ 个尾巴 token 甚至会在 FFN 和 FullAttn 里也跟着重复算一遍！)*

#### 第 4 笔账：算术强度与 Roofline 账
- ReplaySSM 的算术强度虽然从 0.88 提到了 **1.94 FLOP/B**，但在现代 GPU（拐点几十～几百 FLOP/B）的 Roofline 图上，**1.94 FLOP/B 依然深陷 HBM 带宽泥潭**，离算力天花板还差一个多数量级（OneLA 做到了 **40.0 FLOP/B**，比它高 **20.6 倍**！）。

---

### 5.4 小结：ReplaySSM 留下的四大病灶（恰好一一指向 OneLA！）

| ReplaySSM 的剩余病灶 | 根本原因 | OneLA 的精准手术刀（下一节展开） |
|---|---|---|
| **① 尾巴 $$\rho$$ 反复重算** | `align` 模式只认块边界，不区分“长共享 Prompt”和“短后缀” | 精准在 Prompt 末尾落 **1 份 $$S_{ctx}$$**，彻底消灭 $$\rho$$ |
| **② 跨步丢弃重放历史** | 原生 Beam Search 每步建新 Request，不保留历史 | 每步改动压成 **8 KiB 只追加 GTR** + **祖先索引**跨步复用 |
| **③ 同一份 $$S$$ 被重复读 512 遍** | 引擎看不到同组 Beam 共享前缀，无跨 Beam 复用 | **融合 Shared-Context Kernel**：片上加载 1 次 $$S_{ctx}$$，跨 Beam 复用变 GEMM |
| **④ 仍是矩阵级重放（占 2 GiB 工作态）** | 重放过程仍逐 token 重建完整的 $$d_v \times d_k$$ 矩阵 | **投影回放**：只算 $$S q_t, S k_t$$ 两个向量，绝不物化 per-beam 矩阵！ |

---

## 6. 方案三：从 ReplaySSM 一步步压缩到 OneLA（逐式推导 + 全景拆解）

第 5 节结尾我们把 ReplaySSM 留下的四大病灶钉在了墙上。OneLA 的全部精妙之处，就在于它用 **四步环环相扣的压缩**，把这四个病灶逐个连根拔起：

```mermaid
flowchart LR
    B1["病灶① 尾巴 ρ 反复重算 + 1 MiB 写回太大"] --> S1["压缩①：精准 S_ctx + 127.5× 压缩为 GTR"]
    B2["病灶④ 仍在重建 d_v×d_k 矩阵 (O(dv·dk))"] --> S2["压缩②：投影回放 (矩阵降维成 2 个向量)"]
    B3["病灶② 每步丢历史 / 重排要搬家"] --> S3["压缩③：动态祖先索引 (GDN 版 Block Table)"]
    B4["病灶③ 同一份 S 被重复读 512 遍 (GEMV)"] --> S4["压缩④：融合 Kernel (S_ctx 跨 Beam 变 GEMM)"]
    style S1 fill:#cdeedd,stroke:#1d7a4f
    style S2 fill:#cdeedd,stroke:#1d7a4f
    style S3 fill:#cdeedd,stroke:#1d7a4f
    style S4 fill:#cdeedd,stroke:#1d7a4f
```

---

### 6.1 压缩①：精准落盘 $$S_{ctx}$$ + 把 1 MiB 状态改写成 8 KiB 的 GTR（压缩 127.5×）

#### 第 1 步：彻底消灭 Prompt 尾巴 $$\rho$$
OneLA 明确区分 **“长共享 Prompt”** 和 **“短 Decode 后缀”**：
- Prefill 结束时，直接在 **Prompt 的精确最后一个 token 处**落盘 1 份共享状态 $$S_{ctx}$$（每请求仅存 1 份，1 MiB FP32），不再迁就 `align` 模式的 Block 边界——尾巴 $$\rho$$ 直接归零！

#### 第 2 步：把 GDN 状态更新改写成“紧凑三元组 GTR”
回顾 GDN 的原始递推式（论文式 1），把括号里那一大串纠偏向量打包成一个整体，记作 **$$\delta_t \in \mathbb{R}^{d_v}$$**（论文式 2）：

$$
S_t = \alpha_t S_{t-1} + \underbrace{\beta_t\big(v_t - \alpha_t S_{t-1} k_t\big)}_{\text{打包记作 }\delta_t}\, k_t^\top \;=\; \alpha_t S_{t-1} + \delta_t k_t^\top
$$

OneLA 把这个三元组 **$$r_t = (\alpha_t,\ \delta_t,\ k_t)$$** 称为一条 **GTR（GDN Transition Record，状态转移记录）**。

**算清显存与写入压缩比（Qwen3.5-0.8B 几何，单层单 Beam）**：
- **FullState 写回完整矩阵 $$S_t$$（FP32）**：$$H_V \times d_v \times d_k \times 4\text{ B} = 16 \times 128 \times 128 \times 4\text{ B} = \mathbf{1,048,576\text{ B} = 1\text{ MiB}}$$；
- **OneLA 只追加 1 条 GTR $$r_t$$（BF16）**：$$\big[H_V \times (1 + d_v) + H_K \times d_k\big] \times 2\text{ B} = 16 \times (1 + 128 + 128) \times 2\text{ B} = \mathbf{8,224\text{ B} \approx 8\text{ KiB}}$$；
- **压缩比**：$$1,048,576 \div 8,224 = \mathbf{127.5\times}$$！（正好对应论文实测“逻辑写入减少 127×”！）

#### 灵魂一问：为什么存 $$\delta_t$$，而不是像 ReplaySSM 那样存原始输入 $$(\beta_t, v_t)$$？
我们来**连推 3 步**（从 $$S_{ctx} \to S_0 \to S_1 \to S_2$$），答案立刻水落石出：
- Step 0：$$S_0 = \alpha_0 S_{ctx} + \delta_0 k_0^\top$$
- Step 1：$$S_1 = \alpha_1 S_0 + \delta_1 k_1^\top = (\alpha_1 \alpha_0) S_{ctx} + (\alpha_1 \delta_0) k_0^\top + \delta_1 k_1^\top$$
- Step 2：$$S_2 = \alpha_2 S_1 + \delta_2 k_2^\top = (\alpha_2\alpha_1\alpha_0) S_{ctx} + (\alpha_2\alpha_1 \delta_0) k_0^\top + (\alpha_2 \delta_1) k_1^\top + \delta_2 k_2^\top$$

一般地，任意第 $$t$$ 步前的状态都能展开成（**后缀完全线性叠加**）：

$$
S_{t-1} = \Big(\prod_{j=0}^{t-1} \alpha_j\Big)\, S_{ctx} \;+\; \sum_{j=0}^{t-1} \Big(\prod_{i=j+1}^{t-1} \alpha_i\Big)\, \delta_j k_j^\top
$$

> **深度提示**：**看懂这一步，你就看懂了 OneLA 一半的魔法！**
> - **如果只存 $$(\beta_j, v_j)$$**：每步的真实写入量 $$\beta_j(v_j - \alpha_j S_{j-1} k_j)$$ **还死死绑着当时的父矩阵 $$S_{j-1}$$**；以后每次想用第 $$j$$ 条记录，都必须先把完整的 $$S_{j-1}$$ 重建出来才能算减法——又退回 ReplaySSM 的矩阵重放了！
> - **存 $$\delta_j$$**：在生成第 $$j$$ 步的当下，我们已经顺手把对 $$S_{j-1}$$ 的依赖算完、**凝固成常量向量 $$\delta_j$$** 存下来了！
> - 从展开式一眼可见：**后缀部分彻底退化成了一个“以 $$k_j$$ 为 Key、以 $$\delta_j$$ 为 Value、带衰减的只追加 KV 列表”！** 这与我们在 3.1 节 Prefill Stage 5 看到的 $$V_{\text{new}}$$ 完全同构！

---

### 6.2 压缩②：投影回放（Projection Replay）—— 把矩阵重放压缩成 2 个向量！

有了 $$S_{ctx}$$ 和一串 GTR $$r_0, \dots, r_{t-1}$$，到第 $$t$$ 步时，我们**绝对不能**按上面展开式把 $$128\times 128$$ 矩阵 $$S_{t-1}$$ 重新拼出来！

#### 一步步代数推导（仅 3 行，严格等价、零近似！）
1. **第 1 步（观察本步到底需要 $$S_{t-1}$$ 的什么）**：
   把 $$S_t = \alpha_t S_{t-1} + \delta_t k_t^\top$$ 代入输出公式 $$o_t = S_t q_t$$：

   $$
   \delta_t = \beta_t\Big(v_t - \alpha_t\, \underbrace{S_{t-1} k_t}_{\text{只需这 1 个向量！}}\Big), \qquad o_t = \alpha_t\, \underbrace{S_{t-1} q_t}_{\text{和这 1 个向量！}} +\, \delta_t\,(k_t^\top q_t)
   $$

   **结论**：当前第 $$t$$ 步从头到尾只需要两个 $$d_v$$ 维向量——**$$S_{t-1} q_t$$（查询投影）** 和 **$$S_{t-1} k_t$$（键投影）**，根本不需要整张 $$d_v \times d_k$$ 矩阵 $$S_{t-1}$$！

2. **第 2 步（把状态转移式两边直接右乘 $$q_t$$ 和 $$k_t$$）**：
   对任意历史深度 $$j \in \{0, \dots, t-1\}$$，在 $$S_j = \alpha_j S_{j-1} + \delta_j k_j^\top$$ 两边同时右乘当前步的 $$q_t$$，**利用结合律先把 $$(k_j^\top q_t)$$ 括成 1 个标量**：

   $$
   \underbrace{S_j q_t}_{u_q^{(j)}} = \alpha_j\, \underbrace{(S_{j-1} q_t)}_{u_q^{(j-1)}} + \delta_j\, \underbrace{(k_j^\top q_t)}_{\text{仅 1 个标量点积！}}
   $$

   同理右乘 $$k_t$$，定义两个极小的 $$d_v$$ 维向量累加器 $$u_q^{(j)} \equiv S_j q_t$$、$$u_k^{(j)} \equiv S_j k_t$$，即得 **投影回放公式（论文式 3）**：

   $$
   u_q^{(-1)} = S_{ctx} q_t, \qquad u_q^{(j)} = \alpha_j\, u_q^{(j-1)} + \delta_j\,(k_j^\top q_t), \qquad 0 \le j < t
   $$

   $$
   u_k^{(-1)} = S_{ctx} k_t, \qquad u_k^{(j)} = \alpha_j\, u_k^{(j-1)} + \delta_j\,(k_j^\top k_t), \qquad 0 \le j < t
   $$

3. **第 3 步（回放结束直接出结果，论文式 4）**：
   循环跑完 $$j = 0 \dots t-1$$ 后，$$u_q^{(t-1)}$$ 就是精确的 $$S_{t-1} q_t$$，$$u_k^{(t-1)}$$ 就是精确的 $$S_{t-1} k_t$$，直接算出当前步的新 GTR 核心 $$\delta_t$$ 和层输出 $$o_t$$：

   $$
   \delta_t = \beta_t\big(v_t - \alpha_t\, u_k^{(t-1)}\big), \qquad o_t = \alpha_t\, u_q^{(t-1)} + \delta_t\,(k_t^\top q_t)
   $$

[![投影回放 vs 重建矩阵](/assets/images/gdn-vllm-onela/fig_projection_replay.svg)](/assets/images/gdn-vllm-onela/fig_projection_replay.svg)

*投影回放 vs 重建矩阵（点击可查看原尺寸 SVG）*

#### 完整闭环 2×2 手算验证（同时验证 $$\delta_1$$ 和 $$o_1$$，证明严格等价！）
设共享上下文 $$S_{ctx}=\begin{bmatrix}1&2\\3&4\end{bmatrix}$$，Step 0 已存 GTR：$$r_0 = \big(\alpha_0=0.5,\ \delta_0=\begin{bmatrix}1\\1\end{bmatrix},\ k_0=\begin{bmatrix}1\\0\end{bmatrix}\big)$$。
现在来到 **Step 1**，输入 $$q_1=\begin{bmatrix}1\\1\end{bmatrix},\ k_1=\begin{bmatrix}0\\1\end{bmatrix},\ v_1=\begin{bmatrix}2\\3\end{bmatrix},\ \alpha_1=0.5,\ \beta_1=1.0$$：

| 步骤 | ❌ 笨办法（重建完整矩阵 $$S_0, S_1$$） | ✅ OneLA 投影回放（全程不建任何矩阵！） |
|---|---|---|
| **起点** | 重建 $$S_0 = 0.5\begin{bmatrix}1&2\\3&4\end{bmatrix}+\begin{bmatrix}1\\1\end{bmatrix}\begin{bmatrix}1&0\end{bmatrix} = \begin{bmatrix}1.5&1\\2.5&2\end{bmatrix}$$ | 用共享 $$S_{ctx}$$ 初始化两个向量：<br/>$$u_q^{(-1)} = S_{ctx} q_1 = [3, 7]^\top$$，$$u_k^{(-1)} = S_{ctx} k_1 = [2, 4]^\top$$ |
| **消化 Step 0** | 查旧值：$$S_0 k_1 = \begin{bmatrix}1.5&1\\2.5&2\end{bmatrix}\begin{bmatrix}0\\1\end{bmatrix} = [1, 2]^\top$$ | 回放 $$r_0$$（纯向量运算）：<br/>• $$k_0^\top q_1 = 1 \implies u_q^{(0)} = 0.5[3,7]^\top + 1\cdot[1,1]^\top = [2.5, 4.5]^\top$$<br/>• $$k_0^\top k_1 = 0 \implies u_k^{(0)} = 0.5[2,4]^\top + 0\cdot[1,1]^\top = \mathbf{[1, 2]^\top}$$ |
| **算本步 $$\delta_1$$** | $$\delta_1 = 1.0\cdot([2,3]^\top - 0.5[1,2]^\top) = \mathbf{[1.5, 2.0]^\top}$$ | $$\delta_1 = 1.0\cdot([2,3]^\top - 0.5\cdot u_k^{(0)}) = \mathbf{[1.5, 2.0]^\top}$$ ✅ |
| **算本步 $$o_1$$** | 再重建 $$S_1 = 0.5 S_0 + \delta_1 k_1^\top = \begin{bmatrix}0.75&2.0\\1.25&3.0\end{bmatrix}$$<br/>再乘 $$q_1$$：$$o_1 = S_1 q_1 = \mathbf{[2.75,\ 4.25]^\top}$$ | $$k_1^\top q_1 = 1$$，直接套式 4：<br/>$$o_1 = 0.5[2.5, 4.5]^\top + 1\cdot[1.5, 2.0]^\top = \mathbf{[2.75,\ 4.25]^\top}$$ ✅ |

**压缩收益量化（单头 $$d_v = d_k = 128$$）**：
- **单步回放计算量**：从矩阵级 $$\mathcal{O}(d_v d_k) \approx 16,384$$ 次操作降到向量级 $$2\times(d_v+d_k) = 512$$ 次操作 —— **直降 32×**！
- **片上工作内存**：从 1 张 $$128\times 128$$ FP32 矩阵（**64 KiB/头**，寄存器根本塞不下！）降到 **2 个 128 维向量（仅 1 KiB/头）** —— **直降 64×，轻松常驻 GPU 寄存器！**
- **数值精度**：论文在 405 组测试形状上对标 FP32 FullState，最大绝对误差仅 **$$4.88\times 10^{-4}$$**（纯浮点舍入级差异，数学严格等价）。

---

### 6.3 压缩③：动态祖先索引（Ancestry Index）—— GDN 版的 PagedAttention Block Table

GTR 已经变成只追加、不可变的记录，那面对 Beam Search 每步的 **剪枝、重排、一父多子（扇出）**，怎么做到像 FullAttn 的 PagedAttention 一样“零数据拷贝”？

答案就是加一层极轻的间接指针表——**祖先索引 $$h_t(b, j)$$**（论文式 5），记录“当前第 $$t$$ 步的逻辑 Beam $$b$$，它在历史第 $$j$$ 步用的 GTR 存在物理 GTR 池的哪个槽位”：

$$
h_t(b, j) = \begin{cases}
h_{t-1}\big(\pi_t(b),\, j\big), & 0 \le j < t-1 \quad \text{（直接抄父 Beam 的旧族谱）} \\
\pi_t(b), & j = t-1 \quad \text{（记下父 Beam 上一步的物理槽位）}
\end{cases}
$$

**看下图左半边（4-Beam 真实演化案例）**：
- 物理 GTR 池按步追加，写进去后**永远锁死不动**；
- Step 2 全局 Top-K 选出父映射 $$\pi_2 = [2, 2, 0, 3]$$（父 `1,2` 一父生二子变成新 Beam 0 和 1；父 `1,0` 重排到 Beam 2；父 `1,1` 被剪枝）：
  - **Beam 0 和 Beam 1** 只需把表项 `h₂` 填成 `[0, 2]`（仅 **2 个 int32 = 8 字节**！），共同指向同一条历史链 `r(0,0) → r(1,2)`；
  - 哪怕生成 $$O=7$$（$$T=6$$），每条 Beam 拷贝祖先索引也只要 $$6 \times 4\text{ B} = \mathbf{24\text{ Bytes}}$$ —— 对比 FullState 每条 Beam 整矩阵 `memcpy` 拷贝 **2 MiB（读 1 + 写 1）**，**搬运量暴降超过 87,000 倍！**
  - 而且整张祖先表极小，可以直接在 GPU 上原地更新，**完美兼容 CUDA Graph**！

[![动态祖先索引与 Fused Shared-Context Kernel 拆解](/assets/images/gdn-vllm-onela/fig_onela_ancestry_and_kernel.svg)](/assets/images/gdn-vllm-onela/fig_onela_ancestry_and_kernel.svg)

*动态祖先索引与 Fused Shared-Context Kernel 拆解（点击可查看原尺寸 SVG）*

---

### 6.4 压缩④：Fused Shared-Context GPU Kernel —— 算术强度暴涨 45.6× 的最后一击！

前面三步把“存多少”和“拷多少”解决完了，但还剩最后一个关键硬件瓶颈：**每个 Beam 算初始投影 $$u_q^{(-1)} = S_{ctx} q_t$$ 和 $$u_k^{(-1)} = S_{ctx} k_t$$ 时，都要用到 $$S_{ctx}$$！**
如果像 ReplaySSM 那样让 512 条 Beam 各自去 HBM 搬一遍 $$S_{ctx}$$，那 4 MiB 的 $$S_{ctx}$$ 还是会被重复读 512 遍，算术强度依然上不去！

**OneLA 的硬件级解法（对照上图右半边与论文 Fig. 5）**：把 **共享上下文投影 + 祖先感知回放 + 当前步更新 + GTR 追加写** 全部融进 **1 个 GPU Kernel**！

1. **Thread Block 任务划分**：每个 Thread Block 负责 Value 维度的 $$B_V$$ 行切片，**同时管一组 $$B_G$$ 个 Beam**（而不是像 vLLM Decode 内核那样 1 个 Block 只管 1 条 Beam！）。
2. **① 片上加载 1 次 $$S_{ctx}$$，跨 $$B_G$$ 个 Beam 复用（GEMV → GEMM 质变！）**：
   - Thread Block 从 HBM **只加载 1 次** `S_ctx[B_V, 128]` 到片上高速缓存（SRAM / 寄存器）；
   - 把组内 $$B_G$$ 个 Beam 的查询向量和键向量拼成一个 `[128 × 2·B_G]` 的矩阵 `[q₀..q_{BG-1}, k₀..k_{BG-1}]`，一口气乘上片上的 `S_ctx[B_V, 128]`！
   - **本质质变**：FullState 是 $$W$$ 张**不同矩阵**各自乘 1 个向量（$$W$$ 次 GEMV，AI ≈ 0.88）；OneLA 变成 **1 张共享矩阵**乘 $$2W$$ 个向量（**高复用 GEMM**）！
3. **② 片上寄存器循环回放（零中间矩阵落 HBM）**：
   - 初始化好的累加器 `u_q[B_V]`、`u_k[B_V]` 一直留在 Warp 寄存器里；
   - 循环 $$j = 0 \dots t-1$$：查祖先表 `slot = h_t(b, j)`，从 HBM gather 对应的 8 KiB GTR `r_j = (α_j, δ_j, k_j)`，直接在寄存器里做向量点积与 axpy 更新 `u_q, u_k`。
4. **③ 片上出结果 + 极轻追加写**：
   - 在寄存器里直接算出 $$\delta_t$$ 和 $$o_t$$；
   - 写回 HBM 时，只写出输出 $$o_t$$ 和 **1 条 8 KiB 的新 GTR $$r_t$$** —— **彻底消灭 1 MiB 状态矩阵的 HBM 写回！**

---

### 6.5 三方案四笔账终极核对、容量边界与实测结果

把 FullState、ReplaySSM、OneLA 放在同一配置（Qwen3.5 几何，$$R=4,\ W=512$$，单层 GDN）下，四笔账一目了然：

[![三方案四笔账终极核对](/assets/images/gdn-vllm-onela/fig_onela_teardown_ledger.svg)](/assets/images/gdn-vllm-onela/fig_onela_teardown_ledger.svg)

*三方案四笔账终极核对（点击可查看原尺寸 SVG）*

#### 逐笔验算 OneLA 的实测数字（全部严丝合缝）
记单层 $$\lvert S \rvert = 1\text{ MiB}$$，$$\lvert r \rvert = 8,224\text{ B} \approx 8.03\text{ KiB}$$：
1. **常驻显存账**：$$\text{Cap}_{\text{OneLA}} = R\cdot\lvert S \rvert + T\cdot R\cdot W\cdot\lvert r \rvert$$
   - **$$O=3\ (T=2)$$**：$$4\text{ MiB} + 2 \times 2048 \times 8.03\text{ KiB} = 4 + 32.1 = \mathbf{36.1\text{ MiB}}$$（论文实测 **36.3 MiB**，对比 FullState **56.5× ↓** ✅）
   - **$$O=7\ (T=6)$$**：$$4\text{ MiB} + 6 \times 16.06\text{ MiB} = \mathbf{100.4\text{ MiB}}$$（论文实测 **101 MiB**，对比 FullState **20.3× ↓** ✅）
   - 18 层全模型显存从 **36 GiB 暴降到 0.65 GiB（O=3）~ 1.8 GiB（O=7）**！
2. **逻辑写入账**：仅追加 GTR，2 步写入 $$2 \times 2048 \times 8.03\text{ KiB} \approx \mathbf{32.1\text{ MiB}}$$（论文实测 **32.3 MiB**，对比 FullState 4,102 MiB 精准下降 **127×** ✅）。
3. **物理 DRAM 流量账**：$$O=3$$ 单层仅搬运 **161 MiB**（对比 FullState 12.1 GiB 降 **76.9×**，对比 ReplaySSM 6.3 GiB 降 **39.9×**；18 层全模型从 216 GiB 降到仅 **2.8 GiB**！）。
4. **算术强度 & 延迟账**：算术强度跃迁至 **40.0 FLOP/B**（比 FullState 高 **45.6×**、比 ReplaySSM 高 **20.6×**），单层延迟暴降到 **0.0755 ms（O=3，快 39.7×）** 和 **0.308 ms（O=7，快 35.4×）**！

#### 适用边界：OneLA 什么时候会失效？（容量平衡点 $$T \approx 127$$）
OneLA 不是银弹——它的 GTR 池随生成步数 $$T$$ 线性增长，累计回放计算量随 $$T$$ 呈二次增长（$$\sum_{t=1}^{T} t = \mathcal{O}(T^2)$$）：
- 当 $$T \approx \lvert S \rvert / \lvert r \rvert \approx \mathbf{127}$$ 步时，OneLA 的显存占用追平 FullState；
- 因此 **OneLA 精准契合“短后缀 + 大 Beam”的生成式推荐场景（$$T = 3\text{–}7 \ll 127$$）**，而不适合普通对话 LLM 生成几千个 token 的长文本解码。

```mermaid
xychart-beta
    title "单层 GDN 显存占用 vs Decode 步数 T（R=4, W=512, MiB）"
    x-axis "Decode 步数 T" ["1", "2", "6", "16", "32", "64", "96", "128"]
    y-axis "MiB" 0 --> 2200
    line [2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048]
    line [20, 36, 100, 261, 518, 1032, 1546, 2060]
```

#### 全套件实测与 Amdahl 端到端拆解
- **405 种形状算子级中位数加速**：对比 vLLM FullState **40.5×**、SGLang FullState **42.5×**、vLLM/SGLang ReplaySSM **17.5×**、FlashInfer **41.5×**、TensorRT-LLM **46.3×**；
- **完整模型端到端 Decode 加速**：**1.54–2.46×**（Qwen3.5-0.8B，$$R=4,\ W=256$$，Prompt 1K/5K，$$O=3\text{–}7$$）。
- **为什么算子快 ~40×，端到端只快 ~2×？** 按 Amdahl 定律 $$\text{Speedup}_{e2e} = \frac{1}{(1-f)+f/s}$$（$$s \approx 37$$）反推：优化前 GDN 状态路径占总 Decode 时间比例 $$f \approx \mathbf{36\%\text{–}61\%}$$。剩下的 40%~60% 耗时在 **6 层 FullAttn、24 层 FFN、LM Head 与 Beam 调度** 上——这就自然引出了下一节：模型里那 6 层（特别是最后一层）FullAttn 到底和 GDN 有什么不一样？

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

这是 Infra 同学最容易产生“顿悟”的地方。让我们在完全相同的配置（**Qwen3.5-0.8B，R=4，W=512，L=5000，O=7**）下，把 FullAttn 和 GDN 拉到同一张表里硬碰硬算一笔账：

| 对比维度 | FullAttn（6 层，含最后一层） | GDN 原生 FullState（18 层） | GDN + OneLA（18 层） |
|---|---|---|---|
| **状态形态** | **KV Cache（只追加、不可变）** | 递归矩阵 $$S$$（原地稠密覆写） | 共享 $$S_{ctx}$$ + **只追加 GTR** |
| **共享 Prompt 显存** | 5K × 2 KiB = **9.8 MiB / 请求 / 层**（4 请求共 **~39 MiB/层**，全 Beam 共享 1 份！） | **无法共享！** 每个 Beam 各自存 1 MiB | 1 MiB / 请求 / 层（4 请求仅 **4 MiB/层**，全 Beam 共享 1 份！） |
| **Beam 后缀显存** | 2048 beams × 7 tokens × 2 KiB ≈ **28 MiB / 层** | 已包含在 2048 × 1 MiB 里 | 2048 beams × 6 steps × 8 KiB ≈ **97 MiB / 层** |
| **单层总显存** | **仅 ~67 MiB / 层** | **2048 MiB（2 GiB）/ 层** | **101 MiB / 层** |
| **全模型合计显存** | 6 层合计 **~400 MiB** | 18 层合计 **36 GiB（大 90 倍！）** | 18 层合计 **~1.8 GiB** |
| **Beam 分叉 / 重排** | **零拷贝**（PagedAttention 改 Block Table 引用计数） | **整矩阵拷贝**（读+写 2 MiB/beam/层） | **零拷贝**（改祖先索引 int32） |
| **Decode 带宽瓶颈** | 512 个 Beam 重复读同一份 5K 共享 Prompt KV | 512 个 Beam 各自读+写 1 MiB 独立矩阵 | 已解决（$$S_{ctx}$$ 跨 Beam 复用变 GEMM） |
| **对应的跨 Beam 加速技术** | **Cascade Attention / Shared-Prefix Attention / FlashInfer Cascade / xGR** | 无解（矩阵不同无法合并） | **OneLA Fused Shared-Context Kernel** |

[![FullAttn vs GDN 本质对比](/assets/images/gdn-vllm-onela/fig_fullattn_vs_gdn.svg)](/assets/images/gdn-vllm-onela/fig_fullattn_vs_gdn.svg)

*FullAttn vs GDN 本质对比（点击可查看原尺寸 SVG）*

> **核心要点**：**两个最值得记住的 Infra 洞察**：
> 1. **反直觉的显存倒挂**：在传统对话场景，我们总觉得 FullAttn 吃显存、LinearAttn 省显存。但在 **大 Beam GR** 里正好反过来——因为 FullAttn 的 KV Cache 天然支持 Prefix Sharing（加之 Qwen3.5 的 GQA 只有 2 个 KV head），6 层 FullAttn 全部加起来才 **~400 MiB**；而 18 层 GDN 在 FullState 下因为无法共享，吃掉了 **36 GiB**（差近 90 倍）！
> 2. **优美的系统对称性**：
>    - 在 FullAttn 侧，解决大 Beam 重复读共享 Prompt KV 的办法是 **Shared-Prefix / Cascade Attention**（把 $$W$$ 个 Beam 的 $$Q$$ 拼成矩阵，一次性流式扫过共享 Prompt KV，GEMV → GEMM，再叠加各自短后缀 KV 的 Attention）；
>    - 在 GDN 侧，**OneLA 做的是完全对称的事**：把 $$W$$ 个 Beam 的 $$q_t, k_t$$ 拼起来，一次性复用共享的 $$S_{ctx}$$（GEMV → GEMM），再用祖先索引叠加各自短后缀 GTR 的投影回放！
> 3. **为什么端到端加速是 1.54–2.46× 而不是 40×？** 当 OneLA 把 18 层 GDN 的瓶颈打掉以后，剩余时间的大头就落在了 **6 层 FullAttn（尤其是 L=5K 时每步扫 5K KV）+ 24 层 FFN + LM Head + Beam Selection 调度** 上。下一步要压榨端到端延迟，就要把 **OneLA（优化 GDN 层）** 和 **xGR / Cascade Attention（优化 FullAttn 层）** 结合起来。

---

## 8. 总结与 vLLM 落地要点

### 8.1 一条线串起全文演进

```mermaid
flowchart LR
    A["FullState 每 Beam 1 份 1 MiB 矩阵 读+写+拷贝, AI≈0.88"] -->|"省写回与拷贝 (Checkpoint+重放)"| B["ReplaySSM AI≈1.94, 快 2.5× 但有尾巴 ρ、无跨 Beam 复用"]
    B -->|"① 精准 S_ctx + 127× GTR ② 投影回放(矩阵→向量) ③ 祖先索引零拷贝 ④ 融合 Kernel(GEMV→GEMM)"| C["OneLA AI=40.0, 算子快 ~40× 显存降 56×, 写入降 127×"]
    C --- D["与 FullAttn 侧的 Cascade/Shared-Prefix Attention 形成完美对称"]
    style A fill:#ffe0d6,stroke:#c0392b
    style B fill:#fde2c4,stroke:#b5651d
    style C fill:#cdeedd,stroke:#1d7a4f
    style D fill:#dbe7f7,stroke:#3a5a8c
```

### 8.2 如果要在 vLLM 里工程落地 OneLA，必须改哪几块？

1. **把 Beam Search 下沉到引擎内部（Native Beam Group）**：不能再在入口层把每个 beam 当独立 request，Scheduler 和 ModelRunner 必须原生感知“这一组 $$W$$ 个 beam 共享同一个 `S_ctx_slot`”。
2. **扩展 `MambaSpec` 状态池**：
   - `S_ctx` 池：`[num_requests, H_V, d_k, d_v]`（FP32，Prefill 精确末尾写入，彻底绕开 `align` block 边界对齐问题）；
   - `GTR` 池：`[num_requests, T_max, W_max, H_V*(1+d_v) + H_K*d_k]`（BF16，若是 $$H_K < H_V$$ 的大尺寸 Qwen 模型，$$k_j$$ 按 $$H_K$$ 存，更省）；
   - `Ancestry Index`：`[num_requests, W_max, T_max]`（int32，Beam 选择后在 GPU 上原地更新，兼容 CUDA Graph）。
3. **补齐 Conv1d 状态的处理（论文未展开）**：Qwen3.5 的 GDN 层还有 `kernel=4` 的 Conv1d 状态（每层 36 KiB/beam，比 SSM 小 ~28 倍）。落地时要么直接按父索引 gather/拷贝这 36 KiB，要么把 pre-conv 的 token 向量也随 GTR 槽位一起按祖先索引回溯 3 步。
4. **配套 FullAttn 侧优化**：6 层 FullAttn 开启 Prefix Caching 并搭配 Cascade / Shared-Prefix Attention 内核（如 FlashInfer Cascade），避免 512 个 beam 在最后一层等 6 层 FullAttn 上重复读 5K Prompt KV，把端到端收益进一步拉满。
