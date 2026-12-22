---
layout: post
title: "512 条 Beam 如何共享一张状态矩阵？从 FullState 到 ReplaySSM 再到 OneLA"
description: "用 15 张图跟踪同一条 Beam。先算清 FullState 直接保存矩阵的好处与代价，再看 ReplaySSM 如何减少写回，最后拆解 OneLA 的共享状态、投影回放、祖先索引和融合内核。"
date: 2026-12-22
category: "生成式推荐"
tags: [OneLA, GDN, Qwen3.5, vLLM, FullState, ReplaySSM, Beam Search, 生成式推荐]
reading_time: "约 15 分钟"
math: true
---

<a id="fullstate"></a>

## 1. FullState 为每条 Beam 保存最新的状态矩阵

假设推荐模型读完 5,000 个用户行为 token，要同时搜索 512 条候选路径。每条路径生成几个语义 ID（SID），组合起来指向一个候选商品。对于模型里的 Gated DeltaNet（GDN）层，每条路径都要继承此前的状态，才能处理下一个 token。

**FullState 的做法是给每条活跃路径保留一份最新的 GDN 状态矩阵。** 下一步读出这张矩阵，算完就用新矩阵替换它。这样做的好处是，无论已经走了多少步，下一步都可以直接接着算。代价在于路径一多，要存、要搬的矩阵也跟着多。

> 本文只看 GDN 递推状态。卷积、门控和整层数据流见[上一篇](/articles/gdn-vllm-onela/)。图可以点击放大。

### 1.1 从一份 Prompt 到多份状态

为看清分叉，先把同时保留的路径数，也就是 Beam 宽度，从 512 缩到 3。Beam Search 每轮给每条路径尝试多个后续 token，再从所有扩展结果中选出得分最高的三条。Prefill 只做一次，留下 Prompt 末尾的状态 $$S_{\mathrm{ctx}}$$，再从最后一组 logits 选出 A、B、C。这三个 token 还没作为输入送进模型，所以此刻只有一份矩阵。

[![从 A、B、C 到 AYM、AXN、AYP 的两轮 Beam 筛选](/assets/images/fullstate-replayssm-onela/02-top-three.svg)](/assets/images/fullstate-replayssm-onela/02-top-three.svg)

*图 1 · 每列由上到下编号 0、1、2。绿色路径先从 A 分出 AY，下一轮 AY 又分出 AYM 和 AYP。*

第一次 Decode 把 A、B、C 送进模型，从同一个起点算出 $$S_A,S_B,S_C$$。如果 A 的概率是 0.5，A 后面接 X 和 Y 的条件概率分别是 0.5 和 0.3，那么 `AX`、`AY` 的路径概率就是 0.25 和 0.15。假设两条路径都进入全局 Top-3，第三名是 `CT`。

第二次 Decode 输入 X、Y、T，写出 $$S_{AX},S_{AY},S_{CT}$$，再选出 `AYM、AXN、AYP`。**如果只需要 3 个 SID，这时就结束了。** Prefill 已经选出第一个，所以输出 $$O$$ 个 SID 需要 $$T=O-1$$ 次 Decode。

如果还要第 4 个 SID，第三次 Decode 才会输入 M、N、P。下面就跟着 M 看。**轮到 M 时，模型怎样拿到 A 和 Y 对当前计算的影响？** FullState 已经把它们保存在 $$S_{AY}$$ 里。

### 1.2 每一步怎样更新整张矩阵？

先只看一层、一个头。用 $$S\in\mathbb{R}^{d_v\times d_k}$$ 表示状态。可以把 $$Sx$$ 理解成沿方向 $$x$$ 读出一个向量。当前 token 带来写入方向 $$k_t$$、目标值 $$v_t$$、查询方向 $$q_t$$，以及衰减门 $$\alpha_t$$ 和更新门 $$\beta_t$$。把查询的缩放并入 $$q_t$$，GDN 的递推公式为

$$
\begin{aligned}
\delta_t &= \beta_t\bigl(v_t-\alpha_t S_{t-1}k_t\bigr),\\
S_t &= \alpha_t S_{t-1}+\delta_t k_t^\top,\\
o_t &= S_t q_t.
\end{aligned}
$$

[![衰减、读旧值、计算纠偏、外积更新和读出](/assets/images/fullstate-replayssm-onela/03-delta-rule.svg)](/assets/images/fullstate-replayssm-onela/03-delta-rule.svg)

*图 2 · 上半部分算出应该改多少，下半部分把本次改动写进状态，再按 q 读出结果。*

为什么要做差？假设 $$k_t$$ 是单位向量，沿同一个方向读回刚写完的状态，有

$$
S_t k_t=(1-\beta_t)\,\alpha_t S_{t-1}k_t+\beta_t v_t.
$$

如果原来读出 10，衰减后剩 6，目标值是 8，更新门取 0.5，就该补 $$0.5(8-6)=1$$，最后读出 7。拿衰减前的 10 算差会减去 1，反而离 8 更远。

### 1.3 优点是直接续算，分叉时可以共读父状态

FullState 只保留最新结果。走过两步和走过两千步，单条 Beam 在这一层占用的递推状态一样大，更新一次矩阵的计算量也一样。对于少量 Beam、长时间连续生成的任务，这个特点很有用。

再看图 1 中 A 分出 X 和 Y 的一刻。两个孩子都能直接读 $$S_A$$，各自写出

$$
\begin{aligned}
S_{AX} &= \alpha_X S_A+\delta_X k_X^\top,\\
S_{AY} &= \alpha_Y S_A+\delta_Y k_Y^\top.
\end{aligned}
$$

[![分叉时两个孩子必须读到同一份父状态](/assets/images/fullstate-replayssm-onela/04-fork.svg)](/assets/images/fullstate-replayssm-onela/04-fork.svg)

*图 3 · 两个孩子可以安全地共读 A。右边用 AXY 表示 Y 错读了 X 已经改过的状态。*

如果内核支持从父槽读、向不同目标槽写，X 和 Y 可以共用这一次分叉的输入。如果只能原地更新，可以先把 A 复制到淘汰 B 后腾出的槽。单纯换序还可以只改映射。

### 1.4 代价是显存和读写量都随 Beam 数增长

共读父状态只解决这次分叉的输入。X 和 Y 的写入方向、衰减和纠偏通常不同，算完就要分别保留 $$S_{AX}$$ 和 $$S_{AY}$$。共享了 Prompt 的 Prefill，后续这些分支的状态仍然占用显存。

按 [Qwen3.5-0.8B 的配置](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json)，18 个 GDN 层各有 16 个 Value 头，$$d_v=d_k=128$$。假设递推矩阵使用 FP32，单层单条 Beam 的矩阵大小为

$$
M_S=16\times128\times128\times4\ \mathrm{B}=1\ \mathrm{MiB}.
$$

[![从 64 KiB 单头状态到 36 GiB 的全模型 GDN 状态](/assets/images/fullstate-replayssm-onela/05-state-bytes.svg)](/assets/images/fullstate-replayssm-onela/05-state-bytes.svg)

*图 4 · 从一个头放大到 4 个请求、每请求 512 条 Beam。这里只统计 GDN 递推矩阵，卷积状态、普通注意力的 KV 和权重另计。*

以 $$R=4$$ 个请求、每个请求 $$W=512$$ 条 Beam 为例。各条路径分开后，18 层的矩阵合计占 **36 GiB**。只看一层，常驻状态占 $$RWM_S=2\ \mathrm{GiB}$$，每步读旧状态、写新状态合计 $$4\ \mathrm{GiB}$$。这是按独立矩阵估算的逻辑访问量，实际经过 HBM 的字节数还受缓存和槽位管理影响。

对每个矩阵元素，衰减约 1 次浮点运算，读旧值、外积更新、读输出各约 1 次乘加。按一次乘加计 2 FLOP，略去向量项，只算递推主体的算术强度为

$$
\begin{aligned}
\mathrm{AI}_{\mathrm{full}}
&\approx \frac{RW H_v d_v d_k(1+2+2+2)}
{RW H_v d_v d_k(4+4)}\\
&=\frac78=0.875\ \mathrm{FLOP/B}.
\end{aligned}
$$

分子和分母里的 Beam 宽度 $$W$$ 约掉了。多加一条 Beam，多做一份计算，也多搬一整份矩阵。算术强度仍然很低，内核很容易受 HBM 带宽限制。

**单层每步 4 GiB 的逻辑读写里，有 2 GiB 用于写回。** 如果这一步只记下改了什么，能否把几次写回合成一次？

<a id="replayssm"></a>

## 2. ReplaySSM 在窗口内只记更新，窗口满了再写回矩阵

ReplaySSM 保留一张完整矩阵作为检查点，再用一个短窗口存放最近几步的更新。轮到 M 时，哪怕手里没有最新的 $$S_{AY}$$，也可以从检查点出发，按顺序应用 A 和 Y 的更新，恢复 M 要用的状态。

### 2.1 为什么一条记录就能描述一次更新？

回看 GDN 公式的第二行。旧矩阵整体乘上一个衰减系数，再加上两个向量的外积。因此，只要存下一个标量和两个向量 $$r_t=(\alpha_t,\delta_t,k_t)$$，就能对已知的旧状态执行这次更新。

把 Prompt 结束时的矩阵作为第一个检查点 $$S_0$$。沿着 `A → AY` 展开两步就能看到两次写入怎样叠加。

$$
\begin{aligned}
S_A &= \alpha_A S_0+\delta_A k_A^\top,\\
S_{AY} &= \alpha_Y\alpha_A S_0
          +\alpha_Y\delta_A k_A^\top+\delta_Y k_Y^\top.
\end{aligned}
$$

这里有个容易写错的系数。A 的更新经历了后来的 Y，所以要乘 $$\alpha_Y$$。Y 的更新刚写入，还没有衰减。令 $$\gamma_{i:j}=\prod_{\ell=i}^{j}\alpha_\ell$$，空乘积取 1，展开任意长度的窗口就得到

$$
S_t=\gamma_{1:t}S_0+
\sum_{j=1}^{t}\gamma_{j+1:t}\delta_j k_j^\top.
$$

每笔更新只乘它写入以后的衰减系数。历史的 $$v_j,\beta_j$$ 已经体现在 $$\delta_j$$ 里，历史的 $$q_j$$ 只影响当时的输出。

### 2.2 四步走完一个窗口，省下了哪几次写回？

沿着 `A → AY → AYM` 继续生成，假设接下来处理 Z、U。把窗口长度设为 4，观察前 4 步怎样共用检查点，以及第 5 步为何无须回放。

[![ReplaySSM 在窗口满时写回 S₄](/assets/images/fullstate-replayssm-onela/06-window.svg)](/assets/images/fullstate-replayssm-onela/06-window.svg)

*图 5 · 前四步都从同一个检查点出发。处理完 Z 后写回新矩阵，轮到 U 时窗口已经清空。*

以 [ReplaySSM 附录 B.2 算法 4](https://arxiv.org/html/2610.13778v1#A2.SS2) 为例。处理 M 时，先读检查点，在片上按 A、Y 的记录恢复出 $$S_{AY}$$ 所需的矩阵分块，再计算 M 的纠偏和输出。中间的 $$S_A$$、$$S_{AY}$$ 都无须单独写回 HBM。每满 $$L$$ 步才用最新矩阵替换检查点。

| 一条路径走完 4 步 | 读整张矩阵 | 写整张矩阵 | 旧记录回放次数 |
|---|---:|---:|---:|
| FullState | 4 | 4 | 0 |
| ReplaySSM，窗口为 4 | 4 | 1 | 0 + 1 + 2 + 3 |

**优点是减少整张矩阵的写回。** 只算大矩阵，一个窗口内的逻辑读写从 $$2LM_S$$ 降到 $$(L+1)M_S$$。这里少写了 3 次，单层一条路径从 8 MiB 降到 5 MiB。

**代价是每步仍要读检查点，还要回放窗口里的记录。** 这四步分别回放 0、1、2、3 条旧记录。一般地，每步平均写回 $$1/L$$ 张矩阵，平均回放 $$(L-1)/2$$ 条记录。拉长窗口能进一步减少写回，也会增加重复计算。

### 2.3 换成 Beam Search，还有哪些问题？

先看同父分叉。X 和 Y 都继承了 A。若两条路径各自执行上面的算法，它们就会各读一次检查点、各回放一次 A。**窗口能减少一条路径的写回次数。不同 Beam 之间的重复读取还需要单独处理。**

再看请求如何衔接。[vLLM 的离线 Beam Search](https://github.com/vllm-project/vllm/blob/f2f9edcac30d128bc090a3c032e4ba125716a641/vllm/entrypoints/generate/beam_search/offline.py#L291-L303) 每轮把活跃路径作为独立请求提交。在[OneLA 论文图 2 的 vLLM 对照实现](https://arxiv.org/html/2609.12399v1#S2.SS3)中，新请求能从哪里继续，取决于前缀缓存命中了哪里。

[![前缀命中位置决定 Prompt 尾部是否会被重复处理](/assets/images/fullstate-replayssm-onela/07-prompt-tail.svg)](/assets/images/fullstate-replayssm-onela/07-prompt-tail.svg)

*图 6 · 假设三轮都只能从第 4,608 个位置恢复。上方色块的长度未按比例绘制，右侧只展示 GDN 的处理方式。*

如果 5,000 个 token 的 Prompt 只命中了 4,608 个，尾部就剩 392 个。沿着 `AYM`，三轮分别要处理 $$392+1$$、$$392+2$$、$$392+3$$ 个 token。这个额外开销来自反复提交请求与检查点位置的组合。能够连续继承窗口的实现可以避开它。

回到 M。即便检查点恰好在 Prompt 末尾，ReplaySSM 的标准 GDN 解码仍要逐步恢复 $$S_{AY}$$ 的矩阵分块。**M 到底需要读这张矩阵里的哪些信息？** 这个问题决定了回放能省掉多少计算。

<a id="onela"></a>

## 3. 相比 ReplaySSM，OneLA 做了哪些改进？

[ReplaySSM 标准 GDN 解码](https://arxiv.org/html/2610.13778v1#A2.SS2)已经保存了纠偏向量，它的[推测解码验证](https://arxiv.org/html/2610.13778v1#A2.SS3)也讨论了直接求输出。OneLA 将这类计算用于同一请求下频繁分叉的 Beam 树，围绕四件事做了优化。

1. 把 Prompt 末尾的状态作为所有 Beam 的[共享起点](#shared-context)，省去对尾部 token 的重复处理。
2. 通过[投影回放](#projection-replay)，每条路径只恢复当前 token 所需的两个向量。
3. 用[祖先索引](#ancestry)管理分叉、剪枝和重排，省去历史记录的搬运。
4. 用[融合内核](#kernel)让多条 Beam 在同一线程块里复用读入的状态分片。

<a id="shared-context"></a>

### 3.1 让所有 Beam 共享 Prompt 末尾的状态

看图 6 右边。OneLA 在第 5,000 个 token 处理完时保留 $$S_{\mathrm{ctx}}$$。这份矩阵在后续 Decode 中保持只读，所有 Beam 共享它。这样每次都能从 Prompt 末尾继续，前面的 392 个尾部 token 也就不用再处理了。

每条 Beam 每步只追加一条 GDN Transition Record（GTR），内容仍是 $$r_j=(\alpha_j,\delta_j,k_j)$$。在处理 M 之前，属于 AY 这条分支的全部历史变化都记在 A、Y 两条记录里。

<a id="projection-replay"></a>

### 3.2 把矩阵回放改成两个向量的回放

FullState 可以直接读 $$S_{AY}$$，ReplaySSM 标准解码先恢复它的分块。OneLA 怎样跳过恢复矩阵这一步？

#### 当前 token 需要旧矩阵的哪两个投影？

把 $$S_t$$ 代入 $$o_t=S_tq_t$$。计算纠偏和计算输出时，各有一处用到了旧矩阵。

$$
\begin{aligned}
\delta_t
&=\beta_t\bigl(v_t-\alpha_t
\underbrace{S_{t-1}k_t}_{u_k}\bigr),\\
o_t
&=\bigl(\alpha_t S_{t-1}+\delta_t k_t^\top\bigr)q_t\\
&=\alpha_t\underbrace{S_{t-1}q_t}_{u_q}
+\delta_t(k_t^\top q_t).
\end{aligned}
$$

第一行用 $$u_k$$ 判断该补多少，最后一行用 $$\alpha_t u_q$$ 算出衰减后、写入前的读数。知道这两个向量就能算出当前输出和新记录。以 128 维为例，旧矩阵有 16,384 个元素，当前计算需要的两个读数合起来只有 256 个元素。

#### 两个向量从哪里来？

固定当前要读的方向 $$x$$，让它取 $$k_M$$ 或 $$q_M$$。用历史第 $$j$$ 步的递推式右乘 $$x$$，就得到 [OneLA 的投影回放](https://arxiv.org/html/2609.12399v1#S3.SS2)。

$$
\begin{aligned}
S_jx&=(\alpha_j S_{j-1}+\delta_j k_j^\top)x\\
&=\alpha_j(S_{j-1}x)+\delta_j\underbrace{(k_j^\top x)}_{\text{一个标量}}.
\end{aligned}
$$

[![同一个矩阵乘向量可以改写成一次点积和一次向量缩放](/assets/images/fullstate-replayssm-onela/08-associativity.svg)](/assets/images/fullstate-replayssm-onela/08-associativity.svg)

*图 7 · 只看一笔历史增量。先算内积就能把一次矩阵更新换成一次向量缩放。*

这一步用的只是乘法结合律。$$k_j^\top x$$ 衡量过去的写入方向与当前读取方向的重合程度。若两者正交，这笔纠偏在该方向上的贡献为零，原来的读数仍要乘 $$\alpha_j$$。若方向相同且都已归一化，整条 $$\delta_j$$ 都会加到读数上。

回到 M。对同一个 $$x$$ 依次应用 A、Y 的更新。

$$
\begin{aligned}
u_0(x)&=S_{\mathrm{ctx}}x,\\
u_A(x)&=\alpha_A u_0(x)+\delta_A(k_A^\top x),\\
u_{AY}(x)&=\alpha_Y u_A(x)+\delta_Y(k_Y^\top x).
\end{aligned}
$$

[![从同一份 S 出发，沿 A 和 Y 回放当前 M 的两个投影](/assets/images/fullstate-replayssm-onela/09-two-projections.svg)](/assets/images/fullstate-replayssm-onela/09-two-projections.svg)

*图 8 · 上路令 x 取 M 的 key，下路令 x 取 M 的 query。两路都只访问 A、Y 的记录。*

把两个结果分别代入，就可以完成 M 的计算。

$$
\begin{aligned}
\delta_M&=\beta_M\bigl(v_M-\alpha_M u_{AY}(k_M)\bigr),\\
o_M&=\alpha_M u_{AY}(q_M)+\delta_M(k_M^\top q_M).
\end{aligned}
$$

举个可以心算的例子。选定一个方向 $$x$$，只看投影向量的一行。如果起点读数是 10，A 保留一半，纠偏这一行是 4，点积是 0.5，就得到 $$0.5\times10+4\times0.5=7$$。Y 保留八成，纠偏是 2，点积是 −0.3，结果就是 $$0.8\times7-2\times0.3=5$$。其余各行在同一历史步共享这个点积，再乘各自的纠偏分量。

#### 每次 Decode 都要从共享矩阵重新算吗？

**是的。每一步都用当前 token 的两个新方向，重新投影同一份共享矩阵。** 处理 Y 时算出的 $$S_A k_Y$$ 无法直接回答处理 M 时需要的 $$S_A k_M$$。能跨步保留下来的是共享矩阵和历史记录。

[![连续三步都投影同一份上下文，回放零、一、两条旧记录](/assets/images/fullstate-replayssm-onela/10-each-step.svg)](/assets/images/fullstate-replayssm-onela/10-each-step.svg)

*图 9 · 从上往下读三行。绿色矩阵始终不变，每步新增一条记录，下一步才会用到它。*

因此，原 Prompt 无须重新 Prefill，旧 token 的 QKV、门控和纠偏值也无须重算。每步仍有两次初始矩阵乘向量，每多一位祖先，额外工作从更新整张矩阵的 $$O(d_vd_k)$$ 变为处理两个向量的 $$O(d_v+d_k)$$。

<a id="ancestry"></a>

### 3.3 用祖先索引处理剪枝、分叉和重排

回放公式告诉我们怎么用 A、Y，但内核怎么知道 M 应该读 A、Y，N 应该读 A、X？

把前两次 Decode 写出的 GTR 放进一个二维池。行号表示第几次 Decode，列号表示当时的物理槽位。第一行写入 `[A, B, C]`，第二行写入 `[X, Y, T]`。其中 Y 已经携带了它在 A 之后计算出的纠偏。

[![两行物理记录对应三条不同的逻辑路径](/assets/images/fullstate-replayssm-onela/11-ancestry.svg)](/assets/images/fullstate-replayssm-onela/11-ancestry.svg)

*图 10 · 左边的记录写完就留在原位。右边按新 Beam 顺序列出每个孩子要读的两个槽号。*

第一次筛选留下 `AX、AY、CT`，父槽是 `[0, 0, 2]`，所以三条路径各自的历史为 `[0]、[0]、[2]`。第二次筛选留下 `AYM、AXN、AYP`，父槽变成 `[1, 0, 1]`。

以 `AYM` 为例，它的父路径 AY 在槽 1。先继承 AY 已经保存的 `[0]`，再把 AY 刚写入 Y 的槽号 1 接在末尾，就得到了 `[0, 1]`。用 $$p_b$$ 表示新 Beam $$b$$ 选中的父槽，[祖先表更新](https://arxiv.org/html/2609.12399v1#S3.SS3)可以写成

$$
h_{\mathrm{new}}[b]=h_{\mathrm{old}}[p_b]\ \Vert\ [p_b],
$$

其中 $$\Vert$$ 表示拼接。沿用旧表的快照构造新表，可以避免重排时覆盖后续还要读的行。

```python
# 每轮先把本步处理过的 token 写到当时的物理槽，再做全局筛选
pool.append(records)
history = [history[p] + [p] for p in parents]

# parents = [0, 0, 2]  →  [[0], [0], [2]]
# parents = [1, 0, 1]  →  [[0, 1], [0, 0], [0, 1]]
```

现在，**剪枝**让 B 所在的分支失去引用，**重排**让 AX 从第一名移到第二名，**分叉**让两个孩子共享 AY 的两条历史记录。AYM 和 AYP 的索引虽然相同，接下来 M 和 P 的方向不同，所以各自的投影仍要分别算。

<a id="kernel"></a>

### 3.4 用融合内核让多条 Beam 复用一次加载

只改存储方式还有个隐患。如果给每条 Beam 启动一个独立的计算任务，它们仍然可能分别加载同一个 $$S_{\mathrm{ctx}}$$。[OneLA 图 5 的融合内核](https://arxiv.org/html/2609.12399v1#S3.SS4)把一组 Beam 分给同一个 GPU 线程块，让它们在片上共用一片矩阵。

#### 先分行，再分 Beam

用一组便于手算的参数举例。单请求、单头，状态为 $$128\times128$$，每个线程块负责 $$B_V=32$$ 行和 $$G=32$$ 条 Beam，块内每批处理 8 条。这些数字是示意参数，论文未指定这组固定配置。

[![一个 GPU 线程块对应 32 行状态和 32 条 Beam](/assets/images/fullstate-replayssm-onela/12-launch-grid.svg)](/assets/images/fullstate-replayssm-onela/12-launch-grid.svg)

*图 11 · 纵向按 Value 维分成 4 片，横向按 Beam 分成 16 组。深绿色小格对应一个线程块。*

每个块只需加载一片 $$32\times128\times4=16\ \mathrm{KiB}$$ 的 FP32 状态。把同一组 Beam 的 key 和 query 分别按列排成 $$K,Q$$，两组初始投影可以合写成一次矩阵乘法。

$$
\underbrace{[U_k\ U_q]}_{32\times64}
=\underbrace{S_{\mathrm{tile}}}_{32\times128}
\underbrace{[K\ Q]}_{128\times64}.
$$

这说明了为什么更多 Beam 能复用同一批矩阵元素。实现上可以分小批做乘法，无须一次拼出 64 列。

[![同一块内多批 Beam 依次复用同一份状态分片](/assets/images/fullstate-replayssm-onela/13-fused-tiles.svg)](/assets/images/fullstate-replayssm-onela/13-fused-tiles.svg)

*图 12 · 四批输入都用这 16 KiB 状态。每一批依次完成下面四项计算，结束后再处理下一批。*

#### 融合内核把哪些中间量留在片上？

下面的伪代码对应一个线程块。`rows` 选出它负责的 Value 行，`history[b]` 给出当前 Beam 的所有祖先槽号。为方便阅读，批内的多列计算写成逐条循环。

```python
base = S_ctx[rows, :]                       # 放在 Beam 循环外
for batch in split(group, size=8):
    for b in batch:
        k, q, v, a, beta = inputs[b]
        uk, uq = base @ k, base @ q
        for j, slot in enumerate(history[b]):
            aj, dj, kj = pool[j][slot]
            uk = aj * uk + dj[rows] * dot(kj, k)
            uq = aj * uq + dj[rows] * dot(kj, q)

        d = beta * (v[rows] - a * uk)
        output[b, rows] = a * uq + d * dot(k, q)
        new_delta[b, rows] = d
        if first_row_tile:
            new_alpha[b], new_key[b] = a, k
```

关键是 `base` 放在循环外，`uk、uq` 从初始化到回放再到输出一直留在片上。块间可以按行独立写出 $$\delta$$ 和输出，$$\alpha,k$$ 与行号无关，逻辑上各存一份即可。

在这个例子里，单头单步逐 Beam 读取状态需要 $$512\times64\ \mathrm{KiB}=32\ \mathrm{MiB}$$。按组加载只需 $$64\times16\ \mathrm{KiB}=1\ \mathrm{MiB}$$。**“只读一次”的范围是一个线程块。** 其他块、下一次 Decode 都可能再次加载同一片，实际有多少字节到达 HBM 还取决于缓存命中。

### 3.5 四项改进合起来，少存多少、少搬多少、快多少？

#### 先用记录大小估算常驻显存

假设 $$\delta,k$$ 用 16 位，$$\alpha$$ 用 FP32。单层 16 个头，每条 Beam 每步新增的记录大小为

$$
m=16\bigl[2(128+128)+4\bigr]\ \mathrm{B}
=8{,}256\ \mathrm{B}.
$$

忽略祖先索引、对齐和临时空间，$$R$$ 个请求、每个请求 $$W$$ 条 Beam，走完 $$T$$ 次 Decode 后，两种布局分别占用

$$
\begin{aligned}
C_{\mathrm{full}}&\approx R W M_S,\\
C_{\mathrm{OneLA}}&\approx R M_S+RWTm.
\end{aligned}
$$

代入 $$R=4,W=512,T=2$$，共享矩阵占 4 MiB，4,096 条记录占 32.25 MiB，合起来是 **36.25 MiB**，对应 FullState 同一层的 **2 GiB**。每步追加一条记录约为写回整张矩阵的 $$1/127$$。整个请求还要保留共享矩阵和多轮记录，常驻显存的缩减比例自然小一些。

[![在论文图 8 的配置下，三种方案的递推路径累计耗时](/assets/images/fullstate-replayssm-onela/14-reported-results.svg)](/assets/images/fullstate-replayssm-onela/14-reported-results.svg)

*图 13 · 根据 OneLA 论文图 8 的数值重绘。计时包含这条递推路径上的显式 Beam 状态维护。*

[论文图 8](https://arxiv.org/html/2609.12399v1#S4.SS4)的 Qwen 配置使用 4 个请求、每个请求 512 条 Beam。把两种输出长度放在一起，便能看到延迟随步数的变化。

| 单层递推路径 | vLLM FullState | vLLM ReplaySSM | OneLA |
|---|---:|---:|---:|
| 输出 3 个 SID，累计 2 步 | 3.00 ms | 1.20 ms | 0.0755 ms |
| 输出 7 个 SID，累计 6 步 | 10.9 ms | 4.06 ms | 0.308 ms |
| 输出 3 个 SID，物理 DRAM 读写 | 约 12.1 GiB | 约 6.3 GiB | 161 MiB |
| 论文报告的算术强度 | 约 0.88 FLOP/B | 约 1.94 FLOP/B | 40.0 FLOP/B |

OneLA 每步重新投影，也要回读历史记录。不过，回放读到的是小记录，最贵的矩阵读取又能由多条 Beam 分摊。输出 3 个 SID 时，整条递推路径的物理 DRAM 流量降到 FullState 的约 $$1/76.9$$。

#### 怎样理解论文报告的 40 FLOP/B？

先只算初始投影。一个块读入 $$B_Vd_k$$ 个 FP32 元素，为 $$G$$ 条 Beam 各算两次矩阵乘向量。按每个乘加 2 FLOP 估算，把两次投影的运算量除以块内加载状态的字节数，得到

$$
\begin{aligned}
\mathrm{AI}_{\mathrm{ctx}}
&\approx\frac{2\times2B_Vd_kG}{4B_Vd_k}\\
&=G\ \mathrm{FLOP/B}.
\end{aligned}
$$

这里的 $$G$$ 留在分子里了。回看 FullState 的 $$7/8$$，就能看出跨 Beam 复用为什么有用。示例中 $$G=32$$，这个局部比值就是 32。它只算了状态分片的读取。

**40.0 FLOP/B 是论文报告值。** 统计整个内核还要考虑输入、输出、记录读写、缓存命中与实际执行的运算量。论文没有列出完整的 FLOP 计数明细。只数公式里的有效乘加等运算，忽略分块重复与指令补齐，文末脚本算出两步共约 4.39 GFLOP，除以图 8 的 161 MiB 得到约 26 FLOP/B。两种口径要分开看，不能用 40 反推线程块里有 40 条 Beam。

最后把视角拉回完整模型。上表的 $$3.00/0.0755\approx39.7$$ 倍只对应递推路径。[论文图 6](https://arxiv.org/html/2609.12399v1#S4.SS2)换成 4 个请求、每请求 256 条 Beam、1K 或 5K 的 Prompt。以相同解码流程下的 Controlled FullState 为对照，Qwen3.5-0.8B **整模累计 Decode 前向加速 1.54–2.46 倍**。其他注意力层、投影层和前馈网络仍然要算。

### 3.6 输出变长后，OneLA 要多做多少回放？

处理第 $$t$$ 个输入时，OneLA 要沿当前路径读取 $$t-1$$ 条记录。固定宽度、一直从 Prompt 末尾回放，单请求整棵树累计访问的历史记录数为

$$
N_{\mathrm{replay}}=W\sum_{t=1}^{T}(t-1)
=W\frac{T(T-1)}{2}.
$$

[![每条路径的历史访问量随 Decode 步数呈三角数增长](/assets/images/fullstate-replayssm-onela/15-replay-cost.svg)](/assets/images/fullstate-replayssm-onela/15-replay-cost.svg)

*图 14 · 比较同样宽度下的输出长度。这里统计对记录的逻辑访问次数，多条 Beam 可以读到同一份记录。*

3 个 SID 只需 2 次 Decode，每条路径一共回放 1 条记录。即使输出 7 个 SID，也只有 15 条。要是连续 Decode 32 步，就变成了 496 条。长输出时，定期推进检查点可以限制回放深度，但也要重新考虑分支间还能共享多少状态。

### 3.7 轮到 M 时，三种方案各留下了什么？

[![从独立矩阵到窗口记录，再到共享上下文与分支记录](/assets/images/fullstate-replayssm-onela/01-three-layouts.svg)](/assets/images/fullstate-replayssm-onela/01-three-layouts.svg)

*图 15 · 从左到右，分别看每条 Beam 的独立矩阵、单条序列的窗口，以及同一请求共享的上下文与分支记录。*

回到图 1 的同一条路径。轮到 M 时，A 和 Y 的影响在三种方案中都保留了下来。

| 方案 | M 开始前手里有什么 | 怎样得到 M 所需的读数 |
|---|---|---|
| FullState | 最新的 $$S_{AY}$$ | 直接从矩阵读 |
| ReplaySSM 标准解码 | 检查点和窗口内记录 | 若 A、Y 在窗口里，先回放出对应的状态分块，再读 |
| OneLA | 一份 $$S_{\mathrm{ctx}}$$、记录池和索引 `[0, 1]` | 先算 M 的两个初始投影，再沿 A、Y 更新这两个向量 |

沿着一条路径长时间生成时，FullState 的优势在于每步都能直接续算。整张矩阵写回太贵时，ReplaySSM 可以用少量回放换取更少的写回。回到开头的推荐场景，512 条 Beam 共享很长的 Prompt，却只生成几个 SID。**OneLA 让这 512 条路径分摊大矩阵的读取，每条路径只需回放很短的分支历史。**

<a id="verify"></a>

#### 自己跑一次，验证回放结果

[下载 NumPy 验证脚本](/assets/code/fullstate-replayssm-onela/onela_tile_demo.py)。在装有 NumPy 的环境里运行

```bash
python3 onela_tile_demo.py --width 512 --group 32 --tile 8 --bv 32
```

脚本先走图 1 的两轮筛选，再测试 512 条 Beam 的随机分叉和重排。它逐步对比完整矩阵递推与分块投影回放的输出和纠偏向量。用默认随机种子和 FP64 跑这两组，最大输出绝对误差约为 $$3.33\times10^{-16}$$。这项检查只验证代数与索引逻辑。低精度舍入和 GPU 性能需要另做实测。
