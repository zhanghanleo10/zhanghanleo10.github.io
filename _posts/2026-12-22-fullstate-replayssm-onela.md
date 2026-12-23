---
layout: post
title: "512 条 Beam 需要 512 份状态吗？从 FullState 到 ReplaySSM 再到 OneLA"
description: "同一段用户历史，几百条候选路径，每条只生成几个 token。沿着一条路径看 ReplaySSM 怎样少写矩阵，OneLA 又怎样让多条路径共用一次读取。"
date: 2026-12-22
category: "生成式推荐"
tags: [OneLA, GDN, Qwen3.5, vLLM, FullState, ReplaySSM, Beam Search, 生成式推荐]
reading_time: "约 12 分钟"
math: true
---

假设推荐系统用三个语义 ID（SID）给一件商品编码，比如 `A → Y → M`。模型读完用户的浏览和点击历史，再一位一位地猜商品编码。为了找出 512 个候选，它每轮都保留得分最高的 512 条路径。这种搜索叫 **Beam Search**，每条候选路径叫一条 **Beam**。

用户历史长达 5,000 个 token，所有候选路径都读过一模一样的内容。现在，两条路径分别走到了 `AX` 和 `AY`，只差一个字母。**为了继续生成，哪些数据还能共用，哪些必须分开？**

在 Gated DeltaNet（GDN）层里，模型把已经读过的信息保存在一组矩阵里，称为**状态**。以 Qwen3.5-0.8B 的 FP32 递推状态为例，一条路径在一层的状态就有 1 MiB。512 条路径各存一份，单个请求就要 512 MiB，而且每走一步还得读出旧状态、写入新状态。

**假设商品编码还有第 4 位。** 模型沿着 `A → Y → M` 走到这里，已经处理过 A、Y，正要读入 M 来预测下一位。为了用上 A 和 Y 留下的信息，三种方案各要读什么、写什么？

<div style="text-align: center" markdown="0">
<a href="/assets/images/fullstate-replayssm-onela/00-beam-comparison.svg" aria-label="放大查看三种方案的读写过程和取舍">
  <picture>
    <source media="(max-width: 780px)" srcset="/assets/images/fullstate-replayssm-onela/00-beam-comparison-phone.svg" width="520" height="1324">
    <img src="/assets/images/fullstate-replayssm-onela/00-beam-comparison.svg" width="1040" height="750" alt="输入 M 时，FullState 从 AY 直接续算，但每步都读写整张矩阵。ReplaySSM 在四步窗口内只写回一次矩阵，仍要恢复 AY 的矩阵分块。OneLA 让多条路径共读起点，只在两个向量上回放 A、Y，但路径越长，回放越多。">
  </picture>
</a>
</div>

*从上往下看，[FullState](#fullstate) 让每条路径独立续算，[ReplaySSM](#replayssm) 减少整张矩阵的写回，[OneLA](#onela) 进一步减少重复读取和计算。图中只比较 GDN 状态，点击可放大。*

<details markdown="1">
<summary style="cursor: pointer">展开图 1，比较三种方案在显存里各存了什么</summary>

[![从独立矩阵到窗口记录，再到共享上下文与分支记录](/assets/images/fullstate-replayssm-onela/01-three-layouts.svg)](/assets/images/fullstate-replayssm-onela/01-three-layouts.svg)

*图 1 · 三种方案在每一步结束时，各自留下了什么？文中所有图片都可以点击放大。*

- [FullState](#fullstate) 给每条路径存一份最新状态。下一步可以直接算，代价是每步都要写回整张矩阵。
- [ReplaySSM](#replayssm) 先记下每一步的改动，攒够几步再合并。这样能少写矩阵，但每步仍要读起点，重做最近几次更新。
- [OneLA](#onela) 让同一请求的所有路径共用一份起点。每条路径只计算当前需要的两个向量，GPU 还能让多条路径共用读进来的矩阵数据。

</details>

> **能省多少？** 在 [OneLA 论文图 8](https://arxiv.org/html/2609.12399v1#S4.SS4) 的例子里，4 个请求各保留 512 条 Beam，输出 3 个 SID。从 FullState 换到 OneLA，单层 GDN 保存递推状态所需的显存从 **2 GiB 降到 36.3 MiB**，这部分计算和状态维护的累计耗时从 **3.00 ms 降到 0.0755 ms**。只关心收益和适用条件，可以直接看[性能对比](#results)。

## 1. FullState 为什么要给每条路径单独存状态？
{: #fullstate}

### 选出一个 token 和处理它，差了一步

先把候选路径从 512 条缩到 3 条。每轮模型给所有可能的延伸打分，从中保留总分最高的三条。看绿色的 `AYM` 是怎样选出来的。

[![从 A、B、C 到 AYM、AXN、AYP 的两轮 Beam 筛选](/assets/images/fullstate-replayssm-onela/02-top-three.svg)](/assets/images/fullstate-replayssm-onela/02-top-three.svg)

*图 2 · 从左往右读。第一轮 A 的两个孩子都入选，B 被淘汰。第二轮 AY 又分出两个孩子。*

| 这一轮 | 模型实际读入 | 筛选后保留的路径 |
|---|---|---|
| 处理用户历史（Prefill） | 5,000 个 token | A、B、C |
| 第 1 次解码（Decode） | A、B、C | AX、AY、CT |
| 第 2 次解码 | X、Y、T | AYM、AXN、AYP |

如果商品编码只有 3 位，**选出 M 就结束了**。第一个字母在 Prefill 结束时已经选好，因此只需要两次 Decode。后面为了看清历史怎样传给下一步，假设还要生成第 4 位，这时才把 M 送进模型。

### 为什么 X 和 Y 不能共用同一份可写状态？

先看一次更新。GDN 让旧信息衰减一点，再看它和当前 token 带来的目标值差多少，按比例补上差值，最后从新状态读出结果。

假设其中一个读数从 10 衰减到了 6，目标是 8，本次只补差距的一半。模型就补上 `(8 − 6) × 0.5 = 1`，更新后的读数是 7。把各个分量需要补的数排在一起，就得到图中的纠偏向量 **δ**。

[![衰减、读旧值、计算纠偏、外积更新和读出](/assets/images/fullstate-replayssm-onela/03-delta-rule.svg)](/assets/images/fullstate-replayssm-onela/03-delta-rule.svg)

*图 3 · 上半部分算出改多少，下半部分把改动写入状态。一个衰减系数和两个向量就能描述整张矩阵的变化。*

回到 `AX` 和 `AY`。处理 X 和 Y 前，两条路径在用户历史后都只读过 A，可以共读同一个父状态。假如 X 先把它改成了 `AX` 的状态，Y 接着从这里算，模型看到的历史就成了 `AXY`。X 的信息就混进了 Y 的分支。

[![分叉时两个孩子必须读到同一份父状态](/assets/images/fullstate-replayssm-onela/04-fork.svg)](/assets/images/fullstate-replayssm-onela/04-fork.svg)

*图 4 · 左边两个孩子都读 A，结果分开写。右边 X 覆盖了 A，Y 就读错了历史。*

FullState 的办法很直接。让 X、Y 读同一个父状态，分别写出 `AX`、`AY` 的新状态。如果内核只能原地改写，可以先把 A 复制到 B 淘汰后空出的槽里。轮到 M 时，直接读取 `AY` 的矩阵就能接着算。哪怕已经生成了几千步，单条路径的状态大小和下一步的更新量都保持不变。

### 一步要搬多少数据？

按 [Qwen3.5-0.8B 的配置](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json)，每个 GDN 层有 16 个 Value 头。每个头有一张 128 × 128 的矩阵，按 FP32 每个数 4 字节计算，一层一条路径就是 **16 × 128 × 128 × 4 字节 = 1 MiB**。

[![从 64 KiB 单头状态到 36 GiB 的全模型 GDN 状态](/assets/images/fullstate-replayssm-onela/05-state-bytes.svg)](/assets/images/fullstate-replayssm-onela/05-state-bytes.svg)

*图 5 · 从左到右依次乘上头数、路径数和层数。这里只算 GDN 递推状态，卷积、普通注意力的 KV 缓存和模型权重另计。*

现在同时处理 4 个请求，每个请求 512 条 Beam。路径分开后，FullState 有两笔开销。

- **要存多少？** 单层要存 4 × 512 份状态，共 **2 GiB**。18 个 GDN 层合计 **36 GiB**。
- **每步要搬多少？** 只看一层，读出 2 GiB，写回 2 GiB，合计 **4 GiB**。这是按程序读写的矩阵估算的逻辑字节数，实际显存流量还受缓存和路径重排影响。

多一条 Beam 就多一份矩阵。GPU 对每个元素只做几次运算就要把它写回，很容易受显存带宽限制。先看写回这一半，**如果只记下这一步改了什么，能不能少写几次整张矩阵？**

## 2. ReplaySSM 怎样把四次矩阵写回减到一次？
{: #replayssm}

设想沿一条路径依次处理 A、Y、M、Z。FullState 每一步都保存最新的矩阵。[ReplaySSM 的标准 GDN 解码](https://arxiv.org/html/2610.13778v1#A2.SS2)先保存一张完整矩阵作为**检查点**，之后每步只追加一条小记录。这里约定每 4 步把改动合进检查点，这 4 步就叫一个窗口。

一条记录为什么够用？回看图 3，只要记下旧状态保留多少（α）、这次补多少（δ）、沿哪个方向写入（k），就能重做这一次更新。从检查点出发，按顺序重做这些更新，就叫**回放**。

[![ReplaySSM 在窗口满时写回 S₄](/assets/images/fullstate-replayssm-onela/06-window.svg)](/assets/images/fullstate-replayssm-onela/06-window.svg)

*图 6 · 只跟一条路径。第 3 步要回放 A、Y，第 4 步处理完 Z 才写回整张矩阵。第 5 步从新检查点继续。*

例如处理 M 时，GPU 先把检查点的一块读到片上，再依次应用 A、Y 两条记录。这样就恢复了 `AY` 对应的矩阵分块，可以直接用它计算 M。中间的 A 和 `AY` 都无须整张写回显存。

| 一条路径走完 4 步 | 读整张矩阵 | 写整张矩阵 | 合计读写量 |
|---|---:|---:|---:|
| FullState | 4 次 | 4 次 | 8 MiB |
| ReplaySSM，窗口为 4 | 4 次 | 1 次 | 5 MiB |

**少写了 3 次，为什么总读写量只降了 37.5%？** 因为 4 次读取都还在。上表只统计大矩阵。除此之外，ReplaySSM 还要读小记录，四步分别回放 0、1、2、3 条，合计 6 条。

再看分叉后的 `AX` 和 `AY`。假如两条路径各自回放，它们都要读同一个检查点，也都要重做 A 的更新。**窗口减少了同一条路径的写回次数。多条路径之间重复的读取和计算，怎么省？**

## 3. OneLA 怎样让多条 Beam 共用这份历史？
{: #onela}

再看两个孩子 `AYM` 和 `AYP`。处理 M 和 P 前，它们经历的 A、Y 完全相同。OneLA 把这段共同历史留在原处，让 M 和 P 分别取出自己需要的信息。

| 还存在哪些开销 | OneLA 怎么改 | 直接省下什么 |
|---|---|---|
| 分支各存一份状态，占用大量显存 | [共享用户历史末尾的状态](#shared-context) | 分支只需追加小记录 |
| 回放时要恢复矩阵分块 | [直接更新两个向量](#projection-replay) | 少做历史矩阵更新 |
| 排名变化时要整理路径历史 | [用槽号指向旧记录](#ancestry) | 分叉和重排时不搬旧记录 |
| 多条路径反复加载相同数据 | [让一组 Beam 共用一次加载](#kernel) | 减少共享矩阵的重复读取 |

### 3.1 共享起点，每条分支只记自己的改动
{: #shared-context}

用户的 5,000 个 token 读完后，OneLA 把此刻的状态保存为一份只读矩阵，记作 $$S_{\mathrm{ctx}}$$。同一请求的 512 条 Beam 都从这里出发。处理 A 后，模型只追加一条 A 的记录。随后 X、Y 各写一条新记录，A 仍然只有一条。

[OneLA 论文](https://arxiv.org/html/2609.12399v1#S3.SS2)把这样的一条记录称为 **GDN Transition Record（GTR）**，即 Gated DeltaNet 状态转移记录。对一个头来说，第 $$t$$ 步的 GTR 记作 $$r_t=(\alpha_t,\delta_t,k_t)$$。这三个量分别回答三个问题。

- **旧状态保留多少？** 衰减系数 $$\alpha_t$$ 决定旧矩阵整体缩放多少。比如取 0.8，就保留原来的 80%。
- **这次要改多少？** 纠偏向量 $$\delta_t$$ 记录各个分量要调整的量。先用目标值减去衰减后的读数，再乘以更新门，就得到这次的纠偏量。
- **沿哪个方向写入？** 键向量（Key）$$k_t$$ 指定这次纠偏的写入方向。以后沿不同方向读取时，这笔改动的贡献也会不同。

拿 `A → Y → M` 来说，处理 Y 时，模型把这三个量记进 Y 的 GTR。轮到 M 时，模型按顺序回放 A、Y 的两条 GTR，就能算出这两步对 M 的影响，无须为 `AY` 单独保存一张矩阵。

**一条 GTR 有多大？** 假设 δ 和 k 都是 128 维向量，每个分量占 2 字节，α 占 4 字节。每个头只需 128 × 2 × 2 + 4 = 516 字节。单层 16 个头合计 **8,256 字节**，约为写回 1 MiB 完整状态的 **1/127**。

保留起点的位置也很重要。以[逐轮提交请求的离线搜索](https://github.com/vllm-project/vllm/blob/f2f9edcac30d128bc090a3c032e4ba125716a641/vllm/entrypoints/generate/beam_search/offline.py#L291-L303)为例。假设每轮都把路径当成新请求，前缀缓存又只能恢复到第 4,608 个 token。即使后面只想处理一个 A，前面也得先补算 392 个 token。

[![前缀命中位置决定 Prompt 尾部是否会被重复处理](/assets/images/fullstate-replayssm-onela/07-prompt-tail.svg)](/assets/images/fullstate-replayssm-onela/07-prompt-tail.svg)

*图 7 · 左侧连续三轮都要重算灰色部分。右侧从第 5,000 个 token 后继续，绿色的 A、Y 表示直接使用旧记录。*

沿 `AYM` 走三步，左侧光是用户历史的尾部就重复处理了 392 × 3 = **1,176 个 token**，右侧为 0。[论文图 2](https://arxiv.org/html/2609.12399v1#S2.SS3)展示的正是这种重复计算。只要系统能跨轮保留完整的解码进度，使用 ReplaySSM 也可以避开这部分开销。

### 3.2 处理 M 时，只算它要读的两个向量
{: #projection-replay}

现在手里有起点和 A、Y 两条记录。ReplaySSM 的标准解码会逐块恢复 `AY` 的状态。**M 到底要用这张矩阵做什么？**

- 沿 M 的写入方向 **k** 读一次，看看旧值是多少，才能算出 M 该补多少。
- 沿 M 的查询方向 **q** 再读一次，把旧信息和 M 的新改动合起来，得到输出。

沿一个方向读一次，就是让矩阵乘一个向量，也叫做一次**投影**。一个头的矩阵有 16,384 个数，而这两个读数合计只有 256 个数。能不能直接算出它们？

[![同一个矩阵乘向量可以改写成一次点积和一次向量缩放](/assets/images/fullstate-replayssm-onela/08-associativity.svg)](/assets/images/fullstate-replayssm-onela/08-associativity.svg)

*图 8 · 同一笔历史改动，上路先生成 128 × 128 个数再乘向量，下路先算出一个权重，再用它缩放 128 个数。*

以 A 的记录为例。A 当时沿某个方向写入了纠偏向量 δ。M 现在沿另一个方向读。两个方向做一次点积，就知道 A 的这笔改动在当前方向上能读到多少。假如点积是 0.5，这次就加上一半的 δ。假如方向正交，点积为 0，就只剩旧读数的衰减。

拿向量中的一个分量试算。固定 M 的读取方向，假设从用户历史中读出 10。A、Y 当时记下的纠偏分量分别为 4 和 2，它们的写入方向与当前方向的点积分别是 0.5 和 −0.3。

| 回放哪条记录 | 保留的旧读数 | 这条记录的贡献 | 新读数 |
|---|---:|---:|---:|
| A | 10 × 0.5 = 5 | 4 × 0.5 = 2 | 7 |
| Y | 7 × 0.8 = 5.6 | 2 × (−0.3) = −0.6 | 5 |

读数从 10 变成 7，再变成 5。整个过程都在更新读数。沿 M 的 k 和 q 分别做一遍，就能得到处理 M 需要的两个向量。

[![从同一份 S 出发，沿 A 和 Y 回放当前 M 的两个投影](/assets/images/fullstate-replayssm-onela/09-two-projections.svg)](/assets/images/fullstate-replayssm-onela/09-two-projections.svg)

*图 9 · 上路的结果用来算 M 的纠偏，下路的结果和这次纠偏一起产生输出。两路都按 A、Y 的顺序回放。*

这就是**投影回放**。它省去了每条历史记录对应的矩阵更新。每回放一条记录，只需要做点积和向量运算。[文末有完整推导](#derivation)。

[![连续三步都投影同一份上下文，回放零、一、两条旧记录](/assets/images/fullstate-replayssm-onela/10-each-step.svg)](/assets/images/fullstate-replayssm-onela/10-each-step.svg)

*图 10 · 起点一直不变。处理 Y 时只回放 A，处理 M 时回放 A、Y。*

那能直接沿用上一步的两个读数吗？Y 和 M 的读取方向通常不同，所以每一步仍要用当前的 k、q 重新投影共享矩阵。跨步保留的是起点和更新记录。

### 3.3 路径换了排名，记录留在原位
{: #ancestry}

假如每条路径都把自己的历史排成一行，`AY` 分出两个孩子时，就得给 M 和 P 各复制一份 A、Y。OneLA 把每一步产生的记录按当时的位置存好，给每条路径保留一串位置编号，称为**祖先索引**。

[![两行物理记录对应三条不同的逻辑路径](/assets/images/fullstate-replayssm-onela/11-ancestry.svg)](/assets/images/fullstate-replayssm-onela/11-ancestry.svg)

*图 11 · 左边每一行代表一次 Decode，每一列是一个存放记录的位置，称为槽。右边的索引告诉下一步去哪里读。*

试着按图找一次 M 的历史。第一步的三个槽放着 `[A, B, C]`，第二步放着 `[X, Y, T]`。槽号从 0 开始。

| 新路径 | 父路径 | 要读的槽号 | 实际读到 |
|---|---|---|---|
| AYM | AY | `[0, 1]` | 第 1 行的 A、第 2 行的 Y |
| AXN | AX | `[0, 0]` | 第 1 行的 A、第 2 行的 X |
| AYP | AY | `[0, 1]` | 第 1 行的 A、第 2 行的 Y |

虽然 `AYM` 排到了第一名，它的父路径 `AY` 仍在上一轮的槽 1。`AYM` 和 `AYP` 共用 A、Y 两条记录，各自按 M 和 P 的方向做投影。B 被淘汰后，后续路径不再引用它。**变的是槽号表，已经写好的向量都留在原处。**

### 3.4 显存里只存一份，GPU 会只读一次吗？
{: #kernel}

即便 512 条路径指向同一份矩阵，给每条路径单独安排一个 GPU 任务，仍可能发起 512 次读取。[OneLA 的融合内核](https://arxiv.org/html/2609.12399v1#S3.SS4)把一组路径放在同一个 GPU 线程块里，先把一片矩阵读进来，再分批处理组内的路径。

[![一个 GPU 线程块对应 32 行状态和 32 条 Beam](/assets/images/fullstate-replayssm-onela/12-launch-grid.svg)](/assets/images/fullstate-replayssm-onela/12-launch-grid.svg)

*图 12 · 单请求、单头的示例。矩阵按行切成 4 片，512 条 Beam 分成 16 组，共 64 个线程块。分组大小是为了演示。*

假设每组 32 条 Beam，一个线程块负责 32 行。它读入 32 × 128 个 FP32 数，共 16 KiB。每批处理 8 条 Beam，连续处理 4 批，都用这 16 KiB。

[![同一块内多批 Beam 依次复用同一份状态分片](/assets/images/fullstate-replayssm-onela/13-fused-tiles.svg)](/assets/images/fullstate-replayssm-onela/13-fused-tiles.svg)

*图 13 · 每批在片上完成初始投影、回放、纠偏和输出计算。中间的两个向量不用写回显存。*

只算这一个头、一次解码中共享矩阵的逻辑读取量，逐条读需要 **512 × 64 KiB = 32 MiB**，分组后需要 **64 × 16 KiB = 1 MiB**。同一片矩阵在一个线程块内只加载一次，其他组和下一步仍要加载。实际显存流量还取决于缓存命中情况。

## 4. 改完以后，显存和延迟各降了多少？
{: #results}

先看[论文图 8](https://arxiv.org/html/2609.12399v1#S4.SS4)的同一组对比。4 个请求，每个请求 512 条 Beam，生成 3 个 SID，也就是累计 2 次 Decode。下面只统计**单层 GDN 的递推计算和 Beam 状态维护**。

[![在论文图 8 的配置下，三种方案的递推路径累计耗时](/assets/images/fullstate-replayssm-onela/14-reported-results.svg)](/assets/images/fullstate-replayssm-onela/14-reported-results.svg)

*图 14 · 上方比较同一任务的累计耗时。下方的三个数字分别回答要留多少数据、实际搬了多少数据、处理这些数据用了多久。*

| 指标 | vLLM FullState | vLLM ReplaySSM | OneLA |
|---|---:|---:|---:|
| 累计耗时 | 3.00 ms | 1.20 ms | **0.0755 ms** |
| 实际显存读写量 | 约 12.1 GiB | 约 6.3 GiB | **161 MiB** |

从 FullState 到 ReplaySSM，累计耗时缩短了 **60%**。再从 ReplaySSM 到 OneLA，耗时又缩短了 **约 94%**。三种实现的差异同时涉及存储、回放和 GPU 执行方式，单凭这组结果无法把加速倍数分摊给某一项改动。

### 省下的显存、写入量和实际流量为什么比例不同？

这三个比例衡量的是三件事。以 FullState 为对照，一笔一笔算就很清楚。

1. **常驻状态缩到约 1/56.5。** FullState 要一直留着 2 GiB。OneLA 留 4 份各 1 MiB 的共享状态，另加 4 × 512 × 2 条记录。每条 8,256 字节，合计 32.25 MiB。两部分相加是 **36.25 MiB**，论文取一位小数为 36.3 MiB。
2. **新增状态写入量缩到约 1/127。** 两步下来，FullState 写了两遍 2 GiB，合计 4 GiB。OneLA 只追加 **32.25 MiB** 的记录。原来那 4 MiB 的共享状态一直没改，无须重写。
3. **实际显存读写量缩到约 1/76.9。** 硬件计数器测到这条路径上所有的显存读写，既包括读，也包括写，还受缓存和状态维护影响。OneLA 实测 **161 MiB**，高于只算新增记录得到的 32.25 MiB。

### 递推部分加速 39.7 倍，整个模型呢？

3.00 ÷ 0.0755 ≈ **39.7**，这里计时的只是递推部分。Qwen3.5-0.8B 还有普通注意力、线性投影、前馈网络等计算。即使把递推耗时全部省掉，这些工作也要照做。

[论文图 6](https://arxiv.org/html/2609.12399v1#S4.SS2)单独测了完整模型。它用 4 个请求，**每请求 256 条 Beam**，输入长度为 1K 或 5K，输出 3 到 7 个 SID。保持解码流程相同，把逐条维护矩阵的 Controlled FullState 换成 OneLA，**整模 Decode 前向加速了 1.54–2.46 倍**。论文统计的是多步前向计算的累计 GPU 时间，不含 Prefill。线上请求延迟和推荐质量还需要分别评估。

## 5. 输出变长，还值得从同一个起点回放吗？
{: #tradeoffs}

再多生成一步，FullState 还是更新一张矩阵。OneLA 每条路径也只多写一条记录，但下一步需要回看的历史又长了一条。

[![每条路径的历史访问量随 Decode 步数呈三角数增长](/assets/images/fullstate-replayssm-onela/15-replay-cost.svg)](/assets/images/fullstate-replayssm-onela/15-replay-cost.svg)

*图 15 · 每条路径第 1 步回放 0 条，第 2 步回放 1 条，依此类推。走 6 步，累计回放 0 + 1 + 2 + 3 + 4 + 5 = 15 条。*

输出 3 个 SID，每条路径累计只回放 1 条记录。输出 7 个 SID，就要回放 15 条。在[论文图 8](https://arxiv.org/html/2609.12399v1#S4.SS4)的 7 个 SID 场景中， OneLA 的单层常驻状态增至 **101 MiB**，累计耗时也升到 **0.308 ms**，此时 FullState 和 ReplaySSM 分别为 10.9 ms 和 4.06 ms。

如果连续解码 32 步，每条路径累计就要读 496 条旧记录。因此，选方案要同时看**有多少条路径能共享起点**和**每条路径会走多远**。

- **路径少、输出长**，FullState 每步直接续算，单条路径的状态不会随步数增长。
- **整张矩阵写回太贵，又希望限制回放长度**，ReplaySSM 可以用窗口大小调节写回频率和重复计算量。
- **路径多、共用一段长历史、输出只有几个 SID**，OneLA 能让很多路径分摊矩阵读取成本，每条路径又只要回放很短的历史。

回到开头的 `AX` 和 `AY`。X 不能改掉 Y 将要读取的 A，但也没必要给两个孩子各存一套完整矩阵。**A 的记录只存一份，X 和 Y 分别追加一条。轮到 M 时，只沿着 A、Y 这条路径读，X 的改动就不会混进来。**

---

## 附录 · 从 GDN 公式到可运行的验证
{: #derivation}

下面只看一层、一个头。完整的卷积、门控和整层数据流见[上一篇](/articles/gdn-vllm-onela/)。也可以[直接运行 NumPy 示例](#verify)。

### A. 一条记录为什么足以恢复一次更新？

把状态记成 $$S\in\mathbb{R}^{d_v\times d_k}$$。当前 token 的写入方向是 $$k_t$$，目标值是 $$v_t$$，查询方向是 $$q_t$$（已含缩放）。$$\alpha_t$$ 控制旧信息保留多少，$$\beta_t$$ 控制这次补上多少差距。图 3 对应的三行运算为

$$
\begin{aligned}
\delta_t &= \beta_t\bigl(v_t-\alpha_t S_{t-1}k_t\bigr),\\
S_t &= \alpha_t S_{t-1}+\delta_t k_t^\top,\\
o_t &= S_t q_t.
\end{aligned}
$$

当 $$k_t$$ 是单位向量，沿它读回刚写完的状态，得到

$$
S_t k_t=(1-\beta_t)\,\alpha_t S_{t-1}k_t+\beta_t v_t.
$$

这就是正文里从 6 补到 7 的例子。要用衰减后的 6 和目标 8 作差，如果错用衰减前的 10，纠偏方向就反了。

第二行里，除了旧矩阵，只用到了 $$r_t=(\alpha_t,\delta_t,k_t)$$。从检查点 $$S_0$$ 展开 A 和 Y 两步，可以看清为什么历史记录要按顺序读。

$$
\begin{aligned}
S_A &= \alpha_A S_0+\delta_A k_A^\top,\\
S_{AY} &= \alpha_Y\alpha_A S_0
          +\alpha_Y\delta_A k_A^\top+\delta_Y k_Y^\top.
\end{aligned}
$$

A 的改动后来又经过了 Y 的衰减，所以要乘 $$\alpha_Y$$。Y 刚刚写入，无须再乘。令 $$\gamma_{i:j}=\prod_{\ell=i}^{j}\alpha_\ell$$，空乘积为 1，则一个窗口内的状态可以写成

$$
S_t=\gamma_{1:t}S_0+
\sum_{j=1}^{t}\gamma_{j+1:t}\delta_j k_j^\top.
$$

窗口长度为 $$L$$ 时，每步平均写回 $$1/L$$ 张矩阵，平均回放 $$(L-1)/2$$ 条旧记录。窗口越长，写回越少，重复计算越多。

### B. 为什么只求两个投影就够了？

把状态更新代入输出公式，找出所有用到旧矩阵的位置。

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

旧矩阵只通过 $$u_k$$ 和 $$u_q$$ 参与这一步。对任一方向 $$x$$，把乘法顺序换一下，就得到[投影回放公式](https://arxiv.org/html/2609.12399v1#S3.SS2)。

$$
\begin{aligned}
S_jx&=(\alpha_j S_{j-1}+\delta_j k_j^\top)x\\
&=\alpha_j(S_{j-1}x)+\delta_j\underbrace{(k_j^\top x)}_{\text{一个标量}}.
\end{aligned}
$$

令 $$x$$ 分别取 $$k_M$$ 和 $$q_M$$。对两个方向各做一遍下面的计算。

$$
\begin{aligned}
u_0(x)&=S_{\mathrm{ctx}}x,\\
u_A(x)&=\alpha_A u_0(x)+\delta_A(k_A^\top x),\\
u_{AY}(x)&=\alpha_Y u_A(x)+\delta_Y(k_Y^\top x).
\end{aligned}
$$

把读数代回，就能同时得到 M 的新记录所需的纠偏向量和本步输出。

$$
\begin{aligned}
\delta_M&=\beta_M\bigl(v_M-\alpha_M u_{AY}(k_M)\bigr),\\
o_M&=\alpha_M u_{AY}(q_M)+\delta_M(k_M^\top q_M).
\end{aligned}
$$

两次初始投影仍要访问共享矩阵。省下的是历史回放中每条记录的工作量，从 $$O(d_vd_k)$$ 降到 $$O(d_v+d_k)$$。这里比较的是 [ReplaySSM 标准解码](https://arxiv.org/html/2610.13778v1#A2.SS2)，它的[推测解码验证算法](https://arxiv.org/html/2610.13778v1#A2.SS3)也讨论了直接求输出的做法。

### C. 分叉后怎样找到正确的记录？

设新路径 $$b$$ 选中的父槽为 $$p_b$$。先继承父路径的槽号表，再追加父路径刚写入的槽号。[祖先表更新](https://arxiv.org/html/2609.12399v1#S3.SS3)用伪代码表示如下。

```python
# 每轮先把本步处理过的 token 写到当时的物理槽，再做全局筛选
pool.append(records)
history = [history[p] + [p] for p in parents]

# parents = [0, 0, 2]  →  [[0], [0], [2]]
# parents = [1, 0, 1]  →  [[0, 1], [0, 0], [0, 1]]
```

右边始终从同一份旧表读取，避免重排时覆盖后面还要用的行。接着看图 13 中的一个线程块。`rows` 是它负责的行，`history[b]` 指定每一步从哪个槽取记录。为方便阅读，把一批里的并行计算写成逐条循环。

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

`base` 放在循环外，`uk` 和 `uq` 留在片上。不同的行块分别写出各自负责的纠偏分量和输出。衰减系数和 key 与行号无关，各存一份即可。

### D. 怎样估算容量和回放次数？

设有 $$R$$ 个请求，每个请求固定 $$W$$ 条路径，输出 $$O$$ 个 SID，解码步数 $$T=O-1$$。记一层单条路径的完整状态为 $$M_S$$ 字节，更新记录为 $$m$$ 字节。忽略索引、对齐和临时空间，单层常驻容量为

$$
\begin{aligned}
C_{\mathrm{full}}&\approx R W M_S,\\
C_{\mathrm{OneLA}}&\approx R M_S+RWTm.
\end{aligned}
$$

如果一直从用户历史末尾回放，第 $$t$$ 步每条路径读 $$t-1$$ 条记录。单请求所有路径的累计逻辑访问次数为

$$
N_{\mathrm{replay}}=W\sum_{t=1}^{T}(t-1)
=W\frac{T(T-1)}{2}.
$$

多条路径可能引用同一份记录，所以累计访问次数也不能当成存储条数。

### E. 为什么增加 Beam 数能提高 OneLA 的算术强度？

算术强度表示每搬运 1 字节数据能做多少浮点运算。FullState 对每个矩阵元素做一次衰减，读旧值、外积更新、读输出各算一次乘加。每次乘加计 2 FLOP，FP32 读写各 4 字节。略去向量项，记 Value 头数为 $$H_v$$，得到

$$
\begin{aligned}
\mathrm{AI}_{\mathrm{full}}
&\approx \frac{RW H_v d_v d_k(1+2+2+2)}
{RW H_v d_v d_k(4+4)}\\
&=\frac78=0.875\ \mathrm{FLOP/B}.
\end{aligned}
$$

分子和分母里的 $$W$$ 约掉了。OneLA 则让一块矩阵同时服务 $$G$$ 条路径。以图 12 的 32 行、32 条路径为例，把每条路径的 k 和 q 按列排好，初始投影相当于

$$
\underbrace{[U_k\ U_q]}_{32\times64}
=\underbrace{S_{\mathrm{tile}}}_{32\times128}
\underbrace{[K\ Q]}_{128\times64}.
$$

只计算初始投影的运算量和共享矩阵分片的读取量，设每块负责 $$B_V$$ 行，得到

$$
\begin{aligned}
\mathrm{AI}_{\mathrm{ctx}}
&\approx\frac{2\times2B_Vd_kG}{4B_Vd_k}\\
&=G\ \mathrm{FLOP/B}.
\end{aligned}
$$

这里 $$G$$ 留在分子里。前面的示例取 $$G=32$$，这个局部比值就是 32 FLOP/B。

[论文第 4.4 节](https://arxiv.org/html/2609.12399v1#S4.SS4)报告 OneLA 为 **40.0 FLOP/B**，按文中给出的相对倍数换算，FullState 和 ReplaySSM 约为 0.88 和 1.94 FLOP/B。完整内核还涉及记录、输入输出、缓存命中和指令执行方式。下面的脚本只数公式里的有效运算，两步约 4.39 GFLOP，除以实测的 161 MiB 得到约 26 FLOP/B。论文未逐项列出指令计数，不能用 40 反推线程块里有多少条 Beam。

### F. 自己跑一次，对照完整矩阵和投影回放
{: #verify}

[下载 NumPy 验证脚本](/assets/code/fullstate-replayssm-onela/onela_tile_demo.py)，在装有 NumPy 的环境里运行

```bash
python3 onela_tile_demo.py --width 512 --group 32 --tile 8 --bv 32
```

脚本先走图 2 的两轮筛选，再测试 512 条路径的随机分叉和重排。每步都比较两种做法的输出和纠偏向量。用默认随机种子和 FP64 验证，两组最大输出绝对误差都在 $$10^{-16}$$ 量级。这项检查验证了回放公式和索引逻辑，低精度舍入误差和 GPU 性能仍需单独测试。
