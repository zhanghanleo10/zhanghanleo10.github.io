---
layout: post
title: "Qwen3.5 做 Beam Search，GDN 状态要复制 256 份吗？"
description: "从一次父束重排出发，看 OneLA 如何让 256 条候选共享预填充状态，以及 StateCake 如何回收剪枝后的历史记录。"
date: 2026-12-14
category: "生成式推荐"
tags: [Beam Search, GDN, Qwen3.5, OneLA, StateCake, vLLM-GR]
reading_time: "约 4 分钟"
---

生成式推荐里，一次请求可能要读完几千个 token 的用户历史，再用 Beam Search 生成几百个候选。每个候选的语义 ID（SID）只有几个 token。假设 Beam Width 是 256，Qwen3.5 的 Gated DeltaNet（GDN）层需要把读完用户历史后的状态复制 256 份吗？

**每条候选都要能独立更新，但可以共享同一份初始状态。** [OneLA](https://arxiv.org/abs/2609.12399) 利用了一个很适合推荐场景的条件：从分叉到结束，通常只需要再走几步。

## 1. 同一个父束被选中两次

把 Beam Width 缩到 3。假设这一轮 TopK 选出的父束索引是 `[2, 2, 0]`，三个新 token 分别是 A、B、C。

| 新路径 | 继承的状态 | 下一步读入 |
| --- | --- | --- |
| 0 | 旧路径 2 | A |
| 1 | 旧路径 2 | B |
| 2 | 旧路径 0 | C |

旧路径 1 被剪掉了。新路径 0 和 1 从同一个状态出发。如果两者共用一块可写的状态矩阵，先处理 A 就会改掉 B 的起点。**B 应该看到的是父路径 2 的历史，里面没有 A。**

在 Transformers v5.3.0 中，[Beam Search 循环](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/generation/utils.py#L3052-L3058) 把父束索引传给 [Qwen3.5 的 `reorder_cache`](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L107-L119)。除了普通注意力层的 KV Cache，GDN 还要按同一组索引重排短卷积历史 `conv_states` 和递归矩阵 `recurrent_states`。用 `index_select` 取出两份旧路径 2 的状态很直观，代价是每次分叉都要搬矩阵。

## 2. OneLA 只记录分叉后的变化

看一个 GDN 层的一个头。用 S 表示父路径的状态矩阵，k、v 是当前 token 的键和值，α 和 β 分别控制旧状态的衰减和新信息的写入。按论文的矩阵方向，一步更新可以写成

```text
δ = β · (v − α · S k)
S_new = α · S + δ kᵀ
```

给定父状态，只要保存 `(α, δ, k)` 就能描述这次更新。假设 k 和 δ 都是 128 维，完整矩阵有 16,384 个元素，一条更新记录只有 257 个元素。这里比较的是**单头的一次更新**，共享的初始矩阵仍要保留。

那下一步怎么读状态？对当前的查询或键向量 x，把上式两边右乘 x 就得到

```text
S_new x = α · (S x) + δ · (kᵀ x)
```

先用共享的初始矩阵算出投影，再沿当前路径逐条应用更新，就能得到需要的向量。回到 `[2, 2, 0]` 的例子，前两条路径引用同一段祖先记录，随后分别追加 A 和 B 的更新。分叉时只复制索引，历史记录留在原处。[OneLA 第 3 节](https://arxiv.org/html/2609.12399v1#S3)

这也解释了为什么短 SID 很合适。输出越短，每次需要重放的记录就越少。

## 3. 算子快了多少，模型又快了多少？

[OneLA 第 4 节](https://arxiv.org/html/2609.12399v1#S4) 给了两组容易混淆的数字。

- **GDN 算子**在多组形状上相对 vLLM FullState 的中位加速是 40.5 倍，相对 SGLang FullState 是 42.5 倍。
- **全模型解码前向**用 Qwen3.5-0.8B，含 18 层 GDN 和 6 层普通注意力。4 个请求、Beam Width 256、输入 1K 或 5K、输出 3～7 个 token 时，相对同一解码流程下的 FullState，累计 GPU 前向加速为 1.54～2.46 倍。

第二组数据也不能直接换算成线上请求延迟。评估完整请求时，还得把 prefill、候选打分、TopK 和调度一起计时。

## 4. 路径变长以后怎么办？

OneLA 追加的记录会随解码步数增长，剪枝后也会留下用不到的记录。[StateCake 第 6.4 节，图 10](https://arxiv.org/html/2612.14411v1#S6.SS4) 进一步把多条存活路径共有的历史合并成共享检查点，并回收失去引用的分支。它在宽 Beam 的 GDN 实验中，最低可将峰值状态内存降到完整复制方案的约 17%。放到完整的 Qwen3.5-0.8B 上，普通注意力的 KV Cache 占了大头，整模峰值显存与原生实现接近。

如果在 vLLM-GR 里验证这条路径，我会先保留 `[2, 2, 0]` 这个小用例。让 A 和 B 分别从父路径 2 单独跑一步，再和批量分叉后的 logits 对齐。验证通过后，再把 Beam Width 拉到 128 和 256，分别量状态搬运、GDN 前向和完整请求的耗时。

想继续读实现，可以从 [NVIDIA 的 ReplaySSM 博客](https://developer.nvidia.com/blog/replayssm-rethinking-state-storage-for-faster-hybrid-model-decoding/) 和 [vLLM 的 GDN ReplaySSM 内核](https://docs.vllm.ai/en/latest/api/vllm/model_executor/layers/mamba/ops/gdn_replayssm/) 入手，重点看如何用重放减少矩阵读写。OneLA 在此类思路上进一步利用了同一请求内多条候选共享前缀的特点。
