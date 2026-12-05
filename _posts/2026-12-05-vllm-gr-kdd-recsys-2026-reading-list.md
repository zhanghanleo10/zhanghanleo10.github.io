---
layout: post
title: "KDD 与 RecSys 2026 的 vLLM-GR 相关论文"
description: "从 KDD 与 RecSys 2026 的 13 篇论文出发，梳理 HSTU、长序列、生成式召回和推荐 Agent，并附 5 篇分布式 KV Cache、MoE 与解码延伸阅读。"
date: 2026-12-05
category: "生成式推荐"
tags: [vLLM-GR, KDD, RecSys, HSTU, KV Cache, MoE, Agent]
reading_time: "约 8 分钟"
---

对推荐系统推理来说，长行为历史、候选打分和宽 Beam 解码会把压力放在不同的环节。长历史增加 prefill 计算和 KV Cache 容量，候选打分需要在多个候选之间复用用户历史，宽 Beam 则需要减少对共享前缀的重复读取。沿着这几个问题，我选了 KDD 2026 的 6 篇和 RecSys 2026 的 7 篇论文，再附上 5 篇关于分布式缓存、Qwen MoE 和约束解码的延伸阅读。[vLLM-GR 官方路线图](https://vllm.ai/blog/2026-11-24-vllm-gr-announcement#future-roadmap)

## HSTU、长序列与缓存复用

1. **Bending the Scaling Law Curve in Large-Scale Recommendation Systems**（KDD 2026）。论文提出 ULTRA-HSTU，通过输入序列设计、半局部注意力和分层截断降低长历史建模成本。适合与普通 HSTU 做对照，判断增加历史长度后，开销主要来自 attention 计算、显存占用还是数据搬运。[论文](https://arxiv.org/abs/2602.16986)
2. **WHALE: A Scalable Unified Model for Recommendation with Wukong-HSTU Architecture**（RecSys 2026）。将 Wukong 的非序列特征交互与 HSTU 的行为序列建模结合。设计 HSTU 服务压测时，可以参考它的模型形态，把候选和上下文特征也纳入端到端测试。[论文](https://arxiv.org/abs/2607.17017)
3. **SequenceO1: End-to-End Ultra-Long (100K) Sequence Modeling in Recommendation with Low-Rank Caching**（RecSys 2026）。把超长行为历史压成定长的用户摘要，再结合最近 10K 行为做候选相关建模。摘要可跨候选和请求复用，适合用来比较完整历史 KV 与压缩用户表示的质量、容量和延迟。[论文](https://arxiv.org/abs/2609.08443)
4. **FuXi-Linear: Unleashing the Power of Linear Attention in Long-term Time-aware Sequential Recommendation**（KDD 2026）。用时间感知的线性注意力建模长行为序列，提供了一个衡量计算成本和排序质量的对照架构。[论文](https://arxiv.org/abs/2602.23671) · [代码](https://github.com/USTC-StarTeam/fuxi-linear)
5. **UniPinRec: Unifying Generative Retrieval and Ranking at Pinterest Scale**（RecSys 2026）。共享 Transformer 编码用户历史，再分别做 ANN 召回和交叉注意力排序。它把召回阶段算出的 KV 复用到排序阶段，适合参考如何让 vLLM-GR 的召回和候选打分共享计算。[论文](https://arxiv.org/abs/2606.00422)

## 生成式召回、语义 ID 与约束解码

1. **Vectorizing the Trie: Efficient Constrained Decoding for LLM-based Generative Retrieval on Accelerators**（KDD 2026）。STATIC 将目录前缀树转换成稀疏转移表，在加速器上批量计算合法的下一跳。可以固定模型、目录和 Beam 配置，与现有目录约束实现比较尾延迟、吞吐和显存占用。[论文](https://arxiv.org/abs/2602.22647) · [代码](https://github.com/youtube/static-constraint-decoding)
2. **FORGE: Forming Semantic Identifiers for Generative Retrieval in Industrial Datasets**（KDD 2026）。提供工业数据上的语义 ID 构建基准。适合在修改推理后端之前固定召回质量基线，比较不同编码方式对召回和目录覆盖的影响。[论文](https://doi.org/10.1145/3770855.3817477) · [代码](https://github.com/selous123/al_sid)
3. **A Unified Model for Personalization: Language-Steerable Generative Recommendation, Search, and User Understanding**（KDD 2026）。NEO 将自然语言和商品语义 ID 放到同一个模型里，提供了一个可用语言指令控制生成式召回的模型方案。[论文](https://doi.org/10.1145/3770855.3817955) · [代码](https://github.com/denadai2/NEO-Language-Steerable-LLM-Semantic-IDs)
4. **Stochastic Primal-Dual Decoding for Multiobjective Generative Recommender Systems**（KDD 2026）。根据列表生成进度动态调整相关性、新颖性等目标的权重。适合研究如何在推理阶段实现列表级多目标控制。[论文](https://arxiv.org/abs/2607.19357)

## 推荐 Agent 与评测

1. **Personalized Recommendation Tool Learning via Autonomous Language Agents**（RecSys 2026）。PRTA 让 LLM 规划并选择推荐工具，由相应的推荐模型处理候选。可参考这种分工，将生成式召回、向量检索和候选打分接成可独立评估的工具。[论文](https://arxiv.org/abs/2607.19739)
2. **τ-Rec: A Verifiable Benchmark for Agentic Recommender Systems**（RecSys 2026）。用可程序验证的目录条件评估多轮推荐，并用 `pass^k` 检查同一任务反复运行的稳定性。适合检验 Agent 能否持续遵守预算、品牌等条件。[论文](https://arxiv.org/abs/2606.10156) · [代码与数据](https://github.com/nbharaths/tau-rec)
3. **Melo: A Production LLM-Powered Music Recommendation Agent**（RecSys 2026）。网易云音乐的线上推荐 Agent，将工具调用、结果检查和失败恢复做成明确的状态节点。适合参考工具超时、召回为空或候选不合条件时的处理流程。[论文](https://arxiv.org/abs/2607.23718)
4. **Who Are We Recommending To? Recommender Systems in the Agentic Web**（RecSys 2026，观点论文）。讨论当用户把筛选或决策委托给 Agent 时，推荐接口和评价标准会如何变化。对推荐服务的一个具体启发是，候选结果需要带上可供下游核验的属性和约束信息。[论文](https://arxiv.org/abs/2609.11945)

## 延伸阅读

1. **Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot**（FAST 2025）。围绕分布式 KV Cache 池、缓存感知调度和 Prefill/Decode 分离展开。可以用它设计两组实验，分别测同一请求的 KV 交接，以及后续请求命中远端缓存的收益。[论文](https://www.usenix.org/conference/fast25/presentation/qin)
2. **CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving**（SIGCOMM 2024）。通过压缩与流式加载缩短远端 KV 的读取时间。适合在长历史场景比较直接搬运、压缩后传输和本地重算的成本。[论文](https://doi.org/10.1145/3651890.3672274)
3. **Qwen3 Technical Report**（2025 年技术报告）。介绍 Qwen3 的稠密与 MoE 模型。以 Qwen3-30B-A3B 为服务基线时，可以配合模型配置估算 KV 容量，并分别测量 attention 和专家并行的开销。[技术报告](https://arxiv.org/abs/2505.09388) · [模型配置](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json)
4. **Optimize the Cob, Then the Kernel: Optimizing Beam Search for Generative Recommendation Inference**（2026 年预印本）。针对长输入、宽 Beam、短输出的推荐负载，用树形注意力和运行时优化减少共享前缀 KV 的重复访问。适合和 vLLM-GR 的 BeamAttn 做对照。[预印本](https://arxiv.org/abs/2611.23339)
5. **RoutingTrie: Metadata Routing for Constrained Generative Retrieval**（2026 年预印本）。在 Beam 选择前使用元数据约束剪枝。对于地区、品牌等随请求变化的条件，可以和召回后过滤比较候选不足率、Recall@K 和端到端延迟。[预印本](https://arxiv.org/abs/2611.11016)
