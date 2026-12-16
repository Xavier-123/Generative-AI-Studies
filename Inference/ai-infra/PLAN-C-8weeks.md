# 方案 C · 八周底座强化计划

> 目标：把「给一个 workload，算出瓶颈在哪、把它改快、拿数据证明」这件事练成本能。
> 前 4 周补底座与硬技能，后 4 周进入系统层。第 8 周收口成一个能用数据说话的小项目。
> 节奏假设：每周 10-12 小时（工作日 1h + 周末 4-5h）。时间紧可以拉长到 12 周，不要压缩内容。

---

## 环境基线（已核实，2026-12-15）

| 项 | 实际情况 |
| --- | --- |
| GPU | RTX 5060，sm_120（Blackwell 消费卡），8.5 GB 显存 |
| CUDA | 13.2，nvcc 在 `E:\LenovoSoftstore\Install\NVIDIA GPU Computing Toolkit\CUDA\v13.2` |
| C++ 编译器 | MSVC 14.51（VS 18 Community），`vcvars64.bat` 在 `VC\Auxiliary\Build\` |
| Python 环境 | `swift`（torch 2.13.0+cu132，CUDA 可用）✅ / `llm`（2.11.0+cu128）✅ |
| 禁用环境 | `triton`（CPU 版 torch，跑不了 GPU）❌ |
| Profiling | Nsight Compute 2026.1、Nsight Systems 2024.6.2 / 2025.6.3 已装，nsys 未进 PATH |
| 不可用 | MinGW/g++ 无；WSL 被本机安全策略拉黑（不影响，MSVC + nvcc 足够） |

**开工前一次性准备（第 0 天，约 1 小时）**

1. 确认 `swift` 环境能跑 GPU：`conda run -n swift python -c "import torch;print(torch.cuda.get_device_name(0))"`
2. 跑通一次 MSVC 编译：开 `x64 Native Tools Command Prompt for VS`，`cl /EHsc hello.cpp`
3. 跑通一次 nvcc 编译：`nvcc -o vecadd vecadd.cu`（vector add 即可，只为验证工具链）
4. 把 nsys 加进 PATH（`C:\Program Files\NVIDIA Corporation\Nsight Systems 2025.6.3\`）
5. 新建目录约定：`ai-infra/plan-c/wN-<主题>/`，每周一个子目录，代码和笔记都放里面

---

## 第 1 周 · PyTorch 到源码级

**为什么第一周就啃这个**：JD 里 Python 占 50%、PyTorch 14%，但要求不是「会调 API」而是理解 Autograd、dispatcher、CUDA stream、张量生命周期。这是后面所有优化动作的地基。

**要搞懂的东西**

- Autograd 机制：计算图怎么建、`backward()` 怎么沿图回传、`retain_graph` 什么时候必须开
- 张量生命周期与显存：为什么 `del x` 之后显存不一定释放、`torch.cuda.empty_cache()` 到底做什么
- CUDA stream 语义：默认流 vs 独立流、`synchronize()` 的代价、异步执行为什么会让计时不准
- Dispatcher 概念：`torch.add` 是怎么路由到 CPU/CUDA/自定义算子的（知道有这层就够，不用读全）
- `torch.compile` 做什么、图断裂（graph break）什么时候发生

**动手**

- 写一个脚本，演示同一个 kernel 在「同步计时」和「用 CUDA event 计时」下差多少 —— 这是性能测量第一课
- 用 `torch.cuda.memory_allocated()` + `memory_reserved()` 观察显存随 batch/seq 的变化曲线
- 跑一次 `torch.profiler`，导出 chrome trace，在浏览器里看时间线长什么样

**验收**：能口头讲清「一个 tensor 从创建到释放经历了什么」，并解释为什么 naive 的 `time.time()` 计时 GPU 任务是错的。

**素材**：本地 `llm-inference-book-main` 第 2 章（Transformer 推理的计算与存储分析）、第 3 章（GPU 硬件体系与推理性能建模）。

---

## 第 2 周 · C++ 基础（配合 MSVC）

**为什么放在这**：C++/CUDA 是 AI Infra 与传统后端的分界线。你从零起步，这周只求「能读懂、能改、能写小工具」，不求精通。

**要搞懂的东西**

- 指针与引用、栈 vs 堆、RAII（为什么 C++ 不需要 GC）
- `std::vector` 的连续内存保证、`std::unique_ptr` / `shared_ptr` 的所有权语义
- 引用捕获与值捕获、move 语义（知道什么时候发生拷贝就行）
- 编译链接流程：`.cpp → .obj → .exe`，头文件与符号、为什么会有 ODR 冲突
- 一个 CUDA 扩展的最小结构：`__global__` kernel + host 调用 + `<<<grid, block>>>` 语法

**动手**

- 用 MSVC 写一个 LRU Cache（`unordered_map` + 双向链表），编译并跑通单元测试 —— 这个数据结构在 vLLM 的 prefix cache / KV block 管理里到处是
- 写第一个 CUDA 程序：vector add，然后用 `cudaMalloc`/`cudaMemcpy` 手动管显存，跑通即可
- 读你 `operator-development/demo1_vector_add.py` 里那个 vector add，对照着看它比手写 CUDA 省了什么

**验收**：能独立用 MSVC 编译一个多文件 C++ 小工程，能解释 LRU Cache 的 `get`/`put` 复杂度。

---

## 第 3 周 · 显存与带宽手算（最关键的一周）

**为什么这周最关键**：这是唯一不依赖硬件配置、在任何环境下都能练的硬技能，也是面试最常见的开场题。8GB 显存练不了 FP8/PD 分离，但手算能力不受任何限制。

**要搞懂的东西**

- Roofline 模型：算力上限、带宽上限、算术强度（arithmetic intensity）、一个 kernel 到底是 compute-bound 还是 memory-bound
- 显存四件套：权重、梯度、优化器状态、激活值，各占多少、怎么算
- KV Cache 显存公式：`2 × layers × kv_heads × head_dim × seq_len × batch × bytes_per_elem`，能当场推导 GQA 相比 MHA 省多少
- Prefill vs Decode 的本质差异：prefill 是 compute-bound，decode 是 memory-bound —— 这解释了为什么两者要分离部署
- 权重读取量：decode 阶段每出一个 token 要读多少字节权重，以及它如何决定理论 TPOT

**动手**

- 写一个 `estimator.py`：输入模型名（Qwen2.5-1.5B / Llama-3-8B 等）+ batch + seq_len + dtype，输出权重显存、KV Cache 显存、激活显存、decode 单步理论耗时
- 拿 `swift` 环境跑一个真实小模型，用 `torch.cuda.max_memory_allocated()` 验证你的估算，误差控制在 15% 以内
- 算一遍：Qwen2.5-7B（GQA）在 4K 上下文、batch 32、BF16 下 KV Cache 占多少 GB —— 8.5GB 的卡装得下吗

**验收**：给一个没见过的模型配置，2 分钟内算出它的 KV Cache 显存，并判断 decode 阶段是算力受限还是访存受限。

**素材**：本地知识库 `4. 推理优化篇.md` 的量化与 KV Cache 章节。

---

## 第 4 周 · Nsight 性能归因

**为什么放第 4 周**：前 3 周的估算需要用工具验证，这周把「估」和「测」接上。

**要搞懂的东西**

- Nsight Systems（nsys）：看时间线 —— kernel launch gap、CPU 侧阻塞、通信与计算是否重叠、空闲时间在哪
- Nsight Compute（ncu）：看单个 kernel —— achieved occupancy、memory bandwidth utilization、tensor core utilization、roofline 位置
- `torch.profiler` 的定位：与 nsys 的分工、什么时候用哪个
- 关键指标的解读：为什么 occupancy 高不等于快、为什么 bandwidth  utilization 比 FLOPS 更能说明问题

**动手**

- 拿你现成的 `attn_opt_and_chunked_prefill.py` 做第一次真实归因：naive attention vs SDPA/FlashAttention，nsys 抓时间线，ncu 抓 attention kernel，对比两者的 HBM 读写量和 latency
- 给 `profiler-torch.py` 里的 nvtx 标记做一次调整，让 prefill/decode 两个阶段在时间线上能一眼分开
- 写一份归因笔记：这个 workload 的瓶颈在哪个 kernel、证据是什么、换什么能变快

**验收**：能指着 nsys 时间线说清「这一段是 kernel launch 开销、这一段是 HBM 带宽打满」，并给出对应的 ncu 数字。

**素材**：`llm-inference-book-main` 第 19 章（基准测试与性能评估）。

---

## 第 5 周 · Attention 变体与 KV Cache

**要搞懂的东西**

- MHA / GQA / MQA / MLA 的结构差异与 KV 显存推导，各自的 tradeoff
- FlashAttention 的三个关键词：Tiling、Online Softmax、Kernel Fusion —— 重点是它为什么能省 HBM 读写，以及它**没有**改变什么（数学等价）
- FlashDecoding：decode 阶段 seq_len=1 时怎么引入并行度
- PagedAttention：block table 怎么映射逻辑块到物理块、为什么能消除显存碎片

**动手**

- 写一个分块 online softmax 的纯 PyTorch 实现，验证它和 `F.softmax` 数值一致（这是理解 FlashAttention 的最快路径）
- 读 vLLM 的 `block_manager` 相关代码，画一张 block table 的示意图
- 跑通你 `vllm-demo/Level 6 - 自定义核心算子与缓存机制.py`，这次要能解释它注册的自定义算子解决了什么问题

**验收**：能推导 GQA 相比 MHA 的 KV 显存节省比例，能讲清 PagedAttention 解决了哪两类显存浪费。

---

## 第 6 周 · 调度与批处理

**要搞懂的东西**

- Continuous batching：为什么静态 batching 在 LLM 上会浪费、迭代级调度怎么工作
- Chunked prefill：把长 prompt 切块与 decode 混跑，代价和收益分别是什么（你已有脚本，重点补理论）
- 调度指标：TTFT（首 token 延迟）、TPOT（每 token 延迟）、吞吐三者的取舍
- 约束解码（structured output）：为什么 Agent 场景要求 100% 合法 JSON，SGLang 的做法

**动手**

- 读 vLLM scheduler 的主循环，画出请求从 pending → running → finished 的状态机
- 用你现有的 chunked prefill 脚本，扫一遍 chunk size，看 TTFT 和 TPOT 怎么变，出一张对比表
- 写一个最小调度模拟器（纯 Python 即可）：给定请求长度分布，比较 static batching 和 continuous batching 的 GPU 利用率

**验收**：能解释「为什么 chunk size 调大 TTFT 变好但 TPOT 变差」，并用自己跑的数据支撑。

---

## 第 7 周 · 并行与通信（纸上 + 小规模实证）

**说明**：单卡 8GB 跑不了真正的多卡并行，这周以手算建模为主，能用 `torch.distributed` 起 2 个本地进程验证通信量就够了。

**要搞懂的东西**

- 六种并行各切什么：DP（数据）、TP（层内矩阵）、PP（层间）、SP（序列/激活）、CP（上下文）、EP（专家）
- 每种并行的通信模式与通信量：TP 为什么要 AllReduce、EP 为什么要 All-to-All、PP 的 1F1B 气泡率
- 集合通信基础：AllReduce / AllGather / ReduceScatter / All-to-All 各传多少字节
- 计算与通信重叠：async NCCL、stream 怎么排
- ZeRO 三个 stage 各分片什么、显存节省与通信代价的 tradeoff

**动手**

- 用 `torch.distributed` + gloo backend 起 2 个本地进程，跑一次 AllReduce，测通信量
- 写一个显存估算表：7B / 70B 在 DDP、ZeRO-2、ZeRO-3、TP=8 下各占多少显存
- 手算：TP=8 训练 70B，一层 Linear 的 AllReduce 通信量是多少 MB

**验收**：给一个模型规模 + 卡数 + 卡显存，能判断该用哪种并行组合，并说明通信瓶颈在哪。

**素材**：本地知识库 `4. 推理优化篇.md` 的分布式优化表格。

---

## 第 8 周 · 收口：一个能用数据说话的项目

**为什么必须有这一步**：JD 里最硬的一条判据是「你把推理成本实际压降了多少」。前 7 周都是练习，这周要产出一个能写进简历的东西。

**选题（三选一，按第 4-6 周哪周最顺手来定）**

1. **KV Cache 量化实测**：给 Qwen2.5-1.5B 试 FP8 / INT8 KV Cache，测显存占用、吞吐、困惑度三者的 tradeoff，出帕累托图
2. **Chunked prefill 调优**：扫 chunk size，找到给定负载下 TTFT/TPOT 的最优配比，给出归因
3. **自定义算子替换**：找一个能融合的算子序列（RMSNorm+RoPE 或 SwiGLU），用 Triton 写融合版，测加速比

**交付物**

- 一个可复现的脚本（固定随机种子、写清环境版本）
- 一份归因报告：瓶颈是什么、证据（nsys/ncu 截图或数字）、改动前后对比、为什么有效
- 一句话简历版：「在 X 模型上做 Y 优化，吞吐提升 Z%，显存下降 W%，瓶颈定位到某某 kernel」

**验收标准**：报告里的每个数字都能用脚本重跑出来。

---

## 每周固定动作

- 读完对应章节后，在 `wN-<主题>/notes.md` 里写 5-10 行自己的话（不复制原文）
- 每周日花 20 分钟回顾：这周哪条「必备」从 ①没听过 变成了 ③能讲清原理
- 代码全部提交到 git，哪怕只是一个脚本

## 优先级提醒

如果时间被压缩，按这个顺序砍：**第 7 周可以只做手算不写代码** → **第 2 周 C++ 减到只做 LRU Cache** → **第 6 周只读源码不做模拟器**。
**绝对不要砍的是第 3 周（手算）和第 4 周（归因）** —— 这两周是整个方案 C 的核心，也是唯一不依赖硬件条件的硬技能。

## 关于转 A 还是 B

走完这 8 周再决定。判断依据：第 5-6 周如果觉得 KV Cache 和调度很有意思、读 vLLM 源码不痛苦 → 转 A（推理线做深）；如果第 7 周的并行通信更对你的胃口、想直接反哺 post-training 主业 → 转 B（训练线 + RL Infra）。
