# 底座与算子学习路线（方案 C）

> 目标：把「给一个 workload，算出瓶颈在哪、把它改快、拿数据证明」这件事练成本能。
> 前 4 周补底座与硬技能（其中插入一个 CUDA 算子专题周），后 4 周进入系统层。第 8 周收口成一个能用数据说话的小项目。
> 节奏假设：每周 10-12 小时（工作日 1h + 周末 4-5h）。时间紧可以拉长到 12 周，不要压缩内容。
> 编号约定：插入周记作「第 2.5 周」，其余周编号保持不变（第 3-8 周内容与原计划一致），实际日历周数 = 9。
>
> **四个专项（2026-12-22 更新，独立于 9 周主线）**：主线走完后按需挑着做，都不是主线的前置。
> - 专项 A · vLLM 适配 Yuan2.0-2B —— 价值最高，但有硬阻碍，做之前先读「阻碍」一节
> - 专项 B · FlashAttention 源码级优化 —— 在你的 sm_120 上可行，且官方有 sm120 专用 kernel
> - 专项 C · CUDA kernel 级优化实战 —— 纯写 kernel，环境风险最低，目标定为「能写能调优」
> - 专项 D · Triton 算子开发 —— **本次新增**，从零到能写融合算子；和第 8 周选题 3 直接连通
>
> **C 和 D 怎么选**：两条都是算子线，深度不同。C 是「手写 CUDA，掌控到指令级」，D 是「用 Python 写 kernel，产出快、和 PyTorch 生态无缝衔接」。**如果你想快速拿到能写进简历的算子成果，先做 D；如果你想真的懂 GPU 到底怎么跑，才做 C。** 详见文末「四个专项怎么排」。

---

## 环境基线（已核实，2026-12-15）

| 项 | 实际情况 |
| --- | --- |
| GPU | RTX 5060 **Laptop** GPU，sm_120（cc 12.0），**7.96 GB** 显存，**26 个 SM**，驱动 610.88 |
| 显存/SMEM 实测 | 每 block 默认 SMEM **48 KB**（`shared_memory_per_block`），每 SM **100 KB**（`shared_memory_per_multiprocessor`）→ 想用满 100 KB 必须开 `cudaFuncSetAttribute` 的 opt-in；每 SM 65536 寄存器、1536 线程上限；**L2 32 MB**（很大，tile 策略要重新想） |
| CUDA | 13.2，nvcc 在 `E:\LenovoSoftstore\Install\NVIDIA GPU Computing Toolkit\CUDA\v13.2`；头文件含 `mma.h` / `cuda_bf16.h` / `cuda_fp8.h` / `cooperative_groups` |
| C++ 编译器 | MSVC 14.51（VS 18 Community），`vcvars64.bat` 在 `VC\Auxiliary\Build\` |
| Python 环境 | `swift`（torch 2.13.0+cu132，CUDA 可用）✅ / `llm`（2.11.0+cu128）✅ |
| 禁用环境 | `triton`（CPU 版 torch，跑不了 GPU）❌ 注意：这是 conda **环境名**，和 Triton 算子库无关，别搞混 |
| Triton 算子库 | `swift` 环境**未安装**（2026-12-22 复核仍为 `ModuleNotFoundError`）。官方 Triton 不发 Windows wheel，需装 `triton-windows`（仓库已迁到 `triton-lang/triton-windows`，PyPI 包名不变）。**版本必须精确配对**：torch 2.13 → **Triton 3.7**（官方兼容表：2.10/2.11→3.6，2.12/2.13→3.7，2.14→3.8，2.15→3.9；torch 2.13 release notes 里 pin 的就是 3.7.1）。Blackwell sm_120 要求 Triton ≥3.3 + PyTorch ≥2.7 + CUDA ≥12.8 —— 全部满足 ✅ |
| Profiling | Nsight Compute 2026.1、Nsight Systems 2024.6.2 / 2025.6.3 已装，nsys 未进 PATH |
| 不可用 | MinGW/g++ 无；WSL 被本机安全策略拉黑（不影响，MSVC + nvcc 足够） |
| Docker | 已装 Docker 29.10.1，但**守护进程当前未运行**（`dockerDesktopLinuxEngine` 管道连不上）；WSL 又被拉黑，所以「用容器绕开 Windows 限制」这条路暂时是断的 |
| 显存实测 | `nvidia-smi` 报 RTX 5060 **Laptop** GPU，8151 MiB，驱动 610.88 —— 计划里写的「8.5 GB」按 8 GB 规划更安全 |

**开工前一次性准备（第 0 天，约 1 小时）**

1. 确认 `swift` 环境能跑 GPU：`conda run -n swift python -c "import torch;print(torch.cuda.get_device_name(0))"`
2. 跑通一次 MSVC 编译：开 `x64 Native Tools Command Prompt for VS`，`cl /EHsc hello.cpp`
3. 跑通一次 nvcc 编译：`nvcc -o vecadd vecadd.cu`（vector add 即可，只为验证工具链）
4. 把 nsys 加进 PATH（`C:\Program Files\NVIDIA Corporation\Nsight Systems 2025.6.3\`）
5. 新建目录约定：`ai-infra/plan-c/wN-<主题>/`，每周一个子目录，代码和笔记都放里面；插入周用 `w2.5-cuda-kernels/`；专项 D 用 `plan-c/d-triton/`
6. 往 `swift` 装 Triton（**版本别装错，装错会 ABI 不匹配报 undefined symbol**）：
   ```bash
   conda run -n swift pip uninstall -y triton
   conda run -n swift pip install "triton-windows>=3.7,<3.8"
   ```
   装完必须立刻验证，别等到专项 D 才发现装不上：
   ```bash
   conda run -n swift python -c "import torch,triton;print(torch.__version__,triton.__version__)"
   conda run -n swift python -c "import triton,torch,triton.language as tl
   @triton.jit
   def add_k(x_ptr,y_ptr,o_ptr,n,BLOCK:tl.constexpr):
       pid=tl.program_id(0); offs=pid*BLOCK+tl.arange(0,BLOCK); m=offs<n
       tl.store(o_ptr+offs,tl.load(x_ptr+offs,mask=m)+tl.load(y_ptr+offs,mask=m),mask=m)
   x=torch.randn(4096,device='cuda');y=torch.randn(4096,device='cuda');o=torch.empty_like(x)
   add_k[(4,)](x,y,o,4096,BLOCK=1024)
   print('triton ok', torch.allclose(o,x+y))"
   ```
   **Windows 上 Triton 的已知坑（按踩坑概率排序）**：
   - `ImportError: DLL load failed while importing libtriton` → vcredist 太旧，装最新 VC++ Redistributable 2015-2022，或 `conda install -c conda-forge vc14_runtime`
   - 别把测试脚本命名成 `triton.py`，也别在当前目录建 `triton/` 文件夹 —— Python 会把它当包，报 `'triton' is not a package`
   - `torch.compile` 报 `[WinError 206] 文件名过长` → 启用 Windows 长路径（post26 之后的 wheel 已修，但你可能装到更早的）
   - 换过 Python / Triton / CUDA 版本后，删掉 `C:\Users\Xavier\.triton\cache\` 和 `%LOCALAPPDATA%\Temp\torchinductor_Xavier\` 再跑
   - wheel 自带 ptxas（3.3-3.7 捆绑 CUDA 12.8 工具链，3.8-3.9 是 12.9）。**torch 2.13 的 cu13 二进制已不再自带 ptxas**，所以别指望系统 CUDA 13.2 能兜底 —— 让 wheel 用自带的工具链，**不要**用 `CUDA_PATH` 强行覆盖成 13.2
   - `No module named 'triton.ops'` → 是别的包太旧（多半是 bitsandbytes），升级那个包，不要降 Triton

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

## 第 2 周 · C++ 基础

**为什么放在这**：C++/CUDA 是 AI Infra 与传统后端的分界线。你从零起步，这周只求「能读懂、能改、能写小工具」，不求精通。

**要搞懂的东西**

- 指针与引用、栈 vs 堆、RAII（为什么 C++ 不需要 GC）
- `std::vector` 的连续内存保证、`std::unique_ptr` / `shared_ptr` 的所有权语义
- 引用捕获与值捕获、move 语义（知道什么时候发生拷贝就行）
- 编译链接流程：`.cpp → .obj → .exe`，头文件与符号、为什么会有 ODR 冲突
- 一个 CUDA 扩展的最小结构：`__global__` kernel + host 调用 + `<<<grid, block>>>` 语法

**动手**

- 用 MSVC 写一个 LRU Cache（`unordered_map` + 双向链表），编译并跑通单元测试 —— 这个数据结构在 vLLM 的 prefix cache / KV block 管理里到处是
- 写第一个 CUDA 程序：vector add，然后用 `cudaMalloc`/`cudaMemcpy` 手动管显存，跑通即可（这周只求跑通，性能优化是第 2.5 周的事）
- 读你 `operator-development/demo1_vector_add.py` 里那个 vector add，对照着看它比手写 CUDA 省了什么

**验收**：能独立用 MSVC 编译一个多文件 C++ 小工程，能解释 LRU Cache 的 `get`/`put` 复杂度。

---

## 第 3 周 · CUDA 算子专题

**为什么插这一周**：原计划里 CUDA 到「跑通 vector add」就停了，后面第 3 周的 roofline 手算只能停在纸面 —— 你会算「这个 kernel 该有多少带宽」，但没见过真实数字长什么样。第 4 周的 ncu 归因也只能对着别人的 kernel 看。这一周把「写 kernel → 测 → 改快 → 再测」这个循环亲手跑三遍，让第 3、4 周有自己写的东西可以对照。

**前置**：第 2 周的 vector add 已跑通，`cudaMalloc`/`cudaMemcpy` 用过，MSVC + nvcc 工具链能编译。

**要搞懂的东西**

- 线程层级：thread → warp（32 线程，SM 的最小调度单位）→ block → grid；为什么 block size 不是越大越好
- 显存层级：register → shared memory → L1/L2 → HBM，各自的延迟与带宽量级差多少倍
- 访存合并（coalescing）：为什么连续访问快、`float4` 向量化在做什么
- shared memory 的 bank 与 bank conflict，padding 怎么消掉它
- warp 级原语：`__shfl_down_sync` 做归约、为什么 warp 内归约不需要 shared memory
- 同步语义：`__syncthreads()` 的代价、为什么 Volta 之后不能再依赖 warp 内隐式同步
- 计时方法：CUDA event、warmup、多次取中位数 —— 承接第 1 周的「为什么 `time.time()` 计时 GPU 是错的」
- Roofline 落地：算术强度怎么算、ncu 报告里看哪几个数字能判断 compute-bound 还是 memory-bound

**动手**

三个算子，每个都做 **naive → 优化 → ncu 对比**，产出「改了什么、快了多少、瓶颈从哪换到了哪」：

1. **Reduce（求和）** —— 理解归约与并行度
   - v0：每个线程 `atomicAdd` 到全局变量
   - v1：block 内 shared memory 树形归约
   - v2：warp 内 `__shfl_down_sync` + 每 warp 写一个值到 shared，最后一个 warp 收尾
   - v3：grid-stride loop + `float4` 向量化读，让一个 block 处理多段数据
   - 对比四版的有效带宽（GB/s），跟 `torch.sum` 比一比差多少

2. **Softmax（按行）** —— 理解 memory-bound 算子怎么优化
   - v0：三趟（求 max → exp → 求和 → 归一化），中间结果全写回 HBM
   - v1：一趟 online softmax，中间量留在寄存器/shared
   - 验证与 `torch.softmax` 数值一致（相对误差 < 1e-5）
   - 关键观察：softmax 的优化空间在读写次数而不在算力

3. **Tiled GEMM** —— 理解 compute-bound 算子与数据复用
   - v0：每个线程算一个输出元素，直接读全局内存
   - v1：shared memory tiling，分块加载 A/B 到 shared 复用
   - v2：寄存器 tiling，一个线程算 4×4 小块
   - v3：padding 消 bank conflict + `float4` 向量化加载
   - 拿 ncu 的 `dram__throughput` 和 `sm__throughput` 看它被什么限制，和 cuBLAS（`torch.matmul`）差几倍

**如果有余力（可选）**：用 `torch.utils.cpp_extension` + pybind11 把 reduce kernel 包成一个 PyTorch 算子，在 Python 里 `torch.ops` 调起来 —— 这一步打通「CUDA 代码 → PyTorch 算子」的链路，第 1 周学的 dispatcher 这时才真正见到实物。

**验收**

- 能说出「reduce 从 atomic 版到 shuffle 版快了多少倍、瓶颈从哪换到了哪」
- 能对着 ncu 报告指出 tiled GEMM 的 shared memory 复用是否生效（看 global load 次数和 `l1tex` 相关指标）
- 三个算子都能用 CUDA event 正确计时，且每个版本都有前后对比数字

**素材**：`operator-development/` 下已有脚本；NVIDIA《CUDA C++ Programming Guide》的 Warp Shuffle 与 Shared Memory 两节；第 3 周的 roofline 公式（这周先预习，下周手算时用上）。

---

## 第 4 周 · 显存与带宽手算

**为什么这周最关键**：这是唯一不依赖硬件配置、在任何环境下都能练的硬技能，也是面试最常见的开场题。8GB 显存练不了 FP8/PD 分离，但手算能力不受任何限制。第 2.5 周写过的三个 kernel 现在是手算的验证靶子 —— 你算出来的理论带宽，拿 ncu 实测数字对一下，差多少、为什么差。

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
- 拿第 2.5 周的 tiled GEMM 做一次「手算 vs 实测」对账：用 roofline 公式算它的算术强度和理论上限，再和 ncu 实测的 `sm__throughput` / `dram__throughput` 对比，解释差距来源（occupancy 未打满？tile 不够大？访存未合并？）

**验收**：给一个没见过的模型配置，2 分钟内算出它的 KV Cache 显存，并判断 decode 阶段是算力受限还是访存受限。

**素材**：本地知识库 `4. 推理优化篇.md` 的量化与 KV Cache 章节。

---

## 第 5 周 · Nsight 性能归因

**为什么放第 4 周**：前 3 周的估算需要用工具验证，这周把「估」和「测」接上。

**要搞懂的东西**

- Nsight Systems（nsys）：看时间线 —— kernel launch gap、CPU 侧阻塞、通信与计算是否重叠、空闲时间在哪
- Nsight Compute（ncu）：看单个 kernel —— achieved occupancy、memory bandwidth utilization、tensor core utilization、roofline 位置
- `torch.profiler` 的定位：与 nsys 的分工、什么时候用哪个
- 关键指标的解读：为什么 occupancy 高不等于快、为什么 bandwidth  utilization 比 FLOPS 更能说明问题

**动手**

- 拿你现成的 `attn_opt_and_chunked_prefill.py` 做第一次真实归因：naive attention vs SDPA/FlashAttention，nsys 抓时间线，ncu 抓 attention kernel，对比两者的 HBM 读写量和 latency
- 给 `profiler-torch.py` 里的 nvtx 标记做一次调整，让 prefill/decode 两个阶段在时间线上能一眼分开
- 拿第 2.5 周的 reduce 或 softmax kernel 再抓一次 ncu：这次不看「有多快」，而是练习读指标 —— achieved occupancy 为什么不到 100%、`dram__throughput` 离峰值差多少、roofline 图上这个 kernel 落在哪个区
- 写一份归因笔记：这个 workload 的瓶颈在哪个 kernel、证据是什么、换什么能变快

**验收**：能指着 nsys 时间线说清「这一段是 kernel launch 开销、这一段是 HBM 带宽打满」，并给出对应的 ncu 数字。

**素材**：`llm-inference-book-main` 第 19 章（基准测试与性能评估）。

---

## 第 6 周 · Attention 变体与 KV Cache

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

## 第 7 周 · 调度与批处理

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

## 第 8 周 · 并行与通信（纸上 + 小规模实证）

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

## 第 9 周 · 收口：一个能用数据说话的项目

**为什么必须有这一步**：JD 里最硬的一条判据是「你把推理成本实际压降了多少」。前 7 周都是练习，这周要产出一个能写进简历的东西。

**选题（三选一，按第 4-6 周哪周最顺手来定）**

1. **KV Cache 量化实测**：给 Qwen2.5-1.5B 试 FP8 / INT8 KV Cache，测显存占用、吞吐、困惑度三者的 tradeoff，出帕累托图
2. **Chunked prefill 调优**：扫 chunk size，找到给定负载下 TTFT/TPOT 的最优配比，给出归因
3. **自定义算子替换**：找一个能融合的算子序列（RMSNorm+RoPE 或 SwiGLU），用 Triton 写融合版，测加速比 —— 第 2.5 周已经把「写 kernel → 测 → 改快」这套动作练过一遍，这里只是换成 Triton 语法。**前提：第 0 天已装好 Triton 3.7（注意版本配对，别装 3.9）**。如果专项 D 已经做完，这个选题基本是白送 —— 换个算子练手即可。

**交付物**

- 一个可复现的脚本（固定随机种子、写清环境版本）
- 一份归因报告：瓶颈是什么、证据（nsys/ncu 截图或数字）、改动前后对比、为什么有效
- 「在 X 模型上做 Y 优化，吞吐提升 Z%，显存下降 W%，瓶颈定位到某某 kernel」

**验收标准**：报告里的每个数字都能用脚本重跑出来。

---

## 每周固定动作

- 读完对应章节后，在 `wN-<主题>/notes.md` 里写 5-10 行自己的话（不复制原文）
- 每周日花 20 分钟回顾：这周哪条「必备」从 ①没听过 变成了 ③能讲清原理
- 代码全部提交到 git，哪怕只是一个脚本

## 优先级提醒

如果时间被压缩，按这个顺序砍：**第 7 周可以只做手算不写代码** → **第 2.5 周砍到只做 reduce 一个算子**（保留 v0→v2 的对比即可，GEMM 推到第 8 周选题里当练手）→ **第 2 周 C++ 减到只做 LRU Cache** → **第 6 周只读源码不做模拟器**。
**绝对不要砍的是第 3 周（手算）和第 4 周（归因）** —— 这两周是整个方案 C 的核心，也是唯一不依赖硬件条件的硬技能。第 2.5 周是这两周的「弹药库」，全砍掉会让它们退化成纯纸面，所以最低限度也要保留 reduce 那一条。

**两个专项的取舍**：如果主线走完只剩有限时间，**优先专项 B（FlashAttention）** —— 它在你机器上确定可行、交付物明确（加速比 + ncu 归因），和第 2.5 周、第 3、4 周的技能直接连得上。专项 A（Yuan）的价值更高（LFA 状态设计是稀缺经验），但环境风险大得多，可能卡在 vLLM Windows 编译上好几天都出不来成果。

> 注：**2026-12-22 更新** —— 新增专项 D（Triton）后，取舍建议已改。**只做一个的话现在推荐 D 而不是 C/B**，因为 D 是读 vLLM/FA 源码的前置、产出最快、且和你 post-training 主业能接上。完整对比见文末「四个专项怎么排」。

## 关于转 A 还是 B

走完这 9 周再决定。判断依据：第 2.5 周写 kernel 是不是痛苦、第 5-6 周如果觉得 KV Cache 和调度很有意思、读 vLLM 源码不痛苦 → 转 A（推理线做深）；如果第 7 周的并行通信更对你的胃口、想直接反哺 post-training 主业 → 转 B（训练线 + RL Infra）。

---

# 专项 A · vLLM 适配 Yuan2.0-2B

> 独立于 9 周主线。做完的标志：你的 vLLM 里能 `YuanForCausalLM` 直接加载 Yuan2-2B-Mars-hf，输出和 HF 逐 token 一致，且有吞吐对比数字。
> 预计投入：2-3 周（其中环境折腾可能占掉一半）。

## 先看清阻碍（这决定你走哪条路，别跳过）

已核实的事实：

| 项 | 实际情况 |
| --- | --- |
| 模型 | `Yuan2-2B-Mars-hf`（ModelScope `IEITYuan/Yuan2-2B-Mars-hf`），4.7 GB `pytorch_model.bin`，BF16 |
| 架构 | `YuanForCausalLM`，`model_type: "yuan"`，hidden 2048 / 24 层 / 32 头 / intermediate 8192 / vocab 135040 / 8K 上下文 |
| 上游 vLLM 支持 | **不支持**。查了 vLLM main 的 `registry.py`，只有腾讯的 `HunYuanDenseV1ForCausalLM`，没有 Yuan |
| 官方 fork | `Yuan-2.0/3rdparty/vllm`，pin 在 **torch 2.1.2 + CUDA 12.1**，2024 年的老分支，跟你 CUDA 13.2 / torch 2.13 差了两个大版本 |
| Windows | vLLM 官方明确不支持 Windows；社区有 `SystemPanic/vllm-windows` 分支，CUDA 13.0-13.2 还要打 `fix_cuda_13_align.py` 补丁 |
| Docker | 装了但守护进程没跑，且 WSL 被拉黑，容器这条路当前是断的 |

**三条路，先选一条：**

1. **自己把 Yuan 移植到当前 vLLM**（推荐，也是这个专项真正的价值）
   照着 `yuan_hf_model.py` 写一个 `vllm/model_executor/models/yuan.py`，注册进 registry。难点在 LFA（见下），不在环境。
   代价：要从零读 vLLM 的模型接口约定（Attention、RotaryEmbedding、MLP 怎么接）。适合：你想真的具备「给推理框架加一个新模型」的能力。

2. **跑官方老 fork**
   需要 torch 2.1.2 + CUDA 12.1，跟你现有环境完全冲突，得单独开一套；而且 Windows 上编译老 vLLM 基本没戏。
   代价：环境地狱，且学到的东西已经过时。**不建议**，除非你只是想把官方实现读一遍。

3. **不接 vLLM，先用 HF + `trust_remote_code` 跑通基线**
   纯粹为了拿到「正确输出」和「HF 版吞吐」当对照基线。
   代价：这不是适配，只是部署。适合：作为路线 1 的第 0 步（**我建议无论如何都先做这一步**，因为没有基线就无法验证你的移植对不对）。

## 核心难点：LFA 到底是什么

这是 Yuan2.0 跟 Llama/Qwen 最大的不同，也是这个专项的价值所在。

`yuan_hf_model.py` 里的 `LocalizedFiltering`（LFA）：

- 两层 `Conv2d`，kernel `(2, 1)`，stride 1，padding 1：`2048 → 1024 → 2048`，后接一个 `YuanRMSNorm`
- 位置：在 **Q/K 投影之前**对 hidden_states 做过滤，V 走的是**过滤前**的 hidden_states
- 推理时需要 `before_hidden_states` —— **前两个 token 的 hidden states**，decode 每步都要用

最后一条是关键：它意味着 LFA 引入了 **KV Cache 之外的第二份状态**。每层要额外缓存 2 个 token 的 hidden_states（2048 维 × 2 × 24 层 ≈ 200 KB/请求），而且这个状态必须跟着请求的生命周期走。vLLM 的 PagedAttention 只管 KV block，你得自己想办法把这个 LFA 状态塞进 block manager 或者单独管。

**这就是面试里能讲的东西**：「给一个带非标准状态依赖的模型做 vLLM 适配，KV cache 之外的状态怎么管」。

## 动手步骤

**Step 0 · 拿基线（半天）**

- 从 ModelScope 拉 `IEITYuan/Yuan2-2B-Mars-hf`
- 用 HF + `trust_remote_code=True` 跑通，固定 prompt 和采样参数（`temperature=1, top_p=0, top_k=1` 即贪心），把输出存成文本文件当 golden
- 记下 HF 版的 TTFT / TPOT / 吞吐，作为后续对比基线
- 注意 EOS 是 `<eod>`（id 77185），别用默认的
- 8 GB 显存装 4.7 GB 权重 + KV，勉强够，长上下文要压 `max_model_len`

**Step 1 · 读懂模型（2-3 天）**

- 通读 `yuan_hf_model.py`（1189 行），重点四个类：`LocalizedFiltering`、`YuanAttention`、`YuanRMSNorm`、`YuanRotaryEmbedding`
- 画一张数据流图：hidden_states → LFA → Q/K，hidden_states → V，标清楚哪些是 per-token、哪些是跨 token 的状态
- 搞清楚 `_train_forward` 和 `_inference_forward` 的区别（推理路径要用 `before_hidden_states` 拼成 3 个 token 再卷）
- 确认 `use_shareqk` 这条分支：config 里没有这个字段，所以走的是 `lf_gate` 那条（有 LFA 的），另一条可以先不管

**Step 2 · 移植到 vLLM（1 周）**

- 搭环境：`SystemPanic/vllm-windows` 分支源码编译，`DISTUTILS_USE_SDK=1`、`VLLM_TARGET_DEVICE=cuda`、CUDA 13.2 记得跑 `fix_cuda_13_align.py`。**这一步可能卡你 2-3 天，做好心理准备**
- 先抄一个最接近的模型做模板（Llama 或 Qwen2），改成 Yuan：权重名映射、`YuanRMSNorm`、`YuanRotaryEmbedding`
- **LFA 状态怎么存** —— 自己设计。三个候选：塞进 KV cache 的 block table（污染 KV 语义）、每请求单独一个固定大小 tensor（最简单）、或者用 vLLM 的 `InputBatch` 扩展
- 写完先跑 forward 单测：拿 Step 0 的 golden 输出逐 token 比对 logits，误差要在 1e-2 以内（BF16）

**Step 3 · 验证与对比（2-3 天）**

- 完整 generate 对比：同 prompt、同采样参数，输出必须和 HF 一致
- 跑 benchmark：TTFT / TPOT / 吞吐，对比 HF 版和 vLLM 版
- 顺手做个小实验：把 LFA 状态改成「只缓存 1 个 token」（牺牲精度）看能省多少显存、掉多少精度 —— 这是很好的 tradeoff 素材

**验收**

- vLLM 里能直接加载 Yuan2-2B-Mars-hf，输出与 HF 一致
- 能说清 LFA 的状态为什么不能直接塞进 PagedAttention 的 KV block、你最后选了哪种方案、代价是什么
- 有一组 vLLM vs HF 的性能数字

**如果卡死了**：把范围缩到「只做 Step 0 + Step 1 + 一份 LFA 状态设计文档」，不接 vLLM。这仍然能支撑「我读懂了一个非标准注意力架构并设计了它在 PagedAttention 下的状态方案」这个说法，只是没有实测数字。

---

# 专项 B · FlashAttention 源码级优化

> 独立于 9 周主线。做完的标志：你能改 FlashAttention 的 sm_120 kernel 参数/代码，拿到可复现的加速比，并用 ncu 说清为什么。
> 预计投入：2 周。**这条路在你的机器上可行**，因为 FA 官方已经有 sm120 专用实现。

## 已核实的环境事实

| 项 | 实际情况 |
| --- | --- |
| FA 版本 | main 分支 `__version__ = "2.8.4"`，含 CuTe DSL 实现（FA4）和传统 C++/CUDA 实现（FA2） |
| sm_120 支持 | **有**。`flash_attn/cute/flash_fwd_sm120.py`（61 行）、`flash_bwd_sm120.py`、`flash_fwd_hd512_sm120.py` |
| 编译默认架构 | `FLASH_ATTN_CUDA_ARCHS` 默认 `80;90;100;110;120`，CUDA ≥12.8 才编 sm_120，CUDA ≥12.9 用 family-specific `compute_120f` |
| Windows 分支 | `setup.py` 里有 `sys.platform == "win32" and DISTUTILS_USE_SDK == "1"` 的专门分支，加 `/Zc:__cplusplus` 等 flag；torch ≥2.13 走 C++20（你的 torch 2.13.0 正好命中） |
| README 说法 | 「Linux. Might work for Windows starting v2.3.2 ... but Windows compilation still requires more testing」—— 官方不保证，但代码路径是通的 |

**关键认知（很重要，别搞错方向）**：sm_120 走的是 **SM80 的 MMA 指令**（`mma.sync.aligned.m16n8k16`），不是 Hopper 的 WGMMA/tcgen05。`FlashAttentionForwardSm120` 继承 `FlashAttentionForwardSm80`，只覆盖了 shared memory 容量检查（**99 KB vs SM80 的 163 KB**）。所以：

- FA3 / FA4 的 Hopper 优化路径在你卡上**物理不存在**（GB202 die 没有 TMEM、没有 WGMMA）
- 你能优化的是 **SM80 路径 + 99KB SMEM 约束下的 tile 配置**，这个空间真实存在，而且官方文档自己都说 FA4 在 SM120 上「不是主要目标」

## 动手步骤

**Step 0 · 编译通过（1-2 天，最容易卡住的地方）**

- 克隆 `Dao-AILab/flash-attention`（含 `csrc/cutlass` submodule，必须 `git submodule update --init --recursive`）
- 只编 sm_120 能省大量时间：`FLASH_ATTN_CUDA_ARCHS=120`、`TORCH_CUDA_ARCH_LIST="12.0"`
- Windows 关键环境变量：`DISTUTILS_USE_SDK=1`、`NVCC_PREPEND_FLAGS="-allow-unsupported-compiler"`、`MAX_JOBS=4`（内存不够会 OOM，每个 nvcc 进程峰值 8-9 GB）
- CUDA 路径太长会导致识别异常，用 `subst Z: "CUDA安装路径"` 映射成短盘符
- **编译耗时**：只编一个 arch 大约 20-40 分钟；全 arch 可能几小时。务必限定 arch
- 验证：跑一次 forward + backward 的 smoke test，和 `F.scaled_dot_product_attention` 对比

**Step 1 · 读懂 sm120 路径（2-3 天）**

- 精读 `flash_attn/cute/flash_fwd_sm120.py` —— 只有 61 行，但它讲清了 sm120 的全部特殊性
- 重点看 `can_implement()` 里那个 SMEM 计算：`Q tile + K tile × stages + V tile × stages` 怎么卡在 99 KB 上
- 往上读 `flash_fwd.py` 的 `FlashAttentionForwardSm80`，理解 tile_m / tile_n / num_stages 这三个旋钮
- 读 `interface.py` 里 `FLASH_ATTENTION_ARCH` 这个环境变量：它能让你在 sm_120 硬件上**强制走 sm_80 kernel**，这是做 A/B 对照的关键工具

**Step 2 · 找优化空间（1 周）**

从易到难三个层次，按你能推进到哪层算哪层：

1. **调 tile 配置**（最容易出结果）：因为 SMEM 只有 99 KB，SM80 上的默认 tile 到 sm120 上可能放不下或不是最优。扫 `tile_m` / `tile_n` / `num_stages` 组合，测 TFLOPs
2. **GQA pack 策略**：8 GB 卡上做 GQA（MQA/MQA 场景）时，`pack_gqa` 的选择对 decode 影响很大，测一测
3. **改 kernel 代码**（最难，但最有说服力）：比如在 99 KB 约束下重新设计 K/V 的 SMEM 复用策略，或者针对 decode（seq_len=1）场景做 split-KV

**Step 3 · 测量与归因（2-3 天）**

- 基准：`flash_attn/cute/benchmark.py` 现成可用，先跑通再改
- 每个改动都用 CUDA event 计时，warmup + 多次取中位数（第 2.5 周练过）
- ncu 抓 kernel：看 `sm__throughput`、`dram__throughput`、achieved occupancy，和第 3 周的 roofline 手算对账
- 特别关注：99 KB SMEM 限制下 occupancy 能到多少、`num_stages` 加不上去是不是瓶颈

**验收**

- 有一组可复现的加速比数字（配置 A → 配置 B，快了多少 %，什么 shape 下）
- 能用 ncu 数字解释为什么快：SMEM 占用变了？occupancy 变了？HBM 读写量变了？
- 能说清 sm_120 和 sm_80/sm_90 的硬件差异，以及为什么 FA4 的 Hopper 路径在你卡上跑不了

**降级方案**：如果 Windows 编译实在过不去，退到「读源码 + 用 PyTorch 复现 sm120 的 tile 策略 + 写分析文档」。但我建议先真试一次 —— 官方 setup.py 有 win32 分支，社区也有人编过（虽然多为 sm_86/sm_89），你的 sm_120 有官方 kernel 支持，比他们条件好。

**如果 Windows 编译失败**，优先考虑修复 Docker Desktop（守护进程当前没运行），容器是最省事的退路。

---

# 专项 C · CUDA kernel 级优化实战

> 独立于 9 周主线，也独立于专项 A/B/D。纯手写 kernel，不依赖 vLLM / FlashAttention / Triton 任何一个外部库。
> 做完的标志：有一个算子从 naive 版本一路优化到**接近但不必等同** cuBLAS/PyTorch 水平，每一步都有可复现的加速比和 ncu 归因。
> 预计投入：3 周。**这是四个专项里环境风险最低的** —— 你只需要 nvcc + MSVC，这两样已经确认能用。

## 深度定标：能写能调优（2026-12-22 修订）

原版专项 C 是按「手写 GEMM 打到 cuBLAS 70-90%」写的，那是**算子专家**路线，投入 6-8 周，和 post-training 主业关系较远。现按「能写能调优」重新划线：

| 层次 | 做什么 | 状态 |
| --- | --- | --- |
| L1 能写 | 独立写出 reduce / softmax / GEMM / 融合算子的 CUDA 版本，数值正确、计时正确 | **必做** |
| L2 能调优 | 会用 ncu 定位瓶颈，会扫 tile/block/向量化参数，说清每一步为什么快 | **必做** |
| L3 能读改 | 读得懂 CUTLASS / FlashAttention 里的 kernel，改得动 tile 配置 | 选做 |
| L4 打极限 | 手写 PTX `mma.sync` + `cp.async` 多级流水，打到 cuBLAS 70-90% | **降级为可选**，见文末「如果你想往 L4 走」 |

**判断标准**：L1+L2 做完，你就具备「给一个算子，能自己实现并调到位」的能力，这已经覆盖推理优化岗位的常见要求。L4 是给「想以此为职业方向」的人准备的，不是这份计划的目标。

## 为什么这个专项值得单独做

第 2.5 周是「学会写 kernel」，这个专项是「把一个 kernel 写到能打」。差别在于：

- 第 2.5 周的验收是「跑通 + 知道快了」，这个专项的验收是「逼近库实现 + 说清每一步为什么快」
- 这里会碰到第 2.5 周碰不到的东西：**Tensor Core（`mma.sync` / WMMA）**、**异步拷贝（`cp.async`）**、**双缓冲流水线**、**register 压力与 spill 的取舍**
- 交付物是干净的性能数字，不受任何框架版本、编译环境牵连 —— 面试时最不容易被问倒
- **和专项 D 的关系**：D 用 Triton 写同样的算子。C 让你知道「Triton 帮你省掉了什么」，D 让你知道「Triton 什么时候不够用」。两条线做同一个算子时对照最有价值，但**不必都做**。

## 你的硬件决定了哪些优化能用（实测数据，别照抄网上的 A100 经验）

| 项 | 实测值 | 对优化的影响 |
| --- | --- | --- |
| SM 数量 | **26** | 很少。这意味着 grid 划分比大卡更受限，wave quantization（波次量化）浪费更明显 —— 26 这个数字不整除任何 2 的幂，选 tile 时要算一下「总 block 数 / 26」余多少 |
| 每 block SMEM | **48 KB 默认** | 想用满 100 KB **必须**调 `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, ...)`，否则编译/运行直接失败 |
| 每 SM SMEM | **100 KB** | 比 A100 的 164 KB 少，比 SM80 的 163 KB 也少 —— tile 能开多大直接被这个卡住 |
| 每 SM 寄存器 | 65536 | 决定每线程能用多少寄存器；用超了会 spill 到 local memory，ncu 上看 `local` 流量会暴增 |
| 每 SM 线程上限 | 1536 | 26 SM × 1536 = 39936 线程同时在飞 |
| L2 | **32 MB** | 非常大。RTX 4090 才 72 MB，A100 40 MB。这意味着**中小矩阵可能整块驻留在 L2**，HBM 带宽压力的估算要重新算 —— 第 3 周的 roofline 手算在这里会得到和 A100 不同的结论 |
| Tensor Core | 有，走 **SM80 的 `mma.sync.aligned.m16n8k16`** | 消费级 Blackwell **没有** Hopper 的 WGMMA / tcgen05，**也没有 TMEM**。所以能用的只有 SM80 世代的 MMA 指令，FA3/FA4 那套用不上 |

**一句话**：你这张卡的优化空间是「SM80 的指令集 + 100KB SMEM + 32MB L2 + 只有 26 个 SM」。网上大部分 FlashAttention/CUTLASS 调优经验是 A100/H100 的，**直接抄会踩坑**。

## 选题（三选一，按你想要的难度挑）

**C1 · 手写 GEMM 打到接近 cuBLAS（原推荐，现降级）**
从 naive GEMM 一路写到 Tensor Core 版本，目标是特定 shape 下达到 cuBLAS 的 70-90%。
难度：最高（属 L4）。收获：Tensor Core、流水线、tile 调优全覆盖。**注意**：按新的深度定标，这条的「打到 70-90%」部分已降为可选，见文末「如果你想往 L4 走」。如果你选 C1，做完 v0→v3（shared/register tiling + padding + 向量化）并用 ncu 归因，就算达标，不必强上 PTX。

**C2 · 融合算子（RMSNorm+RoPE 或 SwiGLU）—— 现在的推荐**
写一个融合 kernel 替代 PyTorch 的多算子序列，测端到端加速比。
难度：中等（属 L1+L2）。收获：fusion 的收益量化、memory-bound 算子的真实优化空间。**和专项 D 的 D3 高度重叠** —— 同一个算子用 CUDA 和 Triton 各写一遍，是这份计划里性价比最高的一次对照（能直接看出 Triton 帮你省了多少、代价是什么）。

**C3 · 量化 GEMM（FP8 / INT8）**
`cuda_fp8.h` 在你的 CUDA 13.2 里有，sm_120 也支持 FP8。写一个 FP8 GEMM，对比 BF16 版本。
难度：中高。收获：量化 kernel 的 scale 布局、精度与速度 tradeoff。8 GB 卡上做量化有实际意义。

## 动手步骤（以 C2 融合算子为例，C1/C3 换算子即可）

> 标注说明：**【必做】**= L1+L2 达标线；**【L4 选做】**= 只有想往算子专家走才做。

**Step 0 · 建测量脚手架（半天，最重要的一步）【必做】**

先写工具再写 kernel，否则后面全是无效劳动：

- `bench.cu`：CUDA event 计时 + warmup + 多次取中位数（承接第 2.5 周）
- `ref.cu`：CPU 参考实现或 cuBLAS 对照，用来验正确性
- 统一的命令行：`-M -N -K -dtype`，方便扫 shape
- 正确性检查：相对误差 < 1e-2（BF16）或 1e-5（FP32）
- **先测出 cuBLAS / PyTorch 在目标 shape 上的性能**，这是你的天花板，写下来当北极星

**Step 1 · 复现第 2.5 周的 naive → tiled 版本（2 天）【必做】**

- v0 naive：每线程算一个输出元素，直接读 global
- v1 shared tiling：分块加载 A/B 到 shared
- v2 register tiling：每线程算 4×4 或 8×8
- v3 padding 消 bank conflict + `float4` 向量化

这一步是热身，把第 2.5 周的东西捡起来，同时跑通脚手架。

**Step 2 · 扫参 + ncu 归因（2-3 天）【必做，这是 L2 的核心】**

- 扫 `tile_m` / `tile_n` / `tile_k` / `block size` 组合，出一张表
- ncu 关键指标：`sm__throughput`、`dram__throughput`、`l1tex` 相关、achieved occupancy、`local` 流量（看有没有 spill）
- **对账第 3 周的 roofline**：算术强度手算值 vs ncu 实测，差距从哪来
- 特别注意 26 个 SM 的波次量化：算一下「总 block 数 ÷ 26」的余数，看是不是浪费了一整波
- **注意 32 MB L2 的干扰**：你的 L2 比 A100 还大，中小矩阵可能整块驻留 L2，`dram__throughput` 会显得偏低（因为很多读被 L2 吃掉了）。手算 roofline 时别把 L2 带宽当成 HBM 带宽来对账，否则会得出错误结论

**Step 3 · Tensor Core（1 周）【L4 选做】**

- 先用 WMMA API（`nvcuda::wmma`）跑通：16×16×16 的 fragment，理解 `load_matrix_sync` / `mma_sync` / `store_matrix_sync`
- 再换成 `mma.sync.aligned.m16n8k16` PTX 指令，手动管 fragment 布局
- **注意**：sm_120 用的是 SM80 世代 MMA，**不要试图用 Hopper 的 `wgmma`** —— 编译直接失败
- 对比 WMMA 版和手写 PTX 版的差距，理解为什么库实现要手写 PTX

**Step 4 · 流水线与异步拷贝（1 周）【L4 选做】**

- `cp.async`（`__pipeline_memcpy_async`）：global → shared 不经过寄存器
- 双缓冲/多级流水：`num_stages` 怎么选（受 100 KB SMEM 硬约束）
- 关键权衡：stage 多了 SMEM 吃紧 → occupancy 下降；stage 少了延迟藏不住。**这里没有标准答案，只能扫参数测**
- 记得开 SMEM opt-in，否则 48 KB 就封顶了

**验收（L1+L2 达标线）**

- 一张优化阶梯表：v0 → v1 → ... → 最佳版，每级的性能、相对 cuBLAS/PyTorch 的百分比、关键 ncu 指标变化
- 能说清「从 vX 到 vY 快了多少、为什么快」—— 每个加速都要有 ncu 数字支撑，不能只说「用了 shared memory」
- 能指出最终版本的瓶颈在哪、还差库实现多少、差距的原因（你的猜测 + 证据）
- 最佳版本的 kernel 代码 + 复现命令，固定随机种子和 shape

**如果你想往 L4 走**（不推荐作为默认路径，投入 6-8 周）：完成 Step 3 + Step 4，验收标准是「在某个特定 shape 下达到 cuBLAS 70%+」，并能解释你的版本和 cuBLAS 差的最后 10-30% 在哪（大概率是 epilogue 融合、split-K 策略、或者 wave quantization）。

**素材**：`mma.h` 和 `cooperative_groups` 都在你的 CUDA 13.2 include 里；CUTLASS 源码可以读（**但先别用**，先手写一遍再用库对照，否则学不到东西）。CUTLASS 3.9+ 支持 SM120 blockscaled GEMM，4.5 有 SM120 FP8 grouped GEMM —— 手写完之后可以拿它当对照。

# 专项 D · Triton 算子开发（本次新增）

> 独立于 9 周主线，也独立于专项 A/B/C。
> 做完的标志：你能用 Triton 独立写出 reduce / softmax / GEMM / 融合算子，能用 autotune 调参，能用 ncu 说清为什么快，并给出和 PyTorch 原生实现的加速比。
> 预计投入：**3-4 周**。环境风险低（一个 pip 包），但**版本配错会卡住**，先读下面「环境」一节。
> 深度定标：**能写能调优** —— 不要求你手写 PTX，不要求打到 cuBLAS 水平。

## 为什么单独开这条线

- **Triton 是现在推理框架的事实标准之一**。vLLM、SGLang、FlashAttention 的 Python 层、torch.compile 的 Inductor 后端，底层全是 Triton kernel。你读 vLLM 源码时绕不开它 —— 而专项 A/B 都要求你读 vLLM / FA 源码，Triton 是前置技能。
- **产出速度快**。同一个融合算子，CUDA 写 200 行 + 编译调试半天，Triton 写 40 行 + autotune 自动扫参。对你这种「想快速拿到能写进简历的成果」的场景，Triton 的投入产出比明显更高。
- **和 post-training 主业能接上**。RL 训练里的 fused loss、logprob 计算、采样后处理，用 Triton 写融合 kernel 是常见操作，不是纯推理的专利。
- **和第 8 周选题 3 直接连通**。如果第 8 周选「自定义算子替换」，Triton 是唯一选项 —— 主线里这一条本来就该走专项 D。

## 环境（先解决，不然第一步就卡）

已核实的事实（2026-12-22）：

| 项 | 实际情况 |
| --- | --- |
| 当前状态 | `swift` 环境**没装 Triton**（`ModuleNotFoundError`） |
| 安装包 | `triton-windows`（官方 Triton 不发 Windows wheel）。仓库已从 `woct0rdho/triton-windows` 迁到 **`triton-lang/triton-windows`**，PyPI 包名不变，`pip install triton-windows` 照旧可用 |
| **版本配对（关键）** | torch **2.13 → Triton 3.7**。完整表：2.10/2.11→3.6，2.12/2.13→3.7，2.14→3.8，2.15→3.9。torch 2.13 release notes 里 Triton pin 的就是 **3.7.1**。**装最新 3.9 会 ABI 不匹配**，报 undefined symbol 或 import 失败 |
| Blackwell sm_120 | 要求 Triton ≥3.3 + PyTorch ≥2.7 + CUDA ≥12.8 —— 全部满足 ✅ |
| ptxas | wheel 自带（3.3-3.7 捆绑 CUDA 12.8 工具链）。**torch 2.13 的 cu13 二进制已不再自带 ptxas**，所以别用 `CUDA_PATH` 强行指向系统 CUDA 13.2，让 wheel 用自己的 |
| C 编译器 | wheel 自带 TinyCC（post13 起），直接调 `triton.jit` 不需要额外编译器。但 `torch.compile` 以 CPU 为目标时仍需要 MSVC |
| Python | swift 是 **3.12.13**，wheel 有 cp312 版本 ✅ |

安装命令（详见「第 0 天」第 6 条）：

```bash
conda run -n swift pip uninstall -y triton
conda run -n swift pip install "triton-windows>=3.7,<3.8"
```

**装完立刻跑一次 vector add 验证**，不要等到 D1 才发现装不上。

## 你的硬件对 Triton 意味着什么

这些是实测数据，别照抄网上的 A100 调优经验：

| 项 | 实测值 | 对 Triton 的影响 |
| --- | --- | --- |
| SM 数量 | **26** | 很少。Triton 的 grid 是按 `cdiv(M, BLOCK_M)` 自动算的，BLOCK 开太大 → grid 装不满 26 个 SM → 一整波浪费。**autotune 里必须包含小 BLOCK 配置**，别只扫大 tile |
| 每 SM SMEM | **100 KB** | 比 A100 的 164 KB 少。`num_stages` 开大了 SMEM 直接不够用，autotune 会自己排除掉不可行配置，但你要有心理预期：能开的 stage 数比 A100 少 |
| L2 | **32 MB** | 非常大（比 A100 40GB 版的 40 MB 只少一点）。中小矩阵可能整块驻留 L2，**小 shape 上的带宽数字会"虚高"** —— 做加速比对比时别只测小 shape，否则你会得出"Triton 比 PyTorch 快很多"的错误结论 |
| Tensor Core | SM80 世代 `mma.sync.m16n8k16` | `tl.dot` 编译出来走的是这条，**不是 Hopper 的 WGMMA**。所以你的 GEMM 天花板是消费级 Blackwell 的水平，别拿 H100 的 TFLOPs 当目标 |
| 支持的数据类型 | fp16 / bf16 / **fp8** / **fp4** / int8 ✅，int4 ❌ | 8 GB 卡上做 fp8 量化有实际意义，Triton 里可以直接写 `tl.float8e4nv` |

## 四周安排

### D1 · 编程模型（1 周）

**要搞懂的东西**

- Triton 的抽象层级：写的是「一个 block 干的事」，不是「一个线程干的事」—— 这是和 CUDA 最本质的区别，也是它能省掉大量样板代码的原因
- `tl.program_id(axis)`、grid 怎么算、`BLOCK_SIZE: tl.constexpr` 为什么必须是编译期常量
- `tl.load` / `tl.store` 的 `mask` 与 `other` 参数：为什么几乎每个 kernel 都要处理越界
- `tl.arange(0, BLOCK)` 是向量不是循环 —— 理解「向量化思维」
- 指针运算：`ptr + offs[:, None] * stride` 这种二维索引怎么读
- `tl.sum` / `tl.max` / `tl.reduce`：block 内归约怎么写，和 CUDA 里 shared memory 归约的对应关系
- **编译期 vs 运行期**：为什么改 `BLOCK` 会重新编译（JIT 缓存）、缓存目录在哪（`~/.triton/cache`）
- 计时陷阱：JIT 编译时间不能算进 kernel 时间，第一次调用会慢几百毫秒 —— 必须 warmup

**动手**

1. vector add（第 0 天已验证，这里补上 mask 版本和不同 BLOCK 的对比）
2. elementwise 融合：`x * w + b` 接 GELU，一个 kernel 干掉 PyTorch 的 3 个算子
3. 写一个 `z = (a + b) * c` 的融合版，测它比 `torch` 链式调用快多少 —— 这是你第一个 fusion 加速比
4. 故意写一个越界版本（不加 mask），看 Triton 报什么错

**验收**：能解释「Triton 的 block 抽象和 CUDA 的 thread block 是什么关系」，能说出为什么 `BLOCK` 必须是 `constexpr`，并能独立写一个带 mask 的 elementwise kernel。

**素材**：Triton 官方 tutorial 01-03（vector add / fused softmax / matrix multiplication）。**注意**：官方 tutorial 是 Linux 写的，Windows 上跑没问题，但别照抄它的 `num_warps` / `num_stages` 默认值当最优。

### D2 · 归约类算子（1 周）

**要搞懂的东西**

- 行归约 vs 列归约的 BLOCK 划分差异
- online softmax 的 Triton 写法：为什么在 Triton 里比 CUDA 里好写这么多（`tl.max` / `tl.sum` 天然是 block 内归约）
- 数值稳定性：softmax 为什么要先减 max、fp16 累加为什么要升 fp32
- `tl.dot` 的形状约束（16 的倍数）、`allow_tf32` 是什么意思

**动手**

1. **行 softmax**：写一个 Triton 版，和 `torch.softmax` 对比数值（相对误差 < 1e-5）和速度
2. **RMSNorm**：这个是 LLM 里最常被融合的算子之一，写完测融合前后的 HBM 读写量变化
3. **LayerNorm**：带 mean/variance 的完整版，注意 fp32 累加
4. 用 `ncu` 抓 softmax kernel，看 `dram__throughput` —— softmax 是典型 memory-bound，理想情况应该接近带宽上限

**验收**：能说清「softmax 从三趟到一趟省了多少次 HBM 读写」，能解释为什么 RMSNorm 适合融合而 LayerNorm 更麻烦一点。

### D3 · GEMM 与融合算子（1 周，这是重点）

**要搞懂的东西**

- `tl.dot` 背后是什么（Tensor Core 的 MMA 指令）、什么时候用得上、什么时候退化成 FMA
- GEMM 的 tiling 策略：`BLOCK_M / BLOCK_N / BLOCK_K` 三个旋钮各自的代价
- `num_stages`（软件流水线深度）与 `num_warps`（每个 block 用几个 warp）的取舍
- **`triton.autotune` 怎么用**：`@triton.autotune(configs=[...], key=['M','N','K'])`，为什么 `key` 要选对（选错了要么缓存失效要么用错配置）
- L2 优化：`tl.load` 的 `eviction_policy` 参数、grouped ordering（`pid` 重排提升 L2 命中率）

**动手**

1. **Triton GEMM**：照 tutorial 写一版，加上 autotune 扫 `BLOCK_M/N/K` + `num_stages` + `num_warps`，和 `torch.matmul`（走 cuBLAS）对比。**目标定在 cuBLAS 的 70-85%，别指望超过** —— cuBLAS 在大 shape 上有手写 PTX + split-K 等一堆优化
2. **融合算子二选一**（这个直接对应第 8 周选题 3）：
   - **RMSNorm + RoPE 融合**：LLM 推理里最经典的融合点，把两个算子的多次 HBM 往返压成一次
   - **SwiGLU 融合**：`gate * silu(up)` 那个双分支乘法
3. **关键对照实验**：如果你也做了专项 C 的 C2，把同一个融合算子的 CUDA 版和 Triton 版放一起比 —— Triton 少写了多少行、性能差多少、差在哪。这是整份计划里最能体现「我真懂两边」的材料。

**验收**：有一张 autotune 前后对比表，说清哪个配置在什么 shape 下最优、为什么。

### D4 · autotune 扫参 + 归因 + 生态（1 周，可压缩）

**要搞懂的东西**

- 怎么设计 autotune 的 config 空间（别瞎扫，26 个 SM + 100 KB SMEM 已经把可行域限得很窄）
- ncu 看 Triton kernel 和看 CUDA kernel 一样，但多一层：Triton 生成的 PTX/SASS 可以 dump 出来看（`TRITON_KERNEL_DUMP=1` / `MLIR_ENABLE_DUMP=1`），**这是理解 Triton 编译器在干什么的最佳窗口**
- `torch.compile` 与 Triton 的关系：Inductor 就是把 `torch` 图 lower 成 Triton kernel。**读一遍 Inductor 生成的 Triton 代码**（`TORCH_LOGS=output_code`），你会看到 autotune 过的、比自己手写更规整的 kernel
- 什么时候**不该**用 Triton：需要 warp 级精细控制（shuffle、warp specialization）、需要 PTX 级指令（`cp.async` 手动编排）、或者算子简单到 launch 开销占主导

**动手**

- 对 D3 的 GEMM 做一次完整扫参，出一张表：`BLOCK_M/N/K × num_stages × num_warps` → TFLOPs
- 跑一次 `torch.compile` 编译一个简单模型，dump 出 Inductor 生成的 Triton 代码读一遍 —— 这是最省力的「看高手怎么写 Triton」的方式
- 写一份归因笔记：你的融合算子比 PyTorch 快多少、瓶颈在哪、证据是什么

**验收**

- 一张完整的 autotune 结果表 + 最优配置
- 一份归因报告：瓶颈是什么、证据（ncu 数字）、改动前后对比
- 一句话简历版：「用 Triton 实现 X 融合算子，相比 PyTorch 原生实现吞吐提升 Y%，HBM 读写减少 Z%」

## 常见坑（Windows + Triton + sm_120 专属）

- **`num_stages` 开不上去**：不是 bug，是 100 KB SMEM 限制。A100 上能开 4-5，你可能只能开 2-3。autotune 会自动排除不可行配置
- **小 shape 上 Triton 反而不快**：kernel launch 开销 + JIT 首次编译。测加速比一定要在**真实 shape**上测，并且 warmup 充分
- **autotune 首次运行很慢**：每个 config 都要编译一次。`key` 参数别放太多维度，否则每次 shape 变都重扫
- **`tl.dot` 要求维度是 16 的倍数**：非 16 倍数要 pad，否则编译报错或退化成慢路径
- **fp16 累加精度不够**：归约和 dot 之后显式 `.to(tl.float32)`
- **别在 kernel 里写 Python 分支**：`if` 只在 `constexpr` 条件下才是编译期分支，否则整个 block 走同一分支

## D 做完能解锁什么

- 第 8 周选题 3（自定义算子替换）从「从头学 Triton」变成「换个算子练手」
- 读 vLLM / SGLang 的自定义算子层不再发怵（专项 A/B 的前置）
- 具备写 fused kernel 补 post-training 训练瓶颈的能力（和你主业直接相关）



## 四个专项怎么排

| | 专项 A（Yuan） | 专项 B（FlashAttention） | 专项 C（CUDA kernel） | 专项 D（Triton） |
| --- | --- | --- | --- | --- |
| 环境风险 | **高**（vLLM Windows 编译） | 中（FA Windows 编译，官方有 win32 分支） | **低**（nvcc + MSVC 已确认可用） | **低**（一个 pip 包，但版本必须配对 3.7） |
| 交付确定性 | 低（可能卡环境） | 中 | **高** | **高** |
| 技能覆盖 | 框架适配、非标准状态设计 | 读/改大型 kernel 库 | 手写高性能 kernel（指令级掌控） | **Python 写 kernel，产出快、生态衔接好** |
| 和主线的衔接 | 弱（依赖第 5-6 周） | 强（第 2.5/3/4 周） | 强（就是第 2.5 周的深化） | **强**（第 8 周选题 3 + 专项 A/B 的前置） |
| 简历说服力 | 高（稀缺经验） | 中高 | 中高（数字干净但不够独特） | 中高（和主流框架生态直接相关） |
| 投入 | 2-3 周 | 2 周 | 3 周（L1+L2）/ 6-8 周（L4） | 3-4 周 |

**我的倾向（2026-12-22 更新，和之前不同）**：如果只做一个，**先做 D**。

理由：

1. **D 是 A 和 B 的前置**。读 vLLM / FlashAttention 源码绕不开 Triton，先做 D 再做 A/B 会顺很多。反过来先做 C，对 A/B 的帮助不如 D 直接。
2. **D 的产出最快**。3-4 周能确定拿到融合算子的加速比数字，而 C 的 L1+L2 至少 3 周、L4 要 6-8 周。
3. **D 和你 post-training 主业能接上**。RL 训练里的 fused loss、logprob 计算用 Triton 写是常规操作，C 的手写 CUDA 在训练场景里反而用得少。
4. **D 覆盖第 8 周选题 3**。做完 D，主线收口项目的算子方向就白送了。

**如果按「先易后难」排**：**D → C → B → A**（D 和 C 都低风险，D 产出更快所以在前）。
**如果按「价值最大化」排**：**A → D → C → B**，但 A 要接受「可能只做到 Step 1 + 设计文档」的结果。
**如果时间只够一个**：**D**。如果你确定要走算子专家路线、享受抠硬件细节：换成 C，但请按新的 L1+L2 深度线走，别一上来就冲 L4。

**C 和 D 都做的情况**（推荐给时间充裕的情况，总共 6-7 周）：先 D 后 C。做完 D 你会知道 Triton 帮你省掉了什么，做 C 时会带着问题去学（"Triton 的 `tl.dot` 到底比我的 WMMA 慢在哪"），效率比反过来高得多。**并且在 D3 和 C2 选同一个融合算子做对照** —— 这是整份计划里性价比最高的一次实验。

