## 1. 建立整体架构认知（第 1 天）

阅读入口和配置：

- `vllm/entrypoints/llm.py`
- `vllm/entrypoints/openai/api_server.py`
- `vllm/v1/engine/llm_engine.py`
- `vllm/v1/engine/async_llm.py`
- `vllm/config/vllm.py`

目标：画出请求链路：

Text

```
OpenAI API / LLM.generate
→ Engine
→ Scheduler
→ Executor
→ Worker / ModelRunner
→ Attention / GPU Kernel
→ Detokenizer / Response
```

产出：一张包含进程、线程和核心对象的架构图。

## 2. 跟踪一次同步生成请求（第 2–3 天）

从 `LLM.generate()` 开始，逐层跟踪：

- 输入解析与消息渲染
- `SamplingParams`
- Request 创建
- Engine Core 调度
- Scheduler 输出
- Worker 执行
- 输出 detokenize

重点文件：

- `vllm/v1/engine/input_processor.py`
- `vllm/v1/engine/core.py`
- `vllm/v1/engine/core_client.py`
- `vllm/v1/engine/output_processor.py`
- `vllm/v1/request.py`

产出：画出一次请求的完整方法调用序列，并标注数据结构转换。

## 3. 理解调度器（第 4–5 天）

重点阅读：

- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/sched/request_queue.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/core/sched/interface.py`

关键问题：

- Request 如何进入等待队列？
- Prefill 和 Decode 如何区分？
- Continuous batching 如何实现？
- Chunked prefill 如何工作？
- Scheduler 如何决定一个 iteration 执行哪些请求？

产出：手工模拟一个包含三个请求的调度过程。

## 4. 理解 Paged KV Cache（第 6–7 天）

重点阅读：

- `vllm/v1/core/kv_cache_manager.py`
- `vllm/v1/core/kv_cache_coordinator.py`
- `vllm/v1/core/block_pool.py`
- `vllm/v1/core/kv_cache_utils.py`
- `vllm/v1/kv_cache_interface.py`

关键问题：

- KV block 如何分配、回收和复用？
- Prefix caching 如何命中？
- Prefix、full 和 sliding window cache 如何共存？
- KV cache 如何映射到 GPU block table？

产出：画出 KV Cache 的 block、page、sequence 和 model state 之间的关系。

## 5. 理解 Worker 与 ModelRunner（第 8–10 天）

重点阅读：

- `vllm/v1/worker/gpu_worker.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/worker/gpu/states.py`
- `vllm/v1/worker/gpu/block_table.py`

理解内容：

- Engine scheduler output 如何转成模型输入？
- Position、attention metadata、sampling metadata 如何构造？
- 为什么使用 CUDA Graph？
- Input batch 的生命周期如何更新？
- Sampling 和 structured output 在哪里执行？

产出：标注一次 `model_runner.execute_model()` 的关键步骤。

## 6. 理解模型加载与执行（第 11–13 天）

阅读：

- `vllm/model_executor/model_loader/`
- `vllm/model_executor/models/`
- `vllm/model_executor/layers/`
- `vllm/model_executor/layers/attention/`
- 一个完整模型，例如 Llama 或 Qwen

重点追踪：

Text

```
ModelLoader
→ Hugging Face weights
→ Model architecture
→ forward()
→ Attention
→ logits
→ sampler
```

产出：详细解释一个 Decoder-only 模型的 `forward()` 过程。

## 7. 理解性能核心（第 14–16 天）

选择性深入：

- Attention backend：`vllm/v1/attention/`
- CUDA Graph：`vllm/compilation/`
- Tensor/Pipeline 并行：`vllm/distributed/`
- Quantization：`vllm/model_executor/layers/quantization/`
- Speculative decoding：`vllm/v1/spec_decode/`
- Structured output：`vllm/v1/structured_output/`

这里可以根据目标只选一个主线，例如：

- 做性能优化：Attention、KV Cache、CUDA Graph、Profiling
- 做模型支持：Model Loader、Model `forward()`、Attention
- 做推理特性：Scheduler、Sampling、Speculative Decoding
- 做硬件适配：Platform、Device、Custom Kernel

## 8. 完成实战检查（第 17–18 天）

至少完成：

1. 从零启动一个最小 vLLM server。
2. 打开或增加一处 debug 日志，观察完整请求生命周期。
3. 编写一个输入 3 个请求的调度测试。
4. 使用现有单元测试验证：
   - Scheduler
   - KV Cache
   - ModelRunner
   - Sampling
5. 阅读一个相关 PR，复现其修改意图。

最终产出应包含：

- 一张整体架构图
- 一条完整请求调用链
- PagedAttention/KV Cache 原理图
- Scheduler 状态流转图
- 你能明确解释 vLLM 与普通 PyTorch 推理的五个主要差异