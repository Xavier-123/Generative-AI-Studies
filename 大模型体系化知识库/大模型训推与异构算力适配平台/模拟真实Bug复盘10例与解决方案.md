# 大模型训推与异构算力适配平台 —— 模拟真实 Bug 复盘 10 例与解决方案

> **性质说明**：以下 10 条是**模拟复盘**——基于本项目真实技术栈（Yuan2.0-51B 的 LFA 结构、vLLM / vllm-ascend、torch_npu + CANN、DeepSpeed、FastAPI 统一网关）按工程实际推演的典型事故，用作面试深挖素材与工程预演，不是线上事故记录。
>
> **数字口径**：现象里的比例、耗时、条数均为**模拟示意值**；引用既有文档的说法标【已有·出处】，公式推导标【算例】，需要真实压测的标【待填实测】。
>
> **代码口径**：代码为示意（按 vLLM v0.3.x–v0.4.x 的 ModelRunner 风格、vllm-ascend 早期插件、DeepSpeed 常用接口简化），接口名与参数名以所装版本源码和 `--help` 为准。《难点一》《源 2.0 复盘》两篇被总览引用但本目录下没有，本文只按现有文档里的转述引用。
>
> **每条结构**：现象 → 定位过程 → 根因 → 解决方案（止血 / 根因修复 / 验证）→ 预防 → 面试一句话。
>
> **与兄弟项目的分工**：按《项目主线总览》§4，本项目讲"跨模型可复现的基线、配方、门禁"。量化校准、Ulysses 序列并行、MindIE TTFT 调优等个案已在《通信运维与客服场景的垂直大模型蒸馏与压缩》的 bug 文档里讲过，本文不重复。

---

## 〇、总表

| # | 主线 / 阶段 | Bug 一句话 | 根因一句话 | 简历核心工作 |
|:---:|:---|:---|:---|:---|
| 1 | 适配 · 跑通（L3） | 生成到 `<eod>` 停不下来，`<sep>` 被切成 5 个字符 | 只换了 tokenizer 类，没补特殊 token、没对齐 eos | 异构适配 |
| 2 | 适配 · 跑通（L1→L3） | 单卡对、TP=2 起输出乱码 | QKV 先拼接再整体均分，各 rank 分片串位 | 异构适配 |
| 3 | 适配 · 跑对（L3/L4） | batch=1 全对、并发一上去就错 | lf_gate 卷积跨越了扁平化 token 流的请求边界 | 异构适配 |
| 4 | 适配 · 跑对（L3/L4） | 首 token 对、并发下偶发从某一步起乱码 | lf_cache 用 batch 内下标当槽位，而 batch 每步重排 | 异构适配 |
| 5 | 性能 · 跑快（L7） | 图模式首请求巨慢、周期性卡顿 | 动态 shape，每个新长度触发一次整图编译 | 高性能推理 |
| 6 | 调度 · 跑对+跑快（L6/L7） | 开 chunked prefill 后长文本掉精度且不可复现 | lf_cache 只在 prefill 结束时写，chunk 边界状态缺失 | 高性能推理 |
| 7 | 训练 · 收敛（L5） | 断点续训后 loss 尖峰，几百步才爬回来 | 并行配置变更导致优化器状态被静默丢弃，scheduler 与数据位点未恢复 | 多范式训练平台 |
| 8 | 显存 · 跑省 | PPO 第一个 optimizer step OOM | 四个模型同时常驻，没做分时复用与角色瘦身 | 多范式训练平台 / 显存优化 |
| 9 | 数据工程 | CoT 蒸馏数据训完，答案准确率不升反降 | 质检只度量"通顺"，没有任何指标度量"正确" | 数据工程与 CoT 蒸馏 |
| 10 | 服务层 | 流式接口中文偶现丢字，非流式正常 | 网关按 TCP chunk 解码 UTF-8，多字节字符被切断 | FastAPI 统一接口 / 模型交付 |

覆盖：简历 5 条核心工作全部有对应；三条主线（适配 4 条、性能 2 条、显存 1 条）+ 训练平台 1 条 + 数据 1 条 + 服务层 1 条；七级阶梯 L1–L7 均有断言补充（见文末防复发清单）。

---

## 主线一 · 适配（跑通 → 跑对）

### Bug 1：生成停不下来、`<sep>` 被切碎 —— tokenizer 特殊 token 没对齐

**阶段**：L3 能出 token ｜ **环境**：A100 线，vLLM v0.3.x–v0.4.x ｜ **严重度**：高（服务不可用，但报错明确、修复快）

#### 现象

- 用 HF `transformers` 的 Demo（2×A100-80G，`device_map="auto"`）输出正常【已有·A100 文档的起点】。换成 vLLM 起服务后：
  - 对话能出字，但**停不下来**：一直写到 `max_tokens`，压测里 `finish_reason=length` 占了绝大多数；
  - 多轮对话从第二轮起答非所问，像在"续写"而不是"回答"。

#### 定位过程

1. 第一次加载直接报错：`config.json` 里 `tokenizer_class` 是 `YuanTokenizer`，`AutoTokenizer` 找不到这个类【已有·A100 文档】。
2. 临时改成 `LlamaTokenizer.from_pretrained(...)` 后不报错了，但症状如上——"不报错"不等于"加载对了"。
3. 三行检查定位根因：

```python
tokenizer.tokenize("<sep>")                  # → ['<', 's', 'e', 'p', '>']  5 个普通字符
tokenizer.convert_tokens_to_ids("<sep>")    # → unk
tokenizer.eos_token                          # → '</s>'，而模型学的结束符是 '<eod>'
```

4. 再对账：embedding 行数大于 `len(tokenizer)`——多出来的行正是没注册的特殊 token。

#### 根因

```python
# 错误写法：只换了类，没补特殊 token、没对齐 eos
tokenizer = LlamaTokenizer.from_pretrained(model_path)
```

- Yuan2.0 的词表文件里不带 `<sep>` / `<eod>` / `<pad>` / `<mask>` 这类控制 token，官方脚本是在运行时用 `add_tokens(..., special_tokens=True)` 追加到词表尾部的，对应的 embedding 行在 checkpoint 里【已有·A100 文档】。
- 不补 token 的连锁反应：
  1. 对话模板里拼的 `<sep>` 被当普通文本切成 5 个字符，模型完全不认轮次边界；
  2. `eos_token` 仍是 Llama 默认的 `</s>`，引擎的停止条件 `token_id == eos_token_id` 永远不命中，而模型实际吐出的是 `<eod>`；
  3. 词表与 embedding 行数对不齐，说明 L1 的"逐参数 shape 对齐"没做干净。

#### 解决方案

**止血（对齐 HF 官方脚本）**

```python
from transformers import LlamaTokenizer

tokenizer = LlamaTokenizer.from_pretrained(model_path, add_eos_token=False)
tokenizer.add_tokens(["<sep>", "<pad>", "<mask>", ...], special_tokens=True)  # 清单以官方推理脚本为准
tokenizer.eos_token = "<eod>"                  # 模型真正学习的结束符

assert tokenizer.convert_tokens_to_ids("<sep>") != tokenizer.unk_token_id
assert len(tokenizer) == model.get_input_embeddings().weight.shape[0]
```

- 把修好的 tokenizer 目录固化进 Model Registry 的模型资产，而不是每次在加载端打补丁；vLLM 从修好的目录加载。
- 请求侧双保险：`stop_token_ids` 里显式带上 `<eod>` 的 id；对话模板注册成 `chat_template`，由网关统一渲染，三个引擎看到同一份 prompt。

**验证（进冒烟集，把 L3 的"stop 正常"细化成断言）**

1. 特殊 token 往返：`<sep>` 是单个 token，且不是 unk；
2. eos 对齐：`eos_token_id == convert_tokens_to_ids("<eod>")`；
3. 词表行数 == embedding 行数；
4. 端到端：`temperature=0` 发 20 条，`finish_reason` 全部是 `stop` 而非 `length`。

#### 预防

- 适配卡的 L1/L3 验收项写死上面 4 条断言，换模型先跑；"换了 tokenizer 类不报错"不算通过。
- 适配光谱里"难度低"的 Embedding / Reranker 模型（bge 系）也常踩同款坑——入库前查三项：`tokenizer_class`、特殊 token 清单、`vocab_size`。

#### 面试一句话

> "能加载 ≠ 加载对。特殊 token 是模型训练时学出来的控制信号，词表里少一个 `<eod>`，模型就永远停不下来。这类问题的验收不是'不报错'，是 token 往返、eos 对齐、词表行数三条断言。"

---

### Bug 2：单卡对、TP=2 乱码 —— 融合 QKV 权重串位

**阶段**：L1 能加载 → L3 能出 token ｜ **环境**：A100 线 TP=2（910B 线 TP=4 同理）｜ **严重度**：高（输出全错，但有 TP=1 基线可对照）

#### 现象

- HF Demo 输出正常；vLLM 以 TP=2 起服务后，任何 prompt 都乱码或复读第一个 token。
- 用单卡放得下的小模型（Yuan2.0-2B）做对照：TP=1 正常、TP=2 乱码——问题在"切分或加载"，与 LFA 的状态管理无关。
- 逐层对拍：embedding 输出 cosine = 1，`lf_gate` 输出 cosine = 1，layer 0 的 attention 输出 cosine 已掉到 0.5 以下。

#### 定位过程

1. 加载阶段没有任何报错——融合后的参数在每个 rank 上都是合法 shape，L1 的"shape 对齐表"是绿的。
2. 在每个 rank 上把融合参数按 q/k/v 三段切开，与 HF 原始 `q_proj` / `k_proj` / `v_proj` 的对应分片逐个算 hash 比对。rank 0 的"k 段"其实等于 q 的后半段，"v 段"等于 k 的前半段——串位实锤。
3. 回看 loader 代码：先 `cat` 再 `chunk`。

#### 根因

```python
# 错误写法：q/k/v 先拼接，再按 rank 整体均分
qkv = torch.cat([q, k, v], dim=0)                    # [3×8192, 8192]
rows = qkv.shape[0] // tp_size
shard = qkv[tp_rank * rows:(tp_rank + 1) * rows]     # ❌ TP=2 时：
# rank0 拿到 [q 全部 + k 前半]，rank1 拿到 [k 后半 + v 全部]
```

- vLLM 的 `QKVParallelLinear` 约定每个 rank 的参数布局是 `[q_shard; k_shard; v_shard]`——**三个投影各自按输出维切分后再拼**，不是"拼好后整体切一半"。整体均分后 shape 仍然合法，所以不报错，只是每个 rank 的 q/k/v 互相顶替。
- 同类坑：SwiGLU 的 `gate_up_proj` 也是"各自切再拼"；`o_proj` / `down_proj` 是 RowParallel，要沿**输入维**（dim=1）切。
- 本项目特有的第二个坑：按设计 `lf_gate` 在每张卡上保留完整副本【已有·A100 / 910B 文档】。如果它误用了并行层的 `weight_loader`，每个 rank 只会加载到一半卷积核——各卡算出的 `lf_gate` 输出不一致，再经 `o_proj` 的 all-reduce 混在一起，表现不像"权重没加载"，更像"数值被污染"。

#### 解决方案

**根因修复**

```python
def shard_qkv(q, k, v, tp_rank, tp_size):
    """q/k/v: [out_features, in_features]。每个投影独立按输出维切分，再按 rank 拼接。"""
    def rows(w):
        assert w.shape[0] % tp_size == 0, "头数必须能被 TP 整除（GQA 看 kv 头数）"
        s = w.shape[0] // tp_size
        return w[tp_rank * s:(tp_rank + 1) * s]
    return torch.cat([rows(q), rows(k), rows(v)], dim=0)
```

- `lf_gate` 用普通模块加不切分的 loader，每个 rank 加载完整权重。
- 加载完做一次跨 rank 一致性检查（debug 开关）：各 rank 对 `lf_gate` 权重算 hash，all-gather 后必须完全相同。

**验证**

- TP=1 与 TP=2/4 下，同一 prompt 的 logits cosine ≥ 0.999（数学等价，只有归约顺序带来的舍入差）。
- "分片指纹表"进 recipe：加载时打印每个融合参数在各 rank 上的 shape 与 hash，作为 L1 的验收产物。

#### 预防

- 手写 weight loader 的三条铁律：列并行切输出维、行并行切输入维、融合参数先分别切再拼；能复用 vLLM 自带 `weight_loader` 的不要手写。
- "shape 对得上"只证明能加载，证明不了加载对——开了 TP 就必须有 TP=1 基线做 logits 对拍。

#### 面试一句话

> "TP 下最阴的 bug 是 shape 合法但语义错位：整体均分的 QKV 在每个 rank 上都是合法张量，加载不报错，输出全错。我的验收是 TP=1 基线对拍加分片指纹表。"

---

### Bug 3：batch=1 全对、并发一上去就错 —— prefill 阶段 lf_gate 跨请求"串味"

**阶段**：L3 → L4 精度对齐 ｜ **环境**：A100 线首发 ｜ **严重度**：极高（静默错误：不报错、只污染，单请求对拍全绿）

#### 现象

- 对拍脚本单条跑：与 HF 逐层 cosine > 0.999，`temperature=0` 输出逐字一致【已有·A100 文档】，L4 门禁通过。
- 一上压测（8 并发）就出现：同一条 prompt 在不同 batch 组合下首 token 不同；排在后面的请求答非所问率明显更高；**batch 里的第一条请求永远是对的**。
- 误差大小取决于"前一条请求的结尾长什么样"，所以现象看起来是随机的。

#### 定位过程

1. 固定 prompt P，构造两种输入：P 单独一条；A（一条无关的长 prompt）加 P 拼成一批。对拍 P 的每层 hidden：
   - 单独一条：与 HF 全部一致；
   - 跟在 A 后面：layer 0 的 `lf_gate` 输出在 **P 的第 0 个 token** 处 cosine 掉到 0.6 左右，从第 1 个 token 起恢复 >0.999。
2. "只有每个请求的首 token 错"是决定性线索：`kernel_size=(2,1)` 的卷积在 token 轴上只看相邻两位，只有边界那一位会读到别人的东西。
3. 后续 token 的注意力输出也轻微偏差——它们要 attend 到首 token 那份错的 K/V；prefill 末位的 logits 取自最后一个 token，误差被带进了首 token 的采样。

#### 根因

```python
# 错误写法：把 vLLM 的扁平化 token 流直接送进 Conv2d
x = hidden_states.view(1, total_tokens, H).permute(0, 2, 1).unsqueeze(-1)   # [1, H, total_tokens, 1]
z = self.conv1(x)        # ❌ kernel=2 沿 token 轴滑动，跨过了请求边界
```

- vLLM 把同一 batch 的多条 prompt 首尾相接拼成 `[total_tokens, H]`，请求之间没有分隔。`lf_gate` 的因果卷积在 token 轴上看"前一位"，请求 B 的首 token 读到的是请求 A 最后一个 token 的隐状态；而在 HF 里每个请求是独立的一条序列，这一位读到的是零填充。
- batch=1 没有边界，所以对拍全绿。这是连续批处理引擎特有的 bug：模型逻辑没错，错在假设了"一批就是一条序列"。

#### 解决方案

**止血（当时的做法【已有·A100 文档】）**：按 `seq_lens` 把 token 流切开，每个请求单独过 `lf_gate`，再拼回扁平流。

- 缺点：batch 里有 N 个请求就产生 N 组不同 shape 的小算子——Python 循环拖慢 prefill，CUDA Graph 无法捕获（当时靠 `--enforce-eager` 兜底），到了 910B 上还会引出 Bug 5 的重编译。

**根因修复（向量化，推荐）**：`kernel=2` 的因果卷积在 token 轴上只依赖相邻两位，可以等价展开成"移位 + 两次矩阵乘"，全程不循环、不出现 Conv2d。

```python
# x: [total_tokens, H]；seq_starts: 本 batch 每个请求首 token 的下标
prev = torch.zeros_like(x)
prev[1:] = x[:-1]            # 同一请求内向后借一位
prev[seq_starts] = 0         # 请求边界清零（对应 HF 的零填充）—— 一次 scatter，无循环

# conv 权重 [C_out, C_in, 2, 1] 沿核维拆成两半，加载后预转置一次
W_prev, W_cur = w[:, :, 0, 0].t(), w[:, :, 1, 0].t()     # [C_in, C_out]
z = prev @ W_prev + x @ W_cur + bias                     # == 第一层卷积（bias 若有）
z = act(norm(z))                                         # YuanRMSNorm + 激活，逐 token 计算，不动序列结构
# 第二层卷积同理（同样是相邻两位的线性组合）；两位谁是"前"谁是"后"，按 HF 参考实现的
# padding 与裁剪来定，对调只需交换下标。
```

- 这和 910B 线 decode 阶段的"Conv2d → Matmul"是同一个等价变换【已有·910B 文档】。统一之后 prefill 与 decode 共用一套公式：`prev` 在 prefill 取"请求内移位"，在 decode 取 `lf_cache` 槽位（见 Bug 4）。
- `W_prev` / `W_cur` 在 `process_weights_after_loading` 里预先算好，运行时没有额外开销。

**验证（进冒烟集："batch 不变性"用例）**

- 同一组 8 条 prompt，用三种方式跑：逐条单独跑、全部拼成一批、打乱顺序再拼一批；每条请求的首 token logits 两两 cosine ≥ 0.999。
- 这条用例对连续批处理引擎是通用防线：任何沿序列维的自定义算子或自管状态（卷积、移位、累积、槽位映射）都要过它。

#### 预防

- 对拍不能只跑单条：**精度对拍的冒烟集必须包含"多请求拼批"和"请求顺序打乱"**，否则连续批处理路径根本没被测到。
- 模型里凡是沿序列维的算子（conv / shift / cumsum / 局部注意力）进引擎前，先问一句"跨请求边界时它读到谁"。
- 口径提醒：LFA 是插在 Q/K/V 投影**之前**的局部卷积，改的是它的状态管理，不是重写 FlashAttention【已有·A100 文档避坑提醒】。

#### 面试一句话

> "连续批处理把多条请求拼成一条 token 流，任何沿序列维的算子都会在边界处串味。这类 bug 单请求对拍永远发现不了，所以我的精度门禁里有一条 batch 不变性：同一请求在不同拼批方式下 logits 必须一致。"

---

### Bug 4：首 token 对、并发下偶发乱码 —— lf_cache 槽位用 batch 下标当身份

**阶段**：L3 → L4 ｜ **环境**：A100 线 / 910B 线通用 ｜ **严重度**：高（线上偶发、与调度相关，难复现）

#### 现象

- 单请求 100% 正确；并发压测（16 路）中约 3% 的请求"首 token 正常，从某一个 token 起突然复读或乱码"。
- 乱码出现的时间点，总与"另一条请求刚结束"或"新请求刚插入"重合；`max_num_seqs=1` 时零复现。
- 关掉采样随机性（`temperature=0`）仍然偶现——排除采样问题。

#### 定位过程

1. 最小复现：A、B 两条请求并发，A 的 `max_tokens=1`（出一个 token 就结束）。B 的输出**必定**从第 2 个 token 起异常——与"A 结束"强相关。
2. 给槽位加"归属戳"：写入时记 `slot_owner[slot] = seq_id`，读出时断言 owner 一致。断言在 A 结束后的下一步触发：B 读到的槽位里写的是 A 的状态。
3. 看代码：槽位号来自 `enumerate(seq_group_metadata_list)` 的循环下标。

#### 根因

```python
# 错误写法：用 batch 内下标当槽位号
for i, seq_group in enumerate(seq_group_metadata_list):     # decode 步
    prev = self.lf_cache[layer][i]          # ❌ i 每一步都会变
    ...
    self.lf_cache[layer][i] = new_state
```

- continuous batching 的本质是**每一步重排 batch**：请求结束就移出、新请求就插入，同一条请求在 batch 里的位置随时变化。用"当前位置"当"身份"，任何一条请求离开后，幸存请求读到的都是别人的状态。
- KV Cache 没有这个问题，是因为引擎给它配了 `slot_mapping` / BlockManager 这套身份管理；`lf_cache` 是我们自己 new 出来的 buffer，挂在引擎的状态管理之外。
- 同源的第二个事故面是抢占（preemption）：KV 换出再换入后是完整的，但 `lf_cache` 槽位没跟着走——要么被新请求复用、要么留着旧值，恢复解码的第一步就读错。这与 910B 文档里"不支持内存抢占 Swap"的遗留问题同源。

#### 解决方案

**根因修复：给 lf_cache 配一套身份管理**

```python
# 1) seq_id → slot 的持久映射：请求进入 running 集合时分配，结束/失败时释放，换出期间不释放
slot_idx = torch.tensor([self.slot_of[sg.seq_ids[0]] for sg in decode_seqs], device=x.device)

# 2) 读写全部走 gather / scatter，不出现 batch 下标
prev = self.lf_cache[layer][slot_idx]          # gather
...
self.lf_cache[layer][slot_idx] = new_state     # scatter
```

**抢占处理**

- recompute 模式：抢占时把槽位标记为失效；重算时 prompt 重新走 prefill 路径，自然重写槽位。
- swap 模式：换出的请求继续持有槽位（不被复用），或把 lf 状态随 KV 一起换出换入。
- 当时的工程兜底【已有·A100 / 910B 文档】：保守限制 `max_num_seqs`（16 / 32）、`gpu_memory_utilization=0.90`，尽量不触发抢占。彻底做法是把 lf 状态注册成引擎管理的 state tensor（后来 Mamba / 混合模型的通用做法）。

**防复发（成本极低的归属戳）**

- 每个槽位附一个 owner 戳：prefill 写入时记 seq_id，decode 读出时校验；只在 debug 开关下启用，线上零开销。
- 回归用例两条必跑："A 结束后 B 继续解码"、"抢占重算后继续解码"。

#### 预防

- 引擎里任何**自管状态**（conv 状态、Mamba 状态、自定义 cache）上线前必须回答三个问题：身份靠什么（稳定 id）、生命周期谁管（分配 / 释放 / 换出）、每步怎么索引（重建索引张量）。答不上来就不上线。
- Bug 3 的"batch 不变性"用例同样能抓住这个问题，建议一起进 CI。

#### 面试一句话

> "continuous batching 下，batch 内下标不是身份。我自己维护的卷积状态缓存没接进引擎的生命周期，第一条请求离开时其余请求就读串了。修法是给状态配 seq_id 到 slot 的持久映射，并处理抢占时的失效。"

---

## 主线二 · 性能与调度（跑快）

### Bug 5：图模式首请求巨慢、周期性卡顿 —— 动态 shape 反复编译

**阶段**：L7 性能达标 ｜ **环境**：910B 线，vllm-ascend 早期版本 + torchair 图模式 ｜ **严重度**：中高（性能事故：稳态变快、长尾变差）

#### 现象

- Eager 模式下并发 ≥ 32 时 Host 侧算子下发明显、TPOT 抖动大【已有·910B 文档】。按手段分级 L2 打开 torchair 图模式（`additional_config` 里的 `torchair_graph_config.enabled`【已有·主线二 §5】），想压 host 开销。
- 打开后：稳态 TPOT 确实降了；但**首请求 40 多秒**才返回，之后每来一个"新长度"的请求就卡 2–8 秒；跑得越久，host 内存和编译缓存目录越大；p99 ITL 反而比 Eager 还差。

#### 定位过程

1. msprof timeline（按【已有·项目篇 Q2】的判读法）：卡顿期间 Device 轨大面积空白、Host 轨被一段长任务占满——典型的 Host 侧阻塞，且与具体请求的到达时刻对齐。
2. 在编译回调里打点统计编译次数：稳态一小时编译了几百次，次数约等于这段时间出现过的不同 `(num_tokens, num_seqs)` 组合数。
3. 对照实验：把所有 prompt pad 到固定长度、固定 `max_num_batched_tokens` 后重新压测——编译次数降到个位数，卡顿消失。实锤是动态 shape 触发重编译。

#### 根因

- 图编译产物按**输入 shape** 缓存。线上 prompt 长度各不相同，每个"新长度"都要重新编译一张图（秒级）。
- 放大器：当时 `lf_gate` 的 prefill 用的是 Bug 3 的"循环切分"方案——batch 里有 N 个请求就产生 N 组不同长度的卷积，N 和长度都是变量，shape 组合是乘法级的。
- 即使编译命中，动态维落在矩阵乘上时 Cube 利用率也偏低（【已有·项目篇 Q2】瓶颈 4："Shape 未对齐 + 动态 Shape 频繁触发重编译"）。

#### 解决方案

**止血**：回退 Eager 上线，`max_num_seqs=32` 限流——与 910B 文档"只跑在 Eager 模式"的叙事一致；同时确认所用 vllm-ascend 版本对该模型的图模式覆盖情况（【已有·主线二 §10】踩坑 6）。

**根因修复（三件套，顺序不能换）**

1. **先向量化 lf_gate**（Bug 3 的根因修复）：shape 只随 `[total_tokens, H]` 变，不再随"batch 里有几个请求、各自多长"变化——这是能固定 shape 的前提。
2. **seq-len 分桶 + padding**：prompt 长度 pad 到 `{256, 512, 1024, 2048, 4096}` 档，decode 的 batch size pad 到 `{1, 2, 4, 8, 16, 32}` 档，`max_num_batched_tokens` 固定，让每一步的 `(num_tokens, num_seqs)` 只落在有限几个组合上【已有·项目篇 Q4 / 主线二 §7.2】。桶的边界按业务长度的 p50 / p90 / p99 定，避免短请求被 pad 得太多白算。
3. **启动预热 + 编译缓存**：服务起来后对每个"桶 × 阶段"组合空跑一遍，把编译挡在流量进来之前；开启编译产物落盘复用（选项名以所装版本为准）。

**验证**

- 预热后压测，**稳态期间编译次数必须为 0**——把"编译次数"做成指标，不靠感觉。
- 同协议复测，填《主线二》的归因阶梯表：Eager → +分桶 → +图模式，每步 delta【待填实测】；门禁看 goodput 与 p99 ITL，不能只看 TPOT 均值。

#### 预防

- 动态 shape 是图模式的头号敌人。开图模式前先在 Eager 下 dump 每步的 `(num_tokens, num_seqs)` 分布，据此设计桶，不拍脑袋。
- 按 L0–L5 的顺序，图模式是 L2：先把 L0（调度参数）和 L1（融合算子）做完再上。
- 性能门禁里加两个长尾指标：首请求耗时、稳态编译次数。

#### 面试一句话

> "图模式拿的是'一次编译、多次重放'，代价是 shape 必须收敛。我的做法是把 shape 收敛拆成三步：先消灭代码里的动态控制流，再分桶加 padding，最后预热——验证标准是稳态编译次数为 0，不是 TPOT 降了。"

---

### Bug 6：开 chunked prefill 修 ITL 尖刺，长文本却掉精度且不可复现

**阶段**：L6 可服务 → L7 ｜ **环境**：A100 线后期（vLLM v0.4.x 起）/ 910B 线通用 ｜ **严重度**：高（静默掉精度，只在长 prompt 和高负载下出现）

#### 现象

- 压测里长 prompt（≥ 3k）一进来，全服务 ITL 尖刺【已有·主线二 §10 踩坑 3】。同事在 recipe 里打开 `--enable-chunked-prefill`，把 `max_num_batched_tokens` 设为 2048。
- ITL 平了，冒烟集全绿。但第二天的长文本评测（长文档摘要、长上下文问答）掉点，且**同一条长 prompt 多次请求结果不一样**；短请求完全正常。

#### 定位过程

1. 二分：同一条 6k prompt，关掉 chunked prefill 结果正确、打开就错——锁定到该开关。
2. "多次请求结果不一样"是关键线索：chunk 怎么切取决于当时 batch 的 token 预算——空载时 6k 切 3 刀，高负载时切 5 刀，切法不同、错的位置和数量就不同。
3. 对拍 `lf_gate` 的输入：chunk 2 的首 token 读到的"上一步隐状态"是零，不是 chunk 1 最后一个 token 的状态。

#### 根因

- `lf_cache` 只在**整个 prompt 的 prefill 结束**时写入（挂在 `num_computed_tokens == num_prompt_tokens` 的分支上）。不开 chunked prefill 时 prefill 一步到位，这样写没问题。
- 开了之后 prefill 被切成多步：中间 chunk 结束时不算"prefill 完成"，缓存没写；下一个 chunk 的首 token 既不是请求首 token（不该清零）、又不在当前这一步的 token 流里（没有"前一位"可借），实现上读到了零或脏值。
- 同理，prefix caching 命中时跳过了前缀的 prefill，边界处同样没有 lf 状态。

#### 解决方案

**止血（当时的决定【已有·910B 文档】）**：能力矩阵里把"LFA 类模型 × chunked prefill / prefix caching"标为不支持，recipe 里显式禁用并写明原因；ITL 尖刺改用"长短请求分流（长 prompt 走独立实例）+ 限流"缓解。

**根因修复（让 lf_cache 跟上每一步）**

- 把写入点从"prefill 结束"改成"**每个 prefill / decode 步结束时**，对本步涉及的每条序列写回最后一个 token 的隐状态"。
- 续 chunk 的首 token：`prev` 从槽位取，而不是移位或清零。在 Bug 3 的向量化实现里只是多一个分支：

```python
prev[seq_starts] = 0                                   # 请求的第一个 chunk：首 token 清零
prev[cont_starts] = self.lf_cache[layer][cont_slots]  # 续 chunk 的首 token：取槽位
# cont_starts / cont_slots：元数据里 num_computed_tokens > 0 的请求的首 token 下标与槽位
```

- prefix caching 的完整支持需要在每个 block 边界保存 lf 状态（成本 = 每 block 每层 1 个向量），先算账再决定做不做。
- 这与 Bug 4 是同一件事的两面：lf 状态要当成随请求生命周期管理的 state，交给调度器统一处理 swap / preempt / chunk。

**验证**

- 同一条 8k prompt，在 chunk 预算 512 / 1024 / 2048 / 不切四种设置下的 logits 两两 cosine ≥ 0.999（"切法不变性"）。
- 冒烟集补两类样本：长度 ≥ 2×chunk 预算的长 prompt；长短混跑的并发样本。

#### 预防

- 能力矩阵不是"引擎有这个开关"就打勾，而是"模型 × 引擎 × 开关组合验证过"才打勾（【已有·主线二 §6.5】能力矩阵的维护口径）。
- 任何"跳过一段计算直接续写"的引擎特性（chunked prefill、prefix caching、投机解码的 draft 续接），对带自管状态的模型都要单独验证。

#### 面试一句话

> "chunked prefill 是把一条 prompt 切成几步算，KV Cache 天然支持增量续写，但模型里自管的状态不会自动跟着走。这类 bug 的特征是只在长 prompt、只在高负载下出现、还不可复现，所以我要求能力矩阵按'模型×引擎×开关'验证后才打勾。"

---

## 训练平台与显存（跑省 / L5）

### Bug 7：断点续训后 loss 尖峰，几百步才爬回来

**阶段**：L5 训练收敛 ｜ **环境**：训练平台（DeepSpeed + ZeRO），GPU / 910B 通用 ｜ **严重度**：高（浪费机时、曲线不可比，严重时训崩）

#### 现象

- 13B LoRA SFT，8 卡，跑到 step 12000 时节点被抢占；平台自动重试，从 step 11500 的 checkpoint 续训。
- 续训后 loss 从 0.9 附近跳到 2.0 左右，梯度范数同步尖峰，约 800 步才爬回中断前的水平；同期没中断的影子任务曲线是平滑的。
- 偶发更糟的一次：loss 冲高后直接 NaN。

#### 定位过程

1. 对齐中断前后的训练日志逐项核对：续训第一步的 lr 回到了 warmup 起点、loss scale 回到初始值、`global_step` 对但 dataloader 从 epoch 头开始消费。
2. 看 checkpoint 目录：只有模型权重和每个 rank 一份的优化器分片，没有 LR scheduler、RNG、dataloader 消费位点的状态文件。
3. 看重试任务的调度记录：原任务 8 卡，重试时集群只剩 4 卡空闲，任务被按 4 卡拉起。ZeRO 的优化器状态是按 rank 分片存的，world size 变了分片对不上，加载直接报错（ZeRO checkpoint 不跨 world size 可移植）——异常被平台的"容错重试"逻辑吞掉，退化成只加载模型权重。

#### 根因

```python
# 错误写法：容错式恢复，失败就静默降级
try:
    model, _ = engine.load_checkpoint(ckpt_dir)       # world_size 不一致 → 异常
except Exception:
    model = load_model_weights_only(ckpt_dir)         # ❌ 优化器/调度器状态全部丢失，但不报错
```

三个问题叠加：

1. **优化器状态静默丢失**（尖峰主因）：AdamW 的一阶 / 二阶动量清零，bias-correct 之后前几步的更新近似 `lr · sign(g)`——没有动量平滑、每个坐标都走满步长，参数被推乱，loss 尖峰后慢慢恢复。
2. **checkpoint 不是原子的**：scheduler、loss scale、RNG、dataloader 消费位点没存；即使优化器加载成功，lr 也会从 warmup 重来、数据会重复消费。
3. **并行配置变更没有校验**：ZeRO 分片与 world size 绑定，"8 卡存、4 卡载"在平台弹性调度下很常见，但续训契约里没写"必须原配置恢复"。

#### 解决方案

**根因修复：原子恢复 + 契约校验**

```python
manifest = json.load(open(f"{ckpt_dir}/manifest.json"))
if manifest["world_size"] != dist.get_world_size() or manifest["parallel"] != current_parallel:
    raise ResumeConfigMismatch(manifest, current)     # 不静默降级：要么等资源，要么先重分片

model, _ = engine.load_checkpoint(ckpt_dir)            # 模型 + 优化器 + LR scheduler 一起恢复
restore_rng_state(ckpt_dir, rank)                      # torch / numpy / python / cuda|npu
skip_to_consumed_samples(dataloader, manifest["consumed_samples"])   # 数据消费位点
```

- **保存侧**：模型、优化器、scheduler、梯度累积计数、loss scale、各 rank 的 RNG、已消费样本数，在同一个 step 上一次性落盘；manifest 记录 `world_size × 并行配置 × 框架版本`。
- **配置变更两条路**：等同等资源再恢复；或先做 checkpoint 重分片（合并成全量 fp32，再按新拓扑重新切分）再恢复。无论哪条都写进任务事件，不允许"只加载权重"这种无记录的降级。
- **910B 上的额外项**：optimizer 状态是显存大头且按 rank shard 保存，恢复时各 rank 的 shard 必须严格对齐【已有·主线三 §12 Q12】。

**验证（L5 的退出条件）**

- 续训后先空跑 2–3 步，与中断前最后几步的 loss 对拍，MAE < 1e-3【已有·项目主线总览 §1.1】。
- 逐项打印对齐：lr、loss scale、已消费样本数、各 rank 的优化器分片 hash。

#### 预防

- 把"续训契约"写进任务模板：checkpoint 是原子的，恢复是校验过的；重试逻辑里禁止任何 try/except 吞掉状态加载失败。
- 回归用例：每个训练范式（PT / SFT / DPO / PPO / GRPO）各跑一次"中断 → 续训"的 loss 连续性检查，进 CI。

#### 面试一句话

> "断点续训难在分布式：要恢复的不只是权重，是优化器动量、学习率、随机状态和数据位置这一整套，而且优化器状态按 rank 分片，并行配置一变就对不上。我的原则是恢复必须原子、配置必须校验，验证标准是续训前后 loss 的 MAE < 1e-3。"

---

### Bug 8：PPO 任务第一个 optimizer step OOM —— 四个模型同时在场

**阶段**：显存主线（跑省）｜ **环境**：训练平台，8×80G（910B 64G 同理），PPO ｜ **严重度**：高（任务起不来；调小 batch 勉强跑起来后吞吐极低）

#### 现象

- 7B PPO：actor + critic + reference + reward，8 卡，想用与 SFT 相同的任务模板起步。
- rollout 阶段正常（vLLM 实例把每卡显存占到 70GB 左右）；切到训练后第一个 optimizer step OOM。
- 把 batch 压到原来的 1/4 能跑，但 rollout 吃不满、训练也吃不满，整体 tokens/s 只有 SFT 同卡数的零头；同模型同卡数的 SFT / DPO 任务没有这个问题。

#### 定位过程（按《主线三》OOM SOP）

1. **定峰值时点**：第一个 optimizer step（优化器状态在此刻首次实例化），而且此时 rollout 的 KV 池还没释放。
2. **对账**【算例，7B】：actor 16N = 112GB、critic 16N = 112GB、reference 2N = 14GB、reward 2N = 14GB，合计 252GB 状态；8 卡完全切分是 31.5GB/卡——**账面上放得下**。说明不是"显存不够"，是"没分匀、没分时"。
3. **memory_summary**：allocated 约 45GB，reserved 却到 78GB；reference / reward 整份常驻没切分；actor 与 critic 是两个独立的 ZeRO 引擎，各持一套通信 buffer 和梯度桶；rollout 实例的 KV 池在训练阶段仍然占着显存。

#### 根因

- 平台的"可插拔训练框架"只抽象了数据流和 loss，**没抽象显存**：SFT 的单模型显存模型被原样套到了四模型的 PPO 上。
- 具体是三件事：
  1. 冻结的 reference / reward 整份常驻；
  2. rollout 引擎与训练**同时**驻留，没有分时复用；
  3. 两个可训练模型各自一套并行状态，峰值叠加。

#### 解决方案（编排 = 分时复用 + 角色瘦身【已有·主线三 §7.1】）

1. **分时**：rollout 引擎与训练 colocate，rollout 结束后 `sleep()`（Level 1 权重卸到 CPU / Level 2 全部释放），训练阶段独占显存；训练完 `wake_up()` 再从训练侧同步权重。
2. **角色瘦身**：reference 只需要 logprobs——rollout 之后一次性算完存盘，训练时不再常驻；GRPO 加可验证奖励的场景没有 reward 模型和 critic；critic 可以从 reward 模型初始化。
3. **切分**：actor / critic 走 ZeRO-3 / FSDP（显存除以卡数）；非训练阶段把优化器状态 offload 到 CPU。
4. **激活**：4k 级 rollout 序列的训练用选择性重计算，按 token 预算切 micro-batch。
5. **预算卡升级**：训练任务提交前的显存预算校验，从"单模型 16N"扩成多角色账本——按**同一时刻真正共存的那些角色**算峰值，而不是全部相加；PPO / GRPO 任务模板默认开启 sleep mode。

**验证**

- 显存曲线应是规整的"方波"：rollout 时高、训练时低，切换处没有重叠的尖峰。
- 长序列（8k）压测不 OOM；对比"不分时"方案的吞吐，量化 `wake_up` 权重同步的代价【待填实测】。

#### 预防

- 多范式训练平台每加一种范式，先交显存账本再交代码：角色清单 × 各角色常驻策略 × 峰值时刻。
- "batch 压小能跑"不是修复，是把显存问题换成了吞吐问题——`tokens/s/GB` 要一起看（【已有·主线三 §5】反面模式）。

#### 面试一句话

> "PPO 的显存问题不是显存不够，是四个模型同时在场。账要按同一时刻真正共存的模型算；手段是分时复用加角色瘦身，而不是把 batch 越压越小。"

---

## 数据与服务层

### Bug 9：CoT 蒸馏数据训完，答案准确率不升反降 —— 质检只度量"通顺"

**阶段**：数据工程（生成 → 清洗 → 质检 → 回流）｜ **严重度**：高（静默：数据管线全绿，模型越训越"自信地胡说"）

#### 现象

- 质检流水线：规则过滤 + PPL 阈值 + 语义去重，三项指标都达标，入库率 78%。
- 用这批 CoT 数据 SFT 学生模型后：格式分、流畅度分上升；**答案准确率下降 3 个点**。人工抽查的 badcase 是"每一步都通顺，最后结论错"，甚至推理链和结论互相矛盾。

#### 定位过程

1. 从训练集分层抽 300 条人工核对：答案正确率只有 71%。
2. 按 PPL 分桶看正确率：PPL<5 为 72%、5–20 为 70%、>20 为 55%——只有极端高 PPL 才略降，PPL 与正确性几乎不相关。
3. 回溯采样日志：教师模型温度 0.8、每题只采 1 次、没有自洽性检查；错得多的题在多次采样下答案摇摆，属于教师"没把握"的题。

#### 根因

- 三个质检指标各自度量的是"像不像好文本"：重复度 = 信息量、PPL = 流畅度、任务一致性 = 相关性【已有·项目篇 Q18】——**没有任何一个度量"对不对"**。
- 教师模型生成的推理链"看着通顺但推理是错的"，纯靠 PPL 筛不出来【已有·项目实现难点分析 难点三】。模型把通顺的错误推理当正样本学，学到的是"自信的推理腔调"，不是可靠的推理。

#### 解决方案（质检金字塔，从便宜到贵）

1. **程序化校验**（数学 / 代码类）：答案正则抽取 + 数值 / 符号等价判断，代码进沙箱跑单元测试——零标注成本，结果确定。
2. **多次采样自洽**：教师对同题采 k 次，按答案投票；只保留多数答案一致、且推理链指向该答案的样本。全体不一致的题标为"超纲题"进人工队列，不直接丢。
3. **过程校验**（无标准答案的开放题）：用 judge 模型做"推理链是否支持结论"的打分，并定期用人工金标集校准 judge 自己的准确率。
4. **PPL 降级为卫生指标**：只负责过滤乱码、断句错乱、机器拼接，不再承担质量判断。
5. **回流写成规则**：校验失败按"题型 × 教师模型 × 温度"聚合，反哺采样策略（难题升温多采、简单题降温）；人工抽检从"随机"改为"按题型 × 校验结果分层"。

**验证**

- 300 条人工金标集固定下来当质检器的回归集：每次改阈值跑一遍，报 precision / recall。
- 用 v2 质检后的数据重训，答案准确率的变化【待填实测】；数据卡里附"各质检指标 × 人工正确性标签"的相关性表。

#### 预防

- **质检器本身也要被评测**：没有金标集的质检，等于没有质检。
- 任何单一指标不得单独做质量门禁。"减少 50%+ 人工标注依赖"的口径是人工只做分层抽检和仲裁，而不是不抽检。

#### 面试一句话

> "PPL 衡量的是流畅度，不是正确性——分桶一看，正确率跟 PPL 几乎不相关。CoT 蒸馏的质检必须分层：能程序验证的交给程序，不能的用多次采样自洽加 judge，PPL 只当卫生指标。"

---

### Bug 10：流式接口中文偶现丢字，非流式完全正常 —— 网关按 TCP chunk 解码 UTF-8

**阶段**：服务层（FastAPI 统一 OpenAI 兼容接口 + 自研网关）｜ **严重度**：中（用户可见、偶现、难复现，但根因一行代码）

#### 现象

- `stream=false` 的请求 100% 正常；`stream=true` 的长回复偶现个别汉字或 emoji 变成 `�` 或丢失，每千字 1–3 处。
- 英文内容几乎不出现；直连引擎端口（绕过网关）正常；经 Nginx 时首包延迟变长，有时整段到达。

#### 定位过程

1. 网关加日志，记录每个上游 chunk 的首尾字节。出错的请求里，某个 chunk 以 `e6 b5` 结尾、下一个 chunk 以 `8b` 开头——正是一个 3 字节 UTF-8 汉字被切在了两个 TCP 包里。
2. 网关代码逐 chunk 解码：`chunk.decode("utf-8", errors="ignore")`——前半个字符被丢弃，后半个字节也被丢弃，整个字就没了；换成 `errors="replace"` 就变成 `�`。
3. 另一处同源问题：SSE 流按"读到的块"而不是按"事件"解析，JSON 偶尔被从中间切断，解析失败的块被吞掉——表现为丢一整句。

#### 根因

```python
# 错误写法：假设"一个 chunk = 若干完整字符"
async for chunk in upstream.content.iter_any():
    yield chunk.decode("utf-8", errors="ignore")        # ❌ 多字节字符被切断 → 丢字
```

- TCP / TLS 的分块边界是任意的，与 UTF-8 字符边界、SSE 事件边界都没有关系。在字节流上直接 decode，等价于假设"一个 chunk 一定是完整字符"。

#### 解决方案

**根因修复（流式转发三原则）**

```python
# 原则 1：字节流必须用增量解码器（跨 chunk 保留不完整的字节）
import codecs
dec = codecs.getincrementaldecoder("utf-8")(errors="strict")
async for chunk in upstream.content.iter_any():
    text = dec.decode(chunk)
    if text:
        yield text
dec.decode(b"", final=True)        # 流结束；仍有残留字节说明上游发了坏数据 → 记日志

# 原则 2（推荐）：按 SSE 事件解析，不碰原始字节
async for event in sse_events(upstream):              # 以空行为事件边界，用现成的 SSE 客户端库
    delta = json.loads(event.data)["choices"][0]["delta"].get("content", "")
    if delta:
        yield delta
```

```nginx
# 原则 3：代理层关缓冲，否则流式退化成"攒齐再发"
proxy_buffering off;
proxy_read_timeout 300s;      # 长生成不被代理掐断
# 应用侧响应头：Cache-Control: no-cache、X-Accel-Buffering: no
```

**验证（确定性单测，不靠线上偶现）**

- 把一段中英混排 + emoji 的完整响应编码成字节流，按随机长度（1–7 字节）重新切块后喂给解析器，断言拼回的文本与原文逐字相同。
- 线上监控加"替换符出现率"指标，非零即告警。

#### 预防

- 流式转发只允许走统一的 `sse_events()` 工具函数，禁止各处手写 `iter_bytes + decode`。
- 冒烟集加"流式 / 非流式一致性"用例（中英混排 + emoji）。

#### 面试一句话

> "TCP 分块边界和 UTF-8 字符边界没有任何关系，按 chunk 解码一定会偶现切字。修法是增量解码器，或者直接按 SSE 事件解析；验证不靠线上复现，靠随机切块的确定性单测。"

---

## 十一、共性规律

| # | 规律 | 对应案例 |
|:---:|:---|:---|
| 1 | **静默错误占大头**——不报错、只污染输出或数据；报错的 bug（Bug 1）反而最快修好。对策只有一个：对拍 + 断言 | Bug 2 / 3 / 4 / 6 / 7 / 9 |
| 2 | **连续批处理引擎的隐含假设最容易破**——"拼起来的 token 流是一条序列""batch 下标是身份"。引擎里任何自管状态、任何沿序列维的算子，都要过 batch 不变性这一关 | Bug 3 / 4 / 6 |
| 3 | **"能加载 / 能跑 / 配置已开启"都不是验收**——验收要落到输出上：token 往返、分片指纹、编译次数、loss 连续性 | Bug 1 / 2 / 5 |
| 4 | **修 A 引出 B**——Bug 3 的止血方案是 Bug 5 的放大器，Bug 6 是为了修 ITL 尖刺才打开的。每次修复都要同协议复测，并看反向指标 | Bug 3 → 5，Bug 6 |
| 5 | **平台的价值在于把个案变成门禁**——每条"预防"都对应七级阶梯的一级退出条件或 recipe 里的一条断言，这正是本项目"个案 → recipe + CI 门禁"的主张【已有·项目主线总览 §0】 | 全部 |

## 十二、防复发清单（对照七级阶梯）

| 阶段 | 现有退出条件【已有·项目主线总览 §1.1】 | 本文补充的断言 |
|---|---|---|
| L1 能加载 | 逐参数 shape 对齐表 | 分片指纹表（各 rank hash）；`lf_gate` 跨 rank 一致【Bug 2】 |
| L2 能前向 | 无算子缺失报错 | — |
| L3 能出 token | 首 token 非乱码、stop 正常 | token 往返 / eos 对齐 / 词表 = embedding 行数【Bug 1】；`finish_reason` 分布 |
| L4 精度对齐 | cosine>0.999 / top1>99% / 分差<1点 | batch 不变性【Bug 3 / 4】；切法不变性【Bug 6】；槽位归属戳【Bug 4】 |
| L5 训练收敛 | 曲线重合 MAE<1e-3 | 中断 → 续训的 loss 连续性用例【Bug 7】 |
| L6 可服务 | 长文本不崩 + 性能达标 | 能力矩阵按"模型 × 引擎 × 开关"验证【Bug 6】；流式 / 非流式一致性【Bug 10】 |
| L7 性能达标 | 吞吐 / TTFT 进门禁 | 稳态编译次数 = 0【Bug 5】；显存方波【Bug 8】 |
| 数据 | 质检指标达标 | 质检器对人工金标集的 precision / recall【Bug 9】 |

## 十三、面试使用建议

1. **讲 bug 的顺序**：现象（带数字）→ 定位路径（说清用了什么工具、看到了什么证据）→ 根因（落到一行代码或一个假设）→ 修复（止血 / 根因 / 验证）→ 沉淀（进了哪条门禁）。
2. **选讲策略**：主推 Bug 3 或 Bug 4——LFA 状态管理是本项目区别于"普通 vLLM 调参"的硬核点，且能把 A100 线与 910B 线串起来。被问"精度怎么保证"讲 Bug 3 的 batch 不变性；被问"显存"讲 Bug 8 的多角色账本；被问"断点续训"讲 Bug 7；被问"自适应/QLoRA"用 Bug 8 的账本接到《主线三》§7.2 的决策表。
3. **诚实边界**：这些是**模拟复盘**（基于真实技术栈的典型事故模式），数字为示意值，真实经历以线上数据为准。主动说明模拟性质，比被追问细节时露馅安全。

## 延伸阅读

- 性能类踩坑（并发 / TTFT / prefix caching / TP 跨机）：《主线二-训推性能优化-详细解决方案.md》§10
- 显存类踩坑（共享卡 OOM / KV 池偏小 / ZeRO-3 吞吐 / 碎片）：《主线三-显存优化-详细解决方案.md》§11
- 昇腾训练侧的两段经历（拼装 RMSNorm → 融合算子；bf16 softmax NaN → 局部 FP32）：《6. 项目篇.md》"昇腾适配"第 3、4 节
- 遗留问题清单（Eager 模式、未量化、冷启动加载慢）：《yuan2.0-vllm适配A100显卡.md》§三、《yuan2.0-vllm-ascend适配910B显卡.md》§三

> **全流程一句话**：本项目的 bug 大多出在"两套系统的交界处"——HF 的单序列假设与引擎的 token 流之间、自管状态与调度器之间、checkpoint 与新拓扑之间、教师文本与正确性之间。**交界处必须有对拍，静默降级必须改成显式报错。**
