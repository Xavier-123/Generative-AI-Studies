# 通信领域大模型训练与对齐优化 —— 10 个真实 Bug 模拟复盘与解决方案

> 说明：以下 Bug 基于本项目真实技术栈（Qwen2.5-32B + DeepSpeed + LoRA/QLoRA + CPT→SFT→DPO→评测）模拟构造，
> 覆盖数据工程、CPT、SFT、DPO、评测闭环五个阶段。每条按"现象 → 根因 → 解决方案 → 预防"复盘，
> 报错日志、参数值、指标数字均为模拟，但问题模式全部是垂域 Post-Training 项目中高频真实踩坑点。

---

## 阶段一：数据工程

### Bug #1：Packing 拼接未做 Attention 隔离 + EOS 分隔符用错 —— 跨文档注意力泄漏

**影响范围**：CPT 预训练语料 ｜ **严重度**：高（隐性污染，评测难以归因）

#### 现象
CPT 训练 2 epoch 后 loss 正常收敛，领域 PPL 从 8.2 降到 3.9。但工单解析评测中出现诡异模式：
模型回答完"基站退服告警排查步骤"后，会**突然续写一段毫不相关的 3GPP 切换参数表格**；
LoRA 版本比全参版本现象更明显。人工抽查 50 条 badcase，其中 17 条存在"内容串扰"。

#### 根因
排查 packing 脚本发现两个叠加问题：

```python
# packing_script.py —— 问题代码
input_ids = tokenizer.encode(doc_text, add_special_tokens=False)
input_ids.append(tokenizer.eos_token_id)        # ← 问题 1
input_ids.extend(next_doc_ids)                  # 直接顺序拼接
attention_mask = [1] * len(input_ids)           # ← 问题 2：全 1，无块对角隔离
```

1. **EOS 用错**：加载的是 Qwen2.5-32B-Instruct 底座，`tokenizer.eos_token` 是 `<|im_end|>`（id 151645），
   而项目规范约定 CPT 用 `<|endoftext|>`（id 151643）。生成的分隔符与预训练分布不一致。
2. **致命的是问题 2**：即使 EOS 正确，attention mask 全 1 意味着 8K 窗口里"工单 A"和"手册 B"之间
   **发生了跨文档注意力计算**——文档拼接规范里明确要求用 `cu_seqlens` 做块对角隔离，脚本没实现。

#### 解决方案
```python
# 1) 显式使用正确的分隔符
EOS_ID = 151643  # <|endoftext|>，写死在配置里并加断言
assert tokenizer.convert_ids_to_tokens(EOS_ID) == "<|endoftext|>"

# 2) 用 FlashAttention-2 的 varlen 模式实现块对角隔离
#    最省事的做法：transformers 自带的 DataCollatorWithFlattening
from transformers import DataCollatorWithFlattening
collator = DataCollatorWithFlattening(return_position_ids=True)
# 它会自动产出 position_ids / cu_seqlens，配合 FA2 实现文档间注意力隔离

# 3) 单元自验：decode 一条 packed batch，确认文档边界 token 正确；
#    构造两个可区分文档（前缀"A文档：" / "B文档："），抓取中间层 attention，
#    验证 A 的 token 对 B 的 attention 权重恒为 0
```

#### 预防
- packing 逻辑改动必须过"边界 decode 单测"，不能只看 loss 曲线；
- 内容串扰类 badcase 归因时，第一时间检查数据构造（本例人工归因花了两天，根因一行代码）。

---

### Bug #2：全角/半角归一化误伤 CLI 代码块 —— 模型输出命令无法执行

**影响范围**：清洗流水线 → SFT CLI 解析任务 ｜ **严重度**：高（直接击穿业务可用性）

#### 现象
SFT 第二阶段（CLI 指令生成任务）后，评测"沙箱执行命令"环节通过率仅 41%。人工检查发现模型输出的
命令充满全角符号：`display current-configuration 【all】`、`ping １０.１.１.１`。
网管侧导入即报语法错误。但训练语料的人工抽检却显示"样本看起来没问题"。

#### 根因
清洗脚本里有一条"中文排版美化"规则：

```python
# clean_normalize.py —— 问题代码
text = text.replace('(', '（').replace(')', '）')      # 半角括号 → 全角
text = text.replace(':', '：').replace('|', '｜')      # 同上
```

规则设计初衷是统一中文段落标点，但**作用于全文档**。设备手册中大量 CLI 示例
（`[Sysname-GigabitEthernet0/0/1]`、`display vlan [ vlan-id ]`）的半角符号被改成全角。
SFT 数据的 doc2query 生成链路继承了这些脏 CLI，模型忠实地学会了输出全角命令。

#### 解决方案
```python
# 1) 先按块级结构切分，标记"保护区"
import re
CODE_FENCE = re.compile(r'```.*?```', re.DOTALL)
CLI_LINE   = re.compile(r'^\s*(<[\w-]+>|(\[[\w-]+-\S+\]))')   # <HUAWEI> / [Sysname-xxx]
TABLE_ROW  = re.compile(r'^\s*\|')

def normalize_text(text: str) -> str:
    segments = split_by_structure(text)   # 切出 code fence / 表格 / CLI 行 → protected
    out = []
    for seg, is_protected in segments:
        if is_protected:
            out.append(seg)               # 保护区：任何符号替换都不做
        else:
            out.append(full2half_punct(seg))
    return ''.join(out)

# 2) 清洗后增加"命令行保真校验"门禁
def cli_fidelity_check(text: str) -> list[str]:
    """返回含全角字符的 CLI 行，非空则打回重清洗"""
    bad = []
    for line in text.splitlines():
        if CLI_LINE.match(line) and re.search(r'[（）【】｜：，。]', line):
            bad.append(line)
    return bad
```

#### 预防
- 任何全局文本变换规则上线前，跑一遍"已知干净样本集"（含 200 条原始 CLI/表格样例）做 diff 校验；
- SFT 的沙箱可执行验证恰好能拦住这类问题——教训是**验证关应该在训练前跑，而不是评测时才发现**。

---

### Bug #3：脱敏映射分块不一致 —— 拓扑指代链断裂，模型学不会故障推理

**影响范围**：脱敏流水线 → CPT/SFT 工单语料 ｜ **严重度**：中高（语义级损伤，无报错、难察觉）

#### 现象
脱敏后人工抽查（合规要求 5% 抽检率）发现：同一篇工单里，`10.1.1.1` 在"故障现象"段被映射为
`<IP_1>`，在"处理过程"段却被映射为 `<IP_3>`。原文的推理链
"从 A 节点 ping B 节点不通，路由下一跳指向 C" 变成了
"从 <IP_1> ping <IP_3> 不通，下一跳指向 <IP_1>"——**拓扑逻辑完全错乱**。
用这批数据训出来的模型，故障定位类问答得分比上一版还低 2.3 个点。

#### 根因
```python
# anonymize_pipeline.py —— 问题代码
# 为提速，按 512 字分块、多进程并行，每个 chunk 独立构建映射表
with Pool(16) as pool:
    chunks = pool.map(anonymize_chunk, split_chunks(doc, 512))
```
1. **映射表以 chunk 为作用域**：同一 IP 跨 chunk 边界（或两次出现分属不同 chunk）时被分配了不同占位符。
2. **正则优先级错误**：CIDR 网段 `10.1.1.0/24` 的匹配晚于单 IP 规则，`10.1.1.0` 先被单 IP 规则吃掉，
   残留 `/24` 孤儿符号，同段两个实体（网段 vs 主机 IP）被合并映射。

#### 解决方案
```python
# 1) 脱敏的原子单元必须是"整篇文档"，不能是 chunk
#    两遍式：第一遍全文抽取实体建全局映射表，第二遍按映射表统一替换（并行替换无状态、安全）
entities = extract_entities(full_doc)          # IP / CIDR / 设备名 / 手机号 / 公司名
mapping  = build_mapping(entities)             # 同一原值 → 恒定同一占位符
masked   = parallel_replace_by_mapping(full_doc, mapping)

# 2) 正则最长优先：先 CIDR 后单 IP
CIDR_RE  = re.compile(r'\b\d{1,3}(\.\d{1,3}){3}/\d{1,2}\b')
IPV4_RE  = re.compile(r'\b\d{1,3}(\.\d{1,3}){3}\b')

# 3) 后置一致性校验器（入库门禁）
def mapping_consistency_check(doc, mapping):
    """反查：文档中每个占位符必须唯一对应一个原值；出现交叉即 fail"""
    ...
```

#### 预防
- 抽检规则从"随机抽"改为"必抽含 ≥3 个不同 IP 的长工单"（拓扑密集样本才是高风险样本）；
- 把"占位符一致性"写进数据集入库 CI，不靠人眼。

---

## 阶段二：持续预训练（CPT）

### Bug #4：纯领域语料 CPT 导致灾难性遗忘 —— 领域分大涨，通用能力崩盘

**影响范围**：CPT 全流程 ｜ **严重度**：极高（项目级返工）

#### 现象
第一版 CPT：2.3B tokens 纯通信语料（工单 + 手册 + 3GPP 标准），全参训练，lr=2e-5，3 epoch。
- ✅ 领域 PPL：8.2 → 3.9，通信知识问答准确率 58% → 71%
- ❌ 通用回归评测：MT-Bench 8.1 → 6.3，GSM8K 82% → 61%，HumanEval 68% → 44%
- ❌ 模型回答风格明显"工单化"，话术变短、口吻像运维日报

业务方验收红线是"通用能力下降不超过 2%"，v1 直接报废重训。

#### 根因
三个因素叠加：
1. **领域数据占比 100%**，没有任何通用 replay 语料——数据处理文档明确要求混 15%~30%，执行时被"领域效果优先"的心态跳过；
2. **lr=2e-5 对 32B 全参 CPT 偏大**，底座通用表征被大幅覆写；
3. **3 epoch 无早停**，过拟合领域分布后风格整体漂移。

#### 解决方案
```
重训配置 v2：
- 数据配比：领域语料 75% + 通用 replay 25%
  （中文百科 + FineWeb 高质量网页 + 代码 + 数学推理，尽量贴近底座原训练分布）
- lr：2e-5 → 5e-6，warmup 3%，cosine decay 到 10%
- epoch：3 → 2，每 epoch 结束跑一次"领域 + 通用"双评测
- 早停规则：任一通用指标跌幅 > 2% 即回滚上一 checkpoint
```

v2 结果：领域 PPL 4.3（略逊于 v1 的 3.9 但达标），MT-Bench 7.9、GSM8K 80%，验收通过。

#### 预防
- **通用回归评测是 CPT 的第一公民**，不是领域 PPL——每 epoch 必跑，写进训练脚本的自动回调；
- "先定验收红线再开训"，避免训完才发现不可交付。

---

### Bug #5：MinHash 去重配置失真 —— 去重失效 + PPL 虚低假象

**影响范围**：去重流水线 → CPT 数据质量 ｜ **严重度**：中高（浪费算力 + 误导决策）

#### 现象
去重流水线声称"剔除重复 12%"，但 CPT 训完后在**留出测试集**上 PPL 异常地低（1.8），
而评测集准确率却没有相应提升——典型的"模型背熟了训练集"信号。深入排查发现：
- 手册 V1.0 与 V1.1 的相同章节（仅改了 3 个参数）**成对保留**在训练集中；
- 某类"基站退服告警"模板工单，仅时间戳和设备号不同，重复出现 **417 次**。

#### 根因
```python
# dedup_minhash.py —— 问题代码
def ngrams(text, n=3):
    words = jieba.lcut(text)          # ← 问题 1：用分词做 n-gram
    return [''.join(words[i:i+n]) for i in range(len(words)-n+1)]

# MinHash: num_perm=128, 阈值 0.95, LSH 参数由库默认给出   ← 问题 2
```
1. **中文分词粒度失真**：同一告警两种措辞（"退服" vs "掉站"）分词结果差异大，Jaccard 被低估，相似对漏检；
2. **阈值 0.95 过高**且 LSH 的 (b, r) 分桶参数未按目标相似度区间反推，0.85~0.94 区间的近似重复大量漏网；
3. 只做了 MinHash 粗去重，文档规范里的 Embedding 语义去重环节没实装。

#### 解决方案
```python
# 1) 改字符级 n-gram（中文不依赖分词）
def char_ngrams(text, n=3):
    text = re.sub(r'\s+', '', text)
    return {text[i:i+n] for i in range(len(text)-n+1)}

# 2) 按目标 Jaccard=0.8 反推 LSH 参数，用已知相似对做参数验证
#    datasketch: threshold=0.8, num_perm=256 自动反解 b/r
from datasketch import MinHashLSH
lsh = MinHashLSH(threshold=0.8, num_perm=256)

# 3) Embedding 语义去重兜底：BGE 向量 + 余弦 > 0.92 剔除
#    （跨措辞、跨厂商原理性重复只有语义级才能抓到）

# 4) 上线前跑边界样本抽检：随机 200 对"判定为重复/不重复"的样本人工复核
```

#### 预防
- **"留出集 PPL 异常低"本身就是数据泄漏/重复的数据质量告警**，写进训练后自动检查项；
- 去重效果用指标说话：抽样标注 200 对的真实重复率 vs 流水线判定重复率，算 recall/precision。

---

## 阶段三：SFT 监督微调

### Bug #6：多轮对话 Label Mask 错误 —— user 轮次也在算 loss

**影响范围**：两阶段 SFT 数据构造 ｜ **严重度**：高（训练"成功"，行为劣化）

#### 现象
SFT 一阶段（指令跟随/多轮对话）loss 收敛漂亮（1.2 → 0.65），但评测暴露两个行为异常：
1. 多轮对话中模型经常**复述或改写用户上一句话**再回答；
2. 生成到回答中段时，模型会自己续出 `<|im_start|>user` **伪造下一轮对话**继续说下去；
3. MT-Bench 多轮子项得分显著低于单轮。

#### 根因
```python
# sft_dataset.py —— 问题代码
text = tokenizer.apply_chat_template(messages, tokenize=False)
input_ids = tokenizer(text, add_special_tokens=False).input_ids
labels = input_ids.copy()
labels = [-100 if t == tokenizer.pad_token_id else t for t in labels]
# ↑ 只 mask 了 padding，system/user 轮次全部在算 loss！
```
模型被训练去**预测用户会说的话**。它学到的是"轮转生成"，而不是"仅作答"。
padding-only mask 是单轮全量 loss 的写法，被无脑套到了多轮对话上。

#### 解决方案
```python
# 逐消息构造：只对 assistant 回复 token（含结尾 <|im_end|>）计算 loss
SPECIAL_LOSS_IDS = set()   # assistant 段的 input_ids 参与 loss，其余全 -100

def build_sample(messages, tokenizer):
    input_ids, labels = [], []
    for msg in messages:
        seg = tokenizer.apply_chat_template(
            [msg], tokenize=True, add_generation_prompt=False,
        )  # 单条消息模板化，保证边界精确
        seg = [t for t in seg if t != tokenizer.bos_token_id]
        input_ids += seg
        if msg["role"] == "assistant":
            labels += seg            # 回复内容 + <|im_end|> 都算 loss
        else:
            labels += [-100] * len(seg)   # system / user 全部 mask
    return {"input_ids": input_ids, "labels": labels}

# 训练前自验（必做）：
sample = train_ds[0]
kept = tokenizer.decode([t for t in sample["labels"] if t != -100])
assert "user" not in kept and "system" not in kept   # 解码结果只应剩 assistant 回复
```

#### 预防
- **"decode(labels != -100)" 三行自验脚本**固化到数据集构建 CI——它能在 10 秒内拦住本 bug；
- loss 收敛曲线不能作为训练正确性的证据：label 错了 loss 一样会降，只是学到的东西不对。

---

### Bug #7：ZeRO-3 下 LoRA 保存/合并异常 —— adapter 权重残缺，评测分数对不上

**影响范围**：DPO/QLoRA 训练工程 ｜ **严重度**：高（产物损坏但训练日志一切正常）

#### 现象
DPO 阶段（LoRA + ZeRO-3）训练完成，日志显示 reward margin 正常上升。保存产物后离线评测：
- `adapter_model.safetensors` 仅 **2.1MB**（预期 ~300MB）；
- 加载 adapter 合并回底座后，评测准确率比训练日志里的在线验证低 **18 个点**；
- 部分层权重加载时报 size mismatch。

#### 根因
1. **ZeRO-3 会把模型参数切分到各 rank**（LoRA 可训练参数例外，但底座参数被 partition）。
   在 DS 上下文内直接调 `model.save_pretrained()` / `merge_and_unload()`，
   拿到的是**本 rank 持有的分片**，PEFT 保存出的 adapter 实际是残缺权重。
2. DeepSpeed 配置里没开保存时聚合：
   ```json
   "stage3_gather_16bit_weights_on_model_save": true   // 配置里缺失
   ```
3. 顺带踩了第二个坑：合并时底座以 fp32 加载、adapter 是 bf16，dtype 不一致导致合并结果轻微劣化。

#### 解决方案
```jsonc
// ds_config.json 增补
"zero_optimization": {
  "stage": 3,
  "stage3_gather_16bit_weights_on_model_save": true
}
```
```python
# 合并放到 ZeRO-3 上下文之外：单卡进程，显式统一 dtype
from peft import AutoPeftModelForCausalLM
import torch

model = AutoPeftModelForCausalLM.from_pretrained(
    "outputs/dpo_v1/adapter", torch_dtype=torch.bfloat16, device_map="cpu",
)
merged = model.merge_and_unload()          # 底座与 adapter 均为 bf16
merged.save_pretrained("outputs/dpo_v1/merged")

# Round-trip 验证：加载合并模型，跑 20 条训练日志里的在线验证样本，
# 输出应与训练结束时一致；不一致即产物损坏，立刻报警而不是先发评测
```

#### 预防
- **保存后 round-trip 校验**（加载 → 复算几条样本 → 对比训练日志）作为所有训练任务的收尾强制步骤；
- adapter 文件大小加合理性检查（LoRA rank=64、32B 底座，adapter 不可能只有 2MB）。

---

## 阶段四：DPO 偏好对齐

### Bug #8：Reference Model 与 Policy 起点不一致 —— DPO 从第一步就在"空转"

**影响范围**：DPO 训练 ｜ **严重度**：高（训练无效但不报错，浪费整个训练周期）

#### 现象
DPO 第一个 step 的日志就反常：
- `loss = 0.31`（DPO 理论初始值应为 **ln(2) ≈ 0.693**，因为初始 policy=ref 时 margin=0）；
- `rewards/margins` 开局就有 4.7 的巨大偏移，`rewards/accuracies` 一开始就 0.92。

训练 2 epoch 后模型行为与 SFT 版几乎无差别，幻觉率纹丝不动。

#### 根因
两个叠加：
1. **ref_model 加载错了 checkpoint**：`--ref_model` 参数指向了底座 base model 路径而非 SFT 产物路径。
   policy 是 SFT 后的模型、ref 是原始底座，开局 margin 就不为 0，DPO 的相对信号从第一步就是错的；
2. 数据预处理曾尝试把对话**预先 tokenize 并拼好**再传入 DPOTrainer，而 TRL 对字符串字段
   （prompt/chosen/rejected）会**再套一次 chat template**——debug 时 decode 样本发现双重
   `<|im_start|>system` 前缀，token 序列已被污染。

#### 解决方案
```python
# 1) 数据只传"原文"字段，template 统一交给 trainer 内部处理
#    （保证 policy 与 ref 看到完全一致的 token 序列，杜绝双重模板）
dataset = Dataset.from_list([
    {"prompt": [{"role": "user", "content": q}],
     "chosen": [{"role": "assistant", "content": ans_good}],
     "rejected": [{"role": "assistant", "content": ans_bad}]}
    for ... ])

# 2) 启动参数核对：ref_model 必须显式指向 SFT checkpoint
#    python dpo_train.py --ref_model outputs/sft_stage2/final ...

# 3) DPO 开局 sanity check（写进训练脚本，第一个 step 自动断言）
assert abs(logs["loss"] - 0.693) < 0.05          # 初始 loss 必须接近 ln2
assert logs["rewards/margins"] < 0.2              # 初始 margin 必须接近 0
```

#### 预防
- "初始 loss ≈ 0.693、初始 margin ≈ 0" 是 DPO 训练的**物理常数级自检**，一行断言成本为 0；
- 任何含 reference model 的训练（DPO/KTO/ORPO），启动脚本里加"ref 与 policy 路径来源链打印"，人工确认。

---

### Bug #9：偏好对长度强相关 + β 过小 —— 学到"说长话"而不是"说对话"

**影响范围**：DPO 数据配比与超参 ｜ **严重度**：中（方向性漂移，效果不及预期）

#### 现象
DPO v1 训完（β=0.05, lr=5e-6, 8k 偏好对）：
- 幻觉率 12% → 11%，几乎没动；
- 平均回复长度 480 → **890 token**，翻倍；
- 评测里"格式完整性/内容详实度"上升，"事实准确性"持平；
- 人工抽检：模型爱堆砌背景知识、罗列清单，关键结论的编造率没降。

#### 根因
1. **chosen 与 rejected 长度强相关**：chosen 多为专家改写的详尽长答（均值 620 token），
   rejected 是模型自采样的简洁短答（均值 310 token）。DPO 的内在长度偏置让它学到
   "长 = 好"这一捷径信号；
2. **β=0.05 过小**，KL 约束太弱，风格漂移不受控地放大了长度捷径；
3. lr=5e-6 对 LoRA DPO 偏大，加剧过拟合偏好集。

#### 解决方案
```
v2 改造（按优先级）：
1. 数据平衡：统计偏好对长度差，|len_chosen - len_rejected| / max > 25% 的对
   （约 34%）用 LLM 把 rejected 重写为"长度相近但质量更差（保留该维度的缺陷）"的版本，
   或直接过滤；确保长度与胜负不相关（相关性 |ρ| < 0.1）
2. β：0.05 → 0.1；lr：5e-6 → 5e-7
3. 训练监控新增 avg_response_length 曲线——它突然单调上升 = 过拟合长度偏好的先行指标
4. 单维差异原则复查：每对 chosen/rejected 只在一个维度分高下
   （本轮维度 = 幻觉控制），混维度的对全部回炉
```
v2 结果：幻觉率 12% → 6.4%（达标），回复长度 480 → 510，稳定。

#### 预防
- 偏好对入库 CI 固化两项检查：**长度-胜负相关性**、**单维差异标注**（每对记录"本对考察的维度"）；
- 回复长度漂移监控是 DPO 过拟合的免费烟雾报警器。

---

## 阶段五：评测与数据闭环

### Bug #10：评测集泄漏进训练集 —— 离线 91 分，上线 72 分

**影响范围**：评测闭环 / 数据治理 ｜ **严重度**：极高（欺骗整个团队的项目决策）

#### 现象
SFT v3 报告：工单解析准确率 **91.4%**（v2 为 84.1%），团队认为达成 SFT 阶段目标。
灰度上线两周，业务方用**真实新工单**回归测试：准确率 **71.8%**，几乎没比 v2 好多少。
线上 badcase 里大量样本是模型"眼熟"的题——回复结构甚至措辞都和训练样本高度相似。

#### 根因
溯源发现：为冲刺指标，数据组新合成的 8000 条"工单改写 SFT 数据"中，**有 1300+ 条是从评测
golden set 的同源历史工单生成的**（同一批工单既被划入评测集，又被挖掘进训练数据）。
embedding 相似度 > 0.95 的"近克隆"样本直接把评测分数刷了上去。

数据治理缺口：
1. 训练集入库**没有与评测集的相似度排查环节**（规范文档里写了，但没落进流水线）；
2. 评测集没有版本冻结，golden set 边界靠"口头约定"；
3. 训练数据无血缘记录，出事后无法反查污染范围。

#### 解决方案
```python
# 1) 训练集入库门禁：全量样本对评测集做 BGE 向量检索
from FlagEmbedding import FlagModel
model = FlagModel('BAAI/bge-large-zh-v1.5')
sims = model.similarity(model.encode(train_texts), model.encode(eval_texts))
# sim > 0.90 → 直接剔除并记录
# 0.75 ~ 0.90 → 进人工审核队列
```
2. 评测集**版本冻结**（golden_v1.2 固定 hash），任何评测报告必须标注所用版本；
3. 训练数据全量记录血缘：`{来源工单ID, 生成方法, 版本, 时间}`，支持反查与回滚；
4. 上线流程增加一道**纯线上回流新样本**的二次验证（离线分数只作参考，不作验收）。

#### 预防
- "评测防泄漏"必须从规范变成**流水线里的硬门禁**——规范写在文档里的检查，等于没有检查；
- 离线分数与线上分数的 gap 要作为常态指标监控，gap 突然拉大即是泄漏/分布漂移信号。

---

## 汇总速查表

| # | 阶段 | Bug | 一句话根因 | 核心预防手段 |
|---|------|-----|-----------|-------------|
| 1 | 数据 | 跨文档注意力泄漏 | packing 无块对角 mask + EOS 用错 | packing 边界单测 |
| 2 | 数据 | CLI 命令全角化 | 标点归一化无保护区 | 清洗后 CLI 保真门禁 |
| 3 | 数据 | 脱敏映射不一致 | 映射按 chunk 作用域而非文档 | 占位符一致性校验器 |
| 4 | CPT | 灾难性遗忘 | 无通用 replay + lr 过大 | 每 epoch 双评测 + 早停 |
| 5 | CPT | 去重失效、PPL 虚低 | 分词 n-gram 失真 + 阈值失配 | 边界样本抽检 + PPL 异常告警 |
| 6 | SFT | user 轮算 loss | padding-only mask 套用到多轮 | decode(labels≠-100) 自验 |
| 7 | 工程 | LoRA 产物残缺 | ZeRO-3 保存未 gather + dtype 不一致 | round-trip 校验 + 文件大小检查 |
| 8 | DPO | ref/policy 起点不一致 | ref 加载错 checkpoint + 双重 template | 初始 loss≈0.693 断言 |
| 9 | DPO | 长度捷径 + β 过小 | chosen/rejected 长度强相关 | 长度相关性 CI + 长度漂移监控 |
| 10 | 评测 | 评测集泄漏 | 训练数据入库无防泄漏门禁 | 相似度门禁 + 版本冻结 + 血缘 |

## 一句话收束

**这类项目的 Bug 有一个共同模式：训练日志一切正常，错误发生在"数据构造"或"产物交接"的缝隙里。**
对策也只有一条：把每一处人工约定的规范（mask 规则、EOS 约定、防泄漏、起点一致性）都变成
流水线里的自动断言——**文档里写的检查等于没检查，CI 里跑的检查才是检查。**
