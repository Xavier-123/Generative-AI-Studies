# 模拟真实 Bug 清单与解决方案（10 例）

> **说明**：本文基于本项目（Qwen3-235B → Qwen3-32B 蒸馏、量化及昇腾全栈落地）的技术栈与四条主线，按流水线阶段推演的 10 个高概率真实 bug。现象、报错与排查路径均按工程实际还原，可直接用于工程预演与面试复盘素材。
>
> **覆盖范围**：主线一（数据，Bug 1–4）→ 主线二（Logits KD / On-Policy，Bug 5–6）→ 主线三（910B 分布式训练，Bug 7–8）→ 主线四（W8A8 + MindIE 部署，Bug 9–10）。
>
> 每条按统一结构组织：**现象 → 影响面 → 排查过程 → 根因 → 解决方案 → 预防措施**。

---

## Bug 1：教师 16 卡并发采样写共享 JSONL，行交错损坏 + 半条轨迹截断

- **所属阶段**：主线一 §3.2 教师采样协议（45 万原始轨迹落盘）
- **严重程度**：P1（数据资产损坏，静默丢失）

### 现象

教师在 2 机 16 卡上批量推理，每张卡的 worker 完成一个任务后把轨迹（prompt + thinking + response 的 JSON）`open("traj.jsonl", "a")` 追加写共享文件。采样结束后解析时大量报错：

```
json.decoder.JSONDecodeError: Extra data: line 37328 column 841 (char 39105)
json.decoder.JSONDecodeError: Unterminated string starting at: line 88214 column 1
```

统计原始轨迹约 44.7 万条（预期 45 万），逐行 `json.loads` 失败约 3000 行；更隐蔽的是部分行"能解析但内容错"——A 任务的 prompt 后半段接上了 B 任务的 thinking。

### 影响面

- 坏行直接丢导致种子任务覆盖矩阵出现空洞（hard 任务恰好采样次数最多、坏行最多，**越难的任务丢得越多**）；
- "能解析但错行"的毒样本混进下游，剪枝层把它当正常轨迹处理，浪费 14B 标注器算力且污染统计口径。

### 排查过程

1. 复现不了单条生成错误——同一个任务重跑输出正常 → 排除教师模型问题，锁定**落盘环节**；
2. 按行号 dump 坏行，发现行内容是两条 JSON 片段拼接，中间插入点不在行边界 → 并发写交错特征；
3. 查 worker 日志时间戳，两条写入相差 <1ms，且单条轨迹 JSON >4KB → 命中"非原子追加"条件。

### 根因

多进程 `append` 同一文件时，`O_APPEND` 只保证**定位**原子，不保证**写入**原子：单次 write 超过 PIPE_BUF/文件系统块约束时，两个进程的缓冲区可能交错落盘；worker 被kill/机器故障时缓冲区半行落盘形成"Unterminated string"。

### 解决方案

```python
# 每个 worker 只写自己的 shard，禁止共享文件句柄
out_path = f"traj/shard-{rank:05d}.jsonl"          # rank 0~15
with open(out_path, "a", encoding="utf-8") as f:
    f.write(json.dumps(record, ensure_ascii=False) + "\n")
    f.flush()
    os.fsync(f.fileno())                            # 防半行落盘，按批 fsync 控制开销
```

1. **一 writer 一文件**：16 个 shard 独立落盘，采样结束统一顺序合并；
2. **坏行可溯源**：每行 JSON 里带 `{"rank": r, "task_id": ..., "ts": ...}`，解析失败按 `task_id` 从种子池定位重采，只补 3000 个任务而不是重跑全量；
3. 解析器逐行 try-except，坏行位置与原因写入 `bad_rows.log`，重采后复核归零。

### 预防措施

- 数据落盘规范固化："永远不要多进程 append 同一文件"写入团队数据工程 checklist；
- 采样完成的 CI 检查项：行数对账（种子数 × n 加权）+ 全量 `json.loads` 扫描，坏行率 >0.1% 直接拦截。

---

## Bug 2：实体别名未归一，死环被误判成"有效反思"，剪枝整体失效

- **所属阶段**：主线一 §2.2(b) 实体层 → 环检测三判据
- **严重程度**：P0（核心机制失效且表现为"软失效"，不易察觉）

### 现象

剪枝 v1 上线后，死环率只从 ~65% 降到 ~58%（预期应降到 20% 以内）。抽 20 条"剪后仍超长"的轨迹，看到同一假设连续多轮：

> "等等，我再重新想想接入与移动性管理功能的问题……" → "不对，再看看 AMF 网元……" → "重新想 AMF 的会话句柄……"

状态机判了三轮"有效反思"全部保留。更严重的连锁反应：用这批数据蒸馏出来的学生，输出长度分布**不降反升**，TTFT 回归测试直接超标。

### 影响面

- 环检测三判据中的**判据②（信息增益）恒为假** → 死环判定逻辑形同虚设；
- "极简 CoT ~1.5K token"的数据目标失守，主线四 TTFT<300ms 的上游前提被破坏。

### 排查过程

1. 写最小死环单测：构造"同一假设换 3 种说法"的合成轨迹喂给 `dead_loop_detect`，发现每轮 `new_ent = arc.entities - ctx_ent` 都非空；
2. dump 实体层输出：`{"接入与移动性管理功能"}`、`{"AMF 网元"}`、`{"AMF"}` 三个集合互不相交 → 字符串 diff 把别名当成新实体；
3. 对人工金标 100 条做交叉验证：状态机召回的死环区间与人工标注重合率仅 ~40%，且漏检全部集中在"别名换说法"型死环。

### 根因

实体比较在**原始字符串**上进行，没有做 canonical 归一。教师多轮反思里对同一网元换写法（全称/缩写/带"网元"后缀）是常态，于是"零信息增益"判据被表面上的"新实体"骗过——正是项目文档里预警的坑，但 v1 的别名表只建了个种子没接进比较逻辑。

### 解决方案

```python
# 实体抽出后先归一，再参与集合运算（归一化是环检测正确性的前提，不是优化项）
def norm_entity(e: str, alias_map: dict) -> str:
    e = e.strip().lower()
    return alias_map.get(e, e)          # alias_map: AMF ← 接入(和)移动性管理功能 ← AMF网元

ctx_ent  = {norm_entity(e, ALIAS) for e in ctx_ent}
new_ent  = {norm_entity(e, ALIAS) for e in arc.entities} - ctx_ent
```

1. **别名表工程化**：3GPP 术语表 + 厂商文档做种子（网元/接口/协议条款号三类优先），badcase 挖漏补录；别名映射落库带版本号；
2. **比较口径全部换归一后集合**：`new_ent`、`same_hyp` 的实体元组比较同步改造；
3. **回归门禁**：人工金标 100 条的死环区间必须全命中，重跑剪枝 v2 → 死环率降到 18%，学生输出长度分布回到监控带内。

### 预防措施

- 归一化单测进 CI：任何实体层改动必须通过"换说法死环"用例；
- "实体字符串 diff" 审计日志：每轮 `new_ent` 抽样 1% 人工看，新增别名及时回填映射表。

---

## Bug 3：doc2query 种子与 golden set 同源泄漏，对齐率虚高 99.1%

- **所属阶段**：主线一 §3.1 种子池 / §4.2 效果口径
- **严重程度**：P0（交付指标造假级风险）

### 现象

v1 学生在分层 golden set 上算出 student/teacher pass@1 对齐率 **99.1%**——比项目基线 96.2% 还高。团队短暂庆祝后，线上真实工单的根因定位准确率只有 **82%**，协议类问题尤其差，且 badcase 集中在"题面换一种问法就不会"。

### 影响面

- 评测结论不可信，v1→v2 迭代方向被误导（按分层归因看"都很好"，找不到优化点）；
- 若按 99.1% 交付，线上翻车是交付事故。

### 排查过程

1. 按 §4.2 分层看：协议类对齐率 99.8%、根因类 98.5%——**两类同时异常高**，真实蒸馏里根因类应该是短板；
2. 对训练集与 golden set 做 embedding 相似度扫描：协议类有 1400+ 对样本相似度 >0.95，抽看发现题面几乎同构——都来自 TS 23.502 的**同一些 chunk**；
3. 追溯构建流程：golden set 的协议题由同一批规范文档人工出题，而种子池的 doc2query 也在切同样的文档——**考卷和教材同源**。

### 根因

golden set 构建时没有登记"来源禁用列表"：规范文档既做了 doc2query 种子（prompt 与答案直接来自 chunk），又做了 golden 人工出题的底料。模型背住了 chunk → 题面相似 → 虚高；真实工单的表述分布与文档措辞差异大，暴露真实能力。

### 解决方案

1. **物理隔离**：golden set 只允许两个来源——线上真实工单（脱敏）+ 未进种子池的文档章节；已在种子池用过的 chunk 进禁用列表，构建评测前强制校验；
2. **准入扫描 gate**：训练数据入库前与 golden set 全量做 embedding 相似度排查，阈值 0.85 以上人工复核、0.92 以上直接剔除；
3. 重建 golden set 后重评：对齐率回到 **96.2%**（与项目口径一致），根因类分层最低（~93%），v2 迭代方向恢复正确——往根因类砸精力的结论重新成立。

### 预防措施

- 评测集构建 SOP 第一条："先登记来源禁用列表，再开始出题"；
- 数据准入流水线把泄漏扫描做成强制 gate，与覆盖矩阵填充率检查并列。

---

## Bug 4：过程门 L5 judge 的 chat template 变更，审计结果一夜反转

- **所属阶段**：主线一 §3.4 五级 Unfaithful-CoT 检测（L5 教师审计）
- **严重程度**：P1（质检门静默失效）

### 现象

两种表现先后出现：

- **阶段 A**：升级推理框架后，L5 审计 PASS 率从 92% 跳到 99%+，与人工抽检（500 条校准集上一致率实测跌破 70%）严重矛盾——judge 变成"什么都放行"；
- **阶段 B**：回滚框架后 FAIL 率又飙到 60%，大量正常轨迹被杀，同任务兄弟轨迹不够补位，RFT 产出骤降。

### 影响面

- 过程门第五级（最后一道软门）要么形同虚设（毒样本入库，学生学坏推理链），要么误杀率失控（goodcase 被杀、产出塌方）——两个方向都是数据资产事故。

### 排查过程

1. 固定 10 条已知答案的探针轨迹（5 条 faithful / 5 条 unfaithful）反复调用 judge，PASS/FAIL 随框架版本翻转 → judge 模型本身没变，变的是**调用方式**；
2. dump judge 原始输出：新版框架默认启用 Qwen3 的 thinking 模式（`enable_thinking` 模板开关），输出带 `<think>…</think>` 段；解析器在全文里正则找 `PASS|FAIL`，thinking 段里的中间词"如果 PASS 则…"被误命中 → 阶段 A 假 PASS；
3. 旧版模板里系统提示词（审计指令 + 输出格式约束）没被渲染进 prompt（模板变量名变更后静默为空）→ judge 退化成开放解题，自作主张输出"FAIL"长文 → 阶段 B 误杀。

### 根因

judge 调用没有固化 chat template 版本与采样参数；结构化输出解析用"全文正则 + 失败 fallback 默认 PASS"的宽容策略，把模板问题掩盖成了静默错误。

### 解决方案

```python
# 1) judge 服务化：唯一入口，template/参数固化在服务端配置并带版本号
resp = judge_client.audit(traj, given_answer=gold,
                          template_version="v7", temperature=0.0)

# 2) 严格解析：thinking 段剥离后再匹配，解析失败必须报错而不是 fallback
body = strip_think(resp)
m = re.fullmatch(r"\s*(PASS|FAIL)\b.*", body, re.S)
if not m:
    raise JudgeParseError(resp)      # 计入监控，进人工队列
```

3. **双 judge 仲裁保留**：不同模板/温度的第二个 judge 与主判不一致 → 人工队列（原设计是对的，问题在于两个 judge 都被 template 污染后"一致地错"——所以探针轨迹集才是根本防线）。

### 预防措施

- 每周跑 500 条人工校准集回归，一致率 <85% 告警（原定指标真正接上告警）；
- 探针轨迹集（已知标签的小样本）放进 judge 服务的健康检查，每次模板/框架变更自动触发；
- LLM 输出解析一律"失败即报错"，禁止静默 fallback。

---

## Bug 5：Top-32 Logits 离线存储的双重温度缩放 + 尾部质量丢弃，KL loss 发散

- **所属阶段**：主线二 Top-32 Logits KD（离线截断 + 动态量化存储，I/O -85%）
- **严重程度**：P1（训练不收敛，定位周期长）

### 现象

蒸馏训练启动后：CE loss 正常下降，**KD loss 先降后震荡发散**；学生输出的采样多样性崩坏——同一 prompt 下反复生成同一 token 串。仓库里 Top-32 存储文件比预估大 ~15%（排查线索之一）。

### 影响面

- 分布级对齐（学生学教师"怎么想"的不确定性）整体失效，96.2% 里属于 Top-K Logits KD 的那一半贡献拿不到；
- 混乱的温度语义还污染了 On-Policy 迭代的重打分数据。

### 排查过程

1. 冻结 KD 分支只训 CE：一切正常 → 问题在 KD 数据或 KD loss 实现；
2. 取一个 sanity batch，学生侧前向拿在线 logits，与离线存储的 Top-32 对拍：**同一位置的分布形状对不上**——离线值整体偏"尖"；
3. 追教师侧导出代码：导出时先 `logits / T`（T=0.7）再 `softmax`，存的是**缩放后的概率**；而训练侧 KD loss 拿到存储值后按标准 KD 公式又做了一次 `log(p / T)` —— 温度被用了两次；
4. 另一个发现：Top-32 截断后剩余尾部（占概率质量 ~2%）直接丢弃、没有 renormalize，训练时这 2% 的目标质量凭空消失，学生被推向"把 100% 概率压在 Top-32 内"，与多样性崩坏现象吻合；存储偏大是因为存概率用了 fp32 而不是计划的 fp16。

### 根因

存储协议定义含糊（"存 logits 还是存 softmax 后的概率"没有写成 schema），温度缩放归属不清导致**教师侧、训练侧各做一次**；截断归一化缺失是设计遗漏。

### 解决方案

```python
# 存储协议 v2：存 raw logits（fp16），温度作为元数据，截断后 renormalize
record = {
  "schema": "topk_logits_v2",
  "temperature": 0.7,                       # 只存不乘，缩放只发生在训练侧 loss 里一次
  "indices": top32_idx,                     # int32
  "logits": raw_top32_logits.astype(np.float16),   # fp16，写盘前校验 range
  "tail_mass": float(1.0 - top32_prob_sum),        # 尾部质量存下来参与 KL
}
```

1. 训练侧统一：`p_t = softmax(z_top32 / T)`，loss = `T² · KL`，温度**只出现一次**；
2. Top-32 概率 renormalize（除以 top32 概率和），尾部质量作为单独项并入 KL 的尾部惩罚，恢复正确分布形状；
3. **对拍单测**：随机抽 100 条样本，教师在线前向重算 Top-32 与离线存储逐位比对（fp16 容差 1e-2），不过不许开训。

### 预防措施

- 存储格式强制带 schema 版本号，读写两侧 schema 校验；
- DataLoader 每 epoch 开头跑一次 sanity batch 对拍教师在线前向，分布 KL > 阈值立即断训。

---

## Bug 6：On-Policy 重打分管道的 token 错位——文本往返 re-tokenize 吃掉特殊 token

- **所属阶段**：主线二 Iterative On-Policy 轨迹重打分
- **严重程度**：P1（重打分结果不可信，且难以察觉）

### 现象

On-Policy v1 迭代：学生采样 → 文本化 → 教师重打分 → 过滤 → 增量蒸馏。跑完一轮发现重打分得分与轨迹质量明显不相关：人工看是"干净正确"的轨迹拿到低分，含糊轨迹反而高分。更怪的是部分轨迹打分时长度比原文**多 1~2 个 token**。

### 影响面

- 重打分过滤等于随机过滤，"抑制长程累积误差"的 On-Policy 闭环第一轮就失效；
- 错位样本进入增量训练，KL 项在错误位置对齐，引入噪声梯度。

### 排查过程

1. 取一条"好轨迹低分"样本逐 token 对比：学生输出文本里 `，` 后多了空格、`<|im_end|>` 变成了**字面字符串**而不是特殊 token id；
2. 复现管道：学生（MindIE 采样）→ `decode()` 成文本 → 教师侧 `tokenizer(text)` 重新编码——re-tokenize 时 `add_special_tokens=True` 自动加了 BOS（长度 +1），文本化时特殊 token 已转义成字面量（又多 1 token）；
3. 再看 batch 组织：学生侧 left-padding、教师打分侧 right-padding，attention mask 口径不一致，logit 取的位置整体偏移。

### 根因

打分管道在"学生输出"与"教师输入"之间做了一次**文本往返**（decode → re-encode），特殊 token 语义丢失 + padding 方向不一致，导致教师实际打分的 token 序列和学生采样的序列不是同一个。

### 解决方案

```python
# 全链路透传 token id，禁止 decode/re-encode 往返
out = student_engine.generate(input_ids, return_token_ids=True)   # 保留 ids
scores = teacher_scorer.score(input_ids=student_input_ids,
                              output_ids=out.token_ids,           # 直接消费 ids
                              padding="left")                     # 与学生侧统一
```

1. 学生采样接口改造为同时返回 `token_ids`，打分侧原样消费；
2. padding 方向全局统一 left-padding，attention mask 随 ids 一并传递；
3. **对拍用例**：10 条样本走"教师在线前向"与"重打分管道"双路，Top-32 索引必须完全一致，纳入上线检查。

### 预防措施

- 团队规范：任何涉及 logits/打分的管道，token id 全链路透传；"文本往返 token 化"必须配对拍测试；
- 打分结果与轨迹元数据（长度、熵）做自动 sanity 统计：打分后长度 ≠ 原长即告警。

---

## Bug 7：MindSpeed FlashAttention 静默回退 + bf16 长序列 NaN，吞吐假达标与训练中断

- **所属阶段**：主线三 910B 分布式训练（FusionAttention / 16K 长序列）
- **严重程度**：P1（性能造假 + 训练崩溃，两个复合问题）

### 现象

两个复合现象：

- **性能侧**：FusionAttention 开关已置 true，但 16K 训练吞吐只提升 ~6%（预期 +28% 级别）；profiler 里 attention 部分看到的是通用 matmul + 手工 softmax，**没有 FA 融合 kernel**；
- **稳定性侧**：一台机器上 16K 训练至 step ~1400 出现 `loss=NaN`，随后梯度全 NaN，训练中断。

### 影响面

- 吞吐报告失真（把"配置生效"当成了"已验证"），主线三"NPU 利用率 +28%、吞吐 +2.1x"的基线根本没建立；
- NaN 中断在双机 16 卡下浪费大量机时（每次崩溃回退 checkpoint 重跑）。

### 排查过程

1. profiler kernel 名单比对：FA 融合算子不存在 → 确认回退；查 MindSpeed 日志发现一行被淹没的 warning：输入 attention mask 为自定义 bool 形态、不满足融合算子约束，**静默 fallback 到 eager 实现**；
2. NaN 定位：挂 PyTorch autograd anomaly + 逐步 hook，NaN 首次出现在长样本（>14K）的 attention softmax 之后；对照实验：同一数据截断到 8K 稳定，16K 才触发 → 长序列下 mask 边界处理 + bf16 数值域问题。

### 根因

- **回退**：`use_flash_attention` 只在输入形态完全匹配时生效，自定义 mask 分支不满足算子约束时框架**静默降级**，训练照跑、结果正确、只是慢——没有任何硬报错；
- **NaN**：bf16 动态范围下，超长序列 + 掩码边界（全掩码行参与 softmax）产生数值异常；训练侧又没有梯度裁剪与 NaN 检测兜底。

### 解决方案

```bash
# 1) 禁止静默回退：不满足条件直接报错，让配置问题在启动期暴露
export MINDSPEED_ATTENTION_FALLBACK=ERROR     # 回退即 raise
# 2) mask 形态改造为融合算子支持的最小掩码形态；升级 CANN/ops 包版本
```

```yaml
# 3) 稳定性三件套
clip_grad: 1.0
loss_scale: dynamic
nan_hook: per_step            # 每 step 检测 loss/grad NaN，命中即回退上一 checkpoint 并跳批
```

4. 改造后复测：FA 融合 kernel 出现在 profiler，吞吐 +28%、NPU 利用率对齐项目口径；16K 全程训练不再 NaN。

### 预防措施

- **算子生效检查常态化**：每次环境（CANN/MindSpeed/ops）变更后，先 profile 5 个 step 核对 kernel 名单，再放训练任务；
- NaN hook + checkpoint 自动回退跳批作为长训标配；环境升级记录与吞吐基线绑定（吞吐不达基线 95% 不开正式训练）。

---

## Bug 8：Ulysses 序列并行规划踩坑——heads 不整除 + SP 组跨机，通信吃掉全部收益

- **所属阶段**：主线三 910B 双机 16 卡 16K 训练（Ulysses 序列并行）
- **严重程度**：P2（配置试错浪费机时 + 吞吐倒退）

### 现象

为撑 16K 上下文，首选 SP=16（16 卡全做序列并行）：启动直接报错

```
ValueError: num_attention_heads (40) is not divisible by sequence_parallel_size (16)
```

改成 SP=8 + DP=2 后能跑通，但吞吐比**纯 DP=16 不开 SP** 还低 ~15%；观察 HCCL 通信面，AllToAll 时间占比 >40%，且跨机流量巨大。

### 影响面

- 16K 端到端蒸馏的并行方案反复试错，烧掉数天机时；错误方案下训练虽然"能跑"，实际比不开 SP 更慢——配置错误以性能倒退而非报错的方式呈现。

### 排查过程

1. 查模型结构：Qwen3-32B `num_attention_heads=40`、`num_key_value_heads=8`（GQA）——40 不能被 16 整除，SP=16 直接不可行（Ulysses 按 attention head 切分，AllToAll 聚合 QKV）；
2. SP=8 时 40/8=5 heads/rank、KV 8/8=1 head/rank，整除没问题——那通信为什么爆？查进程分组：SP group 的 8 个 rank **横跨两台机器**，AllToAll 走跨机 RDMA，而 Ulysses 的收益前提是 AllToAll 尽量在高速互联（单机内）完成；
3. 算通信账：16K 序列 × SP=8，每步每卡 AllToAll 两次（QKV 前向 + 反向），跨机带宽只有机内互联的几分之一——收益全被吃掉。

### 根因

- 不整除：SP 必须满足 `heads % sp_size == 0`（GQA 下 KV heads 也要能整除或可复制），40/16 不成立；
- 拓扑错配：Ulysses 的 AllToAll 对通信拓扑敏感，SP 组跨机时序列并行变成"分布式通信竞赛"，本地收益抵不过跨机开销。

### 解决方案

```
最终并行配置：world_size=16 = DP=2 × SP=8，SP group 绑定单机内 8 卡
- 单机 8 卡 SP=8：heads 40/8=5、KV 8/8=1，整除 ✓
- 16K 序列切到每卡 2K，910B 64GB 显存放得下（激活 + optimizer offload 组合）
- AllToAll 全部在机内高速互联完成，跨机只剩 DP 的梯度 AllReduce
```

复测：吞吐较纯 DP 提升明显（16K 长样本上 SP=8 单机方案收益兑现），长序列显存压力解除，满足"16K 上下文端到端蒸馏"目标。

### 预防措施

- **先算账再定并行**：建一张并行策略决策表（heads 整除约束、显存估算、通信量模型 × 拓扑），改配置必须过表；
- 并行配置固化进启动脚本模板 + 注释写明约束来源，新人不自由发挥；
- 任何新并行配置先跑 30 分钟 benchmark 与上一版对比，吞吐不升不进正式训练。

---

## Bug 9：W8A8 校准集用通用语料，协议术语 token 精度崩

- **所属阶段**：主线四 协议敏感型 W8A8 量化（模型 ~34GB，目标损耗 <0.3%）
- **严重程度**：P0（领域精度事故）

### 现象

量化流水线跑通：通用评测集（C-Eval 类 + 通用对话）几乎无掉点，但**领域 golden set 掉 4~7 个点**。badcase 高度集中：

- 协议条款引用错乱："TS 23.502" 输出成 "TS 23.50?"、条款号张冠李戴；
- 网元名幻觉："SMF" 写成相近形 token，"N26 接口"被替换成不存在的接口名；
- 复现规律：**训练数据里低频的领域术语（rare token）几乎全军覆没**，高频通用词安然无恙。

### 影响面

- "精度损耗 <0.3%"的目标失守 10 倍以上；协议引用错误对通信运维/客服场景是致命错误（误导现场处置），不可上线。

### 排查过程

1. 分桶评测：按 token 频率把 golden set 拆"高频/中频/rare"三桶——掉点全在 rare 桶，定位到词表稀疏区；
2. 抓量化前后的 activation 分布：领域术语对应通道存在**显著 activation outlier**（幅度比均值高 1~2 个量级），而校准时用的通用中文语料里这些通道几乎不激活 → scale 没有覆盖 outlier；
3. 确认量化配置：全模型 per-tensor 粗粒度 scale + embedding/lm_head 也一并量化——outlier 通道被夹逼，rare token 的 logit 直接畸变。

### 根因

三个因素叠加：校准集分布与领域分布错配（通用语料看不到协议术语的激活尖峰）+ per-tensor 粒度太粗（outlier 与普通通道一刀切）+ 对词表敏感的 embedding/lm_head 不该参与激进量化。

### 解决方案

```yaml
# 量化配置 v2
calib_dataset: domain_1024        # 领域校准集：剪枝后训练数据的 prompt + 告警表 + 命令文本，1024 条
weight_quant: per_channel         # 权重 per-channel
act_quant: per_token_dynamic      # 激活 per-token 动态量化
skip_layers: [embed, lm_head]     # 词表相关层跳过量化（或高精度保留）
```

1. 校准集换成领域语料（覆盖 5GC 术语、告警表、MML 命令三类文本形态），重算 scale；
2. 粒度升级 per-channel / per-token；embedding 与 lm_head 跳过量化（这两层对 rare token 的 logit 保真最关键）；
3. 复测：领域 golden set 损耗回到 **<0.3%**，rare token 桶单独回归全绿；模型体积 ~34GB 维持达标。

### 预防措施

- 量化验收强制**双评测集**：通用 + 领域各自设 gate，只看通用集不许放行；
- rare-token 子集（领域术语词表切片）单列回归项；校准集构成写入量化 SOP，禁止用通用语料"顺手"校准。

---

## Bug 10：MindIE 上线压测 TTFT 800ms，三个因素叠加超标

- **所属阶段**：主线四 MindIE 部署（PagedAttention + Chunked Prefill，目标 TTFT<300ms）
- **严重程度**：P0（交付硬指标不达标）

### 现象

4 卡 910B 部署后压测：**TTFT P50 ~520ms、P99 ~1100ms**，远超 300ms 目标。逐项检查配置——Chunked Prefill"开了"、thinking budget"配了"、PagedAttention"默认启用"——单看每一项都"没问题"，但指标就是崩的。并发爬升时 P99 恶化尤其剧烈。

### 影响面

- 交付核心指标（TTFT<300ms、P99 降 68%）不达标，直接卡验收。

### 排查过程

按 TTFT 预算分解逐段计时（首 token = 排队 + prefill + 调度），分别归因：

1. **prefill 段过长**：抓 MindIE 服务日志，单请求 prefill 时间 ~300ms+。input 长度统计发现平均 ~4K token——系统提示词（含协议检索模板）+ 告警表 + 长题目。而 thinking budget 只限制了**生成**长度，前置 prefill 的 token 数没人管；
2. **排队段恶化**：chunked prefill 的 chunk size 配了 8192——一个请求的 prefill 基本一次吃完整个 chunk，等于没切片，长 prefill 独占推理单元，后续请求排队时间在并发下爆炸（P99 恶化的主因）；
3. **重复 prefill**：prefix cache 未开启，多轮会话每轮都从头 prefill 相同的系统提示词；同时抽查线上流量发现约 12% 请求的实际 thinking 输出超过 budget——**这批请求来自数据 v1 训练的灰度实例**（剪枝失效批次混入训练的那批，见 Bug 2 的连锁影响），长输出风格未被完全矫正。

### 根因

三个独立问题叠加：prefill 输入长度失控（只管了生成侧）+ chunk size 与 PagedAttention block 不对齐导致切片形同虚设 + prefix cache 关闭造成固定前缀重复计算；另有少量灰度实例权重版本不一致放大了长尾。

### 解决方案

```yaml
# MindIE 配置 v2
chunked_prefill_size: 2048        # 与 PagedAttention block 对齐，长 prefill 真正切片
prefix_caching: enable            # 固定系统提示词进缓存，多轮会话免重复 prefill
shared_system_prefix: true        # 协议检索模板统一为共享前缀
thinking_budget: 1024             # 请求级 + 引擎级双保险（引擎级兜底防请求侧漏配）
```

1. **输入侧**：系统提示词模板压缩（协议检索结果改为引用式短模板），平均 input 从 ~4K 降到 ~1.8K；
2. **切片侧**：chunk size 调 2048 并与 block 对齐，长 prefill 让出推理单元，排队时间大幅下降；
3. **缓存侧**：prefix caching 打开，固定前缀只算一次；
4. **版本侧**：灰度实例统一回滚到 v2 剪枝数据训练的权重，消灭长输出残留。

复测：TTFT P50 ~180ms、P99 ~290ms，吞吐同步提升（chunked prefill 真正生效后 GPU/NPU 利用率更平稳），交付达标。

### 预防措施

- **TTFT 预算分解表**：目标 300ms 拆到"排队 / prefill / 调度"三段，每段单独压测基线，超段即定位到段；
- 上线前跑配置回归清单（chunk 对齐、prefix cache、budget、权重版本一致性四项必查）；
- 权重版本指纹写入服务健康检查，防止灰度/正式混布。

---

## 附：十条 Bug 速查表

| # | 阶段 | 一句话根因 | 关键解法 | 预防锚点 |
|---|---|---|---|---|
| 1 | 数据采集 | 多进程 append 共享 JSONL 写交错 | 一 writer 一 shard + fsync + 坏行溯源重采 | 行数对账 CI |
| 2 | 剪枝 | 实体别名未归一，信息增益判据失效 | canonical 别名表 + 归一后集合运算 | 归一化单测进 CI |
| 3 | 评测 | 种子与 golden 同源泄漏，99.1% 虚高 | 来源禁用列表 + embedding 泄漏扫描 gate | 评测集构建 SOP |
| 4 | 质检 | judge chat template 变更 + 解析 fallback 静默 | judge 服务化固化模板 + 解析失败即报错 | 探针轨迹健康检查 |
| 5 | KD | 存储概率又做一次温度缩放 + 尾部质量丢弃 | raw logits schema v2 + renormalize + 对拍单测 | sanity batch 断训门 |
| 6 | On-Policy | 文本往返 re-tokenize + padding 错位 | token id 全链路透传 + 统一 left-padding | 双路 Top-32 对拍 |
| 7 | 训练 | FA 静默回退 + bf16 长序列 NaN | fallback=ERROR + clip_grad + NaN hook | 算子生效检查常态化 |
| 8 | 并行 | SP=16 不整除 heads；SP 组跨机通信吃收益 | DP=2×SP=8 绑单机 | 并行决策表 + benchmark 门槛 |
| 9 | 量化 | 通用语料校准 + per-tensor，rare token 畸变 | 领域校准集 + per-channel + 跳过 embed/lm_head | 通用/领域双评测 gate |
| 10 | 部署 | prefill 失控 + chunk 不对齐 + prefix cache 关闭 | 预算分解 + chunk=2048 对齐 + prefix caching | TTFT 分段压测基线 |

> **共性规律**（面试收束用）：十条 bug 里，**6 条是"静默失效"**——配置写着"已开启"但实际没生效（Bug 4/5/6/7/9/10），靠报错找不到，只能靠**对拍（double-path 校验）+ 探针样本 + 分解基线**三类手段兜住；**4 条是数据资产问题**（Bug 1/2/3/9），共同根因是"分布错配/口径不清"。工程防线总结成一句话：**凡是两个系统交界处（存储↔训练、采样↔打分、训练↔量化、数据↔评测），必须有对拍机制；凡是静默 fallback，必须改成显式报错。**
