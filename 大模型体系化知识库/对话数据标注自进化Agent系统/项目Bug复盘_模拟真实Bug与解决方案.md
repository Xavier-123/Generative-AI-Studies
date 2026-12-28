# 项目 Bug 复盘：模拟真实 Bug 与解决方案

> **项目**：基于自进化 Agent 的数据合成与标注系统
>
> **说明**：本文是依据项目架构描述**模拟**出的典型 Bug 场景，用来梳理各模块容易踩的坑及解法。文中代码为示意代码，数字为示例值，可按实际情况替换。

## 总览

| # | 模块 | 现象 | 根因 | 修复 |
|---|------|------|------|------|
| 1 | Multi-class GRPO | 优势全是 `nan`，迭代不动 | temperature 被评测改成 0，K 条轨迹全同；API 失败被当成答错 | 解码参数按调用点传入；零方差组显式处理；失败 ≠ 答错 |
| 2 | 自适应反馈调节 | 门槛在两个值间抖动，经验库忽胖忽瘦 | 用 16 条样本的 batch 准确率驱动阶跃函数 | EMA + 连续门槛 + 滞回 |
| 3 | TextGrad 反思 | `JSONDecodeError` 整轮作废；Prompt 越滚越长 | 输出无容错；修正意见只追加不更新 | 结构化输出 + 带错误反馈的重试；输出改为编辑指令；Prompt 分槽位设预算 |
| 4 | 评测口径 | 准确率虚高；门禁放行了线上变差的版本 | 解析失败的样本被剔出分母；门禁只测主分类不测级联 | 解析失败算错 + 标签注册表；门禁评测完整链路 |
| 5 | 易错类别发现 | 二分类数据集配错对 | 混淆矩阵下标写反；易分类别判据用错；小样本 | 命名函数 + 手算单测；precision 置信下界；最小支持度 |
| 6 | 黄金集门禁 | 同版本结论翻转；过拟合黄金集 | 带噪点估计直接比较；反复过门禁 | 贪心评测 + McNemar；锁箱集；轮换黄金集 |
| 7 | 经验库混合检索 | 向量分支关掉也没影响 | 分数量纲不一致；候选池有偏；中文没分词 | RRF；各路独立候选；jieba |
| 8 | 经验库剪枝 | 剪枝后掉点；规则"变脸" | 无保护期；计数丢更新；索引用 `ntotal` 当 ID | 保护期 + 软删除；原子自增；稳定主键 + 逻辑删除 |
| 9 | 动静隔离 | 线上新旧版本混杂；规则丢失 | 运行期不刷新；非原子发布；多写者读改写 | 版本化 release + 原子指针；单写者事件日志 |

---

## Bug 1：GRPO 采样出的 K 条轨迹完全相同，优势计算出现 NaN

**模块**：非参数化 Multi-class GRPO　**严重程度**：高　**发现方式**：日志告警 + 迭代曲线异常

### 现象

- 编译期日志里 `advantage` 字段大量是 `nan`，偶尔崩溃：`ValueError: probabilities contain NaN`（按优势加权抽取轨迹时触发）。
- 不崩的时候，反思 Agent 拿到的"正轨迹 / 逆轨迹"其实是同一条轨迹重复了 8 遍，提炼出的经验很空泛（"要仔细分析客户意图"），迭代 50 轮准确率基本不动。
- 修掉 NaN 之后还有"幽灵问题"：每次 API 抖动（超时率超过 3%）的那几轮，提炼出的经验明显变差，方向甚至是反的。

### 定位过程

1. 给每条轨迹做 hash，统计每个 group 内的唯一轨迹数：**96% 的 group 只有 1 种轨迹**。
2. 把实际发出的请求参数打出来：`temperature: 0.0`。
3. 追调用链：`evaluate_golden()` 里为了让评测可复现，直接改了共享 client 的默认参数；而 `sample_group()` 没有显式传 temperature，依赖默认值。编译期流程是"先评测、再采样"，于是采样全程是贪心解码。

### 根因

```python
class LLMClient:
    def __init__(self, model):
        self.default_params = {"temperature": 0.7}

    def chat(self, messages, **overrides):
        params = {**self.default_params, **overrides}
        ...

def evaluate_golden(client, prompt, golden):
    client.default_params["temperature"] = 0.0     # ① 改了共享状态
    ...

def sample_group(client, prompt, sample, k=8):
    trajectories = []
    for _ in range(k):
        try:
            trajectories.append(client.chat(build_messages(prompt, sample)))   # ② 没传 temperature
        except Exception:
            trajectories.append("")                  # ③ 调用失败被当成"答错"
    rewards = np.array([1.0 if extract_label(t) == sample.label else 0.0 for t in trajectories])
    advantages = (rewards - rewards.mean()) / rewards.std()   # ④ 全对 / 全错时 0/0
    return trajectories, advantages
```

四个问题叠在一起：

1. **temperature 被污染**：采样变成贪心解码，K 条轨迹完全一样。
2. **零方差未处理**：轨迹全同 → 奖励全 0 或全 1 → `std = 0` → `0/0 = nan`。即使 temperature 正常，二值奖励下"全对"和"全错"的样本组内方差也是 0，这是 GRPO 的固有情况，必须显式处理。
3. **失败 ≠ 答错**：API 超时被 `except` 吞掉后返回空串，提取不出标签 → `reward = 0`，被反思 Agent 当成负例。抽中的"逆轨迹"实际是空的，反思 Agent 就对着一个空轨迹编"它为什么错"。
4. 共享可变配置：解码参数这种关键配置跟着共享对象走，而不是跟着调用点走。

### 解决方案

```python
@dataclass(frozen=True)
class DecodeConfig:
    temperature: float
    top_p: float = 1.0

EVAL_DECODE = DecodeConfig(temperature=0.0)
SAMPLE_DECODE = DecodeConfig(temperature=0.8, top_p=0.95)

def sample_group(client, prompt, sample, k=8, decode=SAMPLE_DECODE):
    trajectories, failed = [], 0
    for _ in range(k):
        out = chat_with_retry(client, build_messages(prompt, sample),
                              decode=decode, retries=3, backoff="exp_jitter")
        if out is None:
            failed += 1                      # 失败单独记，不进奖励计算
        else:
            trajectories.append(out)
    return trajectories, failed

def compute_advantages(rewards, eps=1e-4):
    r = np.asarray(rewards, dtype=np.float64)
    if r.std() < eps:                        # 全对或全错：组内没有对比信号
        return np.zeros_like(r), False
    return (r - r.mean()) / (r.std() + eps), True
```

配套的流程规则：

- **有失败轨迹的组**：整组本轮不参与对比，并计入 API 失败率监控；失败率超过阈值时暂停本轮迭代，不要用残缺的组算均值。
- **零方差的组**：全对 → 本轮跳过（省掉反思开销）；全错 → 送入"难样本池"，交给后面的易错类别二分类 Agent 处理（正好对应分层架构的设计）。
- 解码参数按调用点显式传入（不可变的 `DecodeConfig`），禁止修改共享 client 的状态。

### 效果

- 零方差组占比从 96% 降到约 30%，剩下的全是真·全对的简单样本，直接跳过，反思开销下降约 30%。
- API 抖动时提炼的经验不再"反向"，迭代曲线平稳。

### 复盘要点

- GRPO 的信号来自**组内方差**。temperature = 0、K 太小、奖励全同，任何一个都会让信号消失。遇到"优化不动"，先看 group 内的唯一轨迹数。
- 二值奖励函数里最忌讳把"调用失败"当成 0。"失败"和"答错"必须是两种状态。

---

## Bug 2：自适应更新门槛在临界点反复抖动

**模块**：自适应反馈调节　**严重程度**：中　**发现方式**：经验库规模曲线异常

### 现象

- 设计是"batch 准确率低 → 降低更新门槛（探索）；准确率高 → 收紧门槛（利用）"（门槛指候选经验规则在校验 batch 上的净提升分需要超过多少才会沉淀）。
- 实际运行后经验库的规模曲线是阶梯状的：某几轮一下子涌进几十条规则，接下来十几轮一条不进，然后又涌进一批。
- 涌进来的那批规则质量明显更差，很多是针对单条样本的"特例规则"，最后要靠黄金集门禁才拦住。

### 定位过程

把每轮的 batch 准确率和对应门槛画在一张图上：batch 准确率在 0.6 附近上下跳（batch size = 16，准确率的粒度就是 1/16 = 6.25%），门槛随之在 0.3 / 0.7 两个值之间来回切换。

### 根因

```python
def get_threshold(batch_acc):
    if batch_acc < 0.6:
        return 0.3      # 低准确率：探索
    return 0.7          # 高准确率：利用
```

- 16 条样本的 batch 准确率，标准误约 `sqrt(0.6 × 0.4 / 16) ≈ 12%`，根本不足以判断"当前处于哪个区间"。
- 门槛是**阶跃函数**，临界点附近输入的微小噪声会让输出在两个极端之间跳变，没有滞回。
- 形成正反馈：门槛一低，那几轮产生的特例规则大量沉淀 → 这些规则拉低后续准确率 → 准确率回落到低区间 → 门槛继续偏低。

### 解决方案

```python
class AdaptiveThreshold:
    """用平滑后的准确率驱动连续门槛。"""

    def __init__(self, alpha=0.2, lo=(0.45, 0.25), hi=(0.85, 0.65)):
        self.alpha = alpha               # EMA 系数，越小越平滑
        self.lo, self.hi = lo, hi        # (准确率, 门槛) 的两个锚点
        self.ema = None

    def update(self, batch_acc: float) -> float:
        self.ema = batch_acc if self.ema is None \
            else (1 - self.alpha) * self.ema + self.alpha * batch_acc
        (a0, t0), (a1, t1) = self.lo, self.hi
        ratio = min(max((self.ema - a0) / (a1 - a0), 0.0), 1.0)   # 区间外截断
        return t0 + (t1 - t0) * ratio                              # 准确率越高，门槛越高
```

- 用 EMA（或最近 N 个 batch 的滑动窗口）代替单 batch 的点估计。
- 门槛改为连续函数（线性 / sigmoid），避免阶跃；如果确实需要"区间"语义，加滞回：进入高准确率区间和退出高准确率区间的阈值不同。
- 门槛只决定"准入"，规则的泛化性要由独立校验保证：候选规则必须在一批**没参与提炼的**样本上验证有效才沉淀。

### 效果

门槛曲线平滑，经验库规模近似线性增长，特例规则占比明显下降。

### 复盘要点

任何"根据当前指标切换策略"的逻辑，都要问三个问题：估计量的噪声有多大？切换函数是否连续？有没有滞回？

---

## Bug 3：反思输出的 JSON 解析失败，且 Prompt 只增不减

**模块**：TextGrad 文本梯度反思　**严重程度**：高　**发现方式**：编译期任务报错 + 成本告警

### 现象

- 编译期任务每隔几轮就报 `json.JSONDecodeError`，整轮反思作废，但采样那部分（K × N 次 API 调用）的钱已经花了。跑一晚上 200 轮，大约 15% 的轮次在空转。
- 修掉解析问题之后又发现：Prompt 长度随迭代轮次线性增长，150 轮后约 9k tokens，单次调用成本和延迟是初版的 4 倍以上，而且准确率不升反降。

### 定位过程

- 统计失败样本：70% 是**输出被截断**（`finish_reason == "length"`，`max_tokens=1024`），其余是外面包了一层 Markdown 代码围栏、尾随逗号、字符串里有未转义的换行。
- 截断比例随 Prompt 变长而上升：Prompt 里的规则越多，反思 Agent 在输出里引用的内容就越多。
- 翻 Prompt 的迭代历史：每轮都把"修正意见"整段追加到 Prompt 末尾，从来不删不改。

### 根因

```python
def reflect_and_apply(client, prompt, weighted_trajectories, iteration):
    raw = client.chat(reflection_messages(prompt, weighted_trajectories), max_tokens=1024)
    opinions = json.loads(raw)                        # ① 直接 loads，没有任何容错
    prompt.sections.append(                           # ② 只追加
        f"## 第 {iteration} 轮修正意见\n" + "\n".join(opinions)
    )
    return prompt
```

1. 反思输出没有用结构化输出，也没有容错解析；一处格式问题导致整轮作废。
2. Prompt 被当成"日志"在累积。TextGrad 的修正意见本意是"梯度"，应该用来**更新** Prompt，而不是直接**拼**到 Prompt 上。结果后期的意见和早期的意见互相矛盾，模型无所适从。

### 解决方案

**(1) 结构化输出 + 容错解析 + 带错误反馈的重试**

```python
def call_json(client, messages, schema, max_tokens=2048, retries=2):
    for _ in range(retries + 1):
        resp = client.chat(messages, response_format=schema, max_tokens=max_tokens)  # 供应商支持时用 JSON Schema 模式
        if resp.finish_reason == "length":
            err = "输出被截断。请精简：不要复述原轨迹，每条意见不超过 80 字。"
        else:
            try:
                return schema.validate(json_repair.loads(strip_fences(resp.text)))
            except ValidationError as e:
                err = str(e)
        messages = messages + [
            {"role": "assistant", "content": resp.text},
            {"role": "user", "content": f"输出不合法：{err}。请重新输出合法 JSON。"},
        ]
    raise ReflectionFormatError(err)
```

**(2) 输出改成"编辑指令"，而不是"长篇意见"**

让反思 Agent 输出 `[{op: "add" | "modify" | "delete", rule_id, text}]`，`modify` / `delete` 直接针对已有规则 ID 操作，天然不会膨胀。

**(3) Prompt 分槽位 + 预算**

角色 / 类别定义 / 判定规则 / 示例各占一个槽位，每个槽位有 token 上限；追加前先和已有规则做相似度去重与冲突合并；超预算的迭代直接判失败。

**(4) 单条规则不合法只隔离该条**，不丢整轮。

### 效果

解析失败率 15% → 0.5% 以下；Prompt 稳定在约 1.2k tokens；单轮成本下降约 60%；迭代后期准确率不再回落。

### 复盘要点

- LLM 的结构化输出必须当成不可信输入：**结构化输出模式、容错解析、校验、带错误反馈的重试**，四件套缺一不可。
- 自进化系统里 Prompt 和经验库是"状态"，必须有删除和合并，否则一定膨胀。TextGrad 的输出是梯度，要做的是"更新参数"，不是"把梯度拼到参数后面"。

---

## Bug 4：评测口径与真实链路不一致（准确率虚高 + 门禁只测主分类）

**模块**：量化评测门禁 / 分层 Agent 协同　**严重程度**：高　**发现方式**：线上抽检

### 现象

- 黄金集上准确率 91%，但线上抽检发现约 18% 的数据没有标签（落库为"未识别"）。
- 门禁放行了一个新版本：主分类 Agent 的准确率涨了 1.5 个点，但线上整体准确率（主分类 + 二分类修正之后）反而降了 2 个点。

### 定位过程

- (a) 打印解析失败的预测：`"试驾邀约。"`、`“试驾邀约”`、`A. 试驾邀约`、`预约试驾`（知识体系构建阶段用过的别名）……全部解析成 `None`。
- (b) 对照门禁的评测代码和线上推理代码：门禁只跑了主分类 Agent；线上是"主分类 → 非易分类别 → 二分类诊断 Agent"的级联。

### 根因

```python
def accuracy(samples, preds):
    parsed = [parse_label(p) for p in preds]                        # 解析失败 → None
    pairs = [(s.label, p) for s, p in zip(samples, parsed) if p is not None]
    return sum(y == p for y, p in pairs) / len(pairs)              # (a) 分母把解析失败的样本丢了

def gate(candidate, golden, baseline_acc):
    main_acc = evaluate(candidate.main_prompt, candidate.exp_lib, golden)   # (b) 只测了主分类
    return main_acc >= baseline_acc
```

- **(a) 分母错了**：解析失败应该算错，而不是被剔除。真实准确率约是 91% × 82% ≈ 75%。
- **(b) 测的不是上线的那个系统**：主分类的 Prompt 变了，错误的分布就变了（原来主要是 A → B，新版本放宽了 A 的判定后变成 B → A）；而二分类 Agent 的经验是针对旧的错误模式提炼的，没有重新生成。

### 解决方案

```python
def accuracy(samples, preds, label_registry):
    correct = sum(label_registry.canonical(parse_label(p)) == s.label
                  for s, p in zip(samples, preds))
    return correct / len(samples)                    # 分母 = 全部样本

def gate(candidate, golden, baseline):
    new = evaluate_pipeline(candidate, golden)       # 与线上同一条代码路径：同样的检索、路由、级联
    return all([
        compare(new.correct, baseline.correct) != "worse",    # 配对检验，见 Bug 6
        min_per_class_f1_drop(new, baseline) > -0.02,          # 防止牺牲少数类
        new.oov_rate < 0.01,
    ])
```

- **标签注册表**：知识体系构建阶段产出的每个类别都有稳定的 `class_id` 和别名列表，解析时先归一化到 `class_id`；输出侧尽量用枚举约束（`response_format` 的 enum，或 logit bias）。
- **"未识别率"作为一等指标监控**。
- **发布单元是整个 bundle**（主分类 Prompt + 易分类别列表 + 二分类 Agent 配置 + 经验库版本），门禁评测完整级联，并输出各组件的分解指标。主分类变化后重算混淆矩阵，受影响的二分类 Agent 必须重新优化并重新过门禁。

### 效果

报告的准确率和线上一致；级联退化在门禁阶段就被拦住，不再漏到线上。

### 复盘要点

评测代码和线上代码必须是同一条路径。准确率的**分母**和**解析失败样本的处理方式**，是 LLM 评测里最常见的两个坑。

---

## Bug 5：易错类别发现的统计口径错误，二分类数据集配错对

**模块**：易错类别二分类诊断 Agent　**严重程度**：中　**发现方式**：二分类优化不见效

### 现象

- "试驾邀约"场景里，主分类 Agent 明显把"试驾邀约"判成"售后回访"，但生成的二分类数据集里几乎没有这种样本；二分类 Agent 优化了好几轮，这对类别的混淆没有改善。
- 按项目里的例子：A 同时容易被判成 B 和 C，正确做法是把 B、C 合并成"其它"，先做"A vs 其它"，再做"B vs C"。但系统生成的是 (B, A)、(C, A) 两对独立的数据集。
- 有个只有 6 条黄金样本的类别被判定为"易分类别"，线上直接短路，后来抽检发现其中一半是错的。

### 定位过程

- 把混淆矩阵和生成的配对打印出来对照：代码认为"B 容易判成 A"，实际是"A 容易判成 B"，方向反了。
- 检查"易分类别"的判据：用的是该类的 accuracy 和 recall，没有看 precision。

### 根因

```python
cm = confusion_matrix(golds, preds, labels=labels)      # sklearn：行 = 真实，列 = 预测
for i in range(n):
    for j in range(n):
        # 想表达"类别 i 被判成类别 j 的比例"，实际算的是"j 被判成 i"
        if i != j and cm[j][i] / cm[j].sum() > th:
            pairs.append((labels[i], labels[j]))

easy = [c for c in classes if stats[c].accuracy > 0.9 and stats[c].recall > 0.9]
```

1. **下标写反**：`cm[i][j]` 才是"真实 i、预测 j"。
2. **短路判据用错**：线上短路的依据是"预测为易分类别"，所以应该看 **precision**（预测为该类的里面有多少真的是该类）。recall 高并不能阻止别的类被判成它。
3. **小样本**：6/6 全对就是 100%，纯属运气。

### 解决方案

```python
def confusion_rate(cm, src, dst):
    """真实为 src 的样本中被判成 dst 的比例。行/列语义只在这一处出现。"""
    return cm[src, dst] / cm[src].sum()

def is_easy(cls, min_support=30, min_precision_lb=0.95):
    if cls.predicted_count < min_support:                 # 支持度下限
        return False
    return wilson_lower_bound(cls.precision, cls.predicted_count) > min_precision_lb
```

- 混淆率封装成带名字的函数，并用一个手算的小例子写单测，把行 / 列语义固定下来。
- 易分类别判据：支持度下限 + precision 的 Wilson 置信下界。
- 混淆配对也要有最小样本数（例如至少 10 条），避免噪声配对。

### 效果

二分类数据集里才是真正的易混样本，二分类 Agent 对目标类别对的混淆开始有改善；小样本类别不再被误判为"易分类别"。

### 复盘要点

统计类的 bug 不会报错，只会悄悄给错结果。混淆矩阵、precision / recall 这类容易混淆的量，用**命名函数 + 手算单测**固定下来。

---

## Bug 6：黄金集门禁把采样噪声当成退化，反复过门禁导致过拟合

**模块**：黄金验证集防漂移门禁　**严重程度**：高　**发现方式**：版本回归 + 新流量评测

### 现象

- 同一个 Prompt 版本，连跑 5 次黄金集评测，准确率在 88.2% ~ 91.4% 之间，门禁结论时过时不过。
- 持续迭代两个月后，黄金集准确率涨到 93%，但用下一周的新流量重新标注数据一测只有 89.5%。

### 定位过程

- 评测用的是和线上一样的解码参数（temperature = 0.7）。
- 算了一下：n = 500、p = 0.9 时，准确率二项分布的标准误约 1.3%，95% 置信区间约 ±2.6%，再叠加采样带来的翻转，**单次差异小于 3 个点根本分不出来**。
- 黄金集既是"迭代方向"又是"准入标准"，两个月没换过。

### 根因

```python
def gate(new_result, old_result):
    return new_result.accuracy >= old_result.accuracy - 0.002
```

- 把带噪声的点估计当成真实值来比较。
- "指标不退化才准入" + 不限次数重试 = **在黄金集上做优化**。每次放行的都是"这次运气好"的版本，再评一次就会回落（winner's curse）。

### 解决方案

```python
def compare(new_correct, old_correct, margin=0.01):
    """McNemar 精确检验：只看新旧结果不一致的样本。"""
    b = int(np.sum(~old_correct & new_correct))     # 旧错 → 新对
    c = int(np.sum(old_correct & ~new_correct))     # 旧对 → 新错
    if b + c == 0:
        return "same"
    p = binomtest(b, b + c, 0.5).pvalue
    net = (b - c) / len(new_correct)
    if p < 0.05 and net < 0:
        return "worse"
    if net < -margin:
        return "worse"
    if p < 0.05 and net > 0:
        return "better"
    return "not_worse"
```

- 评测解码改为贪心（temperature = 0）；同一版本若结果仍不一致，跑 3 次取多数。
- 用配对检验代替点估计比较：**显著变好**才替换线上基线，**没有显著变差**才允许留在候选，**显著变差**直接拒绝。
- 黄金集拆成两份：一份用于迭代期的门禁（可反复用、定期轮换），一份"锁箱集"只在最终发布时用。
- 黄金集定期用新标注数据补充 / 替换；监控"黄金集准确率 − 新流量准确率"的差值，差值拉大就是过拟合信号。
- 每次发布限制迭代轮次，不允许"不过门禁就一直迭代"。

### 效果

同版本门禁结论不再翻转；黄金集与新流量的差距从 3.5 个点缩到 1 个点以内。

### 复盘要点

验证集被反复用来做决策就会失效，这是机器学习的基本规律，LLM 时代也没变。小样本上的指标比较要做**显著性检验**。

---

## Bug 7：经验库混合检索退化，向量分支实际上是"死"的

**模块**：经验库动态路由（向量 + BM25 混合检索）　**严重程度**：高　**发现方式**：消融实验

### 现象

- 做消融时发现：把向量检索分支关掉，端到端准确率完全不变。
- 换了更强的 embedding 模型，检索结果也没变化。
- 中文 query 的召回明显差，但单测全是过的（单测用的是英文和数字）。

### 定位过程

- 打印两路分数：BM25 分数在 0 ~ 15 之间，余弦相似度在 0.6 ~ 0.85 之间。加权求和之后，排序几乎完全由 BM25 决定（98% 的 query）。
- 打印中文 query 的分词结果：`['客户说你们这个价格太贵了', '我再考虑考虑']`，按标点切的，BM25 基本等于子串匹配。
- 融合时只对向量分支的候选取了 BM25 分数，BM25 分支自己的候选根本没机会进结果。

### 根因

```python
def hybrid_search(query, k=5, alpha=0.5):
    q_vec = embed(query)
    vec_scores, vec_ids = vec_index.search(q_vec, 4 * k)
    bm25_scores = bm25.get_scores(query.split())                             # ③ 中文没分词
    fused = alpha * vec_scores[0] + (1 - alpha) * bm25_scores[vec_ids]       # ① 量纲不同 ② 候选池有偏
    order = np.argsort(-fused)[:k]
    return [meta[i] for i in vec_ids[order]]
```

1. **量纲不一致**：余弦相似度和 BM25 分数不在一个尺度上，直接加权等于只留了 BM25。
2. **候选池偏差**：融合只在向量分支的候选里重排，BM25 分支无法贡献新候选。
3. **中文分词缺失**。

### 解决方案

```python
def hybrid_search(query, k=5, rrf_k=60):
    q_vec = embed(query)
    _, vec_ids = vec_index.search(q_vec, 4 * k)
    bm25_ids = top_k(bm25.get_scores(jieba.lcut(query)), 4 * k)     # 索引和查询用同一个分词器
    scores = defaultdict(float)
    for ids in (vec_ids[0], bm25_ids):
        for rank, rid in enumerate(ids):
            scores[rid] += 1.0 / (rrf_k + rank + 1)                # RRF：基于排名，不受量纲影响
    ranked = sorted(scores, key=scores.get, reverse=True)
    return load_rules(ranked)[:k]                                   # load_rules 内部处理逻辑删除，见 Bug 8
```

- 用 RRF（或每路各自归一化后再加权），每路独立出候选。
- 索引和查询用同一个分词器（jieba + 领域词典），或者直接用字级 bigram。
- 更深一层的改进：规则的"**索引文本**"和"**展示文本**"分离。用规则附带的典型样例 / 适用场景（和 query 同分布的口语）建索引，而不是用抽象的规则描述。对话文本和抽象规则的 embedding 相似度天然偏弱，这是向量分支"看起来没用"的另一半原因。
- 建一个小规模的检索评测集（query → 规则 ID），把 Recall@K 纳入回归测试，分支"失效"能第一时间发现。

### 效果

Recall@5 从 41% 提到 78%；消融时关掉任何一个分支都会掉点；"试驾邀约"场景端到端提升 2.1 个点。

### 复盘要点

混合检索的两个经典坑（量纲、候选池）加中文场景的一个经典坑（分词）。"某个分支有没有用"要靠消融和检索评测来证明，不能靠感觉。

---

## Bug 8：经验库剪枝误删规则，删完之后索引 ID 错位

**模块**：经验库动态剪枝　**严重程度**：高　**发现方式**：线上掉点 + 抽检

### 现象

- 剪枝（起初是人工按"近 N 天 0 命中"清单删，后来为了省事改成定时任务）每跑一次，线上准确率掉 2 ~ 3 个点，然后花两三天慢慢涨回来。
- 抽样看经验库：前一天晚上刚沉淀的规则没了。
- 更诡异的是：有些规则"变脸"了，ID 没变，内容却变成了另一条规则；命中统计也对不上。

### 定位过程

- 看剪枝日志和规则的创建时间：03:00 剪枝，规则是 01:30 写入的，命中数 0，直接被删。
- 命中计数用的是"读 → 改 → 写"，并且每个 worker 本地攒一批后用 `SET` 覆盖写回，20 个并发 worker 下大量更新互相覆盖。
- 向量索引用 `index.ntotal` 当 ID：删一条之后 `ntotal` 减 1，下一条新规则拿到的 ID 和已有规则撞了。

### 根因

```python
def prune(window_days=7):
    for rule in db.all_rules():
        if db.hits_since(rule.id, days=window_days) == 0:       # ① 没考虑规则自身的年龄
            delete_rule(rule.id)

async def on_hit(rule_id):
    n = await redis.get(f"hits:{rule_id}")                      # 读
    await redis.set(f"hits:{rule_id}", int(n or 0) + 1)         # ② 写：并发下丢更新

def add_rule(rule):
    rule.vec_id = index.ntotal                                   # ③ 用当前向量数当 ID
    index.add(embed(rule.text))
    meta[rule.vec_id] = rule

def delete_rule(rule):
    index.remove_ids([rule.vec_id])                              # ntotal 减 1
    del meta[rule.vec_id]
```

三个独立的 bug 叠在一起，互相放大：

1. "近 N 天 0 命中则删除"没有保护期，新规则和长尾规则（命中少但命中时很关键）被误删。
2. 计数丢更新让真实命中数被低估，进一步加剧误删。
3. ID 撞车让规则被"掉包"，命中记到错的规则上，又反馈到剪枝判断里。

### 解决方案

```python
def prune(now, window_days=30, grace_days=7, min_traffic=100):
    for rule in db.all_rules():
        if (now - rule.created_at).days < grace_days or rule.protected:     # 保护期 / 核心规则
            continue
        if db.retrieval_opportunities(rule.scene, days=window_days) < min_traffic:
            continue                                     # 低流量场景先不动
        if db.hits_since(rule.id, days=window_days) == 0:
            db.soft_delete(rule.id)                      # 软删除，可回滚

async def on_hit(rule_id):
    await redis.incr(f"hits:{rule_id}")                  # 原子自增

def add_rule(rule):                                     # rule.id 由数据库自增主键生成，与 ntotal 无关
    index.add_with_id(embed(rule.text), rule.id)

def delete_rule(rule_id):
    db.tombstone(rule_id)                                # 逻辑删除
    # 检索时 over-fetch（取 3K 条）→ 过滤 tombstone → 截断到 K
    # tombstone 占比超过阈值时再物理重建索引
```

- 剪枝前先出 dry-run 报告（将删除哪些、各自的年龄和命中数），确认后再执行。
- 剪枝后自动跑一次黄金集回归，退化则自动回滚。
- 低流量场景用"命中率"而不是绝对次数。

### 效果

剪枝后准确率不再回落；经验库规模曲线稳定；规则不再"变脸"。

### 复盘要点

"删除"类操作要默认谨慎：**保护期、软删除、dry-run、自动回滚**。计数和索引这类跨存储的状态，要靠稳定主键、原子操作、逻辑删除来保证一致性。

---

## Bug 9：动静隔离下的版本不一致与并发写丢失

**模块**：运行期 / 编译期解耦　**严重程度**：高　**发现方式**：线上结果不可复现

### 现象

- 发布新版本 Prompt 后，监控显示已生效，但线上标注结果"忽新忽旧"：同一条输入，多跑几次结果不同。
- 有一次"新 Prompt + 旧经验库"的组合上线了，效果比旧版本还差。
- 一次跨过 03:00 的长任务结束后，发现那段时间新沉淀的 12 条规则不见了。

### 定位过程

- 20 个线上 worker 各自在启动时加载一次 Prompt，没有刷新机制。发布后恰好有 3 个 worker 重启过，用的是新版本，其余 17 个还是旧版本；而监控只采样了其中一个。
- Prompt 和经验库索引是两个文件，运行期分别加载；索引文件当时还在上传，加载失败被 `try/except` 吞掉，继续用旧索引。
- 编译期任务和剪枝任务都是"读出 JSON → 修改 → 写回"，时间上有重叠，后写的覆盖了先写的。

### 根因

```python
class Runtime:
    def __init__(self):
        self.prompt = load_prompt()             # ① 启动时加载一次，之后不再刷新
        self.exp_index = load_index()

def publish(prompt, exp_lib):
    write_file("prompt.txt", prompt)            # ② 两个文件分别覆盖写，不是原子的
    write_file("exp_lib.json", exp_lib)

def compile_job():
    lib = json.load(open("exp_lib.json"))       # 读
    lib["rules"] += new_rules                   # LLM 调用，分钟级
    json.dump(lib, open("exp_lib.json", "w"))   # 写

def prune_job():
    lib = json.load(open("exp_lib.json"))       # 读
    lib["rules"] = merge(lib["rules"])          # 耗时 40 秒
    json.dump(lib, open("exp_lib.json", "w"))   # ③ 写：覆盖掉 compile_job 刚追加的规则
```

1. 没有版本概念，运行期和编译期之间没有发布协议。
2. Prompt 和经验库不是作为一个整体发布的。
3. 经验库是"整文件读改写"，多写者之间既没有互斥，也没有版本号。

### 解决方案

```python
# 发布：不可变目录 + 原子指针
def publish(prompt, exp_lib_snapshot_version, agents):
    release = Release(version=next_version(), prompt_hash=sha256(prompt),
                      exp_lib_version=exp_lib_snapshot_version, agents=agents)
    write_dir(f"releases/{release.version}/", release)      # 不可变
    db.set_current_release(release.version)                 # 单行事务，原子切换

# 运行期：轮询指针，整体替换
async def refresh(self):
    v = db.get_current_release()
    if v != self.release.version:
        self.release = load_release(v)          # 一次替换整个对象，不在旧对象上修改

# 经验库：单写者 + 追加事件日志
def append_event(op, rule, base_version):       # op ∈ {add, merge, tombstone}
    with writer_lock:                           # 只有写者进程能写
        assert db.head_version() == base_version, "版本冲突，请基于最新版本重放"
        log.append(Event(op, rule, version=base_version + 1))
```

- 每条标注结果都带上 `release_version`，可追溯。
- 发布后等待所有 worker 上报新版本（或摘掉旧 worker 的流量）；先切 5% 流量做金丝雀。
- 经验库的修改统一为追加事件日志，读取方按版本号构建快照；发布时绑定快照版本，保证一个 release 内部是一致的。

### 效果

线上结果可复现；不再出现"新 Prompt + 旧经验库"；规则不再丢失。

### 复盘要点

"编译期 / 运行期解耦"的代价就是一致性问题：发布必须**原子、带版本**；有多个写者时必须有**互斥或乐观并发控制**。

---

## 共性规律

1. **LLM 的输出是不可信输入**：解析失败、格式错误、截断、OOV，每一处都要有兜底和监控。
2. **噪声不是信号**：小样本的准确率、单次评测的差异，都要先算置信区间再做决策（Bug 2、Bug 5、Bug 6）。
3. **评测必须和线上同路径**：包括级联、检索、路由、解码参数（Bug 4）。
4. **自进化系统的状态要有删除 / 合并 / 版本**：Prompt 和经验库只增不减，一定会膨胀或互相矛盾（Bug 3、Bug 8、Bug 9）。
5. **删除要谨慎、发布要原子、写入要互斥**（Bug 8、Bug 9）。
