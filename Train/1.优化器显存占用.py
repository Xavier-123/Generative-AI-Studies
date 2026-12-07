
import torch
import torch.nn as nn
import math


class MyAdamW:
    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01
    ):
        self.params = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay

        # 优化器状态：第一次 step 时才初始化
        self.state = {}
        self.step_count = 0

    @torch.no_grad()
    def step(self):
        self.step_count += 1

        for p in self.params:
            if p.grad is None:
                continue

            grad = p.grad

            # 1. 首次更新时，初始化一阶和二阶动量(显存占用增加 800M)
            if p not in self.state:
                self.state[p] = {
                    "exp_avg": torch.zeros_like(p),
                    "exp_avg_sq": torch.zeros_like(p)
                }

            state = self.state[p]
            m = state["exp_avg"]
            v = state["exp_avg_sq"]

            # 2. 更新一阶动量
            m.mul_(self.beta1).add_(
                grad, alpha=1 - self.beta1
            )

            # 3. 更新二阶动量
            v.mul_(self.beta2).addcmul_(
                grad, grad, value=1 - self.beta2
            )

            # 4. 偏差修正
            bias_correction1 = 1 - self.beta1 ** self.step_count
            bias_correction2 = 1 - self.beta2 ** self.step_count

            # 5. 计算更新方向（显存增加 400M）
            denom = v.sqrt()
            denom.mul_(1 / math.sqrt(bias_correction2))
            denom.add_(self.eps)
            denom.reciprocal_()

            denom.mul_(m)
            denom.mul_(1 / bias_correction1)

            # 6. AdamW 解耦权重衰减 + 参数更新
            p.mul_(1 - self.lr * self.weight_decay)
            p.add_(denom, alpha=-self.lr)

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()


# ================================
# 显存统计
# ================================

def get_mem_mib():
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated() / (1024 ** 2)


assert torch.cuda.is_available()
device = torch.device("cuda")

torch.cuda.empty_cache()
mem0 = get_mem_mib()

# 1. 创建模型
model = nn.Linear(10240, 10240, bias=False).to(device)
mem1 = get_mem_mib()

# 2. 创建自定义 AdamW
optimizer = MyAdamW(model.parameters(), lr=1e-3)
mem2 = get_mem_mib()

# 3. 前向传播和反向传播
x = torch.randn(1, 10240, device=device)
loss = model(x).sum()
loss.backward()

del x, loss
mem3 = get_mem_mib()

# 4. 第一次优化器更新
optimizer.step()
mem4 = get_mem_mib()

# 5. 打印显存
print(f"模型参数:       {mem1 - mem0:8.2f} MiB")
print(f"优化器初始化:   {mem2 - mem1:8.2f} MiB")
print(f"反向传播梯度:   {mem3 - mem2:8.2f} MiB")
print(f"AdamW状态:      {mem4 - mem3:8.2f} MiB")
print(f"总显存:         {mem4 - mem0:8.2f} MiB")

# 6. 查看优化器状态
print("\n--- AdamW 状态详情 ---")
for p, state in optimizer.state.items():
    for name, tensor in state.items():
        size = tensor.numel() * tensor.element_size() / 1024**2
        print(
            f"{name:12s} | "
            f"shape={tuple(tensor.shape)} | "
            f"dtype={tensor.dtype} | "
            f"size={size:.2f} MiB"
        )
