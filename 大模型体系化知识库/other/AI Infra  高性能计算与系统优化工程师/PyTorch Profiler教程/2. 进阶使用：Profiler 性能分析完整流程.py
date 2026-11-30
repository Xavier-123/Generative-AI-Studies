'''
1. 创建测试模型
'''
import torch
import torch.nn as nn


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(1024, 2048)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(2048, 1024)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


device = "cuda" if torch.cuda.is_available() else "cpu"
model = SimpleModel().to(device)
x = torch.randn(256, 1024).to(device)

from torch.profiler import (
    profile,
    ProfilerActivity,
    schedule,
    tensorboard_trace_handler
)

activities = [ProfilerActivity.CPU]

if torch.cuda.is_available():
    activities.append(ProfilerActivity.CUDA)

with profile(
        activities=activities,

        schedule=schedule(
            wait=2,
            warmup=2,
            active=3,
            repeat=1
        ),

        on_trace_ready=tensorboard_trace_handler("./profiler_logs"),
        record_shapes=True,
        profile_memory=True,
        with_stack=True
) as prof:
    for step in range(20):
        output = model(x)
        loss = output.mean()

        loss.backward()

        prof.step()
