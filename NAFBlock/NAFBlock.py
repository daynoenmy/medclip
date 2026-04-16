import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2

class NAFBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        dw_channel = c * 2
        # 第一部分：空间特征提取与门控
        self.blk = nn.Sequential(
            nn.LayerNorm(c), # 这里可以根据需求换成 InstanceNorm 或 BatchNorm
            nn.Conv2d(c, dw_channel, 1, padding=0, bias=False),
            nn.Conv2d(dw_channel, dw_channel, 3, padding=1, groups=dw_channel, bias=False),
            SimpleGate(),
            nn.Conv2d(c, c, 1, padding=0, bias=False),
        )
        # 第二部分：通道注意力 (SCA)
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, c, 1, padding=0, bias=False),
        )
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1), requires_grad=True)

    def forward(self, x):
        # 典型的残差设计
        identity = x
        x = self.blk(x)
        x = x * self.sca(x)
        return identity + x * self.gamma