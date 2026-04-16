from torch import nn
import ipdb
import math
import torch
import torch.nn.functional as F

# --- 先把我们之前定义的 SimpleGate 和 NAFBlock 搬过来 ---

class SimpleGate(nn.Module):
    def forward(self, x):
        # 将特征图在通道维度一分为二，然后相乘
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2

class NAFBlock2D(nn.Module):
    def __init__(self, c):
        super().__init__()
        # NAFBlock 核心：SimpleGate 需要 2倍通道
        dw_channel = c * 2
        
        # 核心卷积与门控分支
        self.blk = nn.Sequential(
            # 使用 InstanceNorm 处理单张图像，防止 batch size 过小导致失真
            nn.InstanceNorm2d(c, affine=True), 
            nn.Conv2d(c, dw_channel, 1, padding=0, bias=False),
            # Depthwise Conv 用于捕捉空间信息
            nn.Conv2d(dw_channel, dw_channel, 3, padding=1, groups=dw_channel, bias=False),
            SimpleGate(), # 激活函数替代者
            nn.Conv2d(c, c, 1, padding=0, bias=False), # 通道还原
        )
        
        # 简化版通道注意力 (SCA)
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, c, 1, padding=0, bias=False),
        )
        
        # 用于稳定训练的残差权重 (初始化为0，确保开始时是等值映射)
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1), requires_grad=True)

    def forward(self, x):
        identity = x
        x = self.blk(x)
        # 元素级乘法进行通道加权
        x = x * self.sca(x)
        return identity + x * self.gamma

# --- 核心：修改你的 SimpleAdapter ---

class NAFAdapter(nn.Module):
    def __init__(self, c_in, c_out=768):
        super(NAFAdapter, self).__init__()
        
        # 1. 维度转换层 (保持你原有的功能)
        self.fc_in = nn.Sequential(
            nn.Linear(c_in, c_out, bias=False),
            nn.LeakyReLU() # 保留原有的非线性
        )
        
        # 2. 核心去噪/增强模块 (处理 2D 特征图)
        # 注意：这里我们让 NAFBlock 运行在 c_out 维度上，以匹配你的输出需求。
        # 如果 c_out (如 768) 过大导致算力紧张，可以用 fc 将通道降下来再处理。
        self.naf_block = NAFBlock2D(c_out)

    def forward(self, x, b_size=None):
        """
        x: 输入特征
        b_size: 可选，显式传入原始 Batch Size (例如 16, 32)
        """
        # 1. 统一转换为 [B, N, C]
        if x.dim() == 2:
            # 如果输入是 [Total_Patches, C]，需要根据 b_size 还原
            if b_size is None:
                # 如果没传 b_size，只能当作单点处理，跳过 NAF
                return self.fc_in(x)
            total_p, c_in = x.shape
            x = x.view(b_size, total_p // b_size, c_in)

        B, N, C = x.shape

        # 2. 线性映射
        x = self.fc_in(x)
        c_out = x.shape[-1]

        # 3. 核心安全检查：如果空间像素点太少，绝对不进 NAFBlock
        # InstanceNorm2d 要求 H*W > 1
        if N <= 1:
            return x

        # 4. 尝试恢复 2D 结构
        h = int(N ** 0.5)
        w = N // h

        # 如果 N 不是平方数且不带 CLS (比如 N=577)，
        # 或者是经过压缩后的奇怪尺寸，为了安全直接跳过
        if h * w != N and (N - 1) != (int((N - 1) ** 0.5) ** 2):
            return x

        # 5. 执行 NAFBlock (显式指定 B)
        # 剥离 CLS 逻辑 (同前)
        if h * w != N:  # 说明带 CLS
            h = w = int((N - 1) ** 0.5)
            x_cls = x[:, :1, :]
            x_spatial = x[:, 1:, :]
        else:
            x_cls = None
            x_spatial = x

        # 确保 reshape 使用的是正确的 B
        x_2d = x_spatial.transpose(1, 2).reshape(B, c_out, h, w).contiguous()
        x_2d = self.naf_block(x_2d)

        # 还原
        x_out = x_2d.flatten(2).transpose(1, 2).contiguous()

        if x_cls is not None:
            x_out = torch.cat([x_cls, x_out], dim=1)

        return x_out


class SimpleAdapter(nn.Module):
    def __init__(self, c_in, c_out=768):
        super(SimpleAdapter, self).__init__()
        self.fc = nn.Sequential(nn.Linear(c_in, c_out, bias=False), nn.LeakyReLU())

    def forward(self, x):
        x = self.fc(x)
        return x


class SimpleProj(nn.Module):
    def __init__(self, c_in, c_out=768, relu=True):
        super(SimpleProj, self).__init__()
        if relu:
            self.fc = nn.Sequential(nn.Linear(c_in, c_out, bias=False), nn.LeakyReLU())
        else:
            self.fc = nn.Linear(c_in, c_out, bias=False)

    def forward(self, x):
        x = self.fc(x)
        return x