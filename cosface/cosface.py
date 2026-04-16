import torch
import torch.nn as nn
import torch.nn.functional as F


class CosFace(nn.Module):
    def __init__(self, in_features, out_features, s=30.0, m=0.35):
        super(CosFace, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m
        # 初始化权重矩阵 W
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, input, label):
        # 1. 对输入特征和权重进行归一化 (L2 Normalization)
        # cosine = x / ||x|| * W / ||W||
        cosine = F.linear(F.normalize(input), F.normalize(self.weight))

        # 2. 提取目标类别的余弦值 (cos_theta_yi)
        # label 的 shape 为 [batch_size]
        one_hot = torch.zeros(cosine.size(), device=input.device)
        one_hot.scatter_(1, label.view(-1, 1).long(), 1.0)

        # 3. 计算 phi = cos_theta - m
        phi = cosine - self.m

        # 4. 只有目标类位置使用 phi，其余位置保持原有的 cosine
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)

        # 5. 乘以缩放因子 s
        output *= self.s

        return output