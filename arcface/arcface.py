import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ArcFace(nn.Module):
    def __init__(self, in_features, out_features, s=64.0, m=0.5):
        """
        in_features: 特征维度
        out_features: 类别数
        s: scale
        m: angular margin
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m

        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, x, labels):
        """
        x: [B, in_features]
        labels: [B]
        """

        # L2 normalize
        x = F.normalize(x)
        W = F.normalize(self.weight)

        # cosine
        cosine = F.linear(x, W)  # [B, C]

        # sine
        sine = torch.sqrt(1.0 - torch.clamp(cosine**2, 0, 1))

        # cos(theta + m)
        phi = cosine * self.cos_m - sine * self.sin_m

        # numerical stability
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        # one hot
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1)

        # only modify target logits
        logits = (one_hot * phi) + ((1.0 - one_hot) * cosine)

        logits *= self.s

        return logits