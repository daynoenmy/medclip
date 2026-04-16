import torch
import matplotlib.pyplot as plt
import os
import torch.nn.functional as F
# 假设 seg_token 已经存在
# seg_token.shape == [32, 1369, 768]
def visualize_2d(seg_token, save_path=None, index=0, resize_hw=None, cmap="jet"):
    """
    将 Transformer patch tokens 还原成 2D token 网格的“特征图”（默认按通道均值聚合）。

    Args:
        seg_token: Tensor, [B, N, C]
        save_path: str|None, 目标文件路径（包含文件名）。为 None 时只返回 feature_map（不保存）
        index: int, 仅用于日志/命名的层编号
        resize_hw: (H,W)|None, 如果提供则插值到该尺寸
        cmap: matplotlib colormap name
    Returns:
        feature_map: Tensor, [H, W]（若 resize_hw 提供则为 resize_hw）
    """
    if seg_token is None:
        return None
    if not torch.is_tensor(seg_token):
        raise TypeError(f"seg_token must be a torch.Tensor, got {type(seg_token)}")

    B, N, C = seg_token.shape
    H = W = int(N ** 0.5)
    if H * W != N:
        # token 数量不是平方数，无法还原 2D
        return None

    # 取 batch 0 做可视化
    feat_2d = seg_token[0].reshape(H, W, C)
    feature_map = feat_2d.mean(dim=2)  # [H, W]

    if resize_hw is not None:
        feature_map = F.interpolate(
            feature_map.unsqueeze(0).unsqueeze(0),
            size=resize_hw,
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).squeeze(0)

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.imsave(
            save_path,
            feature_map.detach().float().cpu().numpy(),
            cmap=cmap,
        )

    return feature_map