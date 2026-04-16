import torch
import torch.nn as nn
import torch.nn.functional as F

class MedSAM_AACLIP_Wrapper(nn.Module):
    def __init__(self, aa_clip, medsam_image_encoder, injection_weight=0.5):
        """
        双分支特征融合模型：结合 CLIP 的泛化性与 MedSAM 的医疗先验
        """
        super().__init__()
        self.aa_clip = aa_clip
        self.medsam = medsam_image_encoder
        self.injection_weight = injection_weight
        
        # MedSAM 输出维度是 256，CLIP ViT-L-14 输出维度是 1024
        self.medsam_proj = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 1024),
            nn.GELU(),
            nn.Linear(1024, 1024)
        )

        # 极致显存优化：冻结 MedSAM 的全部参数
        for param in self.medsam.parameters():
            param.requires_grad = False
        nn.init.constant_(self.medsam_proj[-1].weight, 0)
        nn.init.constant_(self.medsam_proj[-1].bias, 0)
        
        # 建议将 injection_weight 调小，比如从 0.5 改为 0.1
        self.injection_weight = 0.1
        self.medsam.eval()
    @property
    def text_adapter(self):
        return self.aa_clip.text_adapter

    @property
    def image_adapter(self):
        return self.aa_clip.image_adapter
    @property
    def clipmodel(self):
        return self.aa_clip.clipmodel
    def forward(self, x):
        """
        x: 原始医学图像, shape [B, 3, 336, 336]
        """
        # ==========================================
        # 1. MedSAM 分支：提取医疗先验特征
        # ==========================================
        B, _, H, W = x.shape
        
        # 动态计算 CLIP 的 Patch 网格尺寸 (ViT-L-14 的 patch_size 固定为 14)
        grid_h, grid_w = H // 14, W // 14

        # ==========================================
        # 1. MedSAM 分支：提取医疗先验特征
        # ==========================================
        with torch.no_grad():
            # MedSAM 官方预训练的输入分辨率是 1024x1024
            medsam_input = F.interpolate(x, size=(1024, 1024), mode='bilinear', align_corners=False)
            medsam_feats = self.medsam(medsam_input) # 输出 shape: [B, 256, 64, 64]
            
        # ==========================================
        # 2. 空间对齐与维度对齐 (动态适应 518 或 336 输入)
        # ==========================================
        # 将 64x64 的特征图插值到当前 CLIP 的网格尺寸 (例如 518 输入时插值到 37x37)
        medsam_feats = F.interpolate(medsam_feats, size=(grid_h, grid_w), mode='bilinear', align_corners=False)
        
        # 转换形状: [B, 256, grid_h, grid_w] -> [B, 256, N] -> [B, N, 256] 
        # 这里的 N 就是 grid_h * grid_w
        medsam_feats = medsam_feats.flatten(2).transpose(1, 2)
        
        # 投影到 1024 维: [B, N, 1024]
        medsam_tokens = self.medsam_proj(medsam_feats)
        
        # ==========================================
        # 3. 将特征注入到 AA-CLIP 中
        # ==========================================
        seg_tokens, det_token = self.aa_clip(x, external_tokens=medsam_tokens * self.injection_weight)
        
        return seg_tokens, det_token

    def encode_text(self, text, adapt_text=True):
        return self.aa_clip.encode_text(text, adapt_text)