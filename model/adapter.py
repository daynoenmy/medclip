import torch
from torch import nn
import math
import os
import torch.nn.functional as F
from .adapter_modules import SimpleAdapter, SimpleProj,NAFAdapter
from .visual import visualize_2d
class AdaptedCLIP(nn.Module):
    def __init__(
        self,
        clip_model,
        text_adapt_weight: float = 0.1,
        image_adapt_weight: float = 0.1,
        text_adapt_until: int = 3,
        image_adapt_until: int = 6,
        levels: list = [6, 12, 18, 24],
        relu: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.clipmodel = clip_model
        self.image_encoder = clip_model.visual
        self.text_adapt_until = text_adapt_until
        self.image_adapt_until = image_adapt_until
        self.t_w = text_adapt_weight
        self.i_w = image_adapt_weight
        self.levels = levels

        layer_adapters = nn.ModuleList(
            [NAFAdapter(1024, 1024) for _ in range(image_adapt_until)]
        )
        seg_proj = nn.ModuleList(
            [NAFAdapter(1024, 768) for _ in range(len(levels))]
        )
        det_proj = NAFAdapter(1024, 768)
        self.image_adapter = nn.ModuleDict(
            {
                "layer_adapters": layer_adapters,
                "seg_proj": seg_proj,
                "det_proj": det_proj,
            }
        )
        self.text_adapter = nn.ModuleList(
            [SimpleAdapter(768, 768) for _ in range(text_adapt_until)]
            + [SimpleProj(768, 768, relu=True)]
        )

        # -------------------------
        # Transformer ??/?????
        # -------------------------
        self.debug = bool(kwargs.get("debug", False))
        self.debug_dir = kwargs.get("debug_dir", None)  # e.g. args.save_path/debug_transformer
        self.debug_every = int(kwargs.get("debug_every", 1))
        self.debug_max_calls = int(kwargs.get("debug_max_calls", 1))
        self.debug_dump_tokens = bool(kwargs.get("debug_dump_tokens", True))
        self.debug_dump_attn = bool(kwargs.get("debug_dump_attn", True))
        self.debug_layers = kwargs.get("debug_layers", None)
        self.debug_attn_layers = kwargs.get("debug_attn_layers", None)
        self._debug_call_idx = 0

        self._init_weights_()

    def _init_weights_(self):
        for p in self.image_adapter.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for p in self.text_adapter.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward_original(self, x, modality="visual"):
        if modality == "visual":
            cls_features, patch_features = self.clipmodel.encode_image(x, [24])
            patch_features = [
                self.clipmodel.visual._global_pool(t)[1] for t in patch_features
            ]
            patch_features = [self.clipmodel.visual.ln_post(t) for t in patch_features]
            patch_features = [t @ self.clipmodel.visual.proj for t in patch_features]
            return patch_features, cls_features
        else:
            raise ValueError("modality must be visual")

    def forward(self, x,external_tokens=None):
        self._debug_call_idx += 1
        do_debug = (
            self.debug
            and (self._debug_call_idx - 1) % max(self.debug_every, 1) == 0
            and self._debug_call_idx <= max(self.debug_max_calls, 1)
        )

        debug_dir = self.debug_dir
        if do_debug and debug_dir is not None:
            os.makedirs(debug_dir, exist_ok=True)

        x = self.image_encoder.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1)
        x = x.permute(0, 2, 1)

        x = torch.cat(
            [
                self.image_encoder.class_embedding.to(x.dtype)
                + torch.zeros(
                    x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
                ),
                x,
            ],
            dim=1,
        )

        x = x + self.image_encoder.positional_embedding.to(x.dtype)
        if external_tokens is not None:
            # x 的 shape 是 [B, 577, 1024] (1个CLS + 576个Patch)
            # external_tokens 的 shape 是 [B, 576, 1024]
            # 仅对 Patch Token 进行融合，不干扰 CLS Token
            x[:, 1:, :] = x[:, 1:, :] + external_tokens.to(x.dtype)
        x = self.image_encoder.patch_dropout(x)
        x = self.image_encoder.ln_pre(x)

        x = x.permute(1, 0, 2)

        tokens = []
        for i in range(24):
            x, attn = self.image_encoder.transformer.resblocks[i](x, attn_mask=None)

            # -------- debug: attention map (CLS -> patches) --------
            if do_debug and self.debug_dump_attn and attn is not None and torch.is_tensor(attn) and attn.dim() == 3:
                attn_layers = self.debug_attn_layers if self.debug_attn_layers is not None else self.levels
                layer_id = i + 1
                if layer_id in attn_layers:
                    B = x.shape[1]
                    if attn.shape[0] == B:
                        attn_bts = attn
                    elif attn.shape[1] == B:
                        attn_bts = attn.permute(1, 0, 2)
                    else:
                        attn_bts = None

                    if attn_bts is not None and attn_bts.shape[1] >= 1 and attn_bts.shape[2] >= 2:
                        cls_to_patch = attn_bts[:, 0, 1:]
                        N = cls_to_patch.shape[-1]
                        H = int(math.sqrt(N))
                        if H * H == N:
                            attn_map = cls_to_patch[0].reshape(H, H)
                            print(
                                f"[DBG][ViT-Attn][L{layer_id}] attn_map shape={tuple(attn_map.shape)} "
                                f"min={attn_map.min().item():.4g} max={attn_map.max().item():.4g} "
                                f"mean={attn_map.mean().item():.4g} std={attn_map.std().item():.4g}"
                            )
                            if debug_dir is not None:
                                attn_token = attn_map.reshape(1, H * H, 1)
                                attn_png = os.path.join(debug_dir, f"vit_attn_cls_L{layer_id}.png")
                                visualize_2d(attn_token, save_path=attn_png, index=layer_id, resize_hw=(256, 256))

            if i < self.image_adapt_until:
                adapt_out = self.image_adapter["layer_adapters"][i](x)
                adapt_out = (
                    adapt_out
                    * x.norm(dim=-1, keepdim=True)
                    / adapt_out.norm(dim=-1, keepdim=True)
                )
                x = self.i_w * adapt_out + (1 - self.i_w) * x
            if i + 1 in self.levels:
                tokens.append(x[1:, :, :])

        x = x.permute(1, 0, 2)
        tokens = [t.permute(1, 0, 2) for t in tokens]
        tokens = [self.image_encoder.ln_post(t) for t in tokens]
        seg_tokens = [
            self.image_adapter["seg_proj"][i](t) for i, t in enumerate(tokens)
        ]
        seg_tokens = [F.normalize(t, dim=-1) for t in seg_tokens]
        if do_debug and self.debug_dump_tokens:
            dump_layers = self.debug_layers if self.debug_layers is not None else self.levels
            for idx_in_list, layer_id in enumerate(self.levels):
                if layer_id not in dump_layers:
                    continue
                t = seg_tokens[idx_in_list]
                print(
                    f"[DBG][ViT-Tokens][L{layer_id}] seg_tokens shape={tuple(t.shape)} "
                    f"min={t.min().item():.4g} max={t.max().item():.4g} "
                    f"mean={t.mean().item():.4g} std={t.std().item():.4g}"
                )
                if debug_dir is not None:
                    png = os.path.join(debug_dir, f"vit_tokens_mean_L{layer_id}.png")
                    visualize_2d(t, save_path=png, index=layer_id, resize_hw=(256, 256))

        det_token = self.image_adapter["det_proj"](tokens[-1])
        det_token = F.normalize(det_token, dim=-1).mean(1)
        return seg_tokens, det_token

    def encode_text(self, text, adapt_text=True):
        if not adapt_text:
            return self.clipmodel.encode_text(text)
        cast_dtype = self.clipmodel.transformer.get_cast_dtype()
        x = self.clipmodel.token_embedding(text).to(
            cast_dtype
        )  # [batch_size, n_ctx, d_model]

        x = x + self.clipmodel.positional_embedding.to(cast_dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND

        for i in range(12):
            x, attn = self.clipmodel.transformer.resblocks[i](
                x, attn_mask=self.clipmodel.attn_mask
            )
            if i < self.text_adapt_until:
                adapt_out = self.text_adapter[i](x)
                adapt_out = (
                    adapt_out
                    * x.norm(dim=-1, keepdim=True)
                    / adapt_out.norm(dim=-1, keepdim=True)
                )
                x = self.t_w * adapt_out + (1 - self.t_w) * x
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.clipmodel.ln_final(x)  # [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = self.text_adapter[-1](x[torch.arange(x.shape[0]), text.argmax(dim=-1)])
        # x = (
            # x[torch.arange(x.shape[0]), text.argmax(dim=-1)]
            # @ self.clipmodel.text_projection
        # )
        return x