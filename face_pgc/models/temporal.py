"""P4: frame-level P3 + a temporal Transformer (proposed extension, not part of the PGC paper).

    y = mean_t(z_frame_t) + Z_temporal

The Z_temporal head starts at zero, so at initialisation P4 equals P3 with its frame scores
averaged; any later improvement must come from what the temporal module learns.
"""
import torch
import torch.nn as nn

from .pipelines import FacePGCNetwork


class TemporalPGC(nn.Module):
    def __init__(
        self,
        frame_net: FacePGCNetwork,
        n_frames: int = 8,
        d_model: int = 512,
        n_layers: int = 2,
        n_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.frame_net = frame_net
        self.n_frames = n_frames
        in_dim = frame_net.global_dim + 1                     # normalised global feature + z_local
        self.proj = nn.Linear(in_dim, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_frames + 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=4 * d_model, dropout=dropout,
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @property
    def global_dim(self):
        return self.frame_net.global_dim

    def _frame_tokens(self, x: torch.Tensor):
        b, t = x.shape[:2]
        if t > self.n_frames:
            raise ValueError(f"Got {t} frames, model built for at most {self.n_frames}")
        parts = self.frame_net.forward_parts(x.flatten(0, 1))
        z_frame = parts["logit"].view(b, t)
        feat = torch.cat([parts["f_global_normed"], parts["z_local"]], dim=1).view(b, t, -1)
        h = self.proj(feat.to(self.proj.weight.dtype))
        h = torch.cat([self.cls_token.expand(b, -1, -1), h], dim=1) + self.pos_embed[:, : t + 1]
        return z_frame, h, parts

    def forward_parts(self, x: torch.Tensor) -> dict:
        """x: [B, T, 6, H, W]."""
        z_frame, h, parts = self._frame_tokens(x)
        h = self.encoder(h)
        z_temporal = self.head(self.norm(h[:, 0])).float()          # [B, 1]
        logit = z_frame.mean(dim=1, keepdim=True) + z_temporal
        return {"logit": logit, "z_frame": z_frame, "z_temporal": z_temporal, "f_global": parts["f_global"]}

    def forward(self, x: torch.Tensor):
        return self.forward_parts(x)["logit"]

    @torch.no_grad()
    def attention_maps(self, x: torch.Tensor):
        """Per-layer [B, T+1, T+1] attention weights, averaged over heads (for visualization)."""
        _, h, _ = self._frame_tokens(x)
        maps = []
        for layer in self.encoder.layers:
            hn = layer.norm1(h)
            attn, w = layer.self_attn(hn, hn, hn, need_weights=True, average_attn_weights=True)
            maps.append(w)
            h = h + layer.dropout1(attn)
            h = h + layer._ff_block(layer.norm2(h))
        return maps

    def get_trainable_params(self):
        seen, out = set(), []
        own = [p for n, p in self.named_parameters() if not n.startswith("frame_net.")]
        for p in list(self.frame_net.get_trainable_params()) + own:
            if id(p) not in seen:
                seen.add(id(p))
                out.append(p)
        return out
