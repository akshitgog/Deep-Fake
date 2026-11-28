# Derived from PGC/models/pgcm/peak_calibration.py (Apache-2.0, see face_pgc/NOTICE).
# Kept unchanged: the zero-initialised score heads, lambda_rgb = 1, fixed temperatures,
# the log-mean-exp peak aggregation (paper Eq. 3) and Z_local = Z_res + lambda * Z_rgb (Eq. 4).
# Additions:
#   * aggregation="mean": a plain-mean control (the P3-mean ablation), which separates
#     the effect of peak pooling from the effect of adding the scoring heads.
#   * forward(..., return_maps=True) also returns the per-patch score maps for visualization.
import torch
import torch.nn as nn

AGGREGATIONS = ("lse", "mean")


class PeakGuidedCalibrationModule(nn.Module):
    def __init__(
        self,
        rgb_dim: int,
        residual_dim: int,
        tau_rgb: float = 0.5,
        tau_res: float = 0.5,
        aggregation: str = "lse",
    ):
        super().__init__()
        if aggregation not in AGGREGATIONS:
            raise ValueError(f"aggregation must be one of {AGGREGATIONS}, got {aggregation!r}")
        if tau_rgb <= 0.0 or tau_res <= 0.0:
            raise ValueError(f"tau_rgb and tau_res must be > 0, got {tau_rgb} / {tau_res}")

        self.rgb_score_head = nn.Linear(rgb_dim, 1)
        nn.init.zeros_(self.rgb_score_head.weight)
        nn.init.zeros_(self.rgb_score_head.bias)

        self.residual_score_head = nn.Conv2d(residual_dim, 1, kernel_size=1, stride=1, padding=0)
        nn.init.zeros_(self.residual_score_head.weight)
        nn.init.zeros_(self.residual_score_head.bias)

        self.lambda_rgb = nn.Parameter(torch.tensor(1.0))
        self.tau_rgb = float(tau_rgb)
        self.tau_res = float(tau_res)
        self.aggregation = aggregation

    @staticmethod
    def peak_aggregation(scores: torch.Tensor, tau: float) -> torch.Tensor:
        """tau * log(mean(exp(s / tau))); approaches max(s) as tau -> 0 and mean(s) as tau -> inf."""
        if scores.dim() != 2:
            raise ValueError(f"Expected [B, N] scores, got {list(scores.shape)}")
        n = scores.size(1)
        if n == 0:
            return scores.new_zeros((scores.size(0), 1))
        if tau <= 0.0:
            raise ValueError(f"tau must be > 0, got {tau}")
        log_n = scores.new_tensor(float(n)).log()
        z = tau * (torch.logsumexp(scores / tau, dim=1) - log_n)
        return z.unsqueeze(1)

    def _aggregate(self, scores: torch.Tensor, tau: float) -> torch.Tensor:
        if self.aggregation == "mean":
            return scores.mean(dim=1, keepdim=True)
        return self.peak_aggregation(scores, tau)

    def forward(self, f_rgb_tokens: torch.Tensor, f_residual_map: torch.Tensor, return_maps: bool = False):
        # Compute in float32: logsumexp / tau is sensitive to bf16 rounding.
        s_rgb = self.rgb_score_head(f_rgb_tokens).squeeze(-1).float()              # [B, N]
        z_rgb = self._aggregate(s_rgb, self.tau_rgb)                               # [B, 1]

        s_res_map = self.residual_score_head(f_residual_map).float()               # [B, 1, Hr, Wr]
        s_res = s_res_map.flatten(1)                                               # [B, Hr*Wr]
        z_res = self._aggregate(s_res, self.tau_res)                               # [B, 1]

        z_local = z_res + self.lambda_rgb.float() * z_rgb
        if not return_maps:
            return z_local
        return z_local, {"s_rgb": s_rgb, "s_res": s_res_map.squeeze(1), "z_rgb": z_rgb, "z_res": z_res}
