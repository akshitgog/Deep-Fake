"""Frame-level pipelines P1–P3, sharing the PGCNetwork forward logic (PGC/models/pgc.py).

    P1  use_residual=False, use_pgcm=False   global CLS only
    P2  use_residual=True,  use_pgcm=False   + residual stream (global concat)
    P3  use_residual=True,  use_pgcm=True    + PGCM, aggregation="lse"   (the full PGC model)
    P3-mean                                    + PGCM, aggregation="mean"  (control)

All four use the same global head as PGC: concat -> L2 normalisation -> Linear, with the weights
initialised to N(0, 0.02) and the bias to 0. So each change in score comes from exactly one added part.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import DinoBackbone
from .pgc_core.peak_calibration import PeakGuidedCalibrationModule
from .pgc_core.residual_stream import ResidualStream

RESIDUAL_DIM = 256


class FacePGCNetwork(nn.Module):
    def __init__(
        self,
        backbone: DinoBackbone,
        use_residual: bool = True,
        use_pgcm: bool = True,
        aggregation: str = "lse",
        tau_rgb: float = 0.5,
        tau_res: float = 0.5,
    ):
        super().__init__()
        if use_pgcm and not use_residual:
            raise ValueError("use_pgcm requires use_residual (PGCM fuses both streams).")
        self.backbone = backbone
        self.use_residual = use_residual
        self.use_pgcm = use_pgcm

        self.residual_stream = ResidualStream(out_channels=RESIDUAL_DIM) if use_residual else None
        self.pgcm = (
            PeakGuidedCalibrationModule(
                rgb_dim=backbone.embed_dim, residual_dim=RESIDUAL_DIM,
                tau_rgb=tau_rgb, tau_res=tau_res, aggregation=aggregation,
            )
            if use_pgcm
            else None
        )

        self.global_dim = backbone.embed_dim + (RESIDUAL_DIM if use_residual else 0)
        self.classifier = nn.Linear(self.global_dim, 1)
        nn.init.normal_(self.classifier.weight, 0.0, 0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward_parts(self, x: torch.Tensor, return_maps: bool = False) -> dict:
        rgb, residual = x[:, :3], x[:, 3:]
        f_cls, f_tokens = self.backbone(rgb)

        feats = [f_cls]
        f_res_map = None
        if self.use_residual:
            f_res_map = self.residual_stream(residual)
            feats.append(torch.flatten(F.adaptive_avg_pool2d(f_res_map, 1), 1))
        f_global = torch.cat(feats, dim=1)
        f_global_normed = F.normalize(f_global.float(), p=2, dim=1)
        z_global = self.classifier(f_global_normed.to(self.classifier.weight.dtype)).float()

        out = {"f_global": f_global, "f_global_normed": f_global_normed, "z_global": z_global}
        if self.use_pgcm:
            res = self.pgcm(f_tokens, f_res_map, return_maps=return_maps)
            z_local, maps = (res if return_maps else (res, None))
            out["z_local"] = z_local
            if maps is not None:
                out["maps"] = maps
        else:
            out["z_local"] = torch.zeros_like(z_global)
        out["logit"] = z_global + out["z_local"]          # paper Eq. 5
        return out

    def forward(self, x: torch.Tensor):
        return self.forward_parts(x)["logit"]

    def get_trainable_params(self):
        """The same parameter groups as PGCNetwork.get_trainable_params, without duplicates."""
        seen, out = set(), []
        groups = [self.backbone.lora_parameters(), self.classifier.parameters()]
        if self.residual_stream is not None:
            groups.append(self.residual_stream.parameters())
        if self.pgcm is not None:
            groups.append(self.pgcm.parameters())
        for group in groups:
            for p in group:
                if id(p) not in seen:
                    seen.add(id(p))
                    out.append(p)
        return out
