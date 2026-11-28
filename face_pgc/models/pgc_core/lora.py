# Derived from PGC/models/lora/lora.py (Apache-2.0, see face_pgc/NOTICE).
# The LoRA maths is unchanged: A ~ kaiming, B = 0, scale alpha / rank, dropout on the LoRA branch only.
# Changes:
#   * apply_lora_to_linear_layers takes a snapshot of the modules before replacing any, and returns
#     the number of layers wrapped, so callers can check the targets actually matched.
#     (The PGC release targets "attn.qkv" / "attn.proj", which match no Hugging Face DINOv2 layer.)
import math

import torch
import torch.nn as nn


class LoRALayer(nn.Module):
    def __init__(self, in_dim, out_dim, rank=4, alpha=1.0):
        super().__init__()
        self.alpha = alpha
        self.rank = rank
        self.lora_A = nn.Parameter(torch.zeros((rank, in_dim)))
        self.lora_B = nn.Parameter(torch.zeros((out_dim, rank)))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        lora_out = torch.einsum("...d, rd -> ...r", x, self.lora_A.to(x.dtype))
        lora_out = torch.einsum("...r, or -> ...o", lora_out, self.lora_B.to(x.dtype))
        return lora_out * (self.alpha / self.rank)


class LoRALinear(nn.Module):
    def __init__(self, original_layer, rank=4, alpha=1.0, dropout=0.1):
        super().__init__()
        self.original_layer = original_layer
        for param in self.original_layer.parameters():
            param.requires_grad = False
        self.lora = LoRALayer(original_layer.in_features, original_layer.out_features, rank, alpha)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        original_output = self.original_layer(x)
        lora_output = self.dropout(self.lora(x))
        if original_output.shape != lora_output.shape:
            raise ValueError(
                f"dimension mismatch: original output {original_output.shape}, LoRA output {lora_output.shape}"
            )
        return original_output + lora_output

    def __getattr__(self, name):
        if name == "weight":
            return self.original_layer.weight
        if name == "bias":
            return self.original_layer.bias
        if name in ("in_features", "out_features"):
            return getattr(self.original_layer, name)
        return super().__getattr__(name)


def apply_lora_to_linear_layers(model, rank=4, alpha=1.0, target_modules=None, dropout=0.1):
    """Wrap every nn.Linear whose dotted name contains a target string. Returns (model, n_wrapped)."""
    candidates = [
        (name, module)
        for name, module in list(model.named_modules())
        if isinstance(module, nn.Linear)
        and (target_modules is None or any(t in name for t in target_modules))
    ]
    for name, module in candidates:
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        setattr(parent, child_name, LoRALinear(module, rank, alpha, dropout))
    return model, len(candidates)


def get_lora_params(model):
    params, seen = [], set()
    for _, module in model.named_modules():
        if isinstance(module, LoRALinear):
            for p in module.lora.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    params.append(p)
    return params
