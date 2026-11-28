import importlib.util
import os

import pytest
import torch

from face_pgc.engine.checkpoint import load_trainable_state_dict, trainable_state_dict
from face_pgc.models import build_model
from face_pgc.models.backbone import DinoBackbone
from face_pgc.models.pgc_core.lora import LoRALinear
from face_pgc.models.pgc_core.peak_calibration import PeakGuidedCalibrationModule
from face_pgc.models.pgc_core.residual_extractor import QuantizationResidualExtractor

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _cfg(base_cfg, pipeline):
    cfg = dict(base_cfg)
    cfg["pipeline"] = pipeline
    cfg["data"] = dict(base_cfg["data"], n_frames=4)
    return cfg


def test_lora_wraps_attention_and_mlp(tiny_hf_config):
    bb = DinoBackbone(hf_config=tiny_hf_config, lora_rank=4)
    wrapped = [n for n, m in bb.model.named_modules() if isinstance(m, LoRALinear)]
    assert len(wrapped) == 6 * tiny_hf_config.num_hidden_layers
    assert any(n.endswith(("attention.attention.query", "attention.q_proj")) for n in wrapped)
    assert any(n.endswith(("attention.output.dense", "attention.o_proj")) for n in wrapped)
    trainable = {n for n, p in bb.named_parameters() if p.requires_grad}
    assert trainable and all(".lora." in n for n in trainable)


def test_pgc_release_targets_would_match_nothing(tiny_hf_config):
    """Documents the PGC bug: its target names don't exist in HF DINOv2."""
    from transformers import Dinov2Model

    names = [n for n, _ in Dinov2Model(tiny_hf_config).named_modules()]
    assert not any("attn.qkv" in n or "attn.proj" in n for n in names)


@pytest.mark.parametrize("pipeline", ["p1", "p2", "p3", "p3_mean"])
def test_frame_pipelines_shapes(base_cfg, tiny_hf_config, pipeline):
    model = build_model(_cfg(base_cfg, pipeline), hf_config=tiny_hf_config)
    x = torch.randn(2, 6, 224, 224)
    y = model(x)
    assert y.shape == (2, 1)
    parts = model.forward_parts(x)
    assert parts["f_global"].shape[0] == 2 and parts["logit"].shape == (2, 1)


def test_p1_ignores_residual_p3_uses_it(base_cfg, tiny_hf_config):
    torch.manual_seed(0)
    p1 = build_model(_cfg(base_cfg, "p1"), hf_config=tiny_hf_config).eval()
    x = torch.randn(1, 6, 224, 224)
    x2 = x.clone()
    x2[:, 3:] = torch.randn_like(x2[:, 3:])
    assert torch.allclose(p1(x), p1(x2))
    p3 = build_model(_cfg(base_cfg, "p3"), hf_config=tiny_hf_config).eval()
    with torch.no_grad():
        p3.pgcm.residual_score_head.weight.normal_()
    assert not torch.allclose(p3(x), p3(x2))


def test_p4_starts_as_mean_of_frame_logits(base_cfg, tiny_hf_config):
    model = build_model(_cfg(base_cfg, "p4"), hf_config=tiny_hf_config).eval()
    x = torch.randn(2, 4, 6, 224, 224)
    with torch.no_grad():
        parts = model.forward_parts(x)
    assert parts["logit"].shape == (2, 1)
    assert torch.allclose(parts["logit"], parts["z_frame"].mean(1, keepdim=True), atol=1e-6)
    maps = model.attention_maps(x)
    assert len(maps) == 1 and maps[0].shape == (2, 5, 5)


def test_pgcm_aggregations():
    s = torch.tensor([[0.0, 1.0, 5.0, 2.0]])
    lse = PeakGuidedCalibrationModule.peak_aggregation
    assert abs(lse(s, 0.01).item() - (5.0 - 0.01 * torch.log(torch.tensor(4.0)).item())) < 1e-4
    assert abs(lse(s, 1e4).item() - s.mean().item()) < 1e-3
    assert lse(s, 0.5).item() > s.mean().item()
    m = PeakGuidedCalibrationModule(8, 4, aggregation="mean")
    assert torch.allclose(m._aggregate(s, 0.5), s.mean(1, keepdim=True))


def test_residual_matches_pgc_reference():
    spec = importlib.util.spec_from_file_location(
        "pgc_res", os.path.join(REPO, "PGC", "models", "encoder", "residual_extractor.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    x = torch.randint(0, 256, (2, 3, 32, 32)).float() / 255
    assert torch.equal(mod.QuantizationResidualExtractor()(x), QuantizationResidualExtractor()(x))


def test_trainable_checkpoint_roundtrip(base_cfg, tiny_hf_config):
    torch.manual_seed(0)
    a = build_model(_cfg(base_cfg, "p3"), hf_config=tiny_hf_config).eval()
    with torch.no_grad():
        for p in a.get_trainable_params():
            p.add_(torch.randn_like(p) * 0.1)
    sd = trainable_state_dict(a)
    assert not any("original_layer" in k for k in sd)
    assert any("running_mean" in k for k in sd)                    # BatchNorm statistics are kept
    torch.manual_seed(0)
    b = build_model(_cfg(base_cfg, "p3"), hf_config=tiny_hf_config).eval()
    # The same frozen weights (same seed); only the trainable state differs until it is loaded.
    load_trainable_state_dict(b, sd)
    x = torch.randn(1, 6, 224, 224)
    assert torch.allclose(a(x), b(x), atol=1e-6)
