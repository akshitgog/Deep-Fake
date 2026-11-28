"""Modules derived from the PGC reference implementation (Apache-2.0). See face_pgc/NOTICE."""

from .lora import LoRALayer, LoRALinear, apply_lora_to_linear_layers, get_lora_params
from .peak_calibration import PeakGuidedCalibrationModule
from .residual_extractor import QuantizationResidualExtractor
from .residual_stream import ResidualStream

__all__ = [
    "LoRALayer",
    "LoRALinear",
    "apply_lora_to_linear_layers",
    "get_lora_params",
    "PeakGuidedCalibrationModule",
    "QuantizationResidualExtractor",
    "ResidualStream",
]
