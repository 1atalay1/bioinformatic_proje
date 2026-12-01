"""Device helpers shared by the read-outs (attention, perturbation, embeddings).

Inputs are created on the CPU (numpy) and moved to the model's device; random masks are drawn on the CPU so that
results do not depend on the device's random number generator.  Accumulators are float64 except on Apple's MPS
backend, which has no float64.  On the CPU every computation is done exactly as in the original single-device code
(the mini-model results in ``results/`` are reproduced bit for bit)."""
from __future__ import annotations

import torch


def auto_device(device: str | None = "auto") -> str:
    """'auto' -> 'cuda' if available (Colab / Kaggle GPU), else 'mps' (Apple silicon), else 'cpu'."""
    if device not in (None, "auto"):
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def model_device(model) -> torch.device:
    return next(model.parameters()).device


def acc_dtype(dev: torch.device) -> torch.dtype:
    """dtype of score accumulators."""
    return torch.float32 if dev.type == "mps" else torch.float64


def work_dtype(dev: torch.device) -> torch.dtype:
    """dtype of large per-batch tensors (attention maps): float64 on the CPU (as originally), float32 on GPUs."""
    return torch.float64 if dev.type == "cpu" else torch.float32
