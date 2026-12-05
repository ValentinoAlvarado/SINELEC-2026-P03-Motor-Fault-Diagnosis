"""Runtime reproducibility helpers."""

from __future__ import annotations

import logging
import random
from typing import Any

import numpy as np


def configure_runtime(seed: int, deterministic: bool = True) -> dict[str, Any]:
    """Seed supported random generators and detect optional CUDA availability."""
    random.seed(seed)
    np.random.seed(seed)

    device = "cpu"
    torch_version: str | None = None
    cuda_available = False
    try:
        import torch

        torch.manual_seed(seed)
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            torch.cuda.manual_seed_all(seed)
        torch_version = str(torch.__version__)
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
        device = "cuda" if cuda_available else "cpu"
    except ImportError:
        pass

    return {
        "seed": seed,
        "device": device,
        "cuda_available": cuda_available,
        "torch_version": torch_version,
        "deterministic": deterministic,
    }


def configure_logging(level: str = "INFO") -> None:
    """Configure consistent application logging."""
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid logging level: {level}")
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
