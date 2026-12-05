"""Report Python and optional accelerator environment without changing it."""

from __future__ import annotations

import json
import platform
import sys

import numpy
import pandas
import scipy
import sklearn
import yaml


def main() -> None:
    """Print installed runtime versions and CUDA status."""
    report = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "pyyaml": yaml.__version__,
    }
    try:
        import torch

        report["torch"] = str(torch.__version__)
        report["cuda_available"] = bool(torch.cuda.is_available())
        report["cuda_version"] = torch.version.cuda
    except ImportError:
        report["torch"] = None
        report["cuda_available"] = False
        report["cuda_version"] = None
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
