"""Unit tests for runtime configuration."""

from p03.runtime import configure_runtime


def test_runtime_seeds_and_defaults_to_cpu_without_torch_requirement() -> None:
    result = configure_runtime(seed=17, deterministic=True)
    assert result["seed"] == 17
    assert result["device"] in {"cpu", "cuda"}
    assert isinstance(result["cuda_available"], bool)
    assert result["deterministic"] is True
