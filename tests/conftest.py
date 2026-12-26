"""Shared pytest setup.

Tests marked `gpu` need the real policy and simulator (the lerobot-libero pixi env and a CUDA
GPU). They are skipped when either is missing; deselect them with `-m "not gpu"`.
"""

import importlib.util
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("MUJOCO_GL", "egl")


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: needs a CUDA GPU, the π0.5 policy and the LIBERO simulator")


def _gpu_unavailable_reason() -> str | None:
    if importlib.util.find_spec("lerobot") is None or importlib.util.find_spec("libero") is None:
        return "lerobot/LIBERO not installed (run inside the lerobot-libero pixi env)"
    import torch

    if not torch.cuda.is_available():
        return "no CUDA GPU"
    return None


def pytest_collection_modifyitems(config, items):
    gpu_items = [item for item in items if "gpu" in item.keywords]
    if not gpu_items:
        return
    reason = _gpu_unavailable_reason()
    if reason is None:
        return
    skip = pytest.mark.skip(reason=reason)
    for item in gpu_items:
        item.add_marker(skip)
