from pathlib import Path

import pytest
import torch

from dima.config import load_config


@pytest.fixture(scope="session", autouse=True)
def single_cpu_thread():
    torch.set_num_threads(1)


@pytest.fixture
def config():
    return load_config(Path(__file__).parents[1] / "configs/vad_tiny_local.yaml")
