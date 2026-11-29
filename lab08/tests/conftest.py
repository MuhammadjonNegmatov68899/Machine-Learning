"""
Pytest configuration and fixtures for Lab 08 test suite.
"""

from pathlib import Path
import sys
import pytest
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab07.src.models import BaselineCNN, StudentCNN


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def lab08_root(project_root) -> Path:
    return project_root / "lab08"


@pytest.fixture(scope="session")
def baseline_checkpoint_path(project_root) -> Path:
    return project_root / "lab07" / "checkpoints" / "baseline_teacher.pt"


@pytest.fixture(scope="session")
def student_checkpoint_path(project_root) -> Path:
    return project_root / "lab07" / "checkpoints" / "student_distilled.pt"


@pytest.fixture
def synthetic_weight_tensor() -> torch.Tensor:
    torch.manual_seed(42)
    # 4D Conv weight tensor (out_channels=16, in_channels=4, kH=3, kW=3)
    return torch.randn(16, 4, 3, 3) * 0.5


@pytest.fixture
def synthetic_dataloader() -> DataLoader:
    torch.manual_seed(42)
    images = torch.randn(100, 1, 28, 28)
    labels = torch.randint(0, 10, (100,))
    ds = TensorDataset(images, labels)
    return DataLoader(ds, batch_size=20, shuffle=False)
