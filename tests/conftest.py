import os

import numpy as np
import pytest

os.environ.setdefault("MPLBACKEND", "Agg")

from quadlab.params import RobotParams


@pytest.fixture(scope="session")
def p() -> RobotParams:
    return RobotParams()


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)
