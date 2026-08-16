from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zte_isac_sim.config import load_config


@pytest.fixture(scope="session")
def baseline_config():
    return load_config(Path("configs/r4_2611910_baseline.yaml"))
