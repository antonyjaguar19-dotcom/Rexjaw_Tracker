import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def pytest_configure(config):
    # Keep tests away from the artist's real preferences and autosaves.
    import tempfile

    os.environ["REXJAW_CONFIG_DIR"] = tempfile.mkdtemp(prefix="rexjaw_test_cfg_")
