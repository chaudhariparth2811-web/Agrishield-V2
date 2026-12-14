"""Pytest session configuration for writable Keras and Matplotlib cache directories."""

import os
import tempfile
from pathlib import Path


def pytest_configure(config):  # noqa: ARG001
    cache_root = Path(tempfile.gettempdir()) / "agrishield_test_cache"
    keras_dir = cache_root / "keras"
    mpl_dir = cache_root / "matplotlib"
    keras_dir.mkdir(parents=True, exist_ok=True)
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("KERAS_HOME", str(keras_dir))
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
