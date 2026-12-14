"""Smoke tests for the AgriShield Streamlit application module."""

from pathlib import Path

import app


def test_app_module_helpers_and_structure():
    app_path = Path(app.__file__)
    assert app_path.exists()
    source = app_path.read_text(encoding="utf-8")
    compile(source, str(app_path), "exec")

    samples = app.load_legitimate_samples()
    assert isinstance(samples, list)

    metrics = app.load_real_metrics()
    assert metrics is None or isinstance(metrics, dict)
