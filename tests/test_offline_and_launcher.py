"""Tests for offline runtime guarantee, Windows launcher integrity, and Streamlit AppTest startup."""

from pathlib import Path
import socket

from streamlit.testing.v1 import AppTest

from config import PROJECT_ROOT
from recommendation_engine import generate_full_recommendation
from report_generator import generate_diagnosis_pdf


def test_offline_recommendation_and_pdf_without_network(monkeypatch):
    def _block_socket(*args, **kwargs):  # noqa: ARG001
        raise RuntimeError("Network access is forbidden during offline AgriShield inference!")

    monkeypatch.setattr(socket, "create_connection", _block_socket)

    rec = generate_full_recommendation(
        predicted_label="Wheat Yellow Rust",
        confidence=0.91,
        uncertainty_level="confident",
        selected_crop="Wheat",
    )
    assert rec["info"]["crop"] == "Wheat"
    pdf_bytes = generate_diagnosis_pdf(
        predicted_label="Wheat Yellow Rust",
        confidence=0.91,
        probabilities={"Wheat Yellow Rust": 0.91, "Wheat Healthy": 0.09},
    )
    assert pdf_bytes.startswith(b"%PDF-")


def test_windows_launcher_exists_and_targets_streamlit():
    bat_path = PROJECT_ROOT / "START_AGRISHIELD.bat"
    assert bat_path.exists()
    content = bat_path.read_text(encoding="utf-8")
    assert ".venv\\Scripts\\python.exe" in content
    assert "-m streamlit run app.py" in content


def test_streamlit_app_renders_cleanly():
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
    at.run()
    assert len(at.exception) == 0
    assert len(at.tabs) == 5
