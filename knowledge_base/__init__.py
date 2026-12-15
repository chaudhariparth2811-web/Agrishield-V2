"""Modular agricultural knowledge base loader for AgriShield V2 (46 classes across 12 crops)."""

from __future__ import annotations

from typing import Any

from knowledge_base.cereals_and_legumes import build_cereals_and_legumes_records
from knowledge_base.fruits_and_vines import build_fruits_and_vines_records
from knowledge_base.industrial_crops import build_industrial_crops_records
from knowledge_base.solanaceous import build_solanaceous_records


def load_all_knowledge_records() -> dict[str, dict[str, Any]]:
    """Aggregate and return the complete crop-disease knowledge base keyed by canonical class label."""
    combined: dict[str, dict[str, Any]] = {}
    for builder in (
        build_solanaceous_records,
        build_fruits_and_vines_records,
        build_cereals_and_legumes_records,
        build_industrial_crops_records,
    ):
        combined.update(builder())
    return combined
