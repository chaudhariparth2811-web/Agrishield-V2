"""Schema and record constructors for AgriShield V2 agricultural knowledge base."""

from __future__ import annotations

from typing import Any

from knowledge_base.references import get_crop_references


def make_disease_record(
    *,
    class_label: str,
    crop: str,
    condition: str,
    disease_name: str,
    scientific_name: str,
    disease_category: str,
    pathogen: str,
    summary: str,
    cause: str,
    favorable_conditions: str,
    symptoms: list[str],
    production_impact: str,
    immediate_steps: list[tuple[str, str]],
    recommended_options: list[str],
    organic_biological_options: list[str],
    chemical_guidance: str,
    irrigation_management: str,
    soil_and_nutrient_management: str,
    crop_recovery_and_monitoring: str,
    when_to_consult_expert: str,
    prevention_measures: dict[str, str],
    timeline: list[tuple[str, str]],
    limitations: str = "",
) -> dict[str, Any]:
    """Construct a complete, schema-verified disease knowledge record."""
    class_id = class_label.lower().replace(" ", "_")
    return {
        "class_id": class_id,
        "class_label": class_label,
        "crop": crop,
        "condition": condition,
        "disease_name": disease_name,
        "scientific_name": scientific_name,
        "disease_category": disease_category,
        "is_healthy": False,
        "pathogen": pathogen,
        "severity_badge": "Disease Alert",
        "summary": summary,
        "cause": cause,
        "favorable_conditions": favorable_conditions,
        "symptoms": symptoms,
        "production_impact": production_impact,
        "immediate_action_plan": [{"step": s, "detail": d} for s, d in immediate_steps],
        "treatment_and_recovery": {
            "recommended_options": recommended_options,
            "organic_biological_options": organic_biological_options,
            "fungicide_guidance": chemical_guidance,
            "irrigation_management": irrigation_management,
            "soil_and_nutrient_management": soil_and_nutrient_management,
            "crop_recovery_and_monitoring": crop_recovery_and_monitoring,
            "when_to_consult_expert": when_to_consult_expert,
        },
        "prevention_measures": prevention_measures,
        "prevention": [
            prevention_measures["crop_rotation"],
            prevention_measures["watering_practices"],
            prevention_measures["field_sanitation"],
            prevention_measures["resistant_varieties"],
        ],
        "recommendations": recommended_options[:3] + [when_to_consult_expert],
        "recovery_monitoring_plan": {
            "schedule_disclaimer": (
                "Note: This is a structured monitoring and crop-care schedule, not a guaranteed "
                "recovery period. Field outcomes depend on weather, pathogen pressure, cultivar "
                "tolerance, and timely intervention."
            ),
            "timeline": [{"window": w, "action": a} for w, a in timeline],
        },
        "healthy_guidance": None,
        "limitations": limitations
        or (
            "Visual leaf screening is preliminary; laboratory confirmation or extension specialist "
            "review is advised before applying targeted chemical treatments."
        ),
        "references": get_crop_references(crop),
    }


def make_healthy_record(
    *,
    class_label: str,
    crop: str,
    scientific_name: str,
    summary: str,
    symptoms: list[str],
    production_impact: str,
    maintenance_tips: list[str],
    prevention_tips: list[str],
    water_nutrient_tips: list[str],
    prevention_measures: dict[str, str],
    timeline: list[tuple[str, str]],
) -> dict[str, Any]:
    """Construct a complete, schema-verified healthy crop maintenance record."""
    class_id = class_label.lower().replace(" ", "_")
    return {
        "class_id": class_id,
        "class_label": class_label,
        "crop": crop,
        "condition": "Healthy",
        "disease_name": f"Healthy {crop} Foliage (No Disease Detected)",
        "scientific_name": scientific_name,
        "disease_category": "Healthy",
        "is_healthy": True,
        "pathogen": "None detected",
        "severity_badge": "Healthy Foliage",
        "summary": summary,
        "cause": (
            f"No foliar pathogen symptoms were detected on this {crop.lower()} leaf sample. "
            "Healthy leaf coloration and structure indicate effective crop hygiene and balanced nutrition."
        ),
        "favorable_conditions": (
            "Good canopy airflow, balanced soil fertility, clean planting material, and morning "
            "root-zone irrigation support sustained foliar health."
        ),
        "symptoms": symptoms,
        "production_impact": production_impact,
        "immediate_action_plan": [
            {
                "step": "Step 1: Log Healthy Baseline",
                "detail": f"Record the inspection date and field block for routine {crop.lower()} monitoring.",
            },
            {
                "step": "Step 2: Check Multiple Canopy Levels",
                "detail": "Inspect 5–10 additional lower and mid-canopy leaves across the plot, as early infections often start on older foliage.",
            },
            {
                "step": "Step 3: Maintain Preventive Hygiene",
                "detail": "Continue root-zone morning watering, weed control, and clean tool handling.",
            },
        ],
        "treatment_and_recovery": {
            "recommended_options": [
                f"No curative disease treatment is required; this {crop.lower()} leaf appears healthy.",
                "Maintain preventive cultural management and weekly scouting during humid or rainy weather.",
            ],
            "organic_biological_options": [
                "Maintain compost-amended, well-drained soil and beneficial rhizosphere microbes (e.g., Trichoderma spp.) where appropriate.",
            ],
            "fungicide_guidance": (
                "Do not apply unnecessary chemical sprays on healthy foliage; follow local agricultural "
                "extension disease alerts and approved product labels if regional risk rises."
            ),
            "irrigation_management": water_nutrient_tips[0],
            "soil_and_nutrient_management": water_nutrient_tips[-1],
            "crop_recovery_and_monitoring": "Continue routine weekly scouting and re-scan any suspicious spots promptly.",
            "when_to_consult_expert": (
                f"Consult an agricultural extension officer if unusual spots, mosaic mottling, wilting, "
                f"or pest feeding appear on other {crop.lower()} leaves."
            ),
        },
        "prevention_measures": prevention_measures,
        "prevention": list(prevention_tips),
        "recommendations": [
            f"No disease intervention is indicated for this healthy {crop.lower()} sample.",
            "Inspect multiple leaves across the field to confirm uniform crop health.",
            "Keep field sanitation and balanced irrigation active.",
        ],
        "recovery_monitoring_plan": {
            "schedule_disclaimer": (
                "Note: This is a routine preventive monitoring schedule for healthy crops, not a "
                "disease recovery timeline."
            ),
            "timeline": [{"window": w, "action": a} for w, a in timeline],
        },
        "healthy_guidance": {
            "status_summary": f"{crop} foliage appears healthy with no target disease symptoms detected.",
            "crop_maintenance_tips": maintenance_tips,
            "disease_prevention_measures": prevention_tips,
            "water_and_nutrient_guidance": water_nutrient_tips,
        },
        "limitations": (
            "A single healthy leaf photograph confirms only the photographed leaf surface; asymptomatic "
            "early infections or root/stem issues require whole-plant inspection."
        ),
        "references": get_crop_references(crop),
    }
