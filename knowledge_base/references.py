"""Verified agricultural extension and academic reference sources for AgriShield V2."""

from __future__ import annotations

GENERAL_REFERENCES: list[str] = [
    "Hughes, D. P., & Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics (PlantVillage).",
    "UC IPM Pest Management Guidelines, University of California Agriculture and Natural Resources (https://ipm.ucanr.edu/).",
    "Indian Council of Agricultural Research (ICAR) Crop Health & Integrated Pest Management Extension Advisories.",
]

CROP_REFERENCES: dict[str, list[str]] = {
    "Tomato": [
        "UC IPM Pest Management Guidelines: Tomato (Alternaria, Phytophthora, Xanthomonas, Viruses, Spider Mites), UC ANR.",
        "Cornell University Vegetable MD Online: Tomato Disease Identification and Cultural Management.",
        "ICAR – Indian Institute of Horticultural Research (IIHR): Integrated Disease Management in Tomato.",
    ],
    "Potato": [
        "ICAR – Central Potato Research Institute (CPRI), Shimla: Late Blight and Early Blight Management Advisories.",
        "UC IPM Pest Management Guidelines: Potato Early Blight & Late Blight, UC ANR.",
        "Cornell University Vegetable MD Online: Potato Blight Biology and Sanitation Practices.",
    ],
    "Pepper": [
        "UC IPM Pest Management Guidelines: Peppers — Bacterial Spot (Xanthomonas spp.), UC ANR.",
        "Clemson Cooperative Extension Home & Garden Information Center (HGIC): Pepper Diseases.",
    ],
    "Apple": [
        "Penn State Extension: Tree Fruit Production Guide — Apple Scab, Black Rot, and Cedar Apple Rust.",
        "Cornell University New York State IPM Program: Apple Disease Management Guidelines.",
        "ICAR – Central Institute of Temperate Horticulture (CITH): Temperate Fruit Crop Protection.",
    ],
    "Grape": [
        "UC IPM Pest Management Guidelines: Grape — Black Rot, Esca (Measles), and Foliar Diseases, UC ANR.",
        "ICAR – National Research Centre for Grapes (NRCG), Pune: Grapevine Disease Advisory.",
        "Ohio State University Extension / Midwest Fruit Pest Management Guide: Grape Diseases.",
    ],
    "Maize": [
        "ICAR – Indian Institute of Maize Research (IIMR): Maize Foliar Disease Management Guide.",
        "Purdue University Extension: Corn Diseases — Northern Corn Leaf Blight, Gray Leaf Spot, and Common Rust.",
        "CIMMYT Maize Doctor: Field Guide to Maize Diseases and Pests.",
    ],
    "Rice": [
        "ICAR – Indian Institute of Rice Research (IIRR), Hyderabad: Rice Disease Management & IPM.",
        "International Rice Research Institute (IRRI) Rice Knowledge Bank: Blast, Brown Spot, and Bacterial Blight.",
    ],
    "Wheat": [
        "ICAR – Indian Institute of Wheat and Barley Research (IIWBR), Karnal: Wheat Rust Surveillance & Management.",
        "CIMMYT Rust Spore / Wheat Doctor: Stripe (Yellow) Rust and Leaf (Brown) Rust Management.",
    ],
    "Cotton": [
        "ICAR – Central Institute for Cotton Research (CICR), Nagpur: Cotton Leaf Curl Disease & Bacterial Blight IPM.",
        "CottonInfo / Australian Cotton Production Manual & Texas A&M AgriLife Extension: Bacterial Blight of Cotton.",
    ],
    "Sugarcane": [
        "ICAR – Indian Institute of Sugarcane Research (IISR), Lucknow & SBI Coimbatore: Red Rot, Rust, and Mosaic Management.",
        "Daphal, S., & Koli, S. (2022). Sugarcane Leaf Disease Dataset, Mendeley Data (DOI: 10.17632/9424skmnrk.1).",
    ],
    "Banana": [
        "ICAR – National Research Centre for Banana (NRCB), Tiruchirappalli: Sigatoka Leaf Spot Management.",
        "ProMusa / Bioversity International: Sigatoka Leaf Spot Complex (Black & Yellow Sigatoka) Compendium.",
    ],
    "Soybean": [
        "ICAR – Indian Institute of Soybean Research (IISR), Indore: Soybean Rust and Bacterial Blight Advisory.",
        "Crop Protection Network (USDA-NIFA / Land-Grant Universities): Soybean Foliar Diseases Guide.",
    ],
}


def get_crop_references(crop: str) -> list[str]:
    """Return verified references for a crop combined with general foundational references."""
    refs = list(CROP_REFERENCES.get(crop, []))
    for r in GENERAL_REFERENCES:
        if r not in refs:
            refs.append(r)
    return refs
