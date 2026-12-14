"""Offline agronomic disease information, treatment, prevention, and recovery guidance."""

from __future__ import annotations

from typing import Any

from config import normalize_class_name

CONFIDENCE_VS_SEVERITY_NOTE: str = (
    "Model confidence (%) indicates how certain the CNN is that the uploaded leaf image "
    "matches one of the 4 trained PlantVillage classes. It does NOT measure disease severity, "
    "field infection percentage, or yield loss."
)

UNSUPPORTED_CLASS_CAUTION: str = (
    "AgriShield is trained strictly on 4 classes (Potato Healthy, Potato Early Blight, "
    "Tomato Healthy, and Tomato Early Blight). Leaves from other crops, other diseases "
    "(such as Late Blight, Septoria Leaf Spot, or Bacterial Spot), nutrient deficiencies, "
    "or non-leaf images may be misclassified—especially when confidence is low."
)

GENERAL_PRECAUTIONS: list[str] = [
    CONFIDENCE_VS_SEVERITY_NOTE,
    UNSUPPORTED_CLASS_CAUTION,
    "Do not apply unverified chemical mixtures or exceed approved product label rates; "
    "always follow local agricultural extension recommendations and registered product labels.",
    "Wear appropriate protective gear (gloves, eye/skin protection) when handling plant "
    "protection products and observe pre-harvest intervals (PHI).",
    "This system provides preliminary AI screening and educational guidance—consult a "
    "certified agronomist or local agricultural extension officer for critical field decisions.",
]

AGRICULTURAL_REFERENCES: list[str] = [
    "UC IPM Pest Management Guidelines: Tomato & Potato Early Blight (Alternaria solani), University of California Agriculture and Natural Resources.",
    "Cornell University Vegetable MD Online: Early Blight of Tomato and Potato (Biology, Symptoms, and Cultural Control).",
    "ICAR – Central Potato Research Institute (CPRI) & IIHR Extension Advisories: Integrated Management of Foliar Blights in Solanaceous Crops.",
    "Hughes, D. P., & Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics (PlantVillage).",
]

DISEASE_KNOWLEDGE: dict[str, dict[str, Any]] = {
    "Potato Early Blight": {
        "crop": "Potato",
        "condition": "Early Blight",
        "disease_name": "Potato Early Blight (Alternaria Leaf Spot)",
        "is_healthy": False,
        "pathogen": "Alternaria solani (fungal pathogen)",
        "severity_badge": "Disease Alert",
        "summary": (
            "Potato Early Blight is a widespread foliar fungal disease caused by Alternaria solani. "
            "It typically appears first on older, lower leaves and spreads upward under warm, "
            "humid weather or alternating wet-dry cycles."
        ),
        "cause": (
            "Caused by the fungus Alternaria solani, which survives between seasons in infected "
            "potato debris, soil, seed tubers, and related weeds (such as nightshade). Spores "
            "splash onto lower leaves via rain or overhead irrigation and infect tissue most "
            "readily under warm temperatures (24–29 °C), heavy dew, and plant nutrient stress."
        ),
        "symptoms": [
            "Dark brown to black circular or angular lesions appearing first on older lower leaves.",
            "Distinct concentric target-like rings ('bull's-eye' pattern) inside expanding spots.",
            "Yellow chlorotic halo surrounding lesions as leaf tissue weakens and dies.",
            "Lesions may merge during prolonged warm, humid weather, causing premature leaf drop.",
        ],
        "production_impact": (
            "Progressive defoliation reduces the leaf area needed for photosynthesis during tuber "
            "bulking, which can result in smaller tubers and lower marketable yield. In severe "
            "unmanaged outbreaks, spores washed into the soil can also cause dark, sunken tuber "
            "lesions that reduce storage quality."
        ),
        "immediate_action_plan": [
            {
                "step": "Step 1: Inspect Nearby Plants",
                "detail": (
                    "Check lower leaves on neighboring potato rows and any nearby tomato or "
                    "eggplant crops to see whether spots are isolated or widespread."
                ),
            },
            {
                "step": "Step 2: Prune & Dispose Affected Leaves",
                "detail": (
                    "Carefully remove heavily spotted lower leaves when foliage is dry. Bag and "
                    "discard them away from the field—do not place infected leaves in field compost."
                ),
            },
            {
                "step": "Step 3: Sanitize Tools & Hands",
                "detail": (
                    "Clean shears, gloves, and boots after handling diseased plants and avoid "
                    "moving through the field while leaves are wet with dew or rain."
                ),
            },
            {
                "step": "Step 4: Reduce Spread-Favoring Moisture",
                "detail": (
                    "Stop overhead sprinkler irrigation immediately, switch to root-zone watering "
                    "in the morning, and clear dense weeds between rows to improve airflow."
                ),
            },
        ],
        "treatment_and_recovery": {
            "recommended_options": [
                "Combine prompt lower-leaf sanitation with cultural moisture control before disease spreads to upper canopy foliage.",
                "Use an Integrated Pest Management (IPM) approach: remove primary inoculum, reduce leaf wetness duration, and support plant vigor.",
                "If lesions continue advancing toward mid-canopy leaves during humid forecasts, coordinate with a local agronomist on approved protective sprays.",
            ],
            "organic_biological_options": [
                "Locally registered biological fungicides containing Bacillus subtilis or Trichoderma strains may help suppress foliar spore establishment when applied preventively.",
                "OMRI-listed copper-based or botanical protectants (such as approved neem oil formulations) can slow surface spore germination when used strictly according to label directions.",
            ],
            "fungicide_guidance": (
                "Where disease pressure warrants chemical control, agricultural extension guidelines "
                "typically recommend protectant or locally approved targeted fungicides rotated across "
                "different FRAC mode-of-action groups to prevent resistance. Always consult your local "
                "agricultural extension office and follow registered product labels for crop, timing, "
                "and pre-harvest interval compliance."
            ),
            "irrigation_management": (
                "Transition to drip or furrow irrigation at the soil base during early morning hours "
                "so foliage remains dry. Avoid late-evening irrigation that prolongs overnight leaf wetness."
            ),
            "soil_and_nutrient_management": (
                "Maintain balanced soil fertility—adequate nitrogen and potassium help potato foliage "
                "resist premature senescence, as Alternaria solani aggressively colonizes nutrient-stressed "
                "older leaves. Ensure ridges are well-drained and properly hilled to protect developing tubers."
            ),
            "crop_recovery_and_monitoring": (
                "Already damaged lesions will not heal back to green tissue; recovery focuses on "
                "protecting emerging upper leaves during tuber bulking and preventing further upward spread."
            ),
            "when_to_consult_expert": (
                "Consult an agricultural extension officer or agronomist if spots spread rapidly to the "
                "upper canopy, if dark water-soaked lesions appear with white mold underneath (which could "
                "indicate Late Blight rather than Early Blight), or before selecting any registered fungicide."
            ),
        },
        "prevention_measures": {
            "plant_spacing": "Space seed tubers and rows according to cultivar recommendations so sunlight and wind dry lower leaves quickly.",
            "crop_rotation": "Follow a 2- to 3-year rotation with non-solanaceous crops (such as cereals, legumes, or brassicas); avoid planting potatoes after tomatoes or eggplants.",
            "watering_practices": "Use drip or furrow irrigation in the morning rather than overhead sprinklers.",
            "regular_inspection": "Scout lower leaves weekly from emergence onward, increasing checks after rain or warm humid spells.",
            "field_sanitation": "Destroy infected haulms and volunteer potato plants after harvest, and control solanaceous weeds like black nightshade.",
            "balanced_fertilization": "Apply soil-test-guided nitrogen, phosphorus, and potassium so plants stay vigorous without excess soft growth.",
            "resistant_varieties": "Plant certified disease-free seed tubers and choose regionally adapted cultivars with higher Early Blight tolerance.",
        },
        "prevention": [
            "Practice a 2- to 3-year crop rotation with non-solanaceous crops (avoid tomato/eggplant in the same bed).",
            "Use certified disease-free seed tubers and select tolerant cultivars when available.",
            "Switch from overhead sprinklers to drip or furrow irrigation to keep foliage dry.",
            "Maintain balanced soil fertility (especially adequate potassium and nitrogen) to reduce plant stress.",
            "Remove and destroy infected crop debris after harvest so fungal spores do not overwinter.",
        ],
        "recommendations": [
            "Inspect surrounding lower leaves and neighboring potato or tomato plants for early spots.",
            "Carefully prune and dispose of heavily infected lower leaves away from the field/compost pile.",
            "Improve airflow between rows through proper spacing and weed control.",
            "Consult a local agricultural extension officer or agronomist regarding locally approved protective fungicides if disease pressure is increasing.",
        ],
        "recovery_monitoring_plan": {
            "schedule_disclaimer": (
                "Note: This is a structured monitoring and crop-care schedule, not a guaranteed recovery "
                "period. Field outcomes depend on weather, inoculum load, cultivar tolerance, and management."
            ),
            "timeline": [
                {
                    "window": "Day 1: Immediate Action",
                    "action": (
                        "Remove heavily spotted lower leaves when dry, bag debris, sanitize tools, "
                        "stop overhead watering, and inspect neighboring potato and tomato plants."
                    ),
                },
                {
                    "window": "Days 2–3: Treatment & Monitoring",
                    "action": (
                        "Verify soil-level morning irrigation is active, check soil moisture and nutrient "
                        "balance, and begin any locally recommended biological or label-approved protectant "
                        "measure advised by an extension specialist."
                    ),
                },
                {
                    "window": "Day 7: Check for New Symptoms",
                    "action": (
                        "Re-inspect mid-canopy and upper leaves for fresh concentric spots or yellowing halos; "
                        "note whether lesion progression has stabilized."
                    ),
                },
                {
                    "window": "Day 14: Review Crop Condition",
                    "action": (
                        "Evaluate overall canopy health, new leaf growth, and hilling integrity; if new "
                        "lesions persist upward, schedule a field review with a local agronomist."
                    ),
                },
            ],
        },
        "healthy_guidance": None,
        "references": AGRICULTURAL_REFERENCES,
    },
    "Potato Healthy": {
        "crop": "Potato",
        "condition": "Healthy",
        "disease_name": "Healthy Potato Foliage (No Early Blight Detected)",
        "is_healthy": True,
        "pathogen": "None detected",
        "severity_badge": "Healthy Foliage",
        "summary": (
            "The analyzed potato leaf exhibits uniform green coloration and intact leaf tissue "
            "with no visible concentric lesions or chlorotic halos associated with Early Blight."
        ),
        "cause": (
            "No fungal Early Blight lesion pattern was detected on this sample. Healthy foliage "
            "reflects effective moisture control, balanced soil nutrition, and low pathogen pressure."
        ),
        "symptoms": [
            "Uniform green leaf lamina free of necrotic spots or concentric bull's-eye rings.",
            "Intact leaf margins without blight-related chlorotic halos or premature wilting.",
        ],
        "production_impact": (
            "Healthy canopy foliage supports maximum photosynthesis and steady tuber bulking. "
            "Maintaining this leaf condition through preventive care helps protect tuber size and yield."
        ),
        "immediate_action_plan": [
            {
                "step": "Step 1: Log Healthy Baseline",
                "detail": "Note the inspection date and field zone so you can track crop health consistently over the season.",
            },
            {
                "step": "Step 2: Sample Lower Canopy Leaves",
                "detail": "Inspect 5–10 older lower leaves across the field, since Early Blight begins near the soil before reaching upper leaves.",
            },
            {
                "step": "Step 3: Maintain Dry-Canopy Habits",
                "detail": "Keep watering restricted to early morning at the root zone and ensure organic mulch or clean hilling reduces soil splash.",
            },
        ],
        "treatment_and_recovery": {
            "recommended_options": [
                "No curative disease treatment is required because no Early Blight symptoms were detected on this leaf.",
                "Maintain preventive cultural practices to keep foliar disease pressure low during warm, humid periods.",
            ],
            "organic_biological_options": [
                "Beneficial soil microbes (such as Trichoderma-enriched organic matter) and healthy compost practices support resilient root growth.",
            ],
            "fungicide_guidance": (
                "Do not apply unnecessary fungicides on healthy crops without local disease advisories; "
                "follow local agricultural extension forecasts if weather shifts toward prolonged warm wetness."
            ),
            "irrigation_management": "Irrigate at the soil base in the morning; avoid over-irrigation or standing water in furrows.",
            "soil_and_nutrient_management": "Maintain balanced N-P-K nutrition and check soil drainage so tubers and roots remain vigorous.",
            "crop_recovery_and_monitoring": "Continue weekly scouting of lower canopy foliage and re-scan any suspicious spots immediately.",
            "when_to_consult_expert": "Consult an extension officer if unusual spots, curling, yellowing, or pest damage appear on other leaves.",
        },
        "prevention_measures": {
            "plant_spacing": "Keep recommended spacing between tubers and rows to maintain steady airflow through the canopy.",
            "crop_rotation": "Plan a 2- to 3-year rotation with non-solanaceous crops in subsequent seasons.",
            "watering_practices": "Deliver water at the root zone in the morning so foliage stays dry.",
            "regular_inspection": "Scout lower and inner canopy leaves once a week, especially after rainfall or humid nights.",
            "field_sanitation": "Keep rows weed-free, sanitize shared tools, and clear volunteer potato/tomato plants nearby.",
            "balanced_fertilization": "Follow soil-test-based nitrogen and potassium fertilization to avoid plant stress.",
            "resistant_varieties": "Continue using certified disease-free seed tubers and tolerant varieties for future plantings.",
        },
        "prevention": [
            "Continue routine weekly scouting, especially after rain or warm humid spells.",
            "Water at the soil base in the morning so any surface moisture dries quickly.",
            "Apply organic mulch or maintain proper hilling to reduce soil splash onto lower leaves.",
            "Maintain proper plant spacing and balanced fertilization.",
        ],
        "recommendations": [
            "No disease intervention is indicated from this leaf sample.",
            "Re-scan multiple leaves from different canopy levels (especially lower foliage) for thorough field monitoring.",
            "Keep field sanitation practices active throughout the growing season.",
        ],
        "recovery_monitoring_plan": {
            "schedule_disclaimer": (
                "Note: This is a routine preventive monitoring schedule for healthy crops, not a disease "
                "recovery timeline."
            ),
            "timeline": [
                {
                    "window": "Day 1: Baseline Check",
                    "action": "Confirm lower leaves across multiple rows remain free of dark concentric spots.",
                },
                {
                    "window": "Days 2–3: Moisture & Soil Care",
                    "action": "Maintain morning root-zone irrigation and inspect soil drainage and hilling.",
                },
                {
                    "window": "Day 7: Weekly Scouting",
                    "action": "Re-inspect lower foliage after any rain or heavy dew; re-scan suspicious leaves with AgriShield.",
                },
                {
                    "window": "Day 14: Canopy & Nutrient Review",
                    "action": "Review overall vigor, weed control, and nutrient balance to sustain healthy tuber development.",
                },
            ],
        },
        "healthy_guidance": {
            "status_summary": "Potato leaf appears healthy and vigorous with no Early Blight indicators detected.",
            "crop_maintenance_tips": [
                "Maintain well-formed soil hills around stems to shield developing tubers from light and spores.",
                "Remove weeds between rows to preserve sunlight penetration and air movement.",
                "Clean tools between plots to avoid introducing pathogens from other fields.",
            ],
            "disease_prevention_measures": [
                "Inspect lower leaves weekly, especially as plants begin flowering and tuber bulking.",
                "Avoid working in fields when leaves are wet.",
                "Plan multi-year non-solanaceous crop rotation for the next planting cycle.",
            ],
            "water_and_nutrient_guidance": [
                "Keep soil moisture steady—avoid drought stress followed by heavy flooding.",
                "Ensure adequate potassium and balanced nitrogen to prevent early leaf senescence.",
            ],
        },
        "references": AGRICULTURAL_REFERENCES,
    },
    "Tomato Early Blight": {
        "crop": "Tomato",
        "condition": "Early Blight",
        "disease_name": "Tomato Early Blight (Alternaria Leaf Spot)",
        "is_healthy": False,
        "pathogen": "Alternaria solani / Alternaria tomatophila (fungal pathogen)",
        "severity_badge": "Disease Alert",
        "summary": (
            "Tomato Early Blight is a common fungal disease affecting tomato leaves, stems, and "
            "occasionally fruit. Warm temperatures combined with high humidity, rain splash, or "
            "heavy dew accelerate lesion expansion from older lower leaves upward."
        ),
        "cause": (
            "Caused primarily by Alternaria tomatophila and Alternaria solani fungi that overwinter "
            "on infected tomato/potato debris, stakes, soil, and solanaceous weeds. Spores splash "
            "onto lower foliage during watering or rain and germinate rapidly on wet leaves in warm "
            "conditions (24–29 °C)."
        ),
        "symptoms": [
            "Small dark brown lesions on older lower leaves enlarging into concentric 'bull's-eye' rings.",
            "Distinct yellow chlorotic halo around dark lesions as leaf tissue dies.",
            "Lower leaves turn yellow, wither, and drop prematurely, moving upward through the plant.",
            "Possible dark, sunken stem lesions or leathery spots near the stem end of fruit.",
        ],
        "production_impact": (
            "Bottom-up defoliation reduces fruit size and yield while exposing ripening tomatoes to "
            "sunscald. Severe stem or calyx infections can also cause fruit drop and post-harvest rot."
        ),
        "immediate_action_plan": [
            {
                "step": "Step 1: Inspect Lower Foliage & Neighboring Plants",
                "detail": (
                    "Examine the lowest 30 cm of foliage on nearby tomato and potato plants, checking "
                    "for dark concentric spots or yellowing."
                ),
            },
            {
                "step": "Step 2: Prune & Bag Infected Lower Leaves",
                "detail": (
                    "When leaves are dry, prune off severely spotted lower leaves and suckers touching "
                    "the soil. Seal and remove debris from the garden/field (do not compost)."
                ),
            },
            {
                "step": "Step 3: Disinfect Pruning Tools & Wash Hands",
                "detail": (
                    "Wipe pruners and gloves between plants and avoid pruning or tying tomatoes while "
                    "foliage is wet."
                ),
            },
            {
                "step": "Step 4: Mulch & Stop Overhead Watering",
                "detail": (
                    "Apply clean straw or plastic mulch beneath plants to block soil splash and switch "
                    "exclusively to morning base/drip irrigation."
                ),
            },
        ],
        "treatment_and_recovery": {
            "recommended_options": [
                "Combine sanitary pruning of lower leaves, soil mulching, and staking/trellising to lift foliage off the ground.",
                "Eliminate overhead watering to interrupt the moisture cycle required for fungal spore germination.",
                "If lesions continue advancing upward during humid weather, consult a local extension specialist about approved protectant options.",
            ],
            "organic_biological_options": [
                "Bio-fungicides based on Bacillus subtilis or Trichoderma species (where locally registered) can help protect healthy upper leaves when started early.",
                "Approved organic copper-based or horticultural/neem protectants may reduce new lesion spread when applied strictly per product label instructions.",
            ],
            "fungicide_guidance": (
                "When local disease pressure requires fungicide protection, extension specialists "
                "advise rotating approved protectant or systemic fungicides across different FRAC "
                "groups to reduce resistance risk. Always follow local agricultural extension "
                "recommendations, registered product labels, and pre-harvest intervals."
            ),
            "irrigation_management": (
                "Water strictly at the root zone with drip lines or a watering wand early in the morning "
                "so foliage stays dry throughout the day and night."
            ),
            "soil_and_nutrient_management": (
                "Maintain steady moisture and balanced fertilization (adequate potassium, calcium, and "
                "moderate nitrogen). Under-fertilized plants drop lower leaves faster, while excessive "
                "nitrogen creates overly dense, humid canopies."
            ),
            "crop_recovery_and_monitoring": (
                "Spotted leaves do not regain green color; recovery relies on keeping new upper shoots "
                "and fruiting trusses disease-free while maintaining steady watering and airflow."
            ),
            "when_to_consult_expert": (
                "Seek advice from an agricultural extension officer or plant clinic if stem cankers "
                "girdle main stems, if fruit develops dark rot, if water-soaked Late Blight patches "
                "appear, or before selecting registered chemical controls."
            ),
        },
        "prevention_measures": {
            "plant_spacing": "Stake, cage, or trellis tomatoes with generous spacing and prune low suckers for strong airflow.",
            "crop_rotation": "Rotate tomatoes away from tomato, potato, pepper, and eggplant beds for 2–3 years.",
            "watering_practices": "Use drip irrigation or water only at the soil base in the morning; avoid wetting leaves.",
            "regular_inspection": "Inspect lower leaves twice weekly once fruiting begins or during humid periods.",
            "field_sanitation": "Remove all tomato vines and fallen leaves at season end; sanitize stakes and cages before reuse.",
            "balanced_fertilization": "Provide balanced nutrients based on soil testing and avoid sudden moisture swings.",
            "resistant_varieties": "Select tomato varieties bred with Early Blight tolerance and start with disease-free transplants.",
        },
        "prevention": [
            "Rotate tomatoes out of solanaceous plots for at least 2-3 seasons.",
            "Stake or cage plants and prune lower suckers to boost air circulation and keep foliage off the soil.",
            "Apply straw or plastic mulch to prevent soil-borne spores from splashing onto lower leaves.",
            "Water at the root zone using drip irrigation rather than wetting the canopy.",
            "Clear and discard infected plant residues at the end of the season.",
        ],
        "recommendations": [
            "Remove severely spotted lower leaves with clean tools and discard them outside the growing area.",
            "Avoid working among tomato plants while foliage is wet to limit mechanical spore spread.",
            "Monitor nearby potato and tomato crops closely for early symptoms.",
            "Seek guidance from a local extension specialist before selecting or applying any registered crop protection products.",
        ],
        "recovery_monitoring_plan": {
            "schedule_disclaimer": (
                "Note: This is a structured monitoring and crop-care schedule, not a guaranteed recovery "
                "period. Plant response depends on weather, disease pressure, variety tolerance, and care."
            ),
            "timeline": [
                {
                    "window": "Day 1: Immediate Action",
                    "action": (
                        "Prune affected lower leaves when dry, bag debris, clean tools, add mulch under "
                        "plants, and switch to morning root-zone irrigation."
                    ),
                },
                {
                    "window": "Days 2–3: Treatment & Monitoring",
                    "action": (
                        "Tie/trellis sagging branches off the soil, verify canopy airflow, and apply any "
                        "extension-recommended organic or label-approved protectant treatment."
                    ),
                },
                {
                    "window": "Day 7: Check for New Symptoms",
                    "action": (
                        "Inspect mid-canopy leaves and fruit trusses for new dark concentric spots or "
                        "yellow halos; re-check neighboring plants."
                    ),
                },
                {
                    "window": "Day 14: Review Crop Condition",
                    "action": (
                        "Assess whether upper leaves remain healthy and fruit set is progressing; consult "
                        "an agronomist if upward lesion spread continues."
                    ),
                },
            ],
        },
        "healthy_guidance": None,
        "references": AGRICULTURAL_REFERENCES,
    },
    "Tomato Healthy": {
        "crop": "Tomato",
        "condition": "Healthy",
        "disease_name": "Healthy Tomato Foliage (No Early Blight Detected)",
        "is_healthy": True,
        "pathogen": "None detected",
        "severity_badge": "Healthy Foliage",
        "summary": (
            "The analyzed tomato leaf appears healthy, showing even green tissue and clear venation "
            "with no visible signs of Early Blight lesions or fungal necrosis."
        ),
        "cause": (
            "No Early Blight symptoms were detected on this sample. Good canopy airflow, clean "
            "mulching, and dry-foliage watering help keep tomato leaves free of Alternaria infection."
        ),
        "symptoms": [
            "Healthy green lamina free of dark concentric 'bull's-eye' spots.",
            "No blight-associated chlorotic halos or lower-leaf scorching.",
        ],
        "production_impact": (
            "Intact, healthy foliage protects developing flowers and fruit from sunscald while "
            "maximizing sugar production for fruit yield and flavor."
        ),
        "immediate_action_plan": [
            {
                "step": "Step 1: Record Healthy Inspection",
                "detail": "Note the date and plant row as part of your regular weekly crop health log.",
            },
            {
                "step": "Step 2: Check Lower Leaves",
                "detail": "Briefly inspect the oldest lower leaves near the soil line, as Early Blight typically starts at the bottom.",
            },
            {
                "step": "Step 3: Keep Mulch & Airflow Intact",
                "detail": "Verify mulch covers bare soil beneath the plant and lower stems remain trellised off the ground.",
            },
        ],
        "treatment_and_recovery": {
            "recommended_options": [
                "No disease treatment is needed for this healthy sample.",
                "Maintain preventive cultural practices (trellising, mulching, and root-zone watering) to avoid future infection.",
            ],
            "organic_biological_options": [
                "Maintain compost-rich, well-drained soil and beneficial rhizosphere microbes to support vigorous plant immunity.",
            ],
            "fungicide_guidance": (
                "Avoid unnecessary chemical sprays on healthy plants; consult local extension alerts "
                "if extended warm, rainy conditions increase regional blight risk."
            ),
            "irrigation_management": "Water deeply and consistently at the soil base in the morning without splashing lower leaves.",
            "soil_and_nutrient_management": "Provide balanced N-P-K and adequate calcium to prevent blossom-end rot and leaf stress.",
            "crop_recovery_and_monitoring": "Continue weekly scouting of lower and middle leaves throughout flowering and fruiting.",
            "when_to_consult_expert": "Consult an agricultural extension officer if new spots, wilting, leaf curl, or fruit blemishes emerge.",
        },
        "prevention_measures": {
            "plant_spacing": "Trellis or stake plants with proper row spacing so air circulates freely through the canopy.",
            "crop_rotation": "Rotate out of tomato, potato, pepper, and eggplant beds for 2–3 years.",
            "watering_practices": "Use drip irrigation or water at the root zone in the morning; avoid late-evening overhead watering.",
            "regular_inspection": "Check lower leaves every week, especially during warm, humid, or rainy periods.",
            "field_sanitation": "Remove senescent leaves touching the soil, control weeds, and sanitize tools/stakes between seasons.",
            "balanced_fertilization": "Maintain balanced nutrition and avoid excessive nitrogen that traps humidity in dense foliage.",
            "resistant_varieties": "Use healthy transplants and regionally adapted Early Blight-tolerant tomato cultivars.",
        },
        "prevention": [
            "Maintain mulch around the base of the plant to minimize soil splash.",
            "Water consistently at the soil level and avoid late-evening overhead watering.",
            "Keep plants trellised/staked for steady airflow through the canopy.",
            "Inspect lower leaves periodically during warm and humid weather.",
        ],
        "recommendations": [
            "Continue current crop care and irrigation schedule.",
            "Sample additional leaves from lower and middle branches periodically for early detection.",
            "Practice good tool hygiene and remove senescent lower leaves that touch the soil.",
        ],
        "recovery_monitoring_plan": {
            "schedule_disclaimer": (
                "Note: This is a routine preventive monitoring schedule for healthy crops, not a disease "
                "recovery timeline."
            ),
            "timeline": [
                {
                    "window": "Day 1: Baseline Check",
                    "action": "Confirm lower leaves and stems across the crop remain free of concentric spots.",
                },
                {
                    "window": "Days 2–3: Irrigation & Mulch Check",
                    "action": "Keep morning soil-zone watering steady and ensure mulch prevents soil splash.",
                },
                {
                    "window": "Day 7: Weekly Scouting",
                    "action": "Inspect lower and middle foliage, especially after rain or dew; re-scan any questionable spots.",
                },
                {
                    "window": "Day 14: Canopy & Fruit Review",
                    "action": "Prune excess lower suckers touching soil, verify trellis support, and review nutrient balance.",
                },
            ],
        },
        "healthy_guidance": {
            "status_summary": "Tomato foliage appears healthy with no Early Blight indicators detected.",
            "crop_maintenance_tips": [
                "Keep main stems securely tied to stakes or trellises as fruit weight increases.",
                "Prune lowest yellowing/senescent leaves that touch the ground using clean tools.",
                "Maintain an even layer of straw or organic mulch over the root zone.",
            ],
            "disease_prevention_measures": [
                "Inspect lower leaves weekly during warm and humid weather.",
                "Avoid touching or pruning tomato plants while leaves are wet.",
                "Rotate tomato beds away from solanaceous crops in upcoming seasons.",
            ],
            "water_and_nutrient_guidance": [
                "Deliver consistent morning root-zone moisture to support fruit sizing and reduce blossom-end rot.",
                "Use balanced fertilizers with adequate potassium and calcium during flowering and fruiting.",
            ],
        },
        "references": AGRICULTURAL_REFERENCES,
    },
}


def get_disease_info(label: str) -> dict[str, Any]:
    """Return structured disease knowledge for a predicted class label."""
    canonical = normalize_class_name(label) or label
    if canonical in DISEASE_KNOWLEDGE:
        return DISEASE_KNOWLEDGE[canonical]
    return {
        "crop": "Unknown",
        "condition": label,
        "disease_name": label,
        "is_healthy": False,
        "pathogen": "Not specified",
        "severity_badge": "Review Recommended",
        "summary": f"Prediction class '{label}' does not have custom guidance configured.",
        "cause": "Unrecognized crop or disease category outside the 4 supported PlantVillage classes.",
        "symptoms": ["Inspect leaf manually for lesions, discoloration, or pest damage."],
        "production_impact": "Consult an agricultural specialist to evaluate potential crop impact.",
        "immediate_action_plan": [
            {
                "step": "Step 1: Manual Inspection",
                "detail": "Visually inspect the plant and photograph multiple leaves in clear daylight.",
            },
            {
                "step": "Step 2: Expert Verification",
                "detail": "Share samples with a local agricultural extension officer before taking treatment steps.",
            },
        ],
        "treatment_and_recovery": {
            "recommended_options": ["Verify crop species and symptoms with a qualified agronomist before treatment."],
            "organic_biological_options": ["Avoid unverified sprays until diagnosis is confirmed."],
            "fungicide_guidance": "Only use locally registered products per approved labels after expert confirmation.",
            "irrigation_management": "Water at the root zone in the morning to avoid unnecessary leaf wetness.",
            "soil_and_nutrient_management": "Maintain balanced soil fertility and drainage.",
            "crop_recovery_and_monitoring": "Monitor adjacent plants closely for symptom progression.",
            "when_to_consult_expert": "Consult a local agricultural expert immediately for unrecognized categories.",
        },
        "prevention_measures": {
            "plant_spacing": "Maintain adequate spacing for airflow.",
            "crop_rotation": "Follow multi-season crop rotation.",
            "watering_practices": "Prefer morning root-zone watering.",
            "regular_inspection": "Scout foliage weekly.",
            "field_sanitation": "Remove infected debris and sanitize tools.",
            "balanced_fertilization": "Apply soil-test-based balanced nutrients.",
            "resistant_varieties": "Use certified disease-free seed/transplants.",
        },
        "prevention": [
            "Follow standard crop rotation, field sanitation, and root-zone irrigation.",
            "Inspect leaves weekly for early lesions or pest activity.",
            "Use certified disease-free planting material.",
        ],
        "recommendations": [
            "Consult an agricultural specialist for confirmation.",
            "Avoid unverified chemical applications.",
        ],
        "recovery_monitoring_plan": {
            "schedule_disclaimer": "Monitoring schedule only; seek local expert confirmation for unrecognized classes.",
            "timeline": [
                {"window": "Day 1: Immediate Action", "action": "Document symptoms and isolate severely affected foliage if appropriate."},
                {"window": "Days 2–3: Treatment & Monitoring", "action": "Consult an agricultural extension officer for diagnosis."},
                {"window": "Day 7: Check for New Symptoms", "action": "Re-inspect surrounding plants for spread."},
                {"window": "Day 14: Review Crop Condition", "action": "Review plant vigor with extension guidance."},
            ],
        },
        "healthy_guidance": None,
        "references": AGRICULTURAL_REFERENCES,
    }


def build_recommendation_bundle(
    predicted_label: str,
    confidence: float,
    uncertainty_level: str = "confident",
    warning_message: str | None = None,
) -> dict[str, Any]:
    """Build a complete, offline recommendation payload for UI display and PDF export."""
    info = get_disease_info(predicted_label)
    return {
        "predicted_label": predicted_label,
        "confidence": float(confidence),
        "confidence_percent": round(float(confidence) * 100.0, 2),
        "uncertainty_level": uncertainty_level,
        "warning_message": warning_message,
        "confidence_note": CONFIDENCE_VS_SEVERITY_NOTE,
        "precautions": list(GENERAL_PRECAUTIONS),
        "info": info,
    }
