"""Agronomic disease information, prevention guidance, and recommendations."""

from typing import Any

from config import normalize_class_name

DISEASE_KNOWLEDGE: dict[str, dict[str, Any]] = {
    "Potato Early Blight": {
        "crop": "Potato",
        "condition": "Early Blight",
        "is_healthy": False,
        "pathogen": "Alternaria solani (fungal pathogen)",
        "severity_badge": "Disease Detected",
        "summary": (
            "Potato Early Blight is a widespread foliar disease caused by the fungus "
            "Alternaria solani. It typically begins on older, lower leaves and can reduce "
            "photosynthetic capacity and tuber yield if left unmanaged under warm, humid conditions."
        ),
        "symptoms": [
            "Dark brown to black circular or angular lesions on older lower foliage.",
            "Characteristic concentric target-like rings ('bull's-eye' pattern) inside spots.",
            "Yellowing (chlorotic halo) surrounding lesions, leading to premature leaf drop.",
            "Lesions may eventually coalesce under prolonged warm and wet weather.",
        ],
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
    },
    "Potato Healthy": {
        "crop": "Potato",
        "condition": "Healthy",
        "is_healthy": True,
        "pathogen": "None detected",
        "severity_badge": "Healthy Foliage",
        "summary": (
            "The analyzed potato leaf exhibits uniform green coloration and intact leaf "
            "tissue without the characteristic concentric lesions or chlorotic halos "
            "associated with Early Blight."
        ),
        "symptoms": [
            "Even green lamina with no necrotic spots or concentric ring patterns.",
            "Normal leaf margin integrity without blight-induced yellowing or wilting.",
        ],
        "prevention": [
            "Continue routine weekly scouting, especially after rain or warm humid spells.",
            "Water at the soil base in the morning so any surface moisture dries quickly.",
            "Apply organic mulch to reduce soil splash onto lower leaves.",
            "Maintain proper plant spacing and balanced fertilization.",
        ],
        "recommendations": [
            "No disease intervention is indicated from this leaf sample.",
            "Re-scan multiple leaves from different canopy levels (especially lower foliage) for thorough field monitoring.",
            "Keep field sanitation practices active throughout the growing season.",
        ],
    },
    "Tomato Early Blight": {
        "crop": "Tomato",
        "condition": "Early Blight",
        "is_healthy": False,
        "pathogen": "Alternaria solani / Alternaria tomatophila (fungal pathogen)",
        "severity_badge": "Disease Detected",
        "summary": (
            "Tomato Early Blight is a common fungal infection affecting leaves, stems, and "
            "sometimes fruit. Warm temperatures paired with high humidity or heavy dew "
            "accelerate lesion spread from lower leaves upward."
        ),
        "symptoms": [
            "Small dark brown spots on older lower leaves that enlarge into concentric bull's-eye rings.",
            "Bright yellow chlorotic halos around dark lesions as the tissue degrades.",
            "Progressive defoliation from the bottom of the plant upward, exposing fruit to sunscald.",
        ],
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
    },
    "Tomato Healthy": {
        "crop": "Tomato",
        "condition": "Healthy",
        "is_healthy": True,
        "pathogen": "None detected",
        "severity_badge": "Healthy Foliage",
        "summary": (
            "The analyzed tomato leaf appears healthy, showing vibrant green tissue and "
            "clear venation with no visible signs of Early Blight lesions or fungal necrosis."
        ),
        "symptoms": [
            "Healthy green leaf surface free of dark concentric spots.",
            "No surrounding chlorotic halos or blight-related leaf scorching.",
        ],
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
        "is_healthy": False,
        "pathogen": "Not specified",
        "severity_badge": "Review Recommended",
        "summary": f"Prediction class '{label}' does not have custom guidance configured.",
        "symptoms": ["Inspect leaf manually for lesions, discoloration, or pest damage."],
        "prevention": ["Follow standard crop rotation, field sanitation, and root-zone irrigation."],
        "recommendations": ["Consult an agricultural specialist for confirmation."],
    }
