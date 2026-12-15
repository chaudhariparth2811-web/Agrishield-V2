"""Knowledge base records for Cereal & Legume crops: Maize (4), Rice (4), Wheat (3), and Soybean (3)."""

from __future__ import annotations

from typing import Any

from knowledge_base.schema import make_disease_record, make_healthy_record


def build_cereals_and_legumes_records() -> dict[str, dict[str, Any]]:
    """Return structured agronomic records for Maize, Rice, Wheat, and Soybean classes."""
    records: list[dict[str, Any]] = []

    # --- MAIZE (4) ---
    records.append(make_healthy_record(
        class_label="Maize Healthy",
        crop="Maize",
        scientific_name="Zea mays (Healthy)",
        summary="The analyzed maize leaf is uniformly green and free of elongated Northern Leaf Blight lesions, rectangular Gray Leaf Spot patches, or raised Common Rust pustules.",
        symptoms=[
            "Uniform dark-green leaf blade with smooth parallel venation.",
            "No cigar-shaped gray-tan lesions, vein-restricted rectangles, or powdery cinnamon rust pustules.",
        ],
        production_impact="Healthy ear-leaf and upper-canopy foliage during tasseling and grain fill drives maximum kernel weight and standability.",
        maintenance_tips=[
            "Keep field borders and inter-rows weed-free through canopy closure.",
            "Ensure adequate drainage after heavy storms to prevent root asphyxiation.",
        ],
        prevention_tips=[
            "Scout the ear leaf and lower leaves weekly from V8 through R3 (milk stage).",
            "Rotate maize with soybean, pulses, or oilseeds to break residue-borne blight inoculum.",
            "Select regionally adapted disease-tolerant hybrids.",
        ],
        water_nutrient_tips=[
            "Maintain steady root-zone moisture especially from VT (tasseling) through R3 grain fill.",
            "Apply split nitrogen and balanced potassium/zinc based on soil test targets.",
        ],
        prevention_measures={
            "plant_spacing": "Follow hybrid-specific plant population so air flows between rows.",
            "crop_rotation": "Rotate 1–2 years with non-cereal crops (soybean, chickpea, groundnut).",
            "watering_practices": "Furrow or drip irrigation; avoid prolonged surface waterlogging.",
            "regular_inspection": "Scout lower leaves and ear leaves from knee-high through milk stage.",
            "field_sanitation": "Incorporate or manage infected maize stover after harvest in high-blight fields.",
            "balanced_fertilization": "Balanced N-P-K and zinc fertility.",
            "resistant_varieties": "Choose hybrids with high ratings against Northern Leaf Blight, Gray Leaf Spot, and Rust.",
        },
        timeline=[
            ("Day 1: Baseline Check", "Inspect lower and ear-level leaves across multiple rows."),
            ("Days 2–3: Moisture & Weed Check", "Verify soil moisture during vegetative/tasseling stages."),
            ("Day 7: Weekly Scouting", "Re-check ear leaf and adjacent leaves after warm, humid weather."),
            ("Day 14: Tasseling/Grain-Fill Check", "Monitor upper canopy greenness and stalk health."),
        ],
    ))

    records.append(make_disease_record(
        class_label="Maize Common Rust",
        crop="Maize",
        condition="Common Rust",
        disease_name="Maize Common Rust",
        scientific_name="Puccinia sorghi",
        disease_category="Fungal (Rust)",
        pathogen="Puccinia sorghi",
        summary="Maize Common Rust produces small, elongated, cinnamon-brown powdery pustules scattered on both upper and lower leaf surfaces.",
        cause="Airborne urediniospores blow long distances from subtropical regions or alternate Oxalis hosts; spores germinate rapidly in cool-to-moderate humid nights.",
        favorable_conditions="Cool to moderate temperatures (16–23 °C), heavy night dew, and high relative humidity (>95%).",
        symptoms=[
            "Small, oval-to-elongated cinnamon-brown raised pustules breaking through both upper and lower leaf epidermis.",
            "Powdery rust-colored spores that rub off onto fingers when touched.",
            "Pustules darken to black telia as leaves mature; severe clusters cause leaf yellowing.",
        ],
        production_impact="Most field-corn hybrids tolerate mild Common Rust, but early heavy epidemics in susceptible sweet corn or seed lines can reduce photosynthetic ear fill.",
        immediate_steps=[
            ("Step 1: Check Upper vs Lower Leaf Surfaces", "Confirm pustules erupt on BOTH sides (unlike some spots) and check ear-leaf coverage."),
            ("Step 2: Record Growth Stage", "Note whether the crop is pre-tassel, silking, or past dent (R5)."),
            ("Step 3: Check Hybrid Tolerance", "Review seed bag/hybrid rating for Common Rust resistance."),
            ("Step 4: Consult Extension Thresholds", "Only consider treatment if >10% ear-leaf area is affected before silking/milk stage on susceptible hybrids."),
        ],
        recommended_options=[
            "In resistant field maize, economic yield loss from late Common Rust is uncommon—avoid unnecessary sprays.",
            "For susceptible sweet corn or seed maize prior to R3, consult local extension on economic thresholds and approved fungicide options.",
        ],
        organic_biological_options=[
            "Use resistant hybrids and early-season planting so plants reach maturity before peak wind-borne spore influx.",
        ],
        chemical_guidance="Base any fungicide decision strictly on extension economic thresholds (growth stage + hybrid susceptibility) and approved label guidelines.",
        irrigation_management="Avoid midday/evening overhead irrigation where possible; irrigate early morning.",
        soil_and_nutrient_management="Balanced potassium and nitrogen sustain leaf longevity during mild rust pressure.",
        crop_recovery_and_monitoring="Warm mid-summer temperatures (>30 °C) naturally arrest Common Rust; watch whether pustules reach the ear leaf.",
        when_to_consult_expert="Consult an agronomist if rust covers >10% of the ear leaf before silking or if pustules appear tightly clustered on upper leaves (compare with Southern Rust).",
        prevention_measures={
            "plant_spacing": "Follow standard row spacing for morning dew evaporation.",
            "crop_rotation": "Crop rotation has limited effect because spores blow long distances, but weed (Oxalis) control helps.",
            "watering_practices": "Morning irrigation scheduling.",
            "regular_inspection": "Scout susceptible sweet/seed maize weekly from V6 to R3.",
            "field_sanitation": "Control nearby Oxalis weeds.",
            "balanced_fertilization": "Balanced N-P-K.",
            "resistant_varieties": "Plant hybrids carrying Rp-gene or polygenic Common Rust resistance.",
        },
        timeline=[
            ("Day 1: Confirm & Stage Crop", "Verify dual-sided powdery pustules and record maize growth stage."),
            ("Days 2–3: Threshold Review", "Check hybrid rating and consult extension if pre-R3 ear leaf infection exceeds threshold."),
            ("Day 7: Ear-Leaf Check", "Re-assess pustule density on the ear leaf and above."),
            ("Day 14: Canopy Review", "Monitor whether warm weather has slowed pustule spread through grain fill."),
        ],
    ))

    records.append(make_disease_record(
        class_label="Maize Northern Leaf Blight",
        crop="Maize",
        condition="Northern Corn Leaf Blight",
        disease_name="Maize Northern Leaf Blight (Turcicum Leaf Blight)",
        scientific_name="Exserohilum turcicum (Setosphaeria turcica)",
        disease_category="Fungal",
        pathogen="Exserohilum turcicum",
        summary="Northern Leaf Blight causes long, elliptical, 'cigar-shaped' gray-green to tan necrotic lesions that can rapidly blight upper maize leaves and invite stalk rot.",
        cause="Overwinters on infected maize residue on the soil surface; rain splash and wind carry conidia upward from lower leaves during moderate, wet weather.",
        favorable_conditions="Moderate temperatures (18–27 °C), frequent rainfall, heavy dew (>6 hours leaf wetness), and continuous corn-on-corn residue.",
        symptoms=[
            "Long (3–15 cm), elliptical, boat- or cigar-shaped gray-green lesions that turn tan-brown.",
            "Lesions cross leaf veins rather than being sharply bounded by them.",
            "Dark olive-gray dusty sporulation visible in lesion centers after humid nights.",
        ],
        production_impact="When lesions destroy >50% of upper leaf area near silking, grain yield can drop 30% or more and weakened plants suffer lodging/stalk rot.",
        immediate_steps=[
            ("Step 1: Measure Upward Spread", "Check how many leaves below or at the ear leaf show cigar-shaped lesions."),
            ("Step 2: Record Growth Stage", "Assess whether the crop is near VT/R1 (tasseling/silking), when ear-leaf protection is critical."),
            ("Step 3: Check Stalk Integrity", "Pinch lower stalks later in season if blight defoliation is severe."),
            ("Step 4: Consult Extension on Thresholds", "Contact local agronomy extension if blight reaches the ear leaf at or before silking."),
        ],
        recommended_options=[
            "Rotate away from maize for 1–2 years and manage surface residue in severely affected continuous-maize fields.",
            "Plant hybrids with strong Ht-gene and polygenic resistance next season.",
            "If infection threatens the ear leaf around VT–R2 on susceptible hybrids, consult extension on registered fungicide timing.",
        ],
        organic_biological_options=[
            "Crop rotation with legumes and residue tillage/decomposition significantly lowers primary inoculum.",
            "Trichoderma-enriched residue management supports faster stover breakdown.",
        ],
        chemical_guidance="Consult extension on economic thresholds (lesions on/above ear leaf near VT–R2) and approved FRAC rotations per product label.",
        irrigation_management="Irrigate in early morning to minimize prolonged night-time leaf wetness.",
        soil_and_nutrient_management="Adequate potassium helps prevent secondary stalk lodging following leaf blight stress.",
        crop_recovery_and_monitoring="Protecting the ear leaf and the leaves above it through R3 milk/dough preserves most of final kernel yield.",
        when_to_consult_expert="Consult an extension agronomist immediately if cigar-shaped lesions appear on the ear leaf prior to R2 blister stage.",
        prevention_measures={
            "plant_spacing": "Avoid overly dense populations in humid valleys.",
            "crop_rotation": "Rotate 1–2 years with soybean, pulses, or oilseeds.",
            "watering_practices": "Morning irrigation only.",
            "regular_inspection": "Scout lower leaves weekly starting at V8–V10.",
            "field_sanitation": "Bury or decompose heavily infected stover where erosion permits.",
            "balanced_fertilization": "Balanced N and K fertility.",
            "resistant_varieties": "Select hybrids rated highly resistant to Exserohilum turcicum.",
        },
        timeline=[
            ("Day 1: Map Canopy Height", "Check whether cigar lesions are still on bottom leaves or reaching the ear leaf."),
            ("Days 2–3: Extension Thresholds", "Review hybrid resistance and extension guidance around VT–R2."),
            ("Day 7: Ear-Leaf Re-Check", "Monitor upward lesion progression after dew or rain."),
            ("Day 14: Stalk & Grain Review", "Check ear fill and stalk strength; plan rotation/hybrid upgrade post-harvest."),
        ],
    ))

    records.append(make_disease_record(
        class_label="Maize Gray Leaf Spot",
        crop="Maize",
        condition="Gray Leaf Spot",
        disease_name="Maize Gray Leaf Spot",
        scientific_name="Cercospora zeae-maydis / Cercospora zeina",
        disease_category="Fungal",
        pathogen="Cercospora zeae-maydis",
        summary="Gray Leaf Spot produces distinctive narrow, rectangular, matchstick-like tan-to-gray lesions sharply bounded by parallel leaf veins.",
        cause="Survives on maize surface residue in no-till/continuous maize systems; warm, very humid weather triggers long-latent foliar infections.",
        favorable_conditions="Warm temperatures (25–30 °C), relative humidity >90% for 12+ hours, overcast skies, and continuous corn-on-corn residue.",
        symptoms=[
            "Small tan spots with yellow halos that elongate into crisp rectangular lesions strictly bordered by parallel leaf veins.",
            "Lesions turn silvery-gray during humid spore production.",
            "Adjacent rectangles coalesce, blighting entire leaves from bottom up.",
        ],
        production_impact="Severe upper-canopy blighting prior to dent reduces carbohydrate transport to ears, cutting yield and causing severe stalk lodging.",
        immediate_steps=[
            ("Step 1: Verify Vein-Bounded Rectangles", "Confirm crisp straight-sided rectangular edges (unlike rounded cigar edges of NLB)."),
            ("Step 2: Check Lower vs Ear Canopy", "Count leaves below the ear leaf showing rectangular lesions."),
            ("Step 3: Review Field Cropping History", "Note continuous maize residue load for post-harvest rotation planning."),
            ("Step 4: Consult Agronomy Extension", "Seek extension threshold advice if lesions approach the ear leaf before R3."),
        ],
        recommended_options=[
            "Because C. zeae-maydis overwinters strictly on maize residue, rotating 1–2 years out of maize is highly effective.",
            "Select hybrids with strong Gray Leaf Spot tolerance ratings for humid river-bottom or no-till fields.",
            "Consult local extension if susceptible hybrids show rapid upward spread near tasseling.",
        ],
        organic_biological_options=[
            "Non-host crop rotation (soybean, sunflower, legumes) and residue management cut local inoculum sharply.",
        ],
        chemical_guidance="Follow local extension VT–R2 threshold guidelines and approved FRAC rotations strictly per product label.",
        irrigation_management="Irrigate in morning hours so leaves dry well before nightfall.",
        soil_and_nutrient_management="Maintain balanced potassium to reduce late-season stalk lodging risk.",
        crop_recovery_and_monitoring="Monitor ear-leaf and upper-leaf cleanliness through R4 dough stage; harvest severely blighted blocks early to avoid lodging.",
        when_to_consult_expert="Consult an agronomist if rectangular lesions reach the third leaf below the ear before tasseling in humid weather.",
        prevention_measures={
            "plant_spacing": "Moderate planting density in humid, low-lying fields.",
            "crop_rotation": "1–2 year rotation out of maize.",
            "watering_practices": "Morning irrigation.",
            "regular_inspection": "Scout lower leaves from V8 onward.",
            "field_sanitation": "Manage surface stover in high-risk continuous-maize fields.",
            "balanced_fertilization": "Balanced N-P-K.",
            "resistant_varieties": "Use GLS-resistant hybrids.",
        },
        timeline=[
            ("Day 1: Confirm & Map", "Verify vein-bounded rectangular lesions and record height on plant."),
            ("Days 2–3: Extension Thresholds", "Check hybrid tolerance and extension guidance near tasseling."),
            ("Day 7: Upward Spread Check", "Re-check leaves near the ear after humid nights."),
            ("Day 14: Standability Review", "Evaluate grain fill and stalk pinch firmness for harvest scheduling."),
        ],
    ))

    # --- RICE (4) ---
    records.append(make_healthy_record(
        class_label="Rice Healthy",
        crop="Rice",
        scientific_name="Oryza sativa (Healthy)",
        summary="The analyzed rice leaf shows clean green blades without diamond-shaped Blast lesions, oval Brown Spot speckles, or marginal Bacterial Leaf Blight streaks.",
        symptoms=[
            "Upright uniform green leaf blade free of spindle-shaped gray-centered spots or yellow-white marginal blight streaks.",
            "Healthy tillering foliage without tip drying or lesion coalescence.",
        ],
        production_impact="Healthy flag and upper rice leaves contribute over 70% of carbohydrates needed for panicle grain filling.",
        maintenance_tips=[
            "Keep paddy bunds free of grassy weed hosts (e.g., Echinochloa, Leersia) that harbor blast and blight.",
            "Maintain recommended spacing/transplanting density for canopy ventilation.",
        ],
        prevention_tips=[
            "Avoid excessive nitrogen top-dressing, which creates soft, Blast- and Blight-susceptible foliage.",
            "Scout fields weekly from active tillering through panicle initiation and booting.",
            "Use certified, disease-free seed treated per local extension advisories.",
        ],
        water_nutrient_tips=[
            "Use alternate wetting and drying (AWD) or shallow standing water without abrupt drought stress.",
            "Apply split nitrogen based on Leaf Color Chart (LCC) readings alongside adequate potassium and silicon.",
        ],
        prevention_measures={
            "plant_spacing": "Transplant or drill at recommended row spacing (e.g., 20 x 15 cm).",
            "crop_rotation": "Rotate paddy with pulses, oilseeds, or wheat where cropping systems permit.",
            "watering_practices": "Maintain shallow controlled water levels; avoid deep stagnant floodwater.",
            "regular_inspection": "Scout tillering, booting, and heading stages weekly.",
            "field_sanitation": "Remove volunteer rice and grassy bund weeds; manage infected straw post-harvest.",
            "balanced_fertilization": "Leaf-Color-Chart guided split N with balanced P, K, and Zn/Si.",
            "resistant_varieties": "Grow regionally released varieties resistant to Blast and Bacterial Leaf Blight.",
        },
        timeline=[
            ("Day 1: Baseline Check", "Inspect tillers and upper leaves across multiple paddy quadrants."),
            ("Days 2–3: Water & Bund Check", "Verify shallow water depth and clear grassy bund weeds."),
            ("Day 7: Weekly Scouting", "Re-check upper leaves after cloudy humid weather or N top-dressing."),
            ("Day 14: Panicle Prep Review", "Assess Leaf Color Chart nitrogen status before booting."),
        ],
    ))

    records.append(make_disease_record(
        class_label="Rice Brown Spot",
        crop="Rice",
        condition="Brown Spot",
        disease_name="Rice Brown Spot (Helminthosporium Leaf Spot)",
        scientific_name="Bipolaris oryzae (Cochliobolus miyabeanus)",
        disease_category="Fungal (Often Linked to Nutrient/Water Stress)",
        pathogen="Bipolaris oryzae",
        summary="Rice Brown Spot is a fungal disease producing numerous oval-to-circular dark brown spots with gray centers and yellow halos, frequently signaling potassium, silicon, or moisture stress.",
        cause="Seed-borne and survives in infected rice straw and stubbles; severe outbreaks are strongly associated with nutrient-deficient, poorly drained, or drought-stressed soils.",
        favorable_conditions="High humidity (>86%), temperatures of 25–30 °C, cloudy weather, and soils deficient in potassium, silicon, nitrogen, or experiencing water stress.",
        symptoms=[
            "Small circular-to-oval dark brown lesions resembling sesame seeds scattered across the leaf blade.",
            "Older spots develop pale gray-white centers bordered by dark brown rings and faint yellow halos.",
            "Severe spotting causes leaves to dry out and produces discolored, shriveled grains.",
        ],
        production_impact="Reduces tillering, grain weight, and milling recovery; historically linked to major yield losses in nutrient-poor or rainfed fields.",
        immediate_steps=[
            ("Step 1: Assess Soil Fertility & Water", "Check whether the paddy suffered drought, salinity, or skipped potassium/zinc fertilization."),
            ("Step 2: Stabilize Field Moisture", "Restore uniform shallow irrigation if the soil cracked or dried out."),
            ("Step 3: Inspect Seedlings/Panicles", "Check neighboring plots and note crop stage (tillering vs heading)."),
            ("Step 4: Consult Extension Soil & Disease Team", "Seek local ICAR/IRRI-aligned advice on corrective K/Zn nutrition and seed treatment for next season."),
        ],
        recommended_options=[
            "Correcting underlying soil potassium, silicon, zinc, and nitrogen imbalances is critical—fungicides alone perform poorly if nutrient stress persists.",
            "Use hot-water or extension-approved seed treatment and certified clean seed in future plantings.",
            "Where severe foliar/grain infection threatens booting or heading, consult local rice extension on approved protectants.",
        ],
        organic_biological_options=[
            "Incorporate organic compost/rice-hull ash (silicon source) and balanced soil amendments to strengthen leaf cuticles.",
            "Seed biopriming with Trichoderma or Pseudomonas fluorescens per local university advisories.",
        ],
        chemical_guidance="Address nutrient/water stress first; apply registered seed treatments or foliar protectants only per local extension thresholds and labels.",
        irrigation_management="Maintain steady shallow water; avoid prolonged drought stress in rainfed bunds.",
        soil_and_nutrient_management="Apply soil-test-guided potassium, zinc, and split nitrogen; adequate soil silicon markedly increases Brown Spot resistance.",
        crop_recovery_and_monitoring="Once water and nutrition stabilize, new upper leaves and the emerging flag leaf grow cleaner.",
        when_to_consult_expert="Consult an extension agronomist for soil/leaf nutrient diagnostics or if spots appear on emerging panicle glumes.",
        prevention_measures={
            "plant_spacing": "Optimal plant density to prevent mutual shading.",
            "crop_rotation": "Rotate with legumes or green manure (Sesbania/dhaincha) to rebuild soil health.",
            "watering_practices": "Consistent shallow water management.",
            "regular_inspection": "Scout nurseries and tillering paddies.",
            "field_sanitation": "Remove or compost heavily infected straw and clean bund weeds.",
            "balanced_fertilization": "Ensure adequate K, Zn, Si, and balanced N.",
            "resistant_varieties": "Use tolerant local paddy varieties and certified disease-free seed.",
        },
        timeline=[
            ("Day 1: Water & Nutrient Audit", "Check field water stress and fertilizer records (K, Zn, N)."),
            ("Days 2–3: Corrective Action", "Stabilize shallow moisture and consult extension on nutrient/foliar support."),
            ("Day 7: New Leaf Check", "Inspect newly emerging upper leaves for sesame-seed brown spots."),
            ("Day 14: Flag-Leaf & Panicle Check", "Verify flag leaf and emerging panicles remain protected."),
        ],
    ))

    records.append(make_disease_record(
        class_label="Rice Leaf Blast",
        crop="Rice",
        condition="Leaf Blast",
        disease_name="Rice Blast (Leaf Blast)",
        scientific_name="Magnaporthe oryzae (Pyricularia oryzae)",
        disease_category="Fungal",
        pathogen="Magnaporthe oryzae",
        summary="Rice Blast is the most destructive fungal disease of rice globally, causing diamond- or spindle-shaped lesions with pointed ends, dark brown borders, and gray-white centers.",
        cause="Survives on infected rice straw, seed, and grassy weeds; airborne conidia infect leaves rapidly during cool-humid nights, heavy dew, and excessive nitrogen.",
        favorable_conditions="Cool nights with heavy dew (20–28 °C), high humidity (>90%), cloudy drizzle, high nitrogen top-dressing, and upland/drained aerobic soils.",
        symptoms=[
            "Diamond- or spindle-shaped lesions with pointed ends on leaf blades.",
            "Lesion centers are grayish-white (dusty with spores in morning dew) surrounded by dark reddish-brown margins.",
            "Lesions coalesce to scorch entire leaves; pathogen can later attack panicle necks ('neck blast').",
        ],
        production_impact="Severe Leaf Blast stunts seedlings and tillers, and progression to Neck Blast at heading causes completely blank white panicles ('chaffy grains') and 50%+ yield loss.",
        immediate_steps=[
            ("Step 1: Halt Nitrogen Top-Dressing Immediately", "Do NOT apply urea or extra nitrogen while active Blast lesions are present."),
            ("Step 2: Maintain Shallow Standing Water", "If the paddy was drained/dry, restore shallow standing water (Blast worsens in dry/aerobic soil)."),
            ("Step 3: Clear Grassy Bund Weeds", "Remove Digitaria, Echinochloa, and volunteer rice hosts along bunds."),
            ("Step 4: Alert Rice Extension Before Heading", "Seek immediate extension guidance if booting or panicle emergence is approaching."),
        ],
        recommended_options=[
            "Stop excess nitrogen, maintain continuous shallow paddy water, and eliminate bund grass hosts.",
            "Monitor closely as the crop approaches panicle emergence—protecting the panicle neck from Neck Blast is critical.",
            "Consult ICAR-IIRR / local rice extension on timely registered anti-blast fungicides per label if leaf lesions exceed local action thresholds.",
        ],
        organic_biological_options=[
            "Silicon-rich amendments (e.g., rice-husk ash, calcium silicate) strengthen epidermal cells against M. oryzae penetration.",
            "Seed treatment and nursery sprays with registered Pseudomonas fluorescens per university extension protocols.",
        ],
        chemical_guidance="M. oryzae develops resistance rapidly; rotate FRAC groups strictly under local agricultural extension advice and obey pre-harvest intervals.",
        irrigation_management="Keep shallow standing water (2–5 cm) during active Blast rather than drying the field.",
        soil_and_nutrient_management="Avoid excess soluble N; split N using a Leaf Color Chart and ensure adequate potassium and silicon.",
        crop_recovery_and_monitoring="Inspect upper flag leaves and panicle bases (nodes/neck) at heading; clean neck emergence indicates successful containment.",
        when_to_consult_expert="Consult an extension pathologist urgently if diamond lesions reach upper leaves at booting or if dark necrotic rings appear at the panicle neck.",
        prevention_measures={
            "plant_spacing": "Avoid overly dense seeding/transplanting.",
            "crop_rotation": "Rotate where feasible and avoid continuous overlapping rice seasons.",
            "watering_practices": "Avoid drought stress during vegetative/booting stages.",
            "regular_inspection": "Scout nurseries and tillering crops every 4–5 days during misty weather.",
            "field_sanitation": "Destroy infected straw heaps and grassy bund weeds.",
            "balanced_fertilization": "Moderate split N guided by Leaf Color Chart + silicon and K.",
            "resistant_varieties": "Plant locally recommended Blast-resistant rice cultivars.",
        },
        timeline=[
            ("Day 1: Halt N & Flood Shallowly", "Stop urea applications immediately and restore shallow standing water."),
            ("Days 2–3: Extension & Bund Cleanup", "Clear grassy bund weeds and consult extension before booting/heading."),
            ("Day 7: Upper Leaf Check", "Inspect newest emerging leaves for fresh gray-centered diamond spots."),
            ("Day 14: Neck Blast Vigilance", "Inspect panicle necks/nodes carefully as panicles emerge."),
        ],
    ))

    records.append(make_disease_record(
        class_label="Rice Bacterial Leaf Blight",
        crop="Rice",
        condition="Bacterial Leaf Blight",
        disease_name="Rice Bacterial Leaf Blight (BLB)",
        scientific_name="Xanthomonas oryzae pv. oryzae",
        disease_category="Bacterial",
        pathogen="Xanthomonas oryzae pv. oryzae (Xoo)",
        summary="Bacterial Leaf Blight is a serious vascular bacterial disease causing water-soaked yellow-to-straw-colored stripes with wavy margins starting at rice leaf tips and edges.",
        cause="Enters through hydathodes (leaf pores) and wind/insect wounds during typhoons, driving rain, or high floodwater; survives in seed, stubble, and perennial weeds.",
        favorable_conditions="Warm temperatures (25–34 °C), high humidity (>70%), heavy storms/wind damage, deep stagnant paddy water, and high nitrogen.",
        symptoms=[
            "Pale green to water-soaked streaks along leaf margins/tips that turn bright yellow then dry straw-white with wavy edges.",
            "Milky or opaque bacterial ooze droplets visible on young lesions in early morning dew, drying into tiny yellow beads.",
            "In young seedlings ('kresek' phase), entire tillers wilt and turn grayish-green.",
        ],
        production_impact="Reduces photosynthetic flag leaf area and leads to poor grain filling, broken kernels, and severe yield loss in susceptible varieties.",
        immediate_steps=[
            ("Step 1: Drain Excess Deep Water", "Lower deep stagnant paddy water to a shallow level (without severe drought) to slow movement between plants."),
            ("Step 2: Stop Nitrogen Application", "Withhold urea/nitrogen top-dressing immediately."),
            ("Step 3: Do Not Walk Through Wet Canopies", "Avoid brushing against wet foliage, which spreads bacterial ooze down rows."),
            ("Step 4: Confirm Morning Ooze / Extension Review", "Check leaf edges early morning for milky ooze droplets and alert local rice extension."),
        ],
        recommended_options=[
            "Note that standard fungal fungicides do NOT kill Xanthomonas bacteria.",
            "Drain stagnant deep water, halt excess nitrogen, and keep bunds free of Leersia/Cyperus weeds.",
            "Planting Xa-gene resistant rice varieties is the primary sustainable defense against BLB.",
        ],
        organic_biological_options=[
            "Strict water drainage, balanced potassium nutrition, and avoiding storm-flood overflow between fields curb spread.",
            "Extension-validated Pseudomonas/Bacillus seed and nursery treatments where locally approved.",
        ],
        chemical_guidance="Fungicides are ineffective against bacterial blight; consult ICAR-IIRR or local extension before using any bactericide/copper product, as field efficacy is limited once vascular infection occurs.",
        irrigation_management="Drain deep standing water and avoid irrigation water flowing from infected paddies into clean fields.",
        soil_and_nutrient_management="Stop excess N and maintain adequate potassium to toughen leaf tissue.",
        crop_recovery_and_monitoring="Blighted straw-white margins will not recover; aim to protect emerging upper leaves and flag leaves.",
        when_to_consult_expert="Consult an extension agronomist if young plants show systemic 'kresek' wilting or if flag leaves show advancing wavy yellow stripes.",
        prevention_measures={
            "plant_spacing": "Avoid overly close transplanting.",
            "crop_rotation": "Allow fallow/non-host intervals and incorporate infected stubble cleanly.",
            "watering_practices": "Prevent field-to-field floodwater overflow.",
            "regular_inspection": "Inspect nurseries and paddies 3–5 days after storms or typhoons.",
            "field_sanitation": "Remove perennial bund grasses (Leersia hexandra) and infected volunteer ratoons.",
            "balanced_fertilization": "Split nitrogen conservatively; maintain adequate potassium.",
            "resistant_varieties": "Grow varieties carrying Xa4, xa5, xa13, or Xa21 resistance genes.",
        },
        timeline=[
            ("Day 1: Drain & Stop N", "Lower stagnant floodwater, isolate field runoff, and stop nitrogen applications."),
            ("Days 2–3: Dry-Canopy Hygiene", "Avoid mechanical contact while wet and verify diagnosis with extension."),
            ("Day 7: Flag-Leaf Check", "Check upper emerging leaves for new wavy marginal yellow streaks."),
            ("Day 14: Panicle Fill Check", "Assess grain filling and plan BLB-resistant varieties for the next season."),
        ],
    ))

    # --- WHEAT (3) ---
    records.append(make_healthy_record(
        class_label="Wheat Healthy",
        crop="Wheat",
        scientific_name="Triticum aestivum (Healthy)",
        summary="The analyzed wheat leaf shows uniform green tissue free of linear Yellow (Stripe) Rust stripes or scattered Brown (Leaf) Rust pustules.",
        symptoms=[
            "Uniform green wheat leaf blade with smooth parallel veins.",
            "No yellow-orange pustule stripes or circular reddish-brown leaf rust pustules.",
        ],
        production_impact="Healthy flag and penultimate wheat leaves supply the bulk of assimilates for spikelet fertility and thousand-grain weight.",
        maintenance_tips=[
            "Scout fields weekly from tillering through milk stage, checking windward field edges first.",
            "Keep field margins free of volunteer wheat and grass hosts during summer.",
        ],
        prevention_tips=[
            "Plant regionally recommended rust-resistant wheat varieties (check ICAR-IIWBR / national varietal advisories).",
            "Follow timely sowing windows so crops escape late-season rust buildup.",
            "Avoid excessive nitrogen that produces overly lush, rust-prone canopies.",
        ],
        water_nutrient_tips=[
            "Irrigate at critical stages (crown root initiation, tillering, booting, milking) without waterlogging.",
            "Apply balanced N-P-K and micronutrients per soil test.",
        ],
        prevention_measures={
            "plant_spacing": "Use recommended seed rate and row spacing.",
            "crop_rotation": "Rotate wheat with legumes, oilseeds, or rice/maize.",
            "watering_practices": "Timely stage-based irrigation avoiding excess canopy humidity.",
            "regular_inspection": "Scout weekly from jointing through soft dough stage.",
            "field_sanitation": "Eliminate summer volunteer wheat ('green bridge').",
            "balanced_fertilization": "Balanced nitrogen and potassium.",
            "resistant_varieties": "Grow regionally adapted rust-resistant cultivars (mix diverse resistance genes across blocks).",
        },
        timeline=[
            ("Day 1: Baseline Check", "Inspect lower and upper canopy leaves across field transects."),
            ("Days 2–3: Irrigation & Weed Check", "Verify scheduled stage irrigation and clear grassy borders."),
            ("Day 7: Weekly Rust Scouting", "Re-check flag leaves following cool foggy mornings or winds."),
            ("Day 14: Heading/Grain-Fill Review", "Confirm clean flag leaves supporting grain development."),
        ],
    ))

    records.append(make_disease_record(
        class_label="Wheat Yellow Rust",
        crop="Wheat",
        condition="Yellow Rust (Stripe Rust)",
        disease_name="Wheat Yellow Rust (Stripe Rust)",
        scientific_name="Puccinia striiformis f. sp. tritici",
        disease_category="Fungal (Rust)",
        pathogen="Puccinia striiformis f. sp. tritici",
        summary="Wheat Yellow (Stripe) Rust is a fast-spreading airborne fungal rust forming distinctive yellow-orange powdery pustules arranged in long parallel stripes along wheat leaf veins.",
        cause="Airborne urediniospores travel hundreds of kilometers on wind currents from cool foothill/oversummering areas and multiply explosively in cool, moist winter-spring weather.",
        favorable_conditions="Cool temperatures (10–18 °C), morning dew or light rain, overcast skies, and susceptible cultivars.",
        symptoms=[
            "Bright yellow to orange-yellow powdery pustules aligned in narrow linear stripes between parallel leaf veins.",
            "Yellow powdery dust rubs onto fingers or clothing when walking through infected patches ('hotspots').",
            "In severe outbreaks, stripes cover flag leaves and glumes, leading to shriveled grain.",
        ],
        production_impact="Yellow Rust can cause 30–70% yield loss in susceptible cultivars if it reaches the flag leaf before grain fill.",
        immediate_steps=[
            ("Step 1: Map Hotspots Immediately", "Walk windward borders and sheltered damp low spots to check whether rust is localized or field-wide."),
            ("Step 2: Do Not Spread Spores on Clothes", "Inspect clean fields first and wash/change clothing after walking infected hotspots."),
            ("Step 3: Check Growth Stage", "Note whether infection is at tillering, jointing, booting, or flag-leaf emergence."),
            ("Step 4: Alert Wheat Extension Urgently", "Contact local agricultural extension (e.g., ICAR-IIWBR advisories) for immediate hotspot intervention guidance."),
        ],
        recommended_options=[
            "Because Yellow Rust spreads explosively in cool weather, early hotspot detection and timely extension-advised protectant/systemic fungicide action can save the flag leaf.",
            "Plant diverse regionally resistant wheat cultivars next season—never rely on a single susceptible variety across all acres.",
        ],
        organic_biological_options=[
            "Eliminating summer volunteer wheat ('green bridge') and cultivating varietal mixtures with Yr resistance genes reduce regional epidemic onset.",
        ],
        chemical_guidance="Consult local wheat extension immediately for locally registered triazole/strobilurin/SDHI fungicide advisories, rates, and label PHIs.",
        irrigation_management="Avoid over-irrigation during cool foggy spells.",
        soil_and_nutrient_management="Avoid excessive late nitrogen top-dressing in susceptible stands.",
        crop_recovery_and_monitoring="Warm spring daytime temperatures (>25–28 °C) slow Yellow Rust; protecting the flag leaf and penultimate leaf is top priority.",
        when_to_consult_expert="Consult an extension pathologist immediately when yellow stripes are spotted at jointing/booting or on the flag leaf.",
        prevention_measures={
            "plant_spacing": "Standard seed rate—avoid overly dense stands.",
            "crop_rotation": "Destroy volunteer wheat between cropping seasons.",
            "watering_practices": "Schedule irrigation carefully without waterlogging.",
            "regular_inspection": "Scout weekly from early tillering in cool winter/spring regions.",
            "field_sanitation": "Remove volunteer cereals along bunds and irrigation channels.",
            "balanced_fertilization": "Avoid excess nitrogen.",
            "resistant_varieties": "Grow current regionally resistant wheat varieties.",
        },
        timeline=[
            ("Day 1: Map & Alert Extension", "Identify hotspot boundaries, record growth stage, and contact wheat extension."),
            ("Days 2–3: Flag-Leaf Protection", "Execute extension-recommended hotspot or field protection if warranted."),
            ("Day 7: Re-Inspect Flag Leaves", "Check newly emerged flag leaves and adjacent strips for fresh yellow stripes."),
            ("Day 14: Grain-Fill Review", "Monitor whether stripes have dried/halted and inspect heads for spikelet rust."),
        ],
    ))

    records.append(make_disease_record(
        class_label="Wheat Brown Rust",
        crop="Wheat",
        condition="Brown Rust (Leaf Rust)",
        disease_name="Wheat Brown Rust (Leaf Rust)",
        scientific_name="Puccinia triticina",
        disease_category="Fungal (Rust)",
        pathogen="Puccinia triticina",
        summary="Wheat Brown (Leaf) Rust produces small, circular, reddish-orange to rusty-brown powdery pustules scattered randomly across the upper leaf surface rather than in stripes.",
        cause="Wind-borne urediniospores blow regionally from warm-winter wheat belts and infect leaves during mild-to-warm humid nights.",
        favorable_conditions="Moderate-to-warm temperatures (15–25 °C) with overnight dew or brief showers (warmer optimum than Yellow Rust).",
        symptoms=[
            "Small, round-to-oval orange-brown powdery pustules scattered irregularly across upper leaf blades (not aligned in stripes).",
            "Pustules rupture the upper epidermis cleanly and release rusty brown spore dust.",
            "Older pustules darken to black telia beneath the epidermis as leaves senesce.",
        ],
        production_impact="Heavy flag-leaf infection prior to milk stage accelerates premature leaf senescence, reducing kernel weight and test weight by 10–40%.",
        immediate_steps=[
            ("Step 1: Distinguish Brown vs Yellow Rust", "Verify randomly scattered round orange-brown pustules (Brown Rust) vs linear yellow stripes (Yellow Rust)."),
            ("Step 2: Assess Flag Leaf & Growth Stage", "Check percentage of flag leaf and leaf-below-flag affected between booting and milk stage."),
            ("Step 3: Review Cultivar Resistance", "Verify whether the planted wheat variety carries effective Lr resistance."),
            ("Step 4: Consult Local Wheat Extension", "Check regional action thresholds before considering foliar protection."),
        ],
        recommended_options=[
            "Grow wheat cultivars carrying durable adult-plant leaf-rust resistance (APR / Lr genes).",
            "Timely sowing helps grain fill finish before late-spring Brown Rust peaks.",
            "Consult local extension on approved fungicide action only when flag-leaf risk is high prior to soft dough.",
        ],
        organic_biological_options=[
            "Timely planting, resistant cultivars, and destroying summer volunteer wheat are the most reliable non-chemical controls.",
        ],
        chemical_guidance="Follow local extension economic thresholds and registered fungicide label PHIs (late-season sprays past dough stage are rarely economical).",
        irrigation_management="Ensure adequate moisture during grain filling so mild rust does not compound drought senescence.",
        soil_and_nutrient_management="Balanced nitrogen and phosphorus support timely crop maturity.",
        crop_recovery_and_monitoring="Monitor the flag leaf every 5–7 days from heading through soft dough.",
        when_to_consult_expert="Consult an agronomist if scattered brown pustules exceed 5–10% on the flag leaf before milk stage.",
        prevention_measures={
            "plant_spacing": "Follow recommended seeding rates.",
            "crop_rotation": "Eliminate volunteer wheat over summer.",
            "watering_practices": "Timely irrigation through grain fill.",
            "regular_inspection": "Scout upper canopy weekly from booting to milk stage.",
            "field_sanitation": "Destroy volunteer cereals near field borders.",
            "balanced_fertilization": "Balanced fertility avoiding excessive late N.",
            "resistant_varieties": "Use regionally released Brown-Rust resistant wheat varieties.",
        },
        timeline=[
            ("Day 1: Confirm & Stage", "Confirm scattered circular brown pustules and note crop stage (booting/heading/milk)."),
            ("Days 2–3: Extension Threshold Check", "Consult extension on cultivar susceptibility and flag-leaf threshold."),
            ("Day 7: Flag-Leaf Check", "Re-evaluate pustule density on the flag leaf."),
            ("Day 14: Dough-Stage Review", "Check kernel plumpness and log cultivar performance for next season."),
        ],
    ))

    # --- SOYBEAN (3) ---
    records.append(make_healthy_record(
        class_label="Soybean Healthy",
        crop="Soybean",
        scientific_name="Glycine max (Healthy)",
        summary="The analyzed soybean trifoliate leaf is vibrant green and free of reddish-brown underside Soybean Rust pustules or angular water-soaked Bacterial Blight lesions.",
        symptoms=[
            "Clean trifoliate leaflets with uniform green coloration and smooth margins.",
            "No angular water-soaked necrotic patches or raised volcano-like underside rust pustules.",
        ],
        production_impact="Healthy soybean foliage from flowering (R1) through pod fill (R5–R6) maximizes pod retention and seed protein/oil filling.",
        maintenance_tips=[
            "Keep rows weed-free during early canopy establishment.",
            "Inspect leaf undersides with a 10x hand lens during humid pod-fill stages.",
        ],
        prevention_tips=[
            "Use certified, high-germination, disease-free soybean seed.",
            "Rotate soybean with maize, sorghum, or small grains for 1–2 years.",
            "Avoid cultivating or spraying through wet soybean foliage.",
        ],
        water_nutrient_tips=[
            "Maintain steady soil moisture from R1 flowering through R5–R6 seed fill.",
            "Ensure proper Rhizobium inoculation and adequate phosphorus, potassium, and sulfur.",
        ],
        prevention_measures={
            "plant_spacing": "Maintain recommended row spacing and plant stand for airflow.",
            "crop_rotation": "Rotate 1–2 years with cereals (maize, wheat, sorghum).",
            "watering_practices": "Morning furrow or sprinkler irrigation avoiding prolonged evening wetness.",
            "regular_inspection": "Scout lower-canopy leaf undersides weekly from R1 onward.",
            "field_sanitation": "Incorporate or rotate away from infected soybean residue.",
            "balanced_fertilization": "Balanced P, K, S, and Rhizobium nodulation.",
            "resistant_varieties": "Plant regionally adapted disease-tolerant soybean varieties.",
        },
        timeline=[
            ("Day 1: Baseline Check", "Inspect lower and mid-canopy trifoliate leaf undersides."),
            ("Days 2–3: Moisture & Weed Check", "Verify soil moisture during flowering/pod-set."),
            ("Day 7: Weekly Scouting", "Re-check lower foliage undersides after humid weather."),
            ("Day 14: Pod-Fill Review", "Assess canopy retention and pod filling health."),
        ],
    ))

    records.append(make_disease_record(
        class_label="Soybean Rust",
        crop="Soybean",
        condition="Soybean Rust",
        disease_name="Asian Soybean Rust",
        scientific_name="Phakopsora pachyrhizi",
        disease_category="Fungal (Rust)",
        pathogen="Phakopsora pachyrhizi",
        summary="Soybean Rust is an aggressive foliar fungal rust producing small tan-to-reddish-brown lesions and volcano-shaped spore pustules (uredinia) on lower leaf undersides, causing rapid defoliation.",
        cause="Wind-borne urediniospores blow from overwintering legumes (such as kudzu or perennial hosts) and infect leaves rapidly during warm, humid, dewy weather.",
        favorable_conditions="Moderate temperatures (18–28 °C), prolonged leaf wetness (>6–10 hours), overcast rainy weather, and closed flowering canopies (R1–R5).",
        symptoms=[
            "Tiny yellow-tan to reddish-brown angular flecks on lower-canopy leaves.",
            "Raised volcano-like pustules (uredinia) with a central pore extruding tan spores on leaf undersides.",
            "Rapid yellowing and premature leaf drop progressing from bottom to top of the plant.",
        ],
        production_impact="Uncontrolled Soybean Rust during R1–R5 can cause complete premature defoliation and 40–80% yield loss.",
        immediate_steps=[
            ("Step 1: Hand-Lens Underside Inspection", "Examine lower-canopy leaf undersides with a 10–20x hand lens for volcano-shaped tan pustules."),
            ("Step 2: Record Reproductive Stage", "Note exact growth stage (VE–V6 vegetative vs R1–R6 reproductive pod fill)."),
            ("Step 3: Alert Extension Surveillance Immediately", "Report suspected Asian Soybean Rust to local agricultural extension for regional confirmation."),
            ("Step 4: Prepare Targeted Canopy Protection", "If confirmed during R1–R5, act promptly per extension fungicide timing advice."),
        ],
        recommended_options=[
            "Early detection in the lower canopy before R3–R5 is critical—once upper defoliation begins, yield losses are severe.",
            "Eliminate volunteer soybean and perennial kudzu/legume hosts near field borders.",
            "Consult ICAR-IISR or local extension immediately on approved protectant/systemic fungicide rotations per label.",
        ],
        organic_biological_options=[
            "Early-maturing varieties planted early may escape peak late-season wind-borne spore epidemics.",
            "Wider row spacing improves spray penetration and dries lower canopies faster.",
        ],
        chemical_guidance="Consult extension urgently on approved triazole/strobilurin/SDHI mixtures; rotate FRAC groups strictly and observe pre-harvest intervals.",
        irrigation_management="Irrigate in early morning only; avoid wetting canopies in the evening.",
        soil_and_nutrient_management="Maintain adequate potassium and phosphorus to support pod fill under stress.",
        crop_recovery_and_monitoring="Monitor mid- and upper-canopy undersides every 4–5 days between R1 and R6.",
        when_to_consult_expert="Consult a soybean extension pathologist immediately upon seeing underside volcano-like pustules during flowering or pod set.",
        prevention_measures={
            "plant_spacing": "Moderate density so airflow penetrates lower canopy.",
            "crop_rotation": "Eliminate off-season volunteer soybeans and alternate legume hosts.",
            "watering_practices": "Morning irrigation avoiding extended leaf wetness.",
            "regular_inspection": "Scout lower shaded leaves twice weekly from R1 through R6.",
            "field_sanitation": "Destroy volunteer legumes along field edges.",
            "balanced_fertilization": "Balanced P, K, and micronutrients.",
            "resistant_varieties": "Use regionally tolerant or Rpp-gene cultivars where effective.",
        },
        timeline=[
            ("Day 1: Hand-Lens Check & Alert", "Inspect lower leaf undersides with a 10–20x lens and alert local extension."),
            ("Days 2–3: Rapid Action Plan", "Review growth stage (R1–R5) and extension protection protocol."),
            ("Day 7: Mid-Canopy Check", "Check mid-canopy undersides for fresh tan flecks or pustules."),
            ("Day 14: Pod-Fill Review", "Assess leaf retention and pod development through R6."),
        ],
        limitations="Early Soybean Rust lesions closely resemble Bacterial Pustule or Brown Spot; confirm raised volcano-like underside pustules with a 10–20x hand lens or lab check.",
    ))

    records.append(make_disease_record(
        class_label="Soybean Bacterial Blight",
        crop="Soybean",
        condition="Bacterial Blight",
        disease_name="Soybean Bacterial Blight",
        scientific_name="Pseudomonas savastanoi pv. glycinea",
        disease_category="Bacterial",
        pathogen="Pseudomonas savastanoi pv. glycinea",
        summary="Soybean Bacterial Blight is a cool-wet weather bacterial disease causing angular water-soaked spots with bright yellow halos on upper leaves that turn dark brown and tear into ragged holes.",
        cause="Seed-borne and overwinters in soybean crop residue; enters leaves through stomata and wind/hail wounds during cool rainy storms.",
        favorable_conditions="Cool-to-moderate temperatures (20–26 °C), driving rainstorms, wind-whipping, and mechanical cultivation through wet canopies.",
        symptoms=[
            "Small, angular, water-soaked spots on young upper leaves that rapidly turn dark brown-black surrounded by bright yellow halos.",
            "Dead centers become brittle and drop out during wind, leaving tattered, ragged leaves.",
            "Often appears simultaneously across upper canopy after thunderstorms.",
        ],
        production_impact="Usually causes minor-to-moderate yield impact when warm dry weather returns, though severe early outbreaks can reduce pod fill.",
        immediate_steps=[
            ("Step 1: Stay Out of Wet Fields", "Do NOT cultivate, weed, or drive equipment through soybean rows while foliage is wet."),
            ("Step 2: Wait for Warm Dry Weather", "Note that hot weather (>30 °C) naturally halts Bacterial Blight progression."),
            ("Step 3: Check Upper vs Lower Canopy", "Verify lesions are mostly on upper young leaves (unlike fungal Brown Spot on lower leaves)."),
            ("Step 4: Do NOT Spray Fungicides", "Fungicides have no effect on Pseudomonas bacteria."),
        ],
        recommended_options=[
            "Avoid unnecessary chemical sprays—Bacterial Blight rarely causes economic loss once dry warm weather resumes.",
            "Rotate soybean out for 1–2 years and incorporate infected residue after harvest.",
            "Use certified, disease-free seed next season.",
        ],
        organic_biological_options=[
            "Crop rotation, clean seed, and avoiding wet-canopy field operations are the standard effective cultural controls.",
        ],
        chemical_guidance="Fungicides do not control bacterial diseases, and copper bactericides generally provide little economic benefit in field soybean—consult extension before spraying.",
        irrigation_management="Avoid overhead sprinkler irrigation during cool cloudy spells.",
        soil_and_nutrient_management="Maintain balanced soil fertility and strong Rhizobium nodulation.",
        crop_recovery_and_monitoring="New leaves emerging during warm dry weather grow free of blight; tattered older leaves remain scarred.",
        when_to_consult_expert="Consult an extension agronomist if severe defoliation persists into R3–R5 pod fill or if bacterial pustule/fungal frog-eye co-occurs.",
        prevention_measures={
            "plant_spacing": "Standard row spacing for quick drying.",
            "crop_rotation": "1–2 year rotation with maize, wheat, or sorghum.",
            "watering_practices": "Avoid cool-weather overhead irrigation.",
            "regular_inspection": "Inspect upper leaves 3–5 days after wind-driven rainstorms.",
            "field_sanitation": "Avoid working wet fields and manage infected surface residue.",
            "balanced_fertilization": "Balanced P, K, and S.",
            "resistant_varieties": "Select cultivars with good Bacterial Blight tolerance.",
        },
        timeline=[
            ("Day 1: Dry-Field Hygiene", "Keep tractors and workers out of wet rows; avoid pointless fungicide sprays."),
            ("Days 2–3: Weather & Canopy Check", "Confirm new trifoliates emerging in drier weather are spot-free."),
            ("Day 7: Pod-Set Check", "Inspect emerging upper leaves and flowers/pods."),
            ("Day 14: Recovery Review", "Verify tattered leaves did not progress up the new growth."),
        ],
    ))

    return {r["class_label"]: r for r in records}
