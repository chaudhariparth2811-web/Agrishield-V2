"""Knowledge base records for Industrial & Plantation crops: Cotton (3) and Sugarcane (4)."""

from __future__ import annotations

from typing import Any

from knowledge_base.schema import make_disease_record, make_healthy_record


def build_industrial_crops_records() -> dict[str, dict[str, Any]]:
    """Return structured agronomic records for Cotton and Sugarcane classes."""
    records: list[dict[str, Any]] = []

    # --- COTTON (3) ---
    records.append(make_healthy_record(
        class_label="Cotton Healthy",
        crop="Cotton",
        scientific_name="Gossypium hirsutum / Gossypium barbadense (Healthy)",
        summary="The analyzed cotton leaf shows clean green lobed foliage with no angular Bacterial Blight spots or upward-cupping Leaf Curl viral enations.",
        symptoms=[
            "Uniform green palmately lobed leaf blade with smooth flat margins.",
            "No translucent angular water-soaked spots, black vein necrosis, or leaf-curl cupping.",
        ],
        production_impact="Healthy cotton leaves sustain square retention, boll setting, and fiber elongation and micronaire quality.",
        maintenance_tips=[
            "Keep field borders free of malvaceous weeds (e.g., Sida, Abutilon, hibiscus) that shelter whiteflies and bollworms.",
            "Scout leaf undersides weekly for whitefly nymphs (Bemisia tabaci) and aphids.",
        ],
        prevention_tips=[
            "Use certified acid-delinted, disease-free cotton seed.",
            "Destroy cotton stalks and roots promptly after final picking (closed season).",
            "Maintain timely sowing windows and balanced nutrition.",
        ],
        water_nutrient_tips=[
            "Provide steady drip or furrow irrigation during flowering and boll development; avoid waterlogging.",
            "Apply balanced N-P-K with boron, magnesium, and zinc per soil test.",
        ],
        prevention_measures={
            "plant_spacing": "Follow recommended row and plant spacing for airflow and spray penetration.",
            "crop_rotation": "Rotate cotton with cereals (wheat, sorghum, maize) or pulses.",
            "watering_practices": "Root-zone drip or furrow irrigation; avoid standing water.",
            "regular_inspection": "Scout weekly for whiteflies and early angular leaf flecks.",
            "field_sanitation": "Shred/destroy old cotton stalks after harvest and remove malvaceous weeds.",
            "balanced_fertilization": "Avoid excessive nitrogen that attracts sap-sucking whiteflies.",
            "resistant_varieties": "Grow regionally recommended CLCuD- and bacterial-blight-tolerant cotton hybrids.",
        },
        timeline=[
            ("Day 1: Baseline Check", "Inspect upper young leaves and lower mature leaves across rows."),
            ("Days 2–3: Vector & Weed Check", "Inspect leaf undersides for whiteflies and clear border weeds."),
            ("Day 7: Weekly Scouting", "Re-check after rainstorms or warm humid spells."),
            ("Day 14: Square & Boll Review", "Check square retention, foliage vigor, and balanced K nutrition."),
        ],
    ))

    records.append(make_disease_record(
        class_label="Cotton Bacterial Blight",
        crop="Cotton",
        condition="Bacterial Blight (Angular Leaf Spot)",
        disease_name="Cotton Bacterial Blight (Angular Leaf Spot / Black Arm)",
        scientific_name="Xanthomonas citri pv. malvacearum",
        disease_category="Bacterial",
        pathogen="Xanthomonas citri pv. malvacearum",
        summary="Cotton Bacterial Blight produces small, water-soaked angular leaf spots bounded by leaf veins that turn dark brown-black and may spread along veins ('black arm') or onto bolls.",
        cause="Survives in fuzzy/un-delinted seed and undecomposed cotton crop residue; enters leaves through stomata and wind-blown sand wounds during rainstorms.",
        favorable_conditions="Warm temperatures (28–36 °C), high humidity, wind-driven rainstorms, and overhead irrigation.",
        symptoms=[
            "Small, dark green, water-soaked angular spots sharply bounded by fine leaf veins (translucent when held to light).",
            "Spots turn dark brown to black and may elongate along major leaf veins ('vein blight').",
            "Severe infection causes leaf yellowing, shedding, dark stem lesions ('black arm'), and sunken boll rot.",
        ],
        production_impact="Early defoliation and boll rot stain lint and reduce seed-cotton yield by 15–30% in susceptible varieties.",
        immediate_steps=[
            ("Step 1: Avoid Working Wet Cotton", "Keep cultivators, sprayers, and workers out of fields while leaves are wet with rain or dew."),
            ("Step 2: Isolate Severely Infected Pockets", "Avoid moving irrigation tailwater or equipment from infected plots into clean blocks."),
            ("Step 3: Do NOT Rely on Standard Fungicides", "Standard fungal sprays do not kill Xanthomonas bacteria."),
            ("Step 4: Consult Cotton Extension", "Contact local extension (e.g., ICAR-CICR advisories) to verify boll-rot risk and approved management."),
        ],
        recommended_options=[
            "For future plantings, acid-delinted certified seed and resistant cultivars virtually eliminate primary seed-borne outbreaks.",
            "Incorporate or destroy infected cotton stalks after harvest and rotate with non-host crops for 1–2 seasons.",
            "Avoid overhead sprinklers and wet-canopy field passes.",
        ],
        organic_biological_options=[
            "Hot-water or acid-delinted clean seed, crop rotation, and field residue destruction are the primary non-chemical pillars.",
            "Registered Pseudomonas/Bacillus seed treatments or approved copper formulations only where local cotton extension recommends them.",
        ],
        chemical_guidance="Fungicides are ineffective against bacterial pathogens; follow local cotton extension guidance before applying any registered copper/bactericide spray.",
        irrigation_management="Use drip or furrow irrigation; avoid overhead sprinkling.",
        soil_and_nutrient_management="Maintain adequate potassium and avoid excess nitrogen that promotes lush, easily wounded foliage.",
        crop_recovery_and_monitoring="Warm dry weather halts secondary splash; monitor developing bolls for dark water-soaked rot spots.",
        when_to_consult_expert="Consult an extension agronomist if lesions spread onto petioles/stems ('black arm') or green bolls.",
        prevention_measures={
            "plant_spacing": "Adequate spacing to reduce canopy wetness.",
            "crop_rotation": "Rotate 1–2 years with maize, sorghum, wheat, or pulses.",
            "watering_practices": "Drip/furrow irrigation only.",
            "regular_inspection": "Scout seedlings and mid-season foliage 3–5 days after storms.",
            "field_sanitation": "Destroy cotton residues promptly after harvest; control volunteer cotton.",
            "balanced_fertilization": "Balanced K and moderate N fertility.",
            "resistant_varieties": "Use acid-delinted seed of Bacterial Blight-resistant cultivars.",
        },
        timeline=[
            ("Day 1: Dry-Canopy Containment", "Stop any wet-field traffic or overhead watering and inspect stem/boll involvement."),
            ("Days 2–3: Extension Consult", "Verify diagnosis and check boll protection guidance with local extension."),
            ("Day 7: New Leaf & Boll Check", "Inspect newly expanded upper leaves and young bolls."),
            ("Day 14: Recovery Review", "Confirm dry weather has halted new angular spots and plan post-harvest residue destruction."),
        ],
    ))

    records.append(make_disease_record(
        class_label="Cotton Leaf Curl Disease",
        crop="Cotton",
        condition="Cotton Leaf Curl Disease (CLCuD)",
        disease_name="Cotton Leaf Curl Disease (CLCuD)",
        scientific_name="Begomovirus complex (Cotton leaf curl virus)",
        disease_category="Viral (Whitefly-Transmitted)",
        pathogen="Cotton leaf curl Begomoviruses (transmitted by Bemisia tabaci whitefly)",
        summary="Cotton Leaf Curl Disease is a serious whitefly-transmitted viral disease causing thickened dark green leaf veins, upward or downward leaf curling, and leafy cup-like outgrowths (enations) on leaf undersides.",
        cause="Transmitted persistently by the silverleaf/cotton whitefly (Bemisia tabaci); NOT spread by seed or simple leaf contact, but harbored in alternate malvaceous weeds and volunteer cotton.",
        favorable_conditions="Hot, dry pre-monsoon weather favoring whitefly population surges, late sowing, high nitrogen, and nearby okra/weed hosts.",
        symptoms=[
            "Thickening and darkening of minor leaf veins visible when holding the leaf against sunlight.",
            "Distinctive upward or downward cupping and curling of young upper leaves.",
            "Small leafy cup-shaped outgrowths ('enations') forming on the underside of main veins.",
            "Stunted internodes and reduced boll formation in early infections.",
        ],
        production_impact="Early-season infection severely stunts plants and can cut seed-cotton yield by 30–70% in susceptible cultivars.",
        immediate_steps=[
            ("Step 1: Check Leaf Undersides for Whiteflies", "Gently turn young leaves early morning to check for tiny whitefly adults and nymphs."),
            ("Step 2: Rogue Isolated Early Plants", "If only a few seedlings are stunted with curled veins early in the season, uproot and bury/destroy them."),
            ("Step 3: Clear Border Weeds", "Remove wild okra, hibiscus, Parthenium, and Abutilon weeds harboring whiteflies and virus."),
            ("Step 4: Avoid Broad Pyrethroids", "Do NOT spray non-selective pyrethroids that flare whitefly outbreaks by killing natural predators."),
        ],
        recommended_options=[
            "No chemical cures an already virus-infected plant—management focuses on suppressing the whitefly vector (Bemisia tabaci) cleanly and protecting healthy neighbors.",
            "Use yellow sticky traps and integrated whitefly IPM (neem/botanical sprays early, selective insect growth regulators only at extension ETL thresholds).",
            "Sow early and plant CLCuD-tolerant cotton hybrids next season.",
        ],
        organic_biological_options=[
            "Install yellow sticky cards to monitor/trap adult whiteflies and conserve natural predators (Chrysoperla lacewings, Encarsia parasitoids, lady beetles).",
            "Approved azadirachtin/neem oil or entomopathogenic fungi (Beauveria bassiana / Lecanicillium lecanii) per extension label during early whitefly buildup.",
        ],
        chemical_guidance="Fungicides and antibiotics have zero effect on viruses. Apply selective whitefly insecticides only when whitefly counts exceed local ICAR-CICR economic thresholds, rotating IRAC classes.",
        irrigation_management="Avoid drought stress (which concentrates whiteflies on stressed plants) as well as excess irrigation.",
        soil_and_nutrient_management="Avoid excess urea/nitrogen, which makes leaves succulent and highly attractive to whiteflies; maintain adequate potassium.",
        crop_recovery_and_monitoring="Mild late-season infections may still produce bolls if whitefly pressure and moisture stress are relieved.",
        when_to_consult_expert="Consult a cotton entomologist/virologist if whitefly nymphs exceed 6–8 per leaf or curling spreads rapidly across young stands.",
        prevention_measures={
            "plant_spacing": "Follow optimal spacing and timely early sowing.",
            "crop_rotation": "Avoid planting cotton adjacent to okra, brinjal, or cucurbits that breed whiteflies.",
            "watering_practices": "Balanced root-zone moisture without drought spikes.",
            "regular_inspection": "Monitor whitefly adults/nymphs on upper leaves twice weekly.",
            "field_sanitation": "Eradicate volunteer cotton and malvaceous weeds during the off-season.",
            "balanced_fertilization": "Moderate nitrogen and adequate potassium.",
            "resistant_varieties": "Plant regionally validated CLCuD-tolerant cotton hybrids.",
        },
        timeline=[
            ("Day 1: Vector & Weed Check", "Count whiteflies on leaf undersides, remove border host weeds, and set yellow sticky traps."),
            ("Days 2–3: Whitefly IPM", "Consult extension on ETL-based selective whitefly suppression (avoid pyrethroids)."),
            ("Day 7: New Shoot Check", "Inspect newly emerging apical leaves for vein thickening and whitefly nymphs."),
            ("Day 14: Boll & Neighbor Check", "Assess whether new top growth is less curled and protect adjacent clean plants."),
        ],
        limitations="Early curl from jassids, thrips, or 2,4-D herbicide drift can mimic viral curling; confirm vein thickening and underside enations before rogueing mature fruiting plants.",
    ))

    # --- SUGARCANE (4) ---
    records.append(make_healthy_record(
        class_label="Sugarcane Healthy",
        crop="Sugarcane",
        scientific_name="Saccharum officinarum (Healthy)",
        summary="The analyzed sugarcane leaf is vibrant green with smooth margins and no midrib Red Rot lesions, orange-brown Rust pustules, or pale Mosaic mottling.",
        symptoms=[
            "Long uniform green leaf blade and clean pale-green midrib.",
            "No reddish midrib lesions, raised rust pustules, or broken yellow-green mosaic streaks.",
        ],
        production_impact="Healthy sugarcane canopies sustain high cane tonnage and maximum sucrose (Brix/Pol) accumulation during grand growth and ripening.",
        maintenance_tips=[
            "Perform timely earthing-up and trash-twisting/detrashing as recommended for airflow.",
            "Keep fields weed-free during the formative 90-day tillering phase.",
        ],
        prevention_tips=[
            "Always plant three-bud setts from certified, disease-free nursery seed cane treated with moist hot air (MHAT) where available.",
            "Avoid ratooning fields that showed Red Rot or severe systemic Mosaic.",
            "Sanitize cane-cutting knives between seed-cane clumps.",
        ],
        water_nutrient_tips=[
            "Provide steady drip or furrow irrigation during formative and grand growth phases with good monsoon drainage.",
            "Apply balanced N-P-K and micronutrients (iron, zinc) per soil test.",
        ],
        prevention_measures={
            "plant_spacing": "Follow recommended 90–120 cm row spacing for airflow and detrashing.",
            "crop_rotation": "Rotate sugarcane with pulses, green manure, or rice/wheat after 1–2 ratoon cycles.",
            "watering_practices": "Furrow or subsurface drip irrigation; maintain clear field drainage.",
            "regular_inspection": "Inspect cane leaves and midribs monthly from tillering through grand growth.",
            "field_sanitation": "Destroy diseased clumps cleanly and keep bunds free of grassy mosaic hosts.",
            "balanced_fertilization": "Balanced N-P-K with organic pressmud/compost.",
            "resistant_varieties": "Plant regionally approved Red-Rot- and Rust-resistant cane varieties.",
        },
        timeline=[
            ("Day 1: Baseline Check", "Inspect spindle and middle leaves across multiple stools."),
            ("Days 2–3: Drainage & Weed Check", "Verify irrigation/drainage channels and inter-row weeds."),
            ("Day 7: Weekly Scouting", "Check upper leaves for mottling, midrib reddening, or rust dust."),
            ("Day 14: Growth Review", "Assess tiller vigor, earthing-up, and nutrient balance."),
        ],
    ))

    records.append(make_disease_record(
        class_label="Sugarcane Red Rot",
        crop="Sugarcane",
        condition="Red Rot",
        disease_name="Sugarcane Red Rot",
        scientific_name="Colletotrichum falcatum (Glomerella tucumanensis)",
        disease_category="Fungal (Stalk & Midrib Disease)",
        pathogen="Colletotrichum falcatum",
        summary="Sugarcane Red Rot is a severe fungal disease causing elongated dark reddish-brown lesions along leaf midribs and internal reddening with characteristic white cross-bands inside the stalk.",
        cause="Carried primarily inside infected planting setts and ratoons; spores also splash from midrib lesions down behind leaf sheaths and enter stalks via borer holes or root primordia during monsoon rains.",
        favorable_conditions="Waterlogged soils, monsoon rains, susceptible varieties, stem-borer injury, and planting infected seed cane or keeping diseased ratoons.",
        symptoms=[
            "Dark reddish lesions with straw-colored centers along the upper surface of the leaf midrib, sometimes studded with tiny black spore dots.",
            "Upper third/fourth spindle leaves yellow and dry along margins, eventually causing entire clump wilting.",
            "Diagnostic stalk symptom (when split): reddened internal pith interrupted by distinct transverse white bands and a sour alcoholic odor.",
        ],
        production_impact="Often called the 'cancer of sugarcane', Red Rot causes rapid clump death, severe cane weight loss, and inverted juice sucrose that ruins sugar recovery.",
        immediate_steps=[
            ("Step 1: Split One Suspected Stalk Lengthwise", "Verify internal reddened pith with white cross-bands and sour odor to confirm systemic Red Rot."),
            ("Step 2: Uproot & Destroy Infected Clumps", "If confirmed, dig out entire affected clumps (including roots/stubbles) and burn/remove away from the field."),
            ("Step 3: Stop Irrigation Water Flowing Through Hotspots", "Prevent irrigation or rainwater runoff from carrying spores from diseased clumps to healthy rows."),
            ("Step 4: Do NOT Ratoon Infected Plots", "Mark the block to plow out after harvest and NEVER take seed setts from this field."),
        ],
        recommended_options=[
            "No foliar fungicide spray can cure Red Rot once inside the sugarcane stalk.",
            "Immediate rogueing of infected clumps, avoiding field-to-field runoff, and switching to clean MHAT-treated nursery seed of resistant cultivars are essential.",
            "Treat soil spots where clumps were uprooted per ICAR-IISR / sugar-mill extension sanitation protocols.",
        ],
        organic_biological_options=[
            "Hot-water / Moist Hot Air Treatment (MHAT) of healthy nursery seed cane and Trichoderma harzianum sett/soil treatment per ICAR-IISR guidelines.",
            "Crop rotation with paddy or green manure breaks soil-borne stubble survival.",
        ],
        chemical_guidance="Foliar sprays cannot reach internal stalk rot; consult sugar-mill agronomy or ICAR-IISR on approved sett-dip treatments for future plantings.",
        irrigation_management="Prevent waterlogging and avoid tailwater passing from affected blocks into healthy cane.",
        soil_and_nutrient_management="Maintain drainage and balanced nutrition; avoid excessive late nitrogen.",
        crop_recovery_and_monitoring="Monitor neighboring stools in the same furrow every 5–7 days for sudden spindle yellowing or midrib reddening.",
        when_to_consult_expert="Consult a sugar-mill cane pathologist or extension officer immediately if split stalks show red pith with white cross-bands.",
        prevention_measures={
            "plant_spacing": "Proper row spacing and deep drainage furrows.",
            "crop_rotation": "Rotate affected blocks with non-host crops (paddy, pulses) for 1–2 years.",
            "watering_practices": "Isolate irrigation channels; eliminate standing monsoon water.",
            "regular_inspection": "Inspect seed-cane nurseries rigorously before planting.",
            "field_sanitation": "Uproot and burn diseased clumps; sterilize cane knives; never ratoon Red-Rot fields.",
            "balanced_fertilization": "Balanced N-P-K and organic matter.",
            "resistant_varieties": "Replace susceptible cultivars with locally certified Red-Rot-resistant varieties.",
        },
        timeline=[
            ("Day 1: Stalk Split & Isolate", "Split a symptomatic stalk lengthwise to check for red pith + white bands; isolate runoff."),
            ("Days 2–3: Rogue & Sanitize", "Uproot confirmed diseased clumps cleanly and alert sugar-mill/extension team."),
            ("Day 7: Neighbor Stool Check", "Inspect adjacent stools along the same row for yellowing spindle leaves."),
            ("Day 14: Block Planning", "Tag block as non-seed / non-ratoon and plan resistant cultivar rotation."),
        ],
        limitations="A leaf/midrib photograph provides a preliminary Red Rot alert only; definitive field diagnosis requires splitting the sugarcane stalk longitudinally to inspect reddened internal pith with transverse white bands and sour odor.",
    ))

    records.append(make_disease_record(
        class_label="Sugarcane Rust",
        crop="Sugarcane",
        condition="Sugarcane Rust",
        disease_name="Sugarcane Common / Orange Rust",
        scientific_name="Puccinia melanocephala / Puccinia kuehnii",
        disease_category="Fungal (Rust)",
        pathogen="Puccinia melanocephala (Brown/Common) / Puccinia kuehnii (Orange)",
        summary="Sugarcane Rust produces numerous small, elongated yellow flecks that develop into raised cinnamon-brown or orange powdery pustules on leaf undersides, drying out older foliage.",
        cause="Airborne urediniospores spread rapidly by wind and establish during cool-to-moderate humid mornings with heavy dew.",
        favorable_conditions="Moderate temperatures (18–26 °C), prolonged morning dew or frequent rain, high humidity, and susceptible young 2–6 month cane.",
        symptoms=[
            "Tiny chlorotic flecks on both leaf surfaces elongating into 2–10 mm narrow streaks parallel to veins.",
            "Raised reddish-brown (Common Rust) or bright orange (Orange Rust) powdery pustules erupting mainly on leaf undersides.",
            "Heavily rusted leaf tips and margins dry prematurely into scorched brown patches.",
        ],
        production_impact="Severe outbreaks during active tillering and stalk elongation reduce stalk height, diameter, and final cane tonnage by 10–30% in susceptible varieties.",
        immediate_steps=[
            ("Step 1: Inspect Leaf Undersides", "Rub leaf undersides gently onto white paper to confirm powdery rust-brown/orange spores."),
            ("Step 2: Record Cane Age & Variety", "Note crop age (young 2–5 month cane is most vulnerable) and cultivar name."),
            ("Step 3: Check Nitrogen & Moisture Balance", "Avoid excess urea top-dressing during active rust weather."),
            ("Step 4: Consult Cane Extension", "Ask local sugar-mill agronomy or extension whether the variety tends to outgrow rust or needs intervention."),
        ],
        recommended_options=[
            "Resistant sugarcane varieties are the most economical, permanent solution to Sugarcane Rust.",
            "In young susceptible crops (<5 months) facing severe premature leaf drying, consult local extension on approved fungicide protocols per label.",
            "Ensure adequate potassium and balanced moisture so plants recover canopy quickly as weather warms/dries.",
        ],
        organic_biological_options=[
            "Avoid overly dense planting and excessive nitrogen; detrashing dead lower leaves improves canopy airflow.",
        ],
        chemical_guidance="Base any fungicide use strictly on cane-extension thresholds (young susceptible cultivars with >15–20% leaf rust) and registered product labels.",
        irrigation_management="Maintain steady root-zone moisture without waterlogging or overhead canopy wetting.",
        soil_and_nutrient_management="Avoid excess soluble N; adequate K and silicon support tougher leaf epidermis.",
        crop_recovery_and_monitoring="Young crops often outgrow mild Common Rust once hot dry weather arrives; monitor newly unfurling spindle leaves.",
        when_to_consult_expert="Consult a cane agronomist if young cane (<5 months) shows extensive necrotic leaf drying across upper leaves.",
        prevention_measures={
            "plant_spacing": "Wide row spacing for canopy ventilation.",
            "crop_rotation": "Replace rust-susceptible varieties when replanting.",
            "watering_practices": "Morning furrow or drip irrigation.",
            "regular_inspection": "Scout 2–6 month cane weekly during cool-humid seasons.",
            "field_sanitation": "Remove severely dried lower trash where feasible.",
            "balanced_fertilization": "Balanced N-P-K avoiding excess N.",
            "resistant_varieties": "Plant rust-resistant varieties recommended by ICAR-IISR / SBI.",
        },
        timeline=[
            ("Day 1: Underside Spore Check", "Confirm powdery underside pustules and record cane age/cultivar."),
            ("Days 2–3: Nutrition & Extension", "Hold extra nitrogen and check extension guidance for young susceptible stands."),
            ("Day 7: Upper Leaf Check", "Inspect newly unfurled leaves for fresh yellow flecks."),
            ("Day 14: Canopy Recovery Check", "Verify whether upper growth is staying green through elongation."),
        ],
    ))

    records.append(make_disease_record(
        class_label="Sugarcane Mosaic Disease",
        crop="Sugarcane",
        condition="Mosaic Disease",
        disease_name="Sugarcane Mosaic Disease (SCMV / SrMV)",
        scientific_name="Sugarcane mosaic virus / Sorghum mosaic virus",
        disease_category="Viral",
        pathogen="Potyviruses (Sugarcane mosaic virus / Sorghum mosaic virus)",
        summary="Sugarcane Mosaic Disease is a viral infection creating alternating light-green/yellowish and normal dark-green irregular mottling and broken streaks across young unfolding spindle leaves.",
        cause="Perpetuated mainly by planting infected seed-cane setts and spread field-to-field by aphids (e.g., Rhopalosiphum maidis, Melanaphis sacchari) moving from sorghum, maize, and grassy weeds.",
        favorable_conditions="Planting unscreened ratoon setts, warm weather favoring winged aphid flights, and nearby sorghum/maize/Johnsongrass reservoirs.",
        symptoms=[
            "Irregular islands or broken pale-green/yellow-green streaks contrasting against darker normal green leaf tissue.",
            "Most clearly visible at the base of young newly unfolded spindle leaves held against diffuse light.",
            "Reduced tiller vigor, shorter internodes, and pale chlorotic canopy appearance in susceptible cultivars.",
        ],
        production_impact="Reduces cane yield and sucrose content by 10–35% in susceptible varieties and worsens sharply across successive ratoon crops.",
        immediate_steps=[
            ("Step 1: Inspect Young Spindle Leaves", "Check the youngest unfurling leaves at the top of stools (old lower leaves often mask mosaic)."),
            ("Step 2: Do NOT Take Seed Setts Here", "Immediately mark this plot as ineligible for seed-cane propagation."),
            ("Step 3: Rogue Early Isolated Stools", "In young plant cane (<60 days) with <5% incidence, uproot infected stools cleanly."),
            ("Step 4: Clear Grassy & Sorghum-Family Weeds", "Remove Johnsongrass, crabgrass, and volunteer sorghum near borders that breed aphid vectors."),
        ],
        recommended_options=[
            "No chemical spray cures Mosaic virus inside sugarcane; control relies on clean seed nurseries and roguing.",
            "Use tissue-culture (meristem-tip) or MHAT/hot-water-treated certified nursery seed cane for replanting.",
            "Do not keep multiple ratoons of heavily mosaic-affected susceptible cultivars.",
        ],
        organic_biological_options=[
            "Meristem tissue-culture clean seed cane, early-stage roguing, and grassy-weed sanitation are the core eco-friendly controls.",
            "Conserve lady beetles and hoverflies that suppress migrating aphids naturally.",
        ],
        chemical_guidance="Fungicides have zero effect on viruses, and insecticide sprays against transient winged aphids rarely stop non-persistent mosaic transmission.",
        irrigation_management="Maintain uniform moisture and avoid stress so mildly affected stands fill adequately until harvest.",
        soil_and_nutrient_management="Ensure adequate nitrogen, iron, and zinc (note: iron/zinc chlorosis forms uniform interveinal stripes rather than irregular mosaic islands).",
        crop_recovery_and_monitoring="Avoid cutting setts from symptomatic fields; plan resistant/tissue-culture replacement at the end of the crop cycle.",
        when_to_consult_expert="Consult a cane virologist or sugar-mill nursery team if mosaic exceeds 10% in young seed-multiplication plots.",
        prevention_measures={
            "plant_spacing": "Maintain weed-free spacing and borders.",
            "crop_rotation": "Avoid intercropping or bordering sugarcane with sorghum/maize in seed nurseries.",
            "watering_practices": "Consistent balanced irrigation.",
            "regular_inspection": "Rogue seed-cane nurseries at 30, 60, and 90 days after planting.",
            "field_sanitation": "Eliminate perennial grassy weeds (Sorghum halepense) and disinfect cane knives.",
            "balanced_fertilization": "Balanced fertility including micronutrients to avoid diagnostic confusion.",
            "resistant_varieties": "Use Mosaic-tolerant cultivars and tissue-culture certified foundation seed.",
        },
        timeline=[
            ("Day 1: Tag & Exclude from Seed", "Verify spindle-leaf mottling and mark plot off-limits for seed cane."),
            ("Days 2–3: Rogue & Weed Control", "Rogue isolated young infected stools (<60 days) and clear grassy border weeds."),
            ("Day 7: Neighbor Stool Check", "Inspect adjacent young stools for newly unfurling mottled leaves."),
            ("Day 14: Nursery Plan", "Arrange certified tissue-culture / virus-indexed seed cane for next planting."),
        ],
    ))

    return {r["class_label"]: r for r in records}
