"""Knowledge base records for Fruit & Plantation crops: Apple (4), Grape (4), and Banana (2)."""

from __future__ import annotations

from typing import Any

from knowledge_base.schema import make_disease_record, make_healthy_record


def build_fruits_and_vines_records() -> dict[str, dict[str, Any]]:
    """Return structured agronomic records for Apple, Grape, and Banana classes."""
    records: list[dict[str, Any]] = []

    # --- APPLE (4) ---
    records.append(make_healthy_record(
        class_label="Apple Healthy",
        crop="Apple",
        scientific_name="Malus domestica (Healthy)",
        summary="The analyzed apple leaf shows uniform green tissue without olive-black Scab spots, Frog-eye Black Rot lesions, or bright orange Cedar Apple Rust pustules.",
        symptoms=[
            "Clean green leaf blade with intact margins and normal venation.",
            "No velvety olive-brown scab lesions, purple-bordered frog-eye spots, or orange rust spots.",
        ],
        production_impact="Healthy apple canopies power blossom bud differentiation for next season's crop and support full fruit sizing and sugar accumulation.",
        maintenance_tips=[
            "Perform dormant-season pruning to keep an open tree canopy with strong sunlight and airflow.",
            "Mulch the root zone while keeping mulch pulled back from the trunk collar.",
            "Clean fallen leaves in autumn to minimize overwintering fungal inoculum.",
        ],
        prevention_tips=[
            "Follow regional apple scab degree-day and wetness-period extension forecasts during spring bud break.",
            "Irrigate via under-canopy micro-sprinklers or drip lines rather than wetting foliage.",
            "Remove mummified fruits and dead cankered branches during winter pruning.",
        ],
        water_nutrient_tips=[
            "Maintain consistent soil moisture during fruit cell division and sizing.",
            "Base nitrogen, boron, and calcium applications on leaf tissue and soil tests.",
        ],
        prevention_measures={
            "plant_spacing": "Train and prune apple trees to maintain an open central leader or spindle canopy.",
            "crop_rotation": "Not applicable to perennial orchards; rely on orchard-floor sanitation and under-story cover.",
            "watering_practices": "Use drip or low-angle under-tree irrigation in the morning.",
            "regular_inspection": "Scout young unfolding leaves weekly from green tip through petal fall.",
            "field_sanitation": "Shred or compost fallen leaves in autumn and prune out dead wood and mummies.",
            "balanced_fertilization": "Avoid excessive spring nitrogen that forces succulent, scab-susceptible shoots.",
            "resistant_varieties": "Plant scab- and rust-resistant cultivars (e.g., Liberty, Enterprise, Honeycrisp where suited).",
        },
        timeline=[
            ("Day 1: Baseline Check", "Verify cluster and terminal leaves remain free of olive spots or orange pustules."),
            ("Days 2–3: Canopy & Irrigation Check", "Confirm under-tree irrigation and clear orchard floor litter."),
            ("Day 7: Spring/Summer Scouting", "Re-inspect young spur leaves after rainy periods."),
            ("Day 14: Orchard Health Review", "Check shoot growth vigor, fruitlet health, and pruning airflow."),
        ],
    ))

    records.append(make_disease_record(
        class_label="Apple Scab",
        crop="Apple",
        condition="Apple Scab",
        disease_name="Apple Scab",
        scientific_name="Venturia inaequalis",
        disease_category="Fungal",
        pathogen="Venturia inaequalis (ascomycete fungus)",
        summary="Apple Scab is the most economically significant fungal disease of apples worldwide, producing velvety olive-green to black leaf lesions and corky, deformed scabs on fruit.",
        cause="Overwinters in fallen infected apple leaves; spring rains release airborne ascospores during bud break through petal fall, followed by secondary conidia splash.",
        favorable_conditions="Cool to moderate spring temperatures (13–24 °C) combined with prolonged leaf wetness (Mills infection periods).",
        symptoms=[
            "Dull olive-green velvety spots on upper or lower leaf surfaces that darken to black.",
            "Puckered, twisted, or yellowing leaves that drop prematurely in severe infections.",
            "Dark, corky, cracked scabs on developing apple skin.",
        ],
        production_impact="Early defoliation weakens trees, reduces flower bud formation for the following year, and causes cracked, unmarketable scabby fruit.",
        immediate_steps=[
            ("Step 1: Assess Canopy Spread", "Inspect cluster leaves and young fruitlets across multiple trees to gauge primary infection."),
            ("Step 2: Remove Fallen Leaf Litter", "Rake or mow-shred fallen scabbed leaves and prune crowded water sprouts when dry."),
            ("Step 3: Avoid Overhead Wetting", "Keep irrigation strictly below the canopy."),
            ("Step 4: Check Regional Scab Alerts", "Consult local orchard extension forecasts for active ascospore infection windows."),
        ],
        recommended_options=[
            "Prioritize autumn/early-spring orchard floor leaf sanitation (shredding + urea spray where extension-approved) to cut primary ascospore load.",
            "Prune trees during dormancy to accelerate leaf drying after spring rains.",
            "Follow local extension spray schedules rotating FRAC fungicide groups per approved label directions.",
        ],
        organic_biological_options=[
            "Approved sulfur or lime-sulfur / potassium bicarbonate programs timed strictly to Mills infection periods (avoid sulfur in hot >30 °C weather).",
            "Mechanical leaf shredding on the orchard floor accelerates microbial decomposition of overwintering pseudothecia.",
        ],
        chemical_guidance="Venturia inaequalis rapidly develops resistance to single-site fungicides (e.g., FRAC 1, 3, 11); follow local extension resistance-management rotations and label PHIs.",
        irrigation_management="Use drip or low micro-sprinklers below the foliage; never wet tree crowns overhead.",
        soil_and_nutrient_management="Apply balanced nitrogen only per leaf/soil tests; excessive soft shoot growth prolongs scab susceptibility.",
        crop_recovery_and_monitoring="Existing leaf scabs remain scarred; protecting emerging terminal leaves prevents mid-summer defoliation and fruit scab.",
        when_to_consult_expert="Consult an orchard extension pathologist if primary scab appears before petal fall or fruit lesions develop.",
        prevention_measures={
            "plant_spacing": "Prune and train canopies for open airflow and rapid drying.",
            "crop_rotation": "Maintain clean orchard floor management and diverse under-tree cover.",
            "watering_practices": "Under-tree drip/micro-irrigation in morning hours.",
            "regular_inspection": "Scout from green tip through 4 weeks post-petal fall after every rain.",
            "field_sanitation": "Destroy or shred fallen apple leaves each autumn.",
            "balanced_fertilization": "Moderate balanced fertilization to avoid rank vegetative flushes.",
            "resistant_varieties": "Select scab-resistant cultivars carrying Vf / Rvi6 resistance where regionally adapted.",
        },
        timeline=[
            ("Day 1: Immediate Action", "Inspect cluster leaves, clear dropped leaf litter, and avoid wetting the canopy."),
            ("Days 2–3: Extension Advisory", "Consult orchard extension on protectant timing aligned with wet-period forecasts."),
            ("Day 7: New Leaf Check", "Inspect newly unfolded terminal leaves and young fruitlets for fresh olive spots."),
            ("Day 14: Orchard Review", "Assess defoliation and fruit-skin cleanliness across upper and lower branches."),
        ],
    ))

    records.append(make_disease_record(
        class_label="Apple Black Rot",
        crop="Apple",
        condition="Black Rot (Frogeye Leaf Spot)",
        disease_name="Apple Black Rot / Frogeye Leaf Spot",
        scientific_name="Botryosphaeria obtusa (Diplodia seriata)",
        disease_category="Fungal",
        pathogen="Botryosphaeria obtusa",
        summary="Apple Black Rot causes distinctive 'frogeye' circular leaf spots with purple-red margins and tan centers, alongside limb cankers and firm black fruit rot.",
        cause="Survives year-round in dead bark, fire-blight-killed twigs, pruning stubs, and mummified apples hanging in the canopy; spores splash during warm rains.",
        favorable_conditions="Warm temperatures (20–32 °C) with frequent spring and summer rainstorms.",
        symptoms=[
            "Small purple flecks on leaves enlarging into circular 'frogeye' lesions with tan-brown centers and purple margins.",
            "Secondary concentric rings as spots expand, sometimes causing yellowing and leaf drop.",
            "Shriveled black mummified fruits and sunken reddish-brown limb cankers nearby.",
        ],
        production_impact="Severe frogeye defoliation weakens tree vigor while blossom-end black rot causes major pre-harvest and storage fruit losses.",
        immediate_steps=[
            ("Step 1: Search Above Leaf Spots", "Look directly above clustered frogeye leaf spots for mummified apples or dead bark cankers."),
            ("Step 2: Prune Dead Wood & Mummies", "When dry, prune out dead twigs, fire-blight strikes, and mummified fruit; burn or haul off-site."),
            ("Step 3: Disinfect Pruning Shears", "Sanitize loppers and saws between cuts on cankered limbs."),
            ("Step 4: Avoid Bark Injury", "Protect trunks from mower or winter damage that creates canker entry points."),
        ],
        recommended_options=[
            "Orchard sanitation—removing all mummified apples and dead wood—is the single most effective long-term control.",
            "Consult local extension on protective fungicide timing from tight cluster through summer cover sprays where pressure is high.",
        ],
        organic_biological_options=[
            "Thorough dormant removal of mummies, dead limbs, and fire-blight strikes reduces spore load dramatically without chemicals.",
            "Approved copper/sulfur programs per extension label may assist during early wet periods.",
        ],
        chemical_guidance="Fungicides alone cannot cure bark cankers; combine physical canker/mummy removal with local extension-recommended protectants per label.",
        irrigation_management="Keep irrigation beneath the canopy and avoid splashing lower branches.",
        soil_and_nutrient_management="Maintain tree vigor with balanced fertility and moisture so bark resists opportunistic canker invasion.",
        crop_recovery_and_monitoring="Once mummies and dead twigs are removed, new leaves emerge clean; monitor for late-season fruit calyx rot.",
        when_to_consult_expert="Consult an orchard specialist if expanding sunken cankers girdle scaffold limbs or fruit rot exceeds 5%.",
        prevention_measures={
            "plant_spacing": "Prune canopies for sunlight and quick drying.",
            "crop_rotation": "Remove dead hardwood brush piles near orchard borders (hosts Botryosphaeria).",
            "watering_practices": "Under-canopy morning drip irrigation.",
            "regular_inspection": "Inspect trees during dormant pruning and after spring hail or storms.",
            "field_sanitation": "Remove all mummies, prunings, and fire-blight-killed twigs from the orchard.",
            "balanced_fertilization": "Avoid late-season nitrogen that increases winter bark injury.",
            "resistant_varieties": "Check cultivar susceptibility to winter injury and fruit rot.",
        },
        timeline=[
            ("Day 1: Locate & Remove Inoculum", "Check above frogeye spots for mummies/dead twigs and prune them out when dry."),
            ("Days 2–3: Sanitation & Advisory", "Dispose of pruned wood away from the orchard and review extension cover-spray guidance."),
            ("Day 7: Canopy Check", "Inspect new leaves and fruit calyx ends for fresh purple specks."),
            ("Day 14: Orchard Review", "Verify no new canker dieback or secondary frogeye defoliation is advancing."),
        ],
    ))

    records.append(make_disease_record(
        class_label="Apple Cedar Apple Rust",
        crop="Apple",
        condition="Cedar Apple Rust",
        disease_name="Cedar Apple Rust",
        scientific_name="Gymnosporangium juniperi-virginianae",
        disease_category="Fungal (Heteroecious Rust)",
        pathogen="Gymnosporangium juniperi-virginianae",
        summary="Cedar Apple Rust is a striking fungal rust that cycles between eastern red cedar / juniper trees and apple or crabapple hosts, causing bright yellow-orange leaf spots.",
        cause="Requires two hosts: overwinters as woody galls on Juniperus/cedar trees, which extrude gelatinous orange spore horns in spring rain and blow onto apple leaves.",
        favorable_conditions="Spring rains at 13–24 °C coinciding with apple pink-bud through petal-fall stages and nearby juniper hosts.",
        symptoms=[
            "Bright yellow to glowing orange-red circular spots on upper leaf surfaces, often with tiny black dots (pycnia).",
            "Raised pale-yellow to cream cup-like fungal tubes (aecia) on leaf undersides later in summer.",
            "Similar orange-yellow spots on apple blossom ends causing deformed fruit.",
        ],
        production_impact="Heavy spotting causes premature mid-summer defoliation, reduced tree vigor, and blemished, unmarketable fruit.",
        immediate_steps=[
            ("Step 1: Check Nearby Junipers/Cedars", "Look within 100–500 m for red cedar or juniper trees bearing woody galls."),
            ("Step 2: Prune Cedar Galls (If Safe)", "In winter/early spring before orange spore horns swell, prune woody galls from ornamental junipers."),
            ("Step 3: Note Apple Growth Stage", "Record whether infection hit young fruit or only older leaves (rust does NOT spread apple-to-apple)."),
            ("Step 4: Consult Orchard Extension", "Ask local extension whether protective sprays are warranted next spring from pink-bud to 2 weeks post-petal fall."),
        ],
        recommended_options=[
            "Because Cedar Apple Rust cannot spread from one apple leaf to another, mid-summer fungicides after spots appear are usually unnecessary—focus on next spring's bloom window.",
            "Remove nearby wild eastern red cedar hosts where feasible, or plant rust-resistant apple cultivars.",
        ],
        organic_biological_options=[
            "Physically removing galls from nearby ornamental junipers in late winter cuts local spore pressure.",
            "Approved sulfur sprays during spring gelatinous-gall discharge (strictly per label and temperature limits) provide partial protection.",
        ],
        chemical_guidance="Consult extension on FRAC 3/7/11 protectants timed specifically during spring cedar-gall spore release; note copper is generally ineffective against cedar rusts.",
        irrigation_management="Under-canopy drip irrigation avoids prolonged foliage wetness.",
        soil_and_nutrient_management="Maintain balanced nutrition and moisture to help trees tolerate partial foliar spotting without early drop.",
        crop_recovery_and_monitoring="Existing orange spots persist through the season, but apple trees will not re-infect themselves from these spots in summer.",
        when_to_consult_expert="Consult an extension horticulturist if fruit infection is occurring or severe defoliation recurs annually.",
        prevention_measures={
            "plant_spacing": "Maintain open canopies for rapid leaf drying.",
            "crop_rotation": "Separate apple plantings from Juniperus virginiana / red cedar windbreaks where practical.",
            "watering_practices": "Under-tree irrigation.",
            "regular_inspection": "Check nearby junipers in early spring for swollen orange gelatinous telial horns.",
            "field_sanitation": "Prune winter cedar galls before spring rains.",
            "balanced_fertilization": "Balanced orchard fertility to sustain healthy foliage.",
            "resistant_varieties": "Plant rust-resistant apple cultivars (e.g., Liberty, Redfree, William's Pride).",
        },
        timeline=[
            ("Day 1: Confirm & Survey", "Verify bright orange upper spots/underside cups and note nearby juniper hosts."),
            ("Days 2–3: Foliage Care", "Maintain tree hydration and nutrition; do not apply redundant mid-summer rust sprays."),
            ("Day 7: Fruit & Drop Check", "Check developing apples for calyx-end rust lesions."),
            ("Day 14: Seasonal Plan", "Log block location for targeted juniper gall removal and spring pink-bud protection."),
        ],
    ))

    # --- GRAPE (4) ---
    records.append(make_healthy_record(
        class_label="Grape Healthy",
        crop="Grape",
        scientific_name="Vitis vinifera / Vitis labrusca (Healthy)",
        summary="The analyzed grapevine leaf is clean, uniformly green, and free of Black Rot reddish-brown spots, Esca tiger-striping, or angular Leaf Blight lesions.",
        symptoms=[
            "Uniformly green palmate leaf blade with crisp margins.",
            "No circular tan Black Rot spots, interveinal Esca scorching, or irregular dark Leaf Blight patches.",
        ],
        production_impact="Healthy grape leaves synthesize the sugars and phenolic compounds essential for uniform cluster ripening and winter cane hardiness.",
        maintenance_tips=[
            "Trellis and tuck shoots vertically to maintain an airy, sun-exposed fruiting zone.",
            "Perform selective basal leaf pulling around clusters after berry set for airflow.",
            "Remove vineyard mummies and diseased canes during winter pruning.",
        ],
        prevention_tips=[
            "Scout leaves and young berries weekly from 10 cm shoot growth through veraison.",
            "Irrigate via drip lines at the vine base rather than overhead sprinklers.",
            "Prune during dry weather and protect large pruning wounds on mature cordons.",
        ],
        water_nutrient_tips=[
            "Provide regulated deficit drip irrigation appropriate for berry development stage.",
            "Monitor potassium, magnesium, and boron via petiole testing to avoid physiological leaf discoloration.",
        ],
        prevention_measures={
            "plant_spacing": "Space vines and rows per trellis system (e.g., VSP) for rapid dew evaporation.",
            "crop_rotation": "Not applicable to perennial vineyards; manage inter-row cover crops.",
            "watering_practices": "Drip irrigation beneath the vine row.",
            "regular_inspection": "Scout foliage and clusters weekly through summer.",
            "field_sanitation": "Drop and remove mummified clusters and pruned canes from the vine row.",
            "balanced_fertilization": "Petiole-guided fertilization to avoid overly dense, shaded canopies.",
            "resistant_varieties": "Choose regionally adapted rootstocks and disease-tolerant varieties.",
        },
        timeline=[
            ("Day 1: Baseline Check", "Confirm leaves in the fruiting zone and upper canopy look uniformly healthy."),
            ("Days 2–3: Canopy Airflow", "Check shoot positioning and morning drip irrigation."),
            ("Day 7: Weekly Scouting", "Re-inspect leaves and clusters after rain or humid nights."),
            ("Day 14: Vineyard Review", "Assess shoot vigor, cluster exposure, and petiole nutrition."),
        ],
    ))

    records.append(make_disease_record(
        class_label="Grape Black Rot",
        crop="Grape",
        condition="Black Rot",
        disease_name="Grape Black Rot",
        scientific_name="Guignardia bidwellii (Phyllosticta ampelicida)",
        disease_category="Fungal",
        pathogen="Guignardia bidwellii",
        summary="Grape Black Rot is a destructive fungal disease of grapevines that produces tan leaf spots with dark borders and black pimple-like dots, turning berries into shriveled black mummies.",
        cause="Overwinters in mummified berries on the vine or vineyard floor and in cane lesions; spring rains trigger ascospore and conidia splash onto young shoots and berries.",
        favorable_conditions="Warm, humid weather (20–32 °C) with 6+ hours of leaf or berry wetness.",
        symptoms=[
            "Reddish-brown to tan circular leaf spots bounded by a narrow dark brown/black margin.",
            "Tiny black pinhead-sized fruiting bodies (pycnidia) arranged in a ring inside older leaf spots.",
            "Soft tan spots on green berries that rapidly shrivel into hard, raisin-like black mummies.",
        ],
        production_impact="Uncontrolled Black Rot can destroy 50–100% of grape clusters in humid climates before berries reach veraison.",
        immediate_steps=[
            ("Step 1: Inspect Berries & Shoots", "Check green clusters and shoot petioles for sunken dark lesions."),
            ("Step 2: Remove Mummies & Badly Spotted Leaves", "Strip and remove mummified berries from trellises and bag heavily infected leaves when dry."),
            ("Step 3: Open the Fruiting Zone", "Tuck stray shoots and lightly remove shading basal leaves for faster drying."),
            ("Step 4: Consult Vineyard Extension", "Seek immediate local advisory if berries are pre-veraison (the highest-risk window)."),
        ],
        recommended_options=[
            "Strict sanitation of all mummified berries on vines and ground before spring bud break is essential.",
            "Consult viticulture extension for protectant spray programs spanning pre-bloom through 4–6 weeks post-bloom (berries become resistant once sugar rises after veraison).",
        ],
        organic_biological_options=[
            "Mummy removal plus canopy leaf-pulling around clusters markedly lowers humidity and spore load.",
            "Approved copper or sulfur programs used carefully per label (note: copper/sulfur phytotoxicity risk varies by grape cultivar—especially Vitis labrusca/hybrids).",
        ],
        chemical_guidance="Consult local extension on cultivar-safe protectant fungicides and strictly follow FRAC rotation and pre-harvest intervals.",
        irrigation_management="Use drip irrigation only; keep vineyard floor weeds mowed low to speed morning drying.",
        soil_and_nutrient_management="Avoid excess nitrogen that creates dense, slow-drying leaf layers over clusters.",
        crop_recovery_and_monitoring="Berries remain susceptible from bloom until 4–6 weeks post-bloom; protecting this window saves the crop.",
        when_to_consult_expert="Consult a viticulture specialist immediately if berry lesions appear between bloom and pea-sized berry stage.",
        prevention_measures={
            "plant_spacing": "VSP shoot positioning and cluster-zone leaf thinning.",
            "crop_rotation": "Remove abandoned wild Vitis vines near vineyard borders.",
            "watering_practices": "Root-zone drip irrigation; eliminate wet weeds under trellises.",
            "regular_inspection": "Scout from 5-leaf shoot stage through veraison.",
            "field_sanitation": "Remove every mummified cluster during dormant pruning and cultivate/mulch floor mummies.",
            "balanced_fertilization": "Balanced vine nutrition avoiding excessive vigor.",
            "resistant_varieties": "Select less susceptible cultivars in high-rainfall regions.",
        },
        timeline=[
            ("Day 1: Immediate Action", "Inspect clusters, remove visible mummies, and improve fruiting-zone airflow when dry."),
            ("Days 2–3: Protection Review", "Verify cultivar-safe extension protectant guidance if berries are pre-veraison."),
            ("Day 7: Berry Check", "Inspect green berries and upper leaves for fresh tan-dark lesions."),
            ("Day 14: Vineyard Review", "Confirm disease progression has halted on newly formed shoots and clusters."),
        ],
    ))

    records.append(make_disease_record(
        class_label="Grape Esca",
        crop="Grape",
        condition="Esca (Black Measles)",
        disease_name="Grape Esca (Black Measles Trunk Disease)",
        scientific_name="Phaeomoniella chlamydospora / Phaeoacremonium spp. / Fomitiporia spp.",
        disease_category="Fungal Trunk Disease Complex",
        pathogen="Wood-colonizing vascular fungi (Phaeomoniella, Phaeoacremonium, Fomitiporia)",
        summary="Esca (Black Measles) is a chronic fungal trunk disease complex where vascular pathogens inside woody trunks release toxins that cause 'tiger-stripe' leaf scorching and spotted berries.",
        cause="Fungi enter through large pruning wounds, colonize older wood/cordons, block xylem vessels, and produce phytotoxins transported upward during warm summer stress.",
        favorable_conditions="Mature vineyards (>7 years), unsealed large pruning cuts made before rain, and hot summer water stress following wet springs.",
        symptoms=[
            "Distinctive 'tiger-stripe' pattern on leaves: yellow (white cultivars) or reddish-purple (red cultivars) bands between green veins that turn necrotic.",
            "Small dark purplish-brown spots ('measles') scattered on berry skins.",
            "Sudden summer collapse ('apoplexy') of whole shoots or vines in severe chronic cases.",
        ],
        production_impact="Reduces berry quality, shrivels fruit, and causes progressive cordon death and vine loss over multiple seasons.",
        immediate_steps=[
            ("Step 1: Tag Affected Vines", "Mark vines showing tiger-stripe leaves or berry measles for winter trunk inspection."),
            ("Step 2: Verify Irrigation & Stress Relief", "Ensure steady drip irrigation during hot spells so damaged xylem does not trigger sudden apoplexy."),
            ("Step 3: Do NOT Spray Foliar Fungicides for Esca", "Foliar sprays cannot reach fungi inside the woody trunk."),
            ("Step 4: Plan Dry-Weather Remedial Pruning", "Schedule trunk-renewal or surgical dead-wood removal during dry late winter."),
        ],
        recommended_options=[
            "Foliar fungicides are ineffective against internal wood pathogens; management relies on pruning-wound protection and trunk renewal.",
            "Retrain a healthy basal sucker from below the infected trunk zone and remove dead cordons.",
            "Prune late in dormancy during dry weather and protect large (>2 cm) cuts with extension-approved wound sealants or Trichoderma biocontrol pastes.",
        ],
        organic_biological_options=[
            "Applying registered Trichoderma atroviride / T. asperellum pruning-wound biological protectants immediately after pruning helps block spore colonization.",
            "Double-pruning (pre-pruning high in winter, final dry pruning near bud-swell) reduces wound infection.",
        ],
        chemical_guidance="No curative foliar spray exists for internal Esca fungi; consult viticulture extension on approved pruning-wound protectant pastes.",
        irrigation_management="Maintain steady drip moisture in midsummer to minimize acute vine collapse (apoplexy).",
        soil_and_nutrient_management="Avoid waterlogging or severe drought; balanced potassium and magnesium prevent misdiagnosis with nutrient deficiencies.",
        crop_recovery_and_monitoring="Symptoms can fluctuate year to year; tagged vines should be evaluated for trunk renewal during winter dormancy.",
        when_to_consult_expert="Consult a viticulture pathologist before removing mature cordons or starting trunk-surgery / Trichoderma wound protocols.",
        prevention_measures={
            "plant_spacing": "Maintain healthy vine balance and avoid mechanical trunk bruising.",
            "crop_rotation": "Remove dead/uprooted woody vine trunks from vineyard piles.",
            "watering_practices": "Consistent drip irrigation avoiding summer drought spikes.",
            "regular_inspection": "Map tiger-stripe vines in mid-to-late summer for winter pruning decisions.",
            "field_sanitation": "Sterilize pruning tools between infected and healthy vines and burn/remove dead trunks.",
            "balanced_fertilization": "Balanced vine nutrition without extreme vigor swings.",
            "resistant_varieties": "Use certified nursery vines screened for trunk pathogens.",
        },
        timeline=[
            ("Day 1: Tag & Hydrate", "Tag symptomatic vines, verify steady drip water, and avoid unnecessary foliar sprays."),
            ("Days 2–3: Cluster & Shoot Check", "Inspect berries for measles spotting and check if shoots are wilting."),
            ("Day 7: Monitor Stability", "Check tagged vines for any signs of rapid apoplexy wilting."),
            ("Day 14: Winter Renewal Plan", "Record vine IDs for dry late-winter trunk renewal and wound protection."),
        ],
        limitations="Esca originates inside woody trunks and cordons; a leaf photo shows secondary tiger-stripe symptoms, while definitive confirmation requires cross-sectioning woody spurs for dark vascular streaking or white spongy rot.",
    ))

    records.append(make_disease_record(
        class_label="Grape Leaf Blight",
        crop="Grape",
        condition="Leaf Blight (Isariopsis Leaf Spot)",
        disease_name="Grape Leaf Blight (Isariopsis Leaf Spot)",
        scientific_name="Pseudocercospora vitis (Isariopsis clavispora)",
        disease_category="Fungal",
        pathogen="Pseudocercospora vitis",
        summary="Grape Leaf Blight is a late-season fungal foliar disease causing irregular dark brown to reddish-black necrotic patches that can lead to premature defoliation.",
        cause="Overwinters in fallen infected grape leaves on the vineyard floor; warm, humid late-summer weather promotes spore dispersal to lower and mid-canopy leaves.",
        favorable_conditions="Warm temperatures (25–30 °C), high humidity, prolonged dew, and dense un-thinned canopies.",
        symptoms=[
            "Irregular dull dark-brown to black spots scattered across mature leaves, often lacking crisp target rings.",
            "Lesions coalesce into large necrotic blotches with yellow margins.",
            "Premature defoliation starting from older basal leaves in late summer.",
        ],
        production_impact="Early defoliation reduces late sugar accumulation in fruit and impairs carbohydrate storage needed for winter bud survival.",
        immediate_steps=[
            ("Step 1: Assess Canopy Density", "Check lower shaded leaves for spreading dark blotches."),
            ("Step 2: Remove Heavily Infected Lower Leaves", "Strip badly blighted basal leaves when dry and dispose off-row."),
            ("Step 3: Improve Airflow", "Tuck overgrown shoots and mow tall inter-row weeds."),
            ("Step 4: Switch Off Overhead Moisture", "Ensure only under-vine drip irrigation is used."),
        ],
        recommended_options=[
            "Practice thorough autumn leaf sanitation on the vineyard floor.",
            "Keep canopies open via shoot positioning and selective leaf thinning.",
            "Consult local viticulture extension on late-season protectants only if early defoliation threatens ripening or wood maturity.",
        ],
        organic_biological_options=[
            "Vineyard-floor leaf mulching/removal and canopy aeration markedly reduce late-season spore pressure.",
            "Approved copper protectants per local extension label and pre-harvest interval.",
        ],
        chemical_guidance="Strictly observe pre-harvest intervals (PHI) if berries are nearing harvest; consult local extension before spraying.",
        irrigation_management="Drip irrigation in the morning; avoid excessive late-season irrigation that maintains canopy humidity.",
        soil_and_nutrient_management="Maintain balanced potassium to support leaf durability and cane lignification.",
        crop_recovery_and_monitoring="Protect remaining upper mid-canopy leaves so fruit finishes ripening and buds harden cleanly.",
        when_to_consult_expert="Consult an extension viticulturist if defoliation reaches the upper canopy well before harvest.",
        prevention_measures={
            "plant_spacing": "Good shoot spacing and vertical trellising.",
            "crop_rotation": "Maintain clean vineyard floor cover.",
            "watering_practices": "Under-vine drip irrigation.",
            "regular_inspection": "Scout basal and mid-canopy foliage from mid-summer onward.",
            "field_sanitation": "Collect or shred fallen leaves after leaf fall.",
            "balanced_fertilization": "Balanced K and moderate N fertility.",
            "resistant_varieties": "Check regional cultivar susceptibility.",
        },
        timeline=[
            ("Day 1: Immediate Action", "Remove severely blighted basal leaves when dry and tuck dense shoots."),
            ("Days 2–3: Canopy & PHI Check", "Ensure drip-only watering and check extension advice if pre-harvest."),
            ("Day 7: Mid-Canopy Check", "Verify lesions are not spreading rapidly into upper ripening leaves."),
            ("Day 14: Post-Season Prep", "Plan autumn fallen-leaf sanitation to break next year's cycle."),
        ],
    ))

    # --- BANANA (2) ---
    records.append(make_healthy_record(
        class_label="Banana Healthy",
        crop="Banana",
        scientific_name="Musa spp. (Healthy)",
        summary="The analyzed banana leaf is lush green without Yellow or Black Sigatoka streaks, necrotic margins, or premature leaf collapse.",
        symptoms=[
            "Broad, intact green leaf blade free of reddish-brown dashes or yellow-bordered necrotic streaks.",
            "Healthy upright functional leaves supporting bunch filling.",
        ],
        production_impact="Maintaining at least 8–10 healthy functional leaves at flowering is critical for full banana bunch weight and uniform ripening.",
        maintenance_tips=[
            "Practice timely de-suckering to leave one main follower sucker per mat.",
            "Trim naturally senescing dry bottom leaves cleanly.",
            "Ensure field drainage trenches stay clear during monsoon rains.",
        ],
        prevention_tips=[
            "Inspect young emerging leaves (leaf #1 to #4) weekly for early pale streaks.",
            "Remove heavily spotted lower leaves early (de-leafing) to cut airborne Sigatoka spores.",
            "Avoid waterlogging around banana mats.",
        ],
        water_nutrient_tips=[
            "Provide steady drip/basin irrigation and high potassium plus balanced nitrogen.",
            "Apply organic mulch around mats to preserve soil moisture and root health.",
        ],
        prevention_measures={
            "plant_spacing": "Maintain recommended pit spacing (e.g., 1.8 x 1.8 m or 2 x 2 m) for wind movement.",
            "crop_rotation": "Rotate banana blocks after 2–3 ratoon cycles with legumes or green manure.",
            "watering_practices": "Use drip or furrow irrigation and ensure rapid monsoon drainage.",
            "regular_inspection": "Scout the youngest unfurled leaves weekly during rainy seasons.",
            "field_sanitation": "Carry out regular de-leafing of old/diseased foliage and keep mats weed-free.",
            "balanced_fertilization": "Apply potassium-rich balanced nutrition via split doses or fertigation.",
            "resistant_varieties": "Use tissue-culture disease-free plantlets and tolerant cultivars where available.",
        },
        timeline=[
            ("Day 1: Baseline Check", "Count functional green leaves per plant (aim for 10+ pre-flowering)."),
            ("Days 2–3: Drainage & Mat Care", "Check drip emitters, de-suckering, and drainage channels."),
            ("Day 7: Young Leaf Scouting", "Inspect leaves #2–#4 for tiny yellow or rust-brown dashes."),
            ("Day 14: Plantation Review", "Monitor bunch development, weed control, and K nutrition."),
        ],
    ))

    records.append(make_disease_record(
        class_label="Banana Sigatoka",
        crop="Banana",
        condition="Sigatoka Leaf Spot Complex",
        disease_name="Banana Sigatoka Leaf Spot (Black / Yellow Sigatoka)",
        scientific_name="Pseudocercospora fijiensis / Pseudocercospora musae",
        disease_category="Fungal (Consolidated Sigatoka Complex)",
        pathogen="Pseudocercospora fijiensis (Black) / P. musae (Yellow)",
        summary="Sigatoka is the most destructive foliar fungal complex of banana, producing narrow yellow or reddish-brown streaks parallel to leaf veins that coalesce into large black necrotic patches.",
        cause="Airborne ascospores and rain-splashed conidia infect young unfurling banana leaves during warm, rainy, humid weather.",
        favorable_conditions="Warm tropical temperatures (25–30 °C), frequent rain, morning dew, high planting density, and poor field drainage.",
        symptoms=[
            "Small pale yellow streaks (Yellow Sigatoka) or reddish-brown dashes (Black Sigatoka) running parallel to leaf veins.",
            "Streaks elongate and merge into dark brown to black water-soaked necrotic blotches with bright yellow halos.",
            "Rapid drying and collapse of entire leaves, leaving few functional leaves at bunch filling.",
        ],
        production_impact="Loss of functional leaves reduces bunch weight by 20–50% and causes premature, uneven fruit ripening in transit.",
        immediate_steps=[
            ("Step 1: Perform Surgical De-Leafing", "Cut away only the heavily necrotic leaf portions (or entire dead leaves) when dry and place face-down between rows or remove."),
            ("Step 2: Clear Drainage & Weeds", "Open blocked drainage channels to lower plantation humidity."),
            ("Step 3: De-Sucker Overcrowded Mats", "Remove excess suckers so air moves freely through the canopy."),
            ("Step 4: Count Functional Leaves", "Check youngest leaf spotted (YLS) score and consult local horticulture extension."),
        ],
        recommended_options=[
            "Weekly surgical de-leafing (removing necrotic tissue before perithecia mature) is the foundation of Sigatoka management.",
            "Improve plantation drainage and remove weeds and excess suckers.",
            "Consult ICAR-NRCB or local horticulture extension on approved protectant/systemic fungicide + horticultural mineral oil rotations where YLS drops rapidly.",
        ],
        organic_biological_options=[
            "Consistent de-leafing, wider spacing, drainage, and balanced potassium fertilization substantially slow epidemic buildup.",
            "Approved mineral/paraffinic spray oils or Bacillus-based biofungicides per local extension advisories.",
        ],
        chemical_guidance="Sigatoka fungi rapidly evolve resistance to FRAC 11 and FRAC 3 fungicides; strictly follow extension-guided multi-site rotations and label intervals.",
        irrigation_management="Prefer drip irrigation; avoid overhead watering and stagnant standing water.",
        soil_and_nutrient_management="Maintain high potassium and adequate zinc/magnesium so leaves stay resilient.",
        crop_recovery_and_monitoring="Track the Youngest Leaf Spotted (YLS) weekly; preserving at least 6–8 clean leaves through bunch maturity prevents premature ripening.",
        when_to_consult_expert="Consult a banana specialist if symptoms appear on leaf #3 or #4 (young upper leaves) before bunch emergence.",
        prevention_measures={
            "plant_spacing": "Avoid overly dense planting; maintain clear row corridors.",
            "crop_rotation": "Replant with certified tissue-culture plantlets on rested blocks.",
            "watering_practices": "Drip irrigation and well-maintained storm drainage.",
            "regular_inspection": "Record Youngest Leaf Spotted weekly across sample mats.",
            "field_sanitation": "Regularly prune and invert/remove necrotic leaf tissue; eliminate old abandoned mats.",
            "balanced_fertilization": "Split potassium + organic compost applications.",
            "resistant_varieties": "Consider FHIA or locally recommended Sigatoka-tolerant banana cultivars.",
        },
        timeline=[
            ("Day 1: De-Leaf & Drain", "Prune necrotic leaf sections cleanly, clear weeds, and check field drains."),
            ("Days 2–3: Extension Consult", "Record Youngest Leaf Spotted and consult extension if young upper leaves show streaks."),
            ("Day 7: Young Leaf Check", "Inspect newly unfurled cigar/top leaves for fresh pale dashes."),
            ("Day 14: Bunch & Canopy Review", "Verify count of clean functional leaves remains adequate for bunch filling."),
        ],
        limitations="Macroscopic smartphone RGB leaf images cannot reliably distinguish Black Sigatoka (P. fijiensis) from Yellow Sigatoka (P. musae) without microscopic conidiophore inspection; both are consolidated under Banana Sigatoka.",
    ))

    return {r["class_label"]: r for r in records}
