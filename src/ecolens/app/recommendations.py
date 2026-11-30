"""Intelligent Recycling Recommendation Assistant for EcoLens AI.

Provides comprehensive, rule-based recycling and disposal guidance across the
canonical 9-class RealWaste taxonomy. Includes preparation actions, contamination
warnings, bin color mappings, and environmental impact summaries.
"""

from typing import Any, Dict, List, Optional


CANONICAL_CLASSES: List[str] = [
    "Cardboard",
    "Food Organics",
    "Glass",
    "Metal",
    "Miscellaneous Trash",
    "Paper",
    "Plastic",
    "Textile Trash",
    "Vegetation",
]

DEFAULT_DISCLAIMER: str = (
    "Recycling capabilities, bin color codings, and contamination thresholds vary "
    "by municipality, council, and regional processing facility. Always cross-reference "
    "with your local waste authority guidelines."
)

RECYCLING_KNOWLEDGE_BASE: Dict[str, Dict[str, Any]] = {
    "Cardboard": {
        "bin": "Yellow / Commingled Recycling (or Dedicated Blue Paper & Cardboard)",
        "recyclable": True,
        "category": "Dry Recyclable Pulp",
        "description": "Corrugated cardboard boxes, shipping packages, cereal boxes, and dry packaging cartons.",
        "preparation_steps": [
            "Flatten and break down boxes to conserve bin space and prevent conveyor jams.",
            "Remove excessive adhesive packing tape, polystyrene inserts, and plastic bubble wrap.",
            "Ensure the cardboard is completely dry and free of heavy food grease.",
        ],
        "contamination_warnings": [
            "Do NOT place grease-soaked pizza boxes or oil-stained cardboard in paper recycling (tear off and compost or bin greasy parts).",
            "Waxed or plastic-laminated cardboard (e.g., waterproof frozen food boxes) may belong in general trash.",
        ],
        "environmental_impact": (
            "Recycling one ton of corrugated cardboard saves approximately 17 trees, 7,000 gallons of water, "
            "and 4,000 kWh of electricity compared to virgin paper manufacturing."
        ),
        "symbol": "📦",
    },
    "Food Organics": {
        "bin": "Green Organics / FOGO (Food Organics and Garden Organics) or Home Compost",
        "recyclable": True,
        "category": "Organic Compostable Matter",
        "description": "Raw and cooked food scraps, vegetable peels, fruit rinds, coffee grounds, eggshells, and plate waste.",
        "preparation_steps": [
            "Drain excess liquids before disposing to minimize odor and leachate formation.",
            "Remove all plastic packaging, rubber bands, produce stickers, and metal ties.",
            "Wrap in certified compostable kitchen caddy liners (AS 4736 / AS 5810 or equivalent) or plain newspaper if permitted.",
        ],
        "contamination_warnings": [
            "Never place conventional plastic bags, cling wrap, or Styrofoam in organics bins.",
            "Treated timber, animal feces, and large animal bones may not be accepted in all municipal compost systems.",
            "Model Notice: RealWaste Food Organics often exhibits visual overlap with vegetation. Verify item identity carefully.",
        ],
        "environmental_impact": (
            "Diverting organic waste from landfills prevents anaerobic decomposition into methane—a potent greenhouse gas "
            "28 times more warming than CO2. Composting enriches soil microbiome and locks carbon."
        ),
        "symbol": "🍎",
    },
    "Glass": {
        "bin": "Yellow / Commingled Recycling (or Dedicated Purple Glass Bin)",
        "recyclable": True,
        "category": "Inert Mineral Container",
        "description": "Clear, brown, and green beverage bottles, condiment jars, and food containers.",
        "preparation_steps": [
            "Empty all liquids and scrape out heavy food residues (a quick rinse is recommended).",
            "Remove metal caps and plastic lids (recycle them separately according to size guidelines).",
            "Paper labels can typically remain on jars; processing furnaces incinerate them cleanly.",
        ],
        "contamination_warnings": [
            "Do NOT include drinking glasses, Pyrex, ceramics, window glass, or light bulbs (these have higher melting points and ruin cullet batches).",
            "Keep unbroken where possible to protect manual sorting operators.",
        ],
        "environmental_impact": (
            "Glass is 100% infinitely recyclable without any loss in purity or structural quality. "
            "Using recycled cullet reduces furnace energy consumption by 2–3% for every 10% cullet added."
        ),
        "symbol": "🍾",
    },
    "Metal": {
        "bin": "Yellow / Commingled Recycling (or Scrap Metal Depot for Bulky Items)",
        "recyclable": True,
        "category": "Ferrous & Non-Ferrous Metals",
        "description": "Aluminum soda cans, tin/steel food cans, foil trays, and metal bottle crowns.",
        "preparation_steps": [
            "Empty and gently rinse food residue from cans.",
            "Scraps of aluminum foil should be baled or scrunched together into a fist-sized ball so optical sorters can capture them.",
            "Leave metal lids attached or place inside the rinsed can and lightly pinch the top shut.",
        ],
        "contamination_warnings": [
            "Do NOT place pressurized aerosol cans in recycling unless 100% empty.",
            "Never dispose of lithium-ion or household batteries in curbside recycling—they represent severe fire hazards. Use certified drop-off kiosks.",
            "Heavy scrap metal (engine parts, pipes, rebar) must go to a dedicated municipal scrap metal yard.",
        ],
        "environmental_impact": (
            "Recycling aluminum cans saves 95% of the energy needed to refine bauxite into primary aluminum. "
            "A single recycled aluminum can saves enough electricity to power a TV for nearly 3 hours."
        ),
        "symbol": "🥫",
    },
    "Miscellaneous Trash": {
        "bin": "Red / General Residual Waste (Landfill)",
        "recyclable": False,
        "category": "Non-Recyclable Residual Waste",
        "description": "Composite packaging, soiled items, multi-material blends, diapers, vacuum dust, and non-recyclable polymers.",
        "preparation_steps": [
            "Ensure the item cannot be repaired, donated, or sorted into specialized stewardship programs.",
            "Bag securely before placing into the general waste bin to prevent litter dispersal and windblown pollution.",
            "Do not allow heavy liquids or hazardous chemicals into domestic bins.",
        ],
        "contamination_warnings": [
            "Never place hazardous chemicals, paint, engine oil, or e-waste in general trash.",
            "Avoid placing recyclable cardboard or clean bottles in this bin whenever clean separation is feasible.",
        ],
        "environmental_impact": (
            "Residual waste sent to sanitary landfill generates long-term leachate and landfill gas. "
            "Responsible source-separation minimizes municipal tipping fees and environmental burdens."
        ),
        "symbol": "🗑️",
    },
    "Paper": {
        "bin": "Yellow / Commingled Recycling (or Dedicated Blue Paper Bin)",
        "recyclable": True,
        "category": "Clean Cellulose Fiber",
        "description": "Office paper, notebook sheets, newspapers, magazines, junk mail, envelopes, and paper brochures.",
        "preparation_steps": [
            "Keep dry and clean; moisture severely degrades paper fiber strength.",
            "Plastic address windows on envelopes and small staples are acceptable (removed during pulping).",
            "Shredded paper should be placed in a paper bag or checked against council rules, as loose shredded paper slips through sorting screens.",
        ],
        "contamination_warnings": [
            "Thermal receipt paper containing BPA/BPS coating should be disposed of in general trash.",
            "Grease-stained napkins, paper towels, and tissue paper are not recyclable (compost if unbleached, or bin in trash).",
            "Foil-embossed or metallic gift wrap is non-recyclable.",
        ],
        "environmental_impact": (
            "Recycled paper produces 73% less air pollution than manufacturing paper from virgin pulpwood. "
            "Each cycle shortens fibers, allowing paper to be re-pulped 5 to 7 times before degradation."
        ),
        "symbol": "📄",
    },
    "Plastic": {
        "bin": "Yellow / Commingled Recycling (Rigid Plastics #1, #2, #5)",
        "recyclable": True,
        "category": "Rigid Polymer Containers",
        "description": "Rigid beverage bottles (PET #1), milk jugs & detergent containers (HDPE #2), and yogurt / takeaway tubs (PP #5).",
        "preparation_steps": [
            "Empty liquids and rinse out lingering sauces or oils.",
            "Reattach clean screw-on plastic lids to bottles (if approved locally) or recycle separately.",
            "Squash or flatten bottles to minimize bin volume and stop them from rolling off conveyers.",
        ],
        "contamination_warnings": [
            "Soft plastics (crinkly chip bags, plastic shopping bags, bubble wrap) must NOT enter yellow bins—they tangle in sorting facility machinery.",
            "Polystyrene / Styrofoam (#6) and mixed PVC packaging (#3) are generally excluded from curbside collections.",
            "Black plastic items are often invisible to near-infrared (NIR) sorting sensors and may be rejected.",
        ],
        "environmental_impact": (
            "Recycling one ton of plastic saves over 16 barrels of crude oil and roughly 5,774 kWh of electric power. "
            "Capturing plastics stops plastic fragmentation and microplastic leakage into marine ecosystems."
        ),
        "symbol": "🧴",
    },
    "Textile Trash": {
        "bin": "Charity Clothing Drop-Off / Textile Recycling Facility (or Red Bin if Unusable)",
        "recyclable": False,
        "category": "Fabrics & Apparel Waste",
        "description": "Worn-out clothing, rags, blankets, towels, footwear, and household fabrics.",
        "preparation_steps": [
            "Inspect condition: if wearable and clean, donate to a local registered charity or thrift organization.",
            "If torn, stained, or unwearable, look for dedicated commercial textile recycling bins (e.g., fast-fashion brand take-back programs).",
            "Cut unwearable 100% cotton garments into household cleaning rags for reuse.",
        ],
        "contamination_warnings": [
            "NEVER place textiles, clothes, or shoes into household curbside recycling bins—they wrap around machinery axles and shut down sorting plants.",
            "Heavily moldy, oil-soaked, or biological hazard textiles must be disposed of in general residual waste.",
        ],
        "environmental_impact": (
            "The textile sector produces 10% of global carbon emissions. Extending garment lifespan by just 9 months "
            "reduces carbon, water, and waste footprints by around 20–30% each."
        ),
        "symbol": "👕",
    },
    "Vegetation": {
        "bin": "Green Garden Organics / FOGO (or Home Mulching / Composting)",
        "recyclable": True,
        "category": "Lignocellulosic Garden Waste",
        "description": "Lawn clippings, trimmed hedge leaves, twigs, branches, dead flowers, weeds, and small foliage.",
        "preparation_steps": [
            "Trim branches and limbs to reasonable lengths (typically under 1 meter and 10 cm diameter).",
            "Place loosely into the green bin—never put garden waste inside plastic garbage bags.",
            "Consider backyard composting or chipping woody branches into natural garden mulch.",
        ],
        "contamination_warnings": [
            "Do NOT include treated, varnished, or painted building timber (contains toxic copper chrome arsenate or chemical binders).",
            "Exclude heavy soil, sod rolls, bricks, garden tools, and terracotta plant pots.",
            "Noxious declared weeds with active seed heads may need careful disposal according to agricultural rules.",
        ],
        "environmental_impact": (
            "Municipal green waste is processed into pasteurized commercial mulch and soil improvers for regional farmers, "
            "reducing soil erosion, conserving moisture, and decreasing synthetic fertilizer runoff."
        ),
        "symbol": "🌿",
    },
}


SUPPORTED_REGIONS: List[str] = ["India", "Australia", "USA", "EU"]

REGIONAL_SYSTEM_OVERVIEW: Dict[str, Dict[str, Any]] = {
    "India": {
        "overview": (
            "Under general Solid Waste Management (SWM) Rules, 2016 practices, Indian households typically "
            "segregate waste into three primary streams: (1) Wet Waste (biodegradable food scraps, garden waste), "
            "(2) Dry Waste (clean paper, cardboard, plastics, metals, glass, textiles), and "
            "(3) Domestic Hazardous Waste (sanitary waste, expired medicines, batteries, paint/chemical containers). "
            "Exact bin colors and collection schedules vary by Urban Local Body (ULB) / municipality."
        ),
        "reference": "Central Pollution Control Board (CPCB) / Ministry of Environment, Forest and Climate Change (MoEFCC) SWM Rules.",
        "class_streams": {
            "Cardboard": "Dry Waste (clean, flattened, dry) — Keep separate from wet kitchen waste.",
            "Food Organics": "Wet Waste (Biodegradable) — Suitable for municipal composting or home compost.",
            "Glass": "Dry Waste (rinse and wrap broken glass safely before handover).",
            "Metal": "Dry Waste (clean metal cans/scrap; aerosol/paint cans may be Domestic Hazardous).",
            "Miscellaneous Trash": "Residual / Non-Recyclable or Domestic Hazardous depending on item composition.",
            "Paper": "Dry Waste (clean & dry); food-soiled paper typically goes to Wet or Residual waste.",
            "Plastic": "Dry Waste (clean & dry); multi-layered/soiled sachets often go to residual collection unless local EPR accepts them.",
            "Textile Trash": "Dry Waste / Reuse Donation; soiled sanitary textiles belong in Domestic Hazardous / wrapped residual stream.",
            "Vegetation": "Wet Waste (Biodegradable / Garden Compostable).",
        },
    },
    "Australia": {
        "overview": (
            "Curbside sorting rules and bin configurations (such as commingled recycling, FOGO organics, "
            "separate glass bins, and general waste) vary significantly by state and local council. "
            "Do not assume universal bin colors across all councils."
        ),
        "reference": "Local Council Waste Guide & Australasian Recycling Label (arl.org.au).",
        "class_streams": {},
    },
    "USA": {
        "overview": (
            "Recycling acceptance in the United States is determined at the municipal or county level "
            "(MRF capability varies widely across cities—for example, glass or specific plastic resin codes "
            "are accepted in some jurisdictions and excluded in others)."
        ),
        "reference": "U.S. Environmental Protection Agency (epa.gov/recycle) & local municipal sanitation directory.",
        "class_streams": {},
    },
    "EU": {
        "overview": (
            "While the EU Waste Framework Directive establishes common recovery targets, household bin colors, "
            "separate collection streams (paper, glass, bio-waste, packaging), and deposit-return schemes "
            "differ by member state and municipality."
        ),
        "reference": "European Commission Waste Framework Directive & national/municipal sorting portal.",
        "class_streams": {},
    },
}


def get_recommendation(
    class_label: str,
    confidence: Optional[float] = None,
    region: str = "India",
    confidence_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Retrieve comprehensive recycling advice for a predicted class and region.

    Args:
        class_label: Predicted category string matching RealWaste taxonomy.
        confidence: Prediction probability in range [0.0, 1.0].
        region: Regional guidance context ('India', 'Australia', 'USA', or 'EU').
        confidence_threshold: Threshold below which a low-confidence warning is raised.

    Returns:
        Structured dictionary with guidance, warnings, preparation, regional context, and disclaimer.
    """
    normalized_label = class_label.strip()

    # Case-insensitive lookup matching canonical classes
    matched_key = None
    for key in RECYCLING_KNOWLEDGE_BASE:
        if key.lower() == normalized_label.lower():
            matched_key = key
            break

    if matched_key:
        record = RECYCLING_KNOWLEDGE_BASE[matched_key].copy()
    else:
        # Fallback for unexpected or out-of-distribution classes
        record = {
            "bin": "General Residual Waste / Local Sorting Center",
            "recyclable": False,
            "category": "Unclassified Material",
            "description": f"Item labeled '{class_label}' was not recognized in the canonical taxonomy.",
            "preparation_steps": [
                "Inspect the packaging for official recycling symbols (e.g., Mobius loop, Australasian Recycling Label, resin code).",
                "Consult municipal sorting schedules or local waste drop-off centers.",
            ],
            "contamination_warnings": [
                "When in doubt, avoid placing unknown composite objects in recycling bins to prevent batch contamination.",
            ],
            "environmental_impact": "Proper manual verification ensures non-recyclables do not degrade municipal recovery streams.",
            "symbol": "❓",
        }

    # Low-confidence caveat
    low_confidence_flag = False
    if confidence is not None and confidence < confidence_threshold:
        low_confidence_flag = True
        record["low_confidence_warning"] = (
            f"Caution: Model confidence is low ({confidence * 100:.1f}% < {confidence_threshold * 100:.0f}% threshold). "
            "Please visually verify the item's true composition before sorting."
        )

    # Class-specific limitation warnings
    if matched_key == "Food Organics":
        record["model_limitation_notice"] = (
            "Known Baseline Note: The original MobileNetV2 baseline had low recall (3.28%) on Food Organics "
            "due to visual overlap with vegetation and packaging in RealWaste. Always verify food/organic items."
        )

    # Regional context (never claiming universal municipal authority)
    selected_region = region if region in REGIONAL_SYSTEM_OVERVIEW else "India"
    reg_info = REGIONAL_SYSTEM_OVERVIEW[selected_region]
    regional_stream = reg_info["class_streams"].get(
        matched_key or "",
        f"Check local {selected_region} municipal sorting rules for '{matched_key or class_label}'.",
    )

    record["class_label"] = matched_key or class_label
    record["region"] = selected_region
    record["regional_stream"] = regional_stream
    record["regional_overview"] = reg_info["overview"]
    record["regional_reference"] = reg_info["reference"]
    record["disclaimer"] = DEFAULT_DISCLAIMER
    record["is_low_confidence"] = low_confidence_flag

    return record

