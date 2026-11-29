"""Selection rules, artifact vetos, and byproduct classification."""

from typing import Any, Dict, List, Tuple

from pipeline.features import FEATURE_NAMES

DIP_MIN_MAG = 0.50
DIP_MIN_SIGMA = 3.0
DEEP_DIP_MAG = 1.00
ENTROPY_MIN = 0.92
MAX_BAD_CORR_FRAC = 0.50
AGN_CLASSES = ("AGN", "QSO", "Blazar")


def evaluate_candidate(packed: Dict[str, Any]) -> Tuple[str, str, List[str]]:
    """Classify an analyzed ZTF object into:
      - ("CANDIDATE", track, tags)  -> Keep for Sunday weirdness scoring & triage
      - ("BYPRODUCT", kind, tags)   -> Save to bonus CSV dataset instead of discarding
      - ("REJECT", reason, [])      -> Bogus / broken reference / boring object

    Tracks:
      - "SHADOW"    : Recent apparent-magnitude drop below the band's own baseline
      - "BLINDSPOT" : Light-curve classifier genuinely confused (high entropy)
      - "HYBRID"    : Both
    """
    fx = {name: float(v) for name, v in zip(FEATURE_NAMES, packed["features"])}
    stamp_cls = str(packed.get("stamp_top_class", "UNKNOWN"))
    stamp_prob = float(packed.get("stamp_top_prob", 0.0))
    lc_cls = str(packed.get("lc_top_class", "UNKNOWN"))
    lc_prob = float(packed.get("lc_top_prob", 0.0))

    # 1. Hard quality vetos
    if fx["rb_median"] < 0.55:
        return "REJECT", "low_real_bogus", []
    if stamp_cls in ("bogus", "asteroid") and stamp_prob >= 0.70:
        return "REJECT", f"stamp_{stamp_cls}", []
    # Most epochs failed the reference correction: moving star or saturated/blended reference
    if float(packed.get("bad_corr_frac", 0.0)) > MAX_BAD_CORR_FRAC:
        return "REJECT", "bad_reference_correction", []

    # 2. Bonus byproduct datasets
    if lc_cls == "E" and lc_prob >= 0.80:
        return "BYPRODUCT", "eclipsing_binary", ["EB_BYPRODUCT"]
    if lc_cls in AGN_CLASSES and lc_prob >= 0.85 and fx["amp_mag"] >= 0.75:
        return "BYPRODUCT", "agn_flare", ["AGN_BYPRODUCT"]

    # 3. SHADOW: real drop against the band's own median baseline (quasars wander, they don't dip)
    shadow_tags: List[str] = []
    if lc_cls not in AGN_CLASSES and fx["dip_mag"] >= DIP_MIN_MAG and fx["dip_sigma"] >= DIP_MIN_SIGMA:
        shadow_tags.append("SHADOW_DIP")
        if fx["dip_mag"] >= DEEP_DIP_MAG:
            shadow_tags.append("DEEP_DIMMING")

    # 4. BLINDSPOT: light-curve classifier has no idea what this is
    blindspot_tags: List[str] = ["HIGH_ENTROPY"] if fx["lc_entropy"] >= ENTROPY_MIN else []

    if not shadow_tags and not blindspot_tags:
        return "REJECT", "no_dip_no_confusion", []
    if shadow_tags and blindspot_tags:
        return "CANDIDATE", "HYBRID", shadow_tags + blindspot_tags
    if shadow_tags:
        return "CANDIDATE", "SHADOW", shadow_tags
    return "CANDIDATE", "BLINDSPOT", blindspot_tags
