"""Rule context builders from batch_video_to_sft_train_ready_rag_input.py."""
from typing import Any, Dict, List, Tuple
import re
import numpy as np

def rule_source_label(source_basis: str) -> str:
    if not source_basis:
        return "external ergonomic/safety KG"
    text = " ".join(str(source_basis).split())
    labels = []
    for key in ["NIOSH", "CPWR", "OSHA", "HSE", "GB/T", "REBA", "RULA"]:
        if key.lower() in text.lower():
            labels.append(key)
    if labels:
        return "/".join(labels) + ": " + text[:180] + ("..." if len(text) > 180 else "")
    return text[:200] + ("..." if len(text) > 200 else "")

def safe_float(x, default=None):
    try:
        if x in [None, "N/A", "NA", "Unknown"]:
            return default
        return float(x)
    except Exception:
        return default

def controls_to_engineering_admin(controls: List[str]) -> Tuple[str, str]:
    eng_kw = ("raise", "lower", "move", "reposition", "use", "install", "provide", "clear", "store", "hoist", "cart", "trolley", "platform", "tool", "scaffold", "guard", "cover")
    admin_kw = ("plan", "rotate", "rotation", "pause", "training", "schedule", "inspect", "limit", "sequence", "team", "check")
    eng, adm = [], []
    for c in controls or []:
        low = c.lower()
        if any(k in low for k in admin_kw):
            adm.append(c)
        elif any(k in low for k in eng_kw):
            eng.append(c)
        else:
            eng.append(c)
    if not eng and controls:
        eng.append(controls[0])
    if not adm:
        adm.append("Plan the task sequence, reduce repeated exposure, and use worker rotation or short pauses if the task is prolonged.")
    return "; ".join(eng[:2]), "; ".join(adm[:2])

def _round_value(x: Any, ndigits: int = 2) -> Any:
    try:
        if isinstance(x, (int, np.integer)):
            return int(x)
        if isinstance(x, (float, np.floating)):
            return round(float(x), ndigits)
    except Exception:
        pass
    return x

def _get_joint_angles_from_results(results: Dict[str, Any]) -> Dict[str, Any]:
    """Extract only observed posture/joint measurements. No ergonomic scores."""
    reba = results.get("REBA", {}) or {}
    ja = reba.get("joint_angles", {}) or {}
    features = results.get("_posture_features", {}) or {}

    # Only observation-level posture information. No REBA/RULA/GB/NIOSH scores.
    out = {
        "neck_angle_deg": _round_value(ja.get("neck_angle", features.get("neck_angle"))),
        "trunk_angle_deg": _round_value(ja.get("trunk_angle", features.get("trunk_angle"))),
        "upper_arm_angle_deg": _round_value(ja.get("upper_arm_angle", features.get("upper_arm_angle"))),
        "lower_arm_angle_deg": _round_value(ja.get("lower_arm_angle", features.get("lower_arm_angle"))),
        "wrist_angle_deg": _round_value(ja.get("wrist_angle", features.get("wrist_angle"))),
        "leg_supported": features.get("leg_supported"),
        "neck_twist_observed": bool(features.get("is_neck_twisted", False)),
        "neck_side_bend_observed": bool(features.get("is_neck_side_bent", False)),
        "trunk_twist_observed": bool(features.get("is_trunk_twisted", False)),
        "trunk_side_bend_observed": bool(features.get("is_trunk_side_bent", False)),
        "shoulder_raised_observed": bool(features.get("shoulder_raised", False)),
        "upper_arm_abducted_observed": bool(features.get("upper_arm_abducted", False)),
        "rapid_or_unstable_movement_observed": bool(features.get("rapid_large_movement_or_unstable", False)),
    }
    return {k: v for k, v in out.items() if v is not None}

def _get_handling_measurements_from_results(results: Dict[str, Any]) -> Dict[str, Any]:
    """Observed/assumed handling and task-condition measurements. No LI/RWL/risk level.

    This block may include default or approximate values used later by the target label
    to calculate NIOSH/handling evidence, but it intentionally excludes calculated
    risk scores such as LI, RWL, REBA/RULA scores, or risk levels.
    """
    niosh = results.get("NIOSH", {}) or {}
    features = results.get("_posture_features", {}) or {}
    out = {
        "load_kg": _round_value(niosh.get("load_kg")),
        "H_cm": _round_value(niosh.get("H_cm")),
        "V_cm": _round_value(niosh.get("V_cm")),
        "D_cm": _round_value(niosh.get("D_cm")),
        "A_deg": _round_value(niosh.get("A_deg")),
        "arm_supported": features.get("is_arm_supported"),
        "wrist_bent_or_twisted": bool(features.get("wrist_bent_or_twisted", False)),
        "static_posture_over_1min_observed": bool(features.get("static_posture_over_1min", False)),
        "repetitive_actions_observed": bool(features.get("repetitive_actions", False)),
        "shock_or_rapid_force_observed": bool(features.get("shock_or_rapid_force", False)),
        "coupling_observation_code": features.get("coupling"),
    }
    # Remove only None. Keep False because it is a meaningful observation.
    return {k: v for k, v in out.items() if v is not None}

def _fmt_condition_value(name: str, value: Any) -> str:
    if value is None:
        return f"{name}=not provided"
    return f"{name}={_round_value(value)}"

def build_matched_scoring_rag_rules(results: Dict[str, Any], max_rules: int = 12) -> List[Dict[str, Any]]:
    """Build compact scoring-rule RAG snippets matched to observed measurements.

    These are rule snippets, not computed labels. They intentionally do NOT include
    final REBA/RULA/GB/NIOSH scores, final risk levels, or full scoring chains.

    Purpose for RAG-FT:
    observed measurements + scoring RAG snippets + intervention RAG snippets
    -> model outputs body-part scores, evidence chain, final risk, and recommendations.
    """
    obs = _get_joint_angles_from_results(results)
    handling = _get_handling_measurements_from_results(results)

    neck = safe_float(obs.get("neck_angle_deg"), None)
    trunk = safe_float(obs.get("trunk_angle_deg"), None)
    upper = safe_float(obs.get("upper_arm_angle_deg"), None)
    lower = safe_float(obs.get("lower_arm_angle_deg"), None)
    wrist = safe_float(obs.get("wrist_angle_deg"), None)

    load = safe_float(handling.get("load_kg"), None)
    h = safe_float(handling.get("H_cm"), None)
    v = safe_float(handling.get("V_cm"), None)
    d = safe_float(handling.get("D_cm"), None)
    a = safe_float(handling.get("A_deg"), None)

    rules: List[Dict[str, Any]] = []

    def add(standard: str, rule_type: str, body_part_or_metric: str, condition: str, score_rule: str,
            evidence: List[str], source: str):
        rules.append({
            "standard": standard,
            "rule_type": rule_type,
            "body_part_or_metric": body_part_or_metric,
            "condition": condition,
            "score_rule": score_rule,
            "matched_evidence": [str(x) for x in evidence if x not in [None, ""]],
            "source": source,
        })

    # ---------------- REBA / RULA posture scoring snippets ----------------
    if neck is not None:
        neck_flags = []
        if obs.get("neck_twist_observed"):
            neck_flags.append("neck_twist_observed=true")
        if obs.get("neck_side_bend_observed"):
            neck_flags.append("neck_side_bend_observed=true")
        add(
            "REBA",
            "posture_scoring_rule",
            "neck",
            "Use neck flexion/extension angle and add adjustment when neck twisting or side-bending is observed.",
            "REBA neck rule: 0–20° flexion is lower score; >20° flexion or extension increases the neck score; add adjustment for twisting/side-bending when observed.",
            [_fmt_condition_value("neck_angle_deg", neck)] + neck_flags,
            "REBA neck posture scoring rule",
        )
        add(
            "RULA",
            "posture_scoring_rule",
            "neck",
            "Use neck flexion angle and neck twist/side-bend observations.",
            "RULA neck rule: larger neck flexion increases neck score; twisting or side-bending should be considered as additional risk evidence.",
            [_fmt_condition_value("neck_angle_deg", neck)] + neck_flags,
            "RULA neck posture scoring rule",
        )

    if trunk is not None:
        trunk_flags = []
        if obs.get("trunk_twist_observed"):
            trunk_flags.append("trunk_twist_observed=true")
        if obs.get("trunk_side_bend_observed"):
            trunk_flags.append("trunk_side_bend_observed=true")
        add(
            "REBA",
            "posture_scoring_rule",
            "trunk",
            "Use trunk flexion angle and add adjustment when trunk twisting or side-bending is observed.",
            "REBA trunk rule: near-neutral trunk is lower score; >20° and especially >60° trunk flexion substantially increase trunk score; add adjustment for twisting/side-bending when observed.",
            [_fmt_condition_value("trunk_angle_deg", trunk)] + trunk_flags,
            "REBA trunk posture scoring rule",
        )
        add(
            "RULA",
            "posture_scoring_rule",
            "trunk",
            "Use trunk flexion angle and trunk support/twist observations.",
            "RULA trunk rule: larger trunk flexion increases trunk score; twisting/side-bending and unsupported trunk posture should increase concern.",
            [_fmt_condition_value("trunk_angle_deg", trunk)] + trunk_flags,
            "RULA trunk posture scoring rule",
        )
        add(
            "GB/T 14774-2023",
            "postural_load_rule",
            "trunk",
            "Use trunk flexion angle to classify postural load.",
            "GB/T trunk postural load rule: larger trunk flexion corresponds to higher postural load; deep flexion should be treated as high postural load evidence.",
            [_fmt_condition_value("trunk_angle_deg", trunk)],
            "GB/T 14774-2023 trunk postural load principle",
        )
        add(
            "OWAS",
            "posture_category_rule",
            "back/trunk",
            "Use back posture category from trunk bending/twisting evidence.",
            "OWAS back rule: straight back is lower category; bent and/or twisted back should be categorized as higher postural load and used as evidence for corrective action.",
            [_fmt_condition_value("trunk_angle_deg", trunk)] + trunk_flags,
            "OWAS back posture category principle",
        )

    if obs.get("leg_supported") is not None:
        add(
            "REBA/RULA",
            "support_scoring_rule",
            "legs",
            "Use whether the legs are supported/balanced.",
            "REBA/RULA leg rule: supported and balanced legs are lower score; unstable, uneven, or unsupported legs increase leg/posture score.",
            [f"leg_supported={obs.get('leg_supported')}"] ,
            "REBA/RULA leg support scoring principle",
        )

    if upper is not None:
        upper_flags = []
        if obs.get("shoulder_raised_observed"):
            upper_flags.append("shoulder_raised_observed=true")
        if obs.get("upper_arm_abducted_observed"):
            upper_flags.append("upper_arm_abducted_observed=true")
        if handling.get("arm_supported") is not None:
            upper_flags.append(f"arm_supported={handling.get('arm_supported')}")
        add(
            "REBA",
            "upper_limb_scoring_rule",
            "upper_arm",
            "Use upper-arm elevation angle and shoulder/abduction/support observations.",
            "REBA upper-arm rule: increasing upper-arm elevation increases score; raised shoulder or abduction increases risk evidence; arm support may reduce concern.",
            [_fmt_condition_value("upper_arm_angle_deg", upper)] + upper_flags,
            "REBA upper-arm posture scoring rule",
        )
        add(
            "RULA",
            "upper_limb_scoring_rule",
            "upper_arm",
            "Use upper-arm elevation angle and shoulder/abduction/support observations.",
            "RULA upper-arm rule: greater upper-arm elevation increases score; raised shoulder/abduction increases concern; supported arm can reduce concern.",
            [_fmt_condition_value("upper_arm_angle_deg", upper)] + upper_flags,
            "RULA upper-arm posture scoring rule",
        )

    if lower is not None:
        add(
            "REBA/RULA",
            "upper_limb_scoring_rule",
            "lower_arm",
            "Check whether lower-arm angle is within the preferred working range.",
            "Lower-arm rule: approximately 60–100° is preferred; angles outside this range indicate awkward elbow/lower-arm posture and should increase the lower-arm score/evidence.",
            [_fmt_condition_value("lower_arm_angle_deg", lower)],
            "REBA/RULA lower-arm posture scoring principle",
        )

    if wrist is not None or handling.get("wrist_bent_or_twisted") is not None:
        add(
            "REBA/RULA",
            "upper_limb_scoring_rule",
            "wrist",
            "Use wrist flexion/deviation/twist observation.",
            "Wrist rule: neutral wrist is lower score; wrist bending, deviation, or twisting increases wrist score/evidence.",
            [_fmt_condition_value("wrist_angle_deg", wrist), f"wrist_bent_or_twisted={handling.get('wrist_bent_or_twisted')}"] ,
            "REBA/RULA wrist posture scoring principle",
        )

    # ---------------- Activity / force / handling scoring snippets ----------------
    activity_ev = []
    for k in ["static_posture_over_1min_observed", "repetitive_actions_observed", "shock_or_rapid_force_observed"]:
        if handling.get(k) is not None:
            activity_ev.append(f"{k}={handling.get(k)}")
    if activity_ev:
        add(
            "REBA/RULA",
            "activity_force_rule",
            "activity_or_force_modifier",
            "Use observed static posture, repetition, shock/rapid force, and load information only when supported.",
            "Activity/force rule: static holding, repetition, rapid force, or higher external load can increase final ergonomic risk; if not observed, state the limitation rather than assuming it.",
            activity_ev + [_fmt_condition_value("load_kg", load)],
            "REBA/RULA activity and force/load modifier principle",
        )

    if any(x is not None for x in [load, h, v, d, a]):
        add(
            "NIOSH",
            "lifting_equation_rule",
            "load_geometry",
            "Use load, horizontal distance H, vertical height V, travel distance D, and asymmetry angle A to estimate RWL and LI when the task is a lifting/manual-handling task.",
            "NIOSH RNLE rule: LI = load/RWL; RWL is reduced by unfavorable H, V, D, A, frequency, and coupling. Treat LI as limited/applicability-dependent if the visible task is not clearly a lifting task or if frequency/coupling is uncertain.",
            [_fmt_condition_value("load_kg", load), _fmt_condition_value("H_cm", h), _fmt_condition_value("V_cm", v), _fmt_condition_value("D_cm", d), _fmt_condition_value("A_deg", a), f"coupling_observation_code={handling.get('coupling_observation_code')}"] ,
            "NIOSH lifting equation principle",
        )

    return rules[:max_rules]

def _compact_intervention_rag_rules_for_input(rules: List[Dict[str, Any]], max_rules: int = 4) -> List[Dict[str, Any]]:
    """Convert matched TTL/KG intervention rules into compact RAG context.

    Keeps confirmed/matched intervention controls only. Does not keep full TTL debug,
    source URLs, final scores, or scoring chains.
    """
    compact: List[Dict[str, Any]] = []
    for r in (rules or [])[:max_rules]:
        engineering, admin = controls_to_engineering_admin(r.get("recommended_controls", []))
        matched_tags = [str(x) for x in (r.get("matched_image_tags") or [])]
        evidence_to_check = [str(x) for x in (r.get("evidence_to_check") or [])[:3]]
        matched_evidence: List[str] = []
        if matched_tags:
            matched_evidence.append("matched tags: " + ", ".join(matched_tags))
        matched_evidence.extend(evidence_to_check)
        compact.append({
            "rule_id": r.get("rule_id") or "",
            "risk_factor": r.get("risk_factor") or r.get("title") or "ergonomic_risk",
            "matched_evidence": matched_evidence[:4],
            "engineering_control": engineering,
            "administrative_control": admin,
            "source": rule_source_label(r.get("source_basis", "")),
        })
    return compact
