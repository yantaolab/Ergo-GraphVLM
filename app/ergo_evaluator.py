import numpy as np
from rdflib import Graph, Namespace, Literal, RDF
from typing import Dict, Optional, Any, List

class ErgoEvaluator:
    POSTURE_KEYPOINTS = {
        0: "nose",
        5: "left shoulder", 6: "right shoulder",
        8: "right elbow", 10: "right wrist",
        11: "left hip", 12: "right hip",
        13: "left knee", 14: "right knee",
        15: "left ankle", 16: "right ankle",
    }

    def __init__(self, ttl_files: list):
        self.g = Graph()
        self.NS = {'core': Namespace("http://example.org/ergokg#")}
        self.g.bind("core", self.NS['core'])

        for f in ttl_files:
            self.g.parse(str(f), format="turtle")

    # ======================
    # 工具函数
    # ======================
    @staticmethod
    def _xy(point):
        """Return the first two numeric coordinates from a keypoint.

        Supported keypoint formats:
        - (x, y)
        - (x, y, confidence)
        - numpy arrays with length >= 2
        - dicts with x/y and optional confidence-like fields
        """
        if point is None:
            return None
        if isinstance(point, dict):
            if "x" in point and "y" in point:
                return np.array([float(point["x"]), float(point["y"])], dtype=float)
            if "xy" in point:
                arr = np.array(point["xy"], dtype=float).reshape(-1)
                if arr.size >= 2:
                    return arr[:2]
        arr = np.array(point, dtype=float).reshape(-1)
        if arr.size < 2:
            return None
        return arr[:2]

    @staticmethod
    def _angle_between_vectors(first, second):
        """Return a projected angle in degrees, with parallel vectors at zero."""
        norm = np.linalg.norm(first) * np.linalg.norm(second)
        if not np.isfinite(norm) or norm == 0:
            return None
        cosine = np.dot(first, second) / norm
        return round(float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))), 8)

    @classmethod
    def _joint_flexion(cls, proximal, joint, distal):
        if any(point is None for point in (proximal, joint, distal)):
            return None
        return cls._angle_between_vectors(joint - proximal, distal - joint)

    def _is_leg_supported(self, k) -> bool:
        """
        Conservative REBA leg-support proxy from 2D pose.

        The earlier version treated straight standing legs as unsupported because it
        returned True only when both knee angles were <170 degrees. This inflated
        REBA scores for normal standing workers. Here, visible bilateral legs are
        considered supported unless the two knee angles are strongly asymmetric,
        which is a rough visual cue for uneven loading or unstable support.
        """
        required = [11, 12, 13, 14, 15, 16]
        if any(k[i] is None for i in required):
            return False
        left_knee = self._joint_flexion(k[11], k[13], k[15])
        right_knee = self._joint_flexion(k[12], k[14], k[16])
        if left_knee is None or right_knee is None:
            return None
        return abs(left_knee - right_knee) < 35

    # ======================
    # 二维姿态特征
    # ======================
    @staticmethod
    def missing_keypoints(keypoints, required):
        return [name for index, name in required.items() if index >= len(keypoints) or keypoints[index] is None]

    def extract_posture_features(self, keypoints: list) -> Dict[str, Any]:
        if self.missing_keypoints(keypoints, self.POSTURE_KEYPOINTS):
            raise ValueError("关键点缺失，无法评估姿势")

        measurements = self.report_measurements(keypoints)
        missing = [name.replace("_", " ") for name, value in measurements.items() if value is None]
        if missing:
            raise ValueError(f"无法计算姿态测量：{', '.join(missing)}")

        return {
            **measurements,
            'wrist_angle': 0.0,
            'is_neck_twisted': None,
            'is_neck_side_bent': None,
            'is_trunk_twisted': None,
            'is_trunk_side_bent': None,
            'is_arm_supported': False,
            'wrist_bent_or_twisted': False,
            'shoulder_raised': False,
            'upper_arm_abducted': False,
            'shock_or_rapid_force': False,
            'static_posture_over_1min': False,
            'repetitive_actions': False,
            'rapid_large_movement_or_unstable': False,
            'coupling': 1,
            'assumptions': [
                'Angles are projected in the image. Image up is used as vertical and the camera is assumed level.',
                'REBA and RULA use the magnitudes of projected angles as flexion estimates. Forward and backward direction are unverified.',
                'Neck deviation uses the shoulder midpoint to nose vector relative to the torso. Right arm angles use the right shoulder, elbow and wrist.',
                'Neck and trunk twist and side-bending are unverified, so no modifiers are added for them.',
                'Leg support is estimated from bilateral knee symmetry. Weight distribution and foot contact are unverified.',
                'Wrist angle is set to 0° because hand/finger keypoints are not available.',
                'Coupling is set to fair by default unless a task-specific value is provided.',
                'Activity/repetition/static duration flags are false unless externally provided.',
            ],
        }

    def report_measurements(self, keypoints):
        """Measure the angles passed to the REBA and RULA flexion bins."""
        k = [self._xy(point) for point in keypoints[:17]]
        k.extend([None] * (17 - len(k)))
        shoulders = (k[5] + k[6]) / 2 if k[5] is not None and k[6] is not None else None
        hips = (k[11] + k[12]) / 2 if k[11] is not None and k[12] is not None else None
        torso_up = shoulders - hips if shoulders is not None and hips is not None else None
        neck = trunk = upper_arm = None
        if torso_up is not None:
            # In image coordinates, Y grows down. Compare hip-to-shoulder with up.
            trunk = self._angle_between_vectors(torso_up, (0, -1))
            if k[0] is not None:
                neck = self._angle_between_vectors(k[0] - shoulders, torso_up)
            if k[6] is not None and k[8] is not None:
                upper_arm = self._angle_between_vectors(k[8] - k[6], -torso_up)
        lower_arm = self._joint_flexion(k[6], k[8], k[10])
        bilateral_legs = all(point is not None for point in k[11:17])
        return {
            "neck_angle": neck,
            "trunk_angle": trunk,
            "upper_arm_angle": upper_arm,
            "lower_arm_angle": lower_arm,
            "leg_supported": self._is_leg_supported(k) if bilateral_legs else None,
        }

    def matched_angle_rules(self, features):
        """Return applicable RDF intervals and their scores as conditional rules."""
        core = self.NS['core']
        angles = {
            core.Neck: features.get('neck_angle'), core.Trunk: features.get('trunk_angle'),
            core.UpperArm: features.get('upper_arm_angle'), core.LowerArm: features.get('lower_arm_angle'),
        }
        matches = []
        for rule in sorted(self.g.subjects(RDF.type, core.ScoringRule)):
            part = self.g.value(rule, core.appliesTo)
            standard = self.g.value(rule, core.hasStandard)
            if standard not in (core.REBA, core.RULA):
                continue
            angle = angles.get(part)
            lower = self.g.value(rule, core.minAngle)
            upper = self.g.value(rule, core.maxAngle)
            score = self.g.value(rule, core.outputScore)
            if None not in (angle, lower, upper, score) and float(lower) <= abs(angle) <= float(upper):
                matches.append({
                    'rule_id': str(rule).rsplit('#', 1)[-1],
                    'standard': str(standard).rsplit('#', 1)[-1],
                    'region': str(part).rsplit('#', 1)[-1],
                    'angle_interval_deg': [float(lower), float(upper)],
                    'rule_base_score': int(score),
                    'condition': 'Apply only if the measured angle represents the required anatomical posture.',
                })
        return matches

    # ======================
    # 知识图谱查询
    # ======================
    def _query_score(self, standard_prefix: str, body_part: str, angle: float) -> Optional[int]:
        standard_uri = f"core:{standard_prefix.upper()}"
        query = f"""
        PREFIX core: <http://example.org/ergokg#>
        SELECT ?score WHERE {{
            ?rule a core:ScoringRule ;
                  core:hasStandard {standard_uri} ;
                  core:appliesTo core:{body_part} ;
                  core:minAngle ?min ;
                  core:maxAngle ?max ;
                  core:outputScore ?score .
            FILTER (?min <= {angle} && {angle} <= ?max)
        }}
        """
        for row in self.g.query(query):
            return int(row.score)
        return None

    def _fallback_final_score(self, standard: str, score_value: int) -> Dict[str, str]:
        """Fallback risk mapping when the corresponding TTL file is missing."""
        standard = str(standard).upper()
        try:
            score_value = int(score_value)
        except Exception:
            return {"riskLevel": "Unknown", "recommendation": "No rule matched"}

        if standard == "REBA":
            if score_value == 1:
                return {"riskLevel": "Negligible risk", "recommendation": "No ergonomic intervention is normally required."}
            if 2 <= score_value <= 3:
                return {"riskLevel": "Low risk", "recommendation": "Changes may be needed."}
            if 4 <= score_value <= 7:
                return {"riskLevel": "Medium risk", "recommendation": "Further investigation and ergonomic changes are needed."}
            if 8 <= score_value <= 10:
                return {"riskLevel": "High risk", "recommendation": "Investigate and implement changes soon."}
            if score_value >= 11:
                return {"riskLevel": "Very high risk", "recommendation": "Implement ergonomic changes immediately."}
        if standard == "RULA":
            if score_value <= 2:
                return {"riskLevel": "Acceptable risk", "recommendation": "Posture is acceptable if not maintained or repeated for long periods."}
            if score_value <= 4:
                return {"riskLevel": "Low to medium risk", "recommendation": "Further investigation is needed; changes may be required."}
            if score_value <= 6:
                return {"riskLevel": "Medium to high risk", "recommendation": "Investigation and changes are required soon."}
            return {"riskLevel": "Very high risk", "recommendation": "Investigation and changes are required immediately."}
        if standard == "NIOSH":
            if score_value == 0:
                return {"riskLevel": "Acceptable or low lifting risk", "recommendation": "Maintain good lifting practice and monitor task changes."}
            if score_value == 1:
                return {"riskLevel": "Elevated lifting risk", "recommendation": "Reduce load, reach, twisting, or lifting frequency."}
            return {"riskLevel": "High lifting risk", "recommendation": "Redesign the lift or use assistance."}
        return {"riskLevel": "Unknown", "recommendation": "No rule matched"}

    def _query_final_score(self, standard: str, score_value: int) -> Dict[str, str]:
        standard_uri = f"core:{standard}"
        query = f"""
        PREFIX core: <http://example.org/ergokg#>
        SELECT ?risk ?rec WHERE {{
            ?s a core:FinalScore ;
               core:hasStandard {standard_uri} ;
               core:finalScoreValue {score_value} ;
               core:riskLevel ?risk ;
               core:recommendationText ?rec .
        }}
        """
        for row in self.g.query(query):
            return {"riskLevel": str(row.risk), "recommendation": str(row.rec)}
        return self._fallback_final_score(standard, score_value)

    # ======================
    # Intervention KG retrieval
    # ======================
    @staticmethod
    def _safe_float(value: Any, default: Optional[float] = None) -> Optional[float]:
        if value is None:
            return default
        if isinstance(value, (int, float, np.integer, np.floating)):
            return float(value)
        if isinstance(value, str):
            v = value.strip()
            if not v or v.upper() in {"N/A", "NA", "NONE", "NULL", "UNKNOWN"}:
                return default
            try:
                return float(v)
            except ValueError:
                return default
        return default

    @staticmethod
    def _json_safe(obj: Any) -> Any:
        """Convert numpy/scalar objects to JSON-serializable Python types."""
        if isinstance(obj, dict):
            return {str(k): ErgoEvaluator._json_safe(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [ErgoEvaluator._json_safe(v) for v in obj]
        if isinstance(obj, tuple):
            return [ErgoEvaluator._json_safe(v) for v in obj]
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        return obj

    @staticmethod
    def _has_na_or_error(obj: Any) -> bool:
        if isinstance(obj, dict):
            if "error" in obj:
                return True
            return any(ErgoEvaluator._has_na_or_error(v) for v in obj.values())
        if isinstance(obj, list):
            return any(ErgoEvaluator._has_na_or_error(v) for v in obj)
        if isinstance(obj, str):
            return obj.strip().upper() in {"N/A", "NA", "UNKNOWN", "NONE", "NULL"}
        return False

    def _kg_values(self, subject: Any, pred_name: str) -> List[Any]:
        return list(self.g.objects(subject, self.NS['core'][pred_name]))

    def _kg_strs(self, subject: Any, pred_name: str) -> List[str]:
        return [str(v) for v in self._kg_values(subject, pred_name)]

    def _kg_first_str(self, subject: Any, pred_name: str, default: str = "") -> str:
        vals = self._kg_strs(subject, pred_name)
        return vals[0] if vals else default

    def _kg_first_float(self, subject: Any, pred_name: str, default: Optional[float] = None) -> Optional[float]:
        vals = self._kg_values(subject, pred_name)
        return self._safe_float(vals[0], default) if vals else default

    def _resolve_metric(self, metric: str, features: Dict[str, Any], results: Optional[Dict[str, Any]], visual_tags: Optional[List[str]]) -> Any:
        """Resolve a KG trigger metric from posture features, assessment results, or visual tags."""
        visual_tags = visual_tags or []
        results = results or {}
        features = features or {}

        if metric.startswith("image_tag."):
            tag = metric.split(".", 1)[1]
            return tag in visual_tags
        if metric in {"trunk_angle_abs", "upper_arm_angle_abs", "neck_angle_abs"}:
            value = self._safe_float(features.get(metric.removesuffix("_abs")))
            return abs(value) if value is not None else None
        if metric == "lower_arm_angle":
            return self._safe_float(features.get("lower_arm_angle"))
        if metric == "load_kg":
            return self._safe_float(features.get("load_kg"))
        if metric == "has_error_or_na":
            return self._has_na_or_error(results)
        if metric in features:
            return features.get(metric)

        cur: Any = results
        for part in metric.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return None
        return cur

    def _condition_matched(self, value: Any, operator: str, threshold: Optional[float] = None,
                           lower: Optional[float] = None, upper: Optional[float] = None) -> bool:
        op = (operator or "").strip()
        if op in {"is_true", "tag_present"}:
            return bool(value)
        v = self._safe_float(value)
        if v is None:
            return False
        if op == ">":
            return threshold is not None and v > threshold
        if op == ">=":
            return threshold is not None and v >= threshold
        if op == "<":
            return threshold is not None and v < threshold
        if op == "<=":
            return threshold is not None and v <= threshold
        if op == "==":
            return threshold is not None and v == threshold
        if op == "outside":
            return lower is not None and upper is not None and not (lower <= v <= upper)
        if op == "inside":
            return lower is not None and upper is not None and (lower <= v <= upper)
        return False

    def _evaluate_rule_conditions(self, rule: Any, features: Dict[str, Any],
                                  results: Optional[Dict[str, Any]],
                                  visual_tags: Optional[List[str]]) -> List[str]:
        """Return human-readable trigger reasons for matched structured conditions."""
        reasons: List[str] = []
        metrics = self._kg_strs(rule, "triggerMetric")
        op = self._kg_first_str(rule, "operator")
        threshold = self._kg_first_float(rule, "threshold")
        lower = self._kg_first_float(rule, "lowerBound")
        upper = self._kg_first_float(rule, "upperBound")
        for metric in metrics:
            value = self._resolve_metric(metric, features, results, visual_tags)
            if self._condition_matched(value, op, threshold, lower, upper):
                condition = f"{op} {threshold}" if threshold is not None else f"{op} [{lower}, {upper}]"
                reasons.append(f"{metric}={value} matched {condition}")

        alt_metrics = self._kg_strs(rule, "alternativeTriggerMetric")
        alt_ops = self._kg_strs(rule, "alternativeOperator")
        alt_thresholds = self._kg_values(rule, "alternativeThreshold")
        alt_lowers = self._kg_values(rule, "alternativeLower")
        alt_uppers = self._kg_values(rule, "alternativeUpper")
        for i, metric in enumerate(alt_metrics):
            alt_op = alt_ops[i] if i < len(alt_ops) else (alt_ops[0] if alt_ops else "")
            alt_thr = self._safe_float(alt_thresholds[i] if i < len(alt_thresholds) else (alt_thresholds[0] if alt_thresholds else None))
            alt_low = self._safe_float(alt_lowers[i] if i < len(alt_lowers) else (alt_lowers[0] if alt_lowers else None))
            alt_up = self._safe_float(alt_uppers[i] if i < len(alt_uppers) else (alt_uppers[0] if alt_uppers else None))
            value = self._resolve_metric(metric, features, results, visual_tags)
            if self._condition_matched(value, alt_op, alt_thr, alt_low, alt_up):
                condition = f"{alt_op} {alt_thr}" if alt_thr is not None else f"{alt_op} [{alt_low}, {alt_up}]"
                reasons.append(f"{metric}={value} matched {condition}")
        return reasons

    def retrieve_intervention_rules_from_kg(self, features: Dict[str, Any], results: Optional[Dict[str, Any]] = None,
                                            visual_tags: Optional[List[str]] = None,
                                            max_rules: int = 10) -> List[Dict[str, Any]]:
        """
        Retrieve intervention rules from external TTL knowledge bases.
        A rule is returned if it matches structured REBA/RULA/NIOSH/pose data or VLM-detected image tags.
        """
        core = self.NS['core']
        visual_tags = visual_tags or []
        retrieved: List[Dict[str, Any]] = []

        for rule in self.g.subjects(RDF.type, core.InterventionRule):
            rule_id = self._kg_first_str(rule, "ruleId")
            if not rule_id:
                continue
            image_tags = self._kg_strs(rule, "imageEvidenceTag")
            matched_tags = sorted(set(image_tags).intersection(set(visual_tags)))
            visual_match = len(matched_tags) > 0
            structured_reasons = self._evaluate_rule_conditions(rule, features, results, visual_tags)
            structured_match = len(structured_reasons) > 0
            if not structured_match and not visual_match:
                continue
            priority = int(self._kg_first_float(rule, "priority", 99) or 99)
            score = (2.0 if structured_match else 0.0) + (1.5 if visual_match else 0.0) + max(0, (100 - priority) / 1000)
            retrieved.append({
                "rule_id": rule_id,
                "title": self._kg_first_str(rule, "title"),
                "risk_factor": self._kg_first_str(rule, "riskFactor"),
                "target_standard": self._kg_strs(rule, "targetStandard"),
                "structured_match": structured_match,
                "structured_reasons": structured_reasons,
                "visual_match": visual_match,
                "matched_image_tags": matched_tags,
                "image_evidence_tags_to_check": image_tags,
                "construction_task": self._kg_strs(rule, "constructionTask"),
                "control_hierarchy": self._kg_first_str(rule, "controlHierarchy"),
                "evidence_to_check": self._kg_strs(rule, "evidenceToCheck"),
                "recommended_controls": self._kg_strs(rule, "recommendedControl"),
                "do_not_assume": self._kg_first_str(rule, "doNotAssume"),
                "source_basis": self._kg_first_str(rule, "sourceBasis"),
                "source_urls": self._kg_strs(rule, "sourceUrl"),
                "priority": priority,
                "match_score": round(score, 3),
            })
        retrieved.sort(key=lambda x: (-x["match_score"], x["priority"], x["rule_id"]))
        return self._json_safe(retrieved[:max_rules])

    # ======================
    # REBA 评估（严格遵循 REBA.pdf 13 步）
    # ======================
    def evaluate_reba(self, features: Dict[str, Any]) -> Dict[str, Any]:
        # --- A. Neck, Trunk, Leg ---
        neck_base = 1 if abs(features['neck_angle']) <= 20 else 2
        neck_score = neck_base
        if features.get('is_neck_twisted', False):
            neck_score += 1
        if features.get('is_neck_side_bent', False):
            neck_score += 1

        trunk_angle = abs(features['trunk_angle'])
        # REBA trunk base score: upright≈1, 0-20° flex/ext=2, 20-60° flexion=3, >60° flexion=4.
        if trunk_angle <= 5:
            trunk_base = 1
        elif trunk_angle <= 20:
            trunk_base = 2
        elif trunk_angle <= 60:
            trunk_base = 3
        else:
            trunk_base = 4
        trunk_score = trunk_base
        if features.get('is_trunk_twisted', False):
            trunk_score += 1
        if features.get('is_trunk_side_bent', False):
            trunk_score += 1

        leg_score = 1 if features.get('leg_supported', True) else 2

        # Table A (Posture Score A)
        n = min(max(neck_score, 1), 3) - 1
        t = min(max(trunk_score, 1), 4) - 1
        l = min(max(leg_score, 1), 2) - 1
        TABLE_A = [
            [[1,2], [2,3], [2,4], [3,5]],
            [[2,3], [3,4], [4,5], [5,6]],
            [[3,4], [4,5], [5,6], [6,7]]
        ]
        posture_score_a = TABLE_A[n][t][l]

        # Force/Load Score
        force_load_score = 0
        load_lbs = features.get('load_lbs', 0)
        if load_lbs > 22:
            force_load_score += 2
        elif load_lbs >= 11:
            force_load_score += 1
        if features.get('shock_or_rapid_force', False):
            force_load_score += 1

        score_a = posture_score_a + force_load_score

        # --- B. Arm and Wrist ---
        ua_angle = abs(features['upper_arm_angle'])
        if ua_angle <= 20:
            upper_base = 1
        elif ua_angle <= 45:
            upper_base = 2
        elif ua_angle <= 90:
            upper_base = 3
        else:
            upper_base = 4
        upper_score = upper_base
        if features.get('shoulder_raised', False):
            upper_score += 1
        if features.get('upper_arm_abducted', False):
            upper_score += 1
        if features.get('is_arm_supported', False):
            upper_score = max(1, upper_score - 1)

        lower_score = 1 if 60 <= features['lower_arm_angle'] <= 100 else 2

        wrist_base = 1 if abs(features['wrist_angle']) <= 15 else 2
        wrist_score = wrist_base
        if features.get('wrist_bent_or_twisted', False):
            wrist_score += 1

        # Table B (Posture Score B)
        u = min(max(upper_score, 1), 4) - 1
        lo = min(max(lower_score, 1), 2) - 1
        w = min(max(wrist_score, 1), 3) - 1
        TABLE_B = [
            [[1,2,3], [1,2,3]],
            [[1,2,3], [2,3,4]],
            [[2,3,4], [3,4,5]],
            [[3,4,5], [4,5,6]]
        ]
        if w >= len(TABLE_B[u][lo]):
            w = len(TABLE_B[u][lo]) - 1
        posture_score_b = TABLE_B[u][lo][w]

        # Coupling Score
        coupling_score = features.get('coupling', 1)  # default: fair

        score_b = posture_score_b + coupling_score

        # --- Table C ---
        TABLE_C = [
            [1,1,1,2,3,3,4,5,6,7,7,7],
            [1,2,2,3,4,4,5,6,6,7,7,8],
            [2,3,3,3,4,5,6,7,7,8,8,8],
            [3,4,4,4,5,6,7,8,8,9,9,9],
            [4,4,4,5,6,7,8,8,9,9,9,9],
            [6,6,6,7,8,8,9,9,10,10,10,10],
            [7,7,7,8,9,9,9,10,10,11,11,11],
            [8,8,8,9,10,10,10,10,10,11,11,11],
            [9,9,9,10,10,10,11,11,11,12,12,12],
            [10,10,10,11,11,11,11,12,12,12,12,12],
            [11,11,11,11,12,12,12,12,12,12,12,12],
            [12,12,12,12,12,12,12,12,12,12,12,12]
        ]
        a_idx = min(max(int(score_a), 1), 12) - 1
        b_idx = min(max(int(score_b), 1), 12) - 1
        table_c_score = TABLE_C[a_idx][b_idx]

        # Activity Score
        activity_score = 0
        if features.get('static_posture_over_1min', False):
            activity_score += 1
        if features.get('repetitive_actions', False):
            activity_score += 1
        if features.get('rapid_large_movement_or_unstable', False):
            activity_score += 1

        reba_score = table_c_score + activity_score

        # Risk Level
        if reba_score == 1:
            risk_level = 1
        elif 2 <= reba_score <= 3:
            risk_level = 2
        elif 4 <= reba_score <= 7:
            risk_level = 3
        elif 8 <= reba_score <= 10:
            risk_level = 4
        else:
            risk_level = 5

        # Query using the actual REBA final score (1-15), not the action/risk level (1-5).
        result = self._query_final_score("REBA", reba_score)

        reba_scoring_logic = [
            f"Projected neck deviation {features.get('neck_angle'):.2f}° → neck score {neck_score}"
            + (" (twist/side-bending adjustment included)" if features.get('is_neck_twisted', False) or features.get('is_neck_side_bent', False) else ""),
            f"Projected trunk tilt from vertical {features.get('trunk_angle'):.2f}° → trunk score {trunk_score}"
            + (" (twist/side-bending adjustment included)" if features.get('is_trunk_twisted', False) or features.get('is_trunk_side_bent', False) else ""),
            f"Leg support {'supported' if features.get('leg_supported', True) else 'not clearly supported'} → leg score {leg_score}",
            f"Table A from neck/trunk/leg → posture score A {posture_score_a}; force/load score {force_load_score}; score A {score_a}",
            f"Projected upper-arm angle relative to torso {features.get('upper_arm_angle'):.2f}° → upper-arm score {upper_score}",
            f"Projected elbow flexion {features.get('lower_arm_angle'):.2f}° → lower-arm score {lower_score}",
            f"Wrist angle {features.get('wrist_angle'):.2f}° (neutral-wrist assumption) → wrist score {wrist_score}",
            f"Table B from arm/wrist → posture score B {posture_score_b}; coupling score {coupling_score}; score B {score_b}",
            f"Table C score {table_c_score}; activity score {activity_score}; final REBA score {reba_score} ({result['riskLevel']})",
        ]

        return {
            "standard": "REBA",
            "scoring_logic": reba_scoring_logic,
            "joint_angles": {
                "neck_angle": features.get('neck_angle'),
                "trunk_angle": features.get('trunk_angle'),
                "upper_arm_angle": features.get('upper_arm_angle'),
                "lower_arm_angle": features.get('lower_arm_angle'),
                "wrist_angle": features.get('wrist_angle'),
            },
            "raw_scores": {
                "neck": neck_score, "trunk": trunk_score, "leg": leg_score,
                "upper_arm": upper_score, "lower_arm": lower_score, "wrist": wrist_score
            },
            "posture_score_a": posture_score_a,
            "force_load_score": force_load_score,
            "score_a": score_a,
            "posture_score_b": posture_score_b,
            "coupling_score": coupling_score,
            "score_b": score_b,
            "table_c_score": table_c_score,
            "activity_score": activity_score,
            "final_score": reba_score,
            "riskLevel": result["riskLevel"],
            "recommendation": result["recommendation"]
        }

    # ======================
    # RULA 评估（修正 Group A/B）
    # ======================
    def evaluate_rula(self, features: Dict[str, Any]) -> Dict[str, Any]:
        # Group A: Upper Arm, Lower Arm, Wrist
        upper_score = self._query_score('RULA', 'UpperArm', abs(features['upper_arm_angle'])) or 1
        lower_score = self._query_score('RULA', 'LowerArm', features['lower_arm_angle']) or 1
        wrist_score = self._query_score('RULA', 'Wrist', features['wrist_angle']) or 1

        if features.get('wrist_bent_or_twisted', False):
            wrist_score = min(wrist_score + 1, 3)

        if features.get('is_arm_supported', False):
            upper_score = max(1, upper_score - 1)

        # Group B: Neck, Trunk, Leg
        neck_score = self._query_score('RULA', 'Neck', abs(features['neck_angle'])) or 1
        trunk_score = self._query_score('RULA', 'Trunk', abs(features['trunk_angle'])) or 1
        leg_score = 1 if features['leg_supported'] else 2

        if features.get('is_neck_twisted', False) or features.get('is_neck_side_bent', False):
            neck_score = min(neck_score + 1, 3)
        if features.get('is_trunk_twisted', False) or features.get('is_trunk_side_bent', False):
            trunk_score = min(trunk_score + 1, 3)

        # Table A: Group A → Score A
        wrist_add = 1 if wrist_score >= 2 else 0
        table_a = [[1, 2], [2, 3], [3, 4], [4, 5]]
        upper_idx = min(upper_score - 1, 3)
        lower_idx = 0 if lower_score == 1 else 1
        score_a = table_a[upper_idx][lower_idx] + wrist_add

        # Table B: Group B → Score B
        leg_add = 0 if leg_score == 1 else 1
        table_b = [[1, 2], [2, 3], [3, 4]]
        trunk_idx = min(trunk_score - 1, 2)
        neck_idx = 0 if neck_score == 1 else 1
        score_b = table_b[trunk_idx][neck_idx] + leg_add

        # Table C
        TABLE_C = {
            (1,1):1, (1,2):2, (1,3):3, (1,4):3, (1,5):4, (1,6):5,
            (2,1):2, (2,2):2, (2,3):3, (2,4):4, (2,5):4, (2,6):5,
            (3,1):3, (3,2):3, (3,3):3, (3,4):4, (3,5):5, (3,6):6,
            (4,1):3, (4,2):4, (4,3):4, (4,4):4, (4,5):5, (4,6):6,
            (5,1):4, (5,2):4, (5,3):5, (5,4):5, (5,5):6, (5,6):7,
            (6,1):5, (6,2):5, (6,3):6, (6,4):6, (6,5):7, (6,6):7,
        }
        preliminary_score = TABLE_C.get((score_a, score_b), 7)

        # Muscle/Force Score (simplified)
        muscle_force_score = 0
        load_kg = features.get('load_kg', 0)
        if load_kg > 20:
            muscle_force_score = 2
        elif load_kg > 10:
            muscle_force_score = 1

        final_score = min(preliminary_score + muscle_force_score, 7)

        result = self._query_final_score("RULA", final_score)
        rula_scoring_logic = [
            f"Projected upper-arm angle relative to torso {features.get('upper_arm_angle'):.2f}° → upper-arm score {upper_score}",
            f"Projected elbow flexion {features.get('lower_arm_angle'):.2f}° → lower-arm score {lower_score}",
            f"Wrist angle {features.get('wrist_angle'):.2f}° (neutral-wrist assumption) → wrist score {wrist_score}",
            f"Group A table from upper arm/lower arm/wrist → score A {score_a}",
            f"Projected neck deviation {features.get('neck_angle'):.2f}° → neck score {neck_score}",
            f"Projected trunk tilt from vertical {features.get('trunk_angle'):.2f}° → trunk score {trunk_score}",
            f"Leg support {'supported' if features.get('leg_supported', True) else 'not clearly supported'} → leg score {leg_score}",
            f"Group B table from neck/trunk/leg → score B {score_b}",
            f"Table C preliminary score {preliminary_score}; muscle/force score {muscle_force_score}; final RULA score {final_score} ({result['riskLevel']})",
        ]
        return {
            "standard": "RULA",
            "scoring_logic": rula_scoring_logic,
            "joint_angles": {
                "neck_angle": features.get('neck_angle'),
                "trunk_angle": features.get('trunk_angle'),
                "upper_arm_angle": features.get('upper_arm_angle'),
                "lower_arm_angle": features.get('lower_arm_angle'),
                "wrist_angle": features.get('wrist_angle'),
            },
            "preliminary_score": preliminary_score,
            "muscle_force_score": muscle_force_score,
            "raw_scores": {
                "neck": neck_score, "trunk": trunk_score, "leg": leg_score,
                "upper_arm": upper_score, "lower_arm": lower_score, "wrist": wrist_score
            },
            "score_a": score_a,
            "score_b": score_b,
            "final_score": final_score,
            "riskLevel": result["riskLevel"],
            "recommendation": result["recommendation"]
        }

    # ======================
    # 其他标准（GB, NIOSH）
    # ======================
    def evaluate_gb(self, features: Dict[str, Any]) -> Dict[str, Any]:
        trunk_score = self._query_score('GB', 'Trunk', abs(features['trunk_angle'])) or 1
        result = self._query_final_score("GB", trunk_score)
        return {
            "standard": "GB/T 14774-2023",
            "scoring_logic": [
                f"Trunk angle {features['trunk_angle']:.2f}° → GB/T trunk score {trunk_score} ({result['riskLevel']})"
            ],
            "trunk_angle": features['trunk_angle'],
            "final_score": trunk_score,
            "riskLevel": result["riskLevel"],
            "recommendation": result["recommendation"]
        }

    def evaluate_niosh(self, load_kg: float, keypoints: list) -> Dict[str, Any]:
        required = {index: name for index, name in self.POSTURE_KEYPOINTS.items() if index != 8}
        required[9] = "left wrist"
        missing = self.missing_keypoints(keypoints, required)
        if missing:
            return {
                "load_kg": load_kg,
                "RWL_kg": "N/A",
                "LI": "N/A",
                "error": "关键点缺失（需全身+双手）",
                "missing_keypoints": missing,
            }

        k = [self._xy(pt) if pt is not None else None for pt in keypoints]
        try:
            # === 1. 估算像素-to-cm 比例（基于身高）===
            # 身高 ≈ nose 到 ankle midpoint 的距离
            ankle_mid = ((k[15][0] + k[16][0]) / 2, (k[15][1] + k[16][1]) / 2)
            height_px = np.linalg.norm(np.array(k[0]) - np.array(ankle_mid))
            ASSUMED_HEIGHT_CM = 170.0  # 假设身高 170cm
            px_to_cm = ASSUMED_HEIGHT_CM / height_px if height_px > 0 else 0.3

            # === 2. 选择操作手（离躯干更近 or 更低）===
            mid_shoulder = ((k[5][0] + k[6][0]) / 2, (k[5][1] + k[6][1]) / 2)
            left_dist = np.linalg.norm(np.array(k[9]) - np.array(mid_shoulder))
            right_dist = np.linalg.norm(np.array(k[10]) - np.array(mid_shoulder))
            hand_idx = 9 if left_dist <= right_dist else 10  # 选更近的手

            # === 3. 计算 NIOSH 参数（单位：cm）===
            wrist = k[hand_idx]
            # H: 手到 ankle_midpoint 的水平距离
            H = abs(wrist[0] - ankle_mid[0]) * px_to_cm
            H = max(25, H)  # NIOSH 要求 H >= 25 cm

            # V: 手的垂直高度（地面为 0）
            V = (ankle_mid[1] - wrist[1]) * px_to_cm  # 图像 y 向下，所以 ankle_y > wrist_y 表示手更高
            V = max(0, V)

            # D: 提升垂直距离（假设起点=hip，终点=wrist）
            mid_hip = ((k[11][0] + k[12][0]) / 2, (k[11][1] + k[12][1]) / 2)
            D = abs(wrist[1] - mid_hip[1]) * px_to_cm
            D = max(0, D)

            # A: 不对称角（手-肩-髋平面）
            shoulder_vec = np.array([mid_shoulder[0] - wrist[0], mid_shoulder[1] - wrist[1]])
            hip_vec = np.array([mid_hip[0] - wrist[0], mid_hip[1] - wrist[1]])
            # 投影到水平面（忽略 y）
            shoulder_2d = np.array([shoulder_vec[0], 0])
            hip_2d = np.array([hip_vec[0], 0])
            if np.linalg.norm(shoulder_2d) == 0 or np.linalg.norm(hip_2d) == 0:
                A = 0.0
            else:
                cos_angle = np.dot(shoulder_2d, hip_2d) / (np.linalg.norm(shoulder_2d) * np.linalg.norm(hip_2d))
                A = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
            A = min(A, 135.0)

            # === 4. NIOSH 方程 ===
            LC = 23.0  # Load Constant
            HM = 25.0 / max(H, 25.0)
            VM = 0.82 + (1.8 / (V + 2.8)) if V > 0 else 0.82
            DM = 0.82 + (1.8 / (D + 2.8)) if D > 0 else 0.82
            AM = 1.0 - (0.0032 * A) if A >= 0 else 1.0
            RWL = LC * HM * VM * DM * AM
            LI = load_kg / RWL if RWL > 0 else float('inf')

            # 风险等级
            if LI <= 1.0:
                niosh_score = 0
            elif LI <= 1.5:
                niosh_score = 1
            else:
                niosh_score = 2

            result = self._query_final_score("NIOSH", niosh_score)

            return {
                "standard": "NIOSH Lifting Equation",
                "scoring_logic": [
                    f"Load={load_kg:.2f} kg; H={H:.1f} cm; V={V:.1f} cm; D={D:.1f} cm; A={A:.1f}°",
                    f"RWL={RWL:.2f} kg; LI={LI:.2f} → {result['riskLevel']}"
                ],
                "load_kg": load_kg,
                "H_cm": round(H, 1),
                "V_cm": round(V, 1),
                "D_cm": round(D, 1),
                "A_deg": round(A, 1),
                "RWL_kg": round(RWL, 2),
                "LI": round(LI, 2),
                "riskLevel": result["riskLevel"],
                "recommendation": result["recommendation"]
            }

        except Exception as e:
            return {
                "load_kg": load_kg,
                "RWL_kg": "N/A",
                "LI": "N/A",
                "error": f"NIOSH 计算失败: {str(e)}"
            }

    def evaluate_all(self, keypoints: list, niosh_params: Optional[Dict] = None) -> Dict[str, Any]:
        features = self.extract_posture_features(keypoints)
        
        # 传入载荷（用于 REBA Force 和 RULA Muscle）
        load_kg = 0.0
        if niosh_params and 'load_kg' in niosh_params:
            load_kg = float(niosh_params['load_kg'])
            features['load_kg'] = load_kg
            features['load_lbs'] = load_kg * 2.20462


        results = {}
        try:
            results['REBA'] = self.evaluate_reba(features)
        except Exception as e:
            results['REBA'] = {"error": str(e)}
        try:
            results['RULA'] = self.evaluate_rula(features)
        except Exception as e:
            results['RULA'] = {"error": str(e)}
        try:
            results['GB'] = self.evaluate_gb(features)
        except Exception as e:
            results['GB'] = {"error": str(e)}
        if niosh_params:
            try:
                results['NIOSH'] = self.evaluate_niosh(load_kg, keypoints)  # ← 传 load_kg
            except Exception as e:
                results['NIOSH'] = {"error": str(e)}

        # Expose posture features and externally retrieved intervention rules for KG/RAG-VLM reporting.
        safe_features = self._json_safe(features)
        results['_posture_features'] = safe_features
        try:
            results['InterventionRules'] = self.retrieve_intervention_rules_from_kg(
                features=safe_features,
                results=results,
                visual_tags=None,
                max_rules=10,
            )
        except Exception as e:
            results['InterventionRules'] = [{"error": f"intervention KG retrieval failed: {e}"}]

        return self._json_safe(results)
