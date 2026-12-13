"""Ours ergonomic assessment dashboard with local Graph-RAG and report entropy."""
from functools import lru_cache
from html import escape
import json
import math
import os
from pathlib import Path
from datetime import datetime
from tempfile import NamedTemporaryFile, TemporaryDirectory
import traceback
from typing import Any, Dict
from uuid import uuid4

import cv2
import gradio as gr
import numpy as np
from peft import PeftModel
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from ergo_evaluator import ErgoEvaluator
from inference import assess, build_context
from yolo_pose_estimator import YOLOPoseEstimator


ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / 'models'
KG_PATHS = [
    ROOT / 'kg' / f'{name}.ttl'
    for name in ('core_ontology', 'reba_kg', 'rula_kg', 'gb_kg', 'niosh_kg', 'intervention_kg')
]
SECTION_CARDS = (
    ('Overall Risk Summary', 'summary-card'),
    ('Scoring Logic and Evidence Chain', 'logic-card'),
    ('Risk Source Interpretation', 'source-card'),
    ('Improvement Recommendations', 'recommendation-card'),
)
RESULTS_DIR = ROOT / 'ours' / 'results'
START_LABEL = '▶  Start Assessment'
UNCERTAINTY_TITLE = "Uncertainty level"


@lru_cache(maxsize=1)
def get_pose_estimator():
    path = Path(os.environ.get('ERGO_POSE_WEIGHTS', MODELS_DIR / 'yolov8l-pose.pt')).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f'YOLO pose weights missing at {path}. See the model setup in README.md.')
    return YOLOPoseEstimator(model_path=str(path), device='cuda' if torch.cuda.is_available() else 'cpu')


@lru_cache(maxsize=1)
def get_ergo_evaluator():
    return ErgoEvaluator(KG_PATHS)


@lru_cache(maxsize=1)
def get_vlm_model():
    model_path = Path(os.environ.get(
        'ERGO_BASE_MODEL', MODELS_DIR / 'Qwen3-VL-8B-Instruct',
    )).expanduser()
    adapter_path = Path(os.environ.get(
        'ERGO_LORA_ADAPTER', MODELS_DIR / 'ergo-lora',
    )).expanduser()
    if not model_path.is_dir():
        raise FileNotFoundError(f'Base model missing at {model_path}. See the model setup in README.md.')
    if not (adapter_path / 'adapter_config.json').is_file():
        raise FileNotFoundError(f'LoRA adapter missing at {adapter_path}. See the model setup in README.md.')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable for Ours.')
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, device_map='auto', dtype=dtype, local_files_only=True,
    )
    model = PeftModel.from_pretrained(base, adapter_path).eval()
    print(f'Loaded Qwen3-VL with LoRA from {adapter_path}', flush=True)
    return model, processor


SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 13), (13, 15),
    (12, 14), (14, 16), (5, 6), (11, 12)
]

def _xy_from_keypoint(kp):
    if kp is None:
        return None
    if isinstance(kp, dict):
        if "x" in kp and "y" in kp:
            return int(kp["x"]), int(kp["y"])
        if "xy" in kp:
            arr = np.array(kp["xy"]).reshape(-1)
            if arr.size >= 2:
                return int(arr[0]), int(arr[1])
    arr = np.array(kp).reshape(-1)
    if arr.size < 2:
        return None
    return int(arr[0]), int(arr[1])

def draw_pose(image, keypoints):
    image = image.copy()

    for i, kp in enumerate(keypoints):
        xy = _xy_from_keypoint(kp)
        if xy is not None:
            x, y = xy
            cv2.circle(image, (x, y), radius=5, color=(0, 255, 0), thickness=-1)
            cv2.putText(image, str(i), (x + 5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
    for start, end in SKELETON:
        xy1, xy2 = _xy_from_keypoint(keypoints[start]), _xy_from_keypoint(keypoints[end])
        if xy1 is not None and xy2 is not None:
            cv2.line(image, xy1, xy2, color=(255, 165, 0), thickness=2)
    return image


def scoring_logic_text(results):
    for standard in ("REBA", "RULA"):
        assessment = results.get(standard, {})
        steps = assessment.get("scoring_logic", [])
        if steps:
            return "; ".join(steps) + "."
    return "Scoring evidence unavailable."


def format_dashboard_scores(results: dict) -> tuple[str, str, str, str, str, str]:
    """Format computed scores for the dashboard."""
    reba = results.get("REBA", {})
    rula = results.get("RULA", {})
    niosh = results.get("NIOSH", {})
    reba_score = reba.get("final_score", "N/A")
    rula_score = rula.get("final_score", "N/A")
    reba_risk = reba.get("riskLevel", "Risk level unavailable")
    rula_risk = rula.get("riskLevel", "Risk level unavailable")
    li = niosh.get("LI", "N/A")
    li_text = f"{li:.2f}" if isinstance(li, (int, float)) else str(li)
    niosh_risk = niosh.get("riskLevel", "Risk level unavailable")
    return str(reba_score), str(reba_risk), str(rula_score), str(rula_risk), li_text, str(niosh_risk)


def baseline_metric_html(index: str, title: str, value: str, detail: str, card_class: str) -> str:
    return f"""
    <div class='baseline-metric {card_class}'>
      <span class='metric-index'>{escape(index)}</span>
      <div class='metric-content'><b>{escape(title)}</b><strong>{escape(value)}</strong><small>{escape(detail)}</small></div>
    </div>
    """


def build_baseline_results_html(results: Dict[str, Any]) -> str:
    reba_score, reba_risk, rula_score, rula_risk, niosh_score, niosh_risk = format_dashboard_scores(results)
    return (
        baseline_metric_html("1", "REBA score", reba_score, reba_risk, "reba-metric")
        + baseline_metric_html("2", "RULA score", rula_score, rula_risk, "rula-metric")
        + baseline_metric_html("3", "NIOSH LI", niosh_score, niosh_risk, "niosh-metric")
    )


def diagnostic_card_html(index: str, title: str, content: str, card_class: str) -> str:
    return f"""
    <div class='diagnostic-card {card_class}'>
      <div class='diagnostic-heading'><span>{escape(index)}</span><b>{escape(title)}</b></div>
      <div class='diagnostic-content'>{_html_text(content)}</div>
    </div>
    """


def status_html(title: str, value: str, card_class: str, details=()) -> str:
    tooltip = f' title="{escape(" ".join(details))}"' if details else ""
    return f"""
    <div class='status-card {card_class}'{tooltip}><span class='status-dot'></span>
      <b>{escape(title)}</b><small>{escape(value)}</small></div>
    """


def _html_text(value: Any) -> str:
    return escape(str(value)).replace("\n", "<br>")




def missing_assessment_data(results, load_kg):
    missing = []
    for standard in ("REBA", "RULA", "GB"):
        score = results.get(standard, {}).get("final_score")
        if type(score) not in (int, float) or not math.isfinite(score):
            label = "GB/T 14774" if standard == "GB" else standard
            missing.append(f"{label} score unavailable.")

    niosh = results.get("NIOSH", {})
    if load_kg is None:
        missing.append("Handling load missing, so NIOSH LI is unavailable.")
    elif niosh.get("missing_keypoints"):
        joints = ", ".join(niosh["missing_keypoints"])
        missing.append(f"NIOSH LI unavailable because these keypoints are missing: {joints}.")
    elif type(niosh.get("LI")) not in (int, float) or not math.isfinite(niosh["LI"]):
        missing.append("NIOSH LI unavailable.")
    return missing


def risk_summary_text(results, report, missing):
    reba_score, reba_risk, rula_score, rula_risk, niosh_li, _ = format_dashboard_scores(results)
    rula_action = results.get("RULA", {}).get("recommendation") or rula_risk
    summary = f"REBA = {reba_score}, {reba_risk}; RULA = {rula_score}, {rula_action.rstrip('.')}; NIOSH LI = {niosh_li}."
    if report:
        assessment = report["Risk_Assessment"].get("overall_evaluation")
        if isinstance(assessment, str) and assessment.strip():
            summary += " " + assessment.strip()
    if missing:
        summary = "Missing assessment data\n" + "\n".join(f"- {item}" for item in missing) + "\n\n" + summary
    return summary


def format_entropy(value):
    return f"{value:.3f} nats" if value is not None else "Unavailable"


def render_cards(contents):
    return tuple(
        diagnostic_card_html(str(i), title, content, card_class)
        for i, ((title, card_class), content) in enumerate(zip(SECTION_CARDS, contents), start=1)
    )


def uncertainty_level(entropy, fast_mode, missing=()):
    if missing:
        return "High"
    if entropy is None or not math.isfinite(entropy):
        return "Unavailable"
    if fast_mode:
        return "No token threshold"
    if entropy <= 0.60:
        return "Low"
    if entropy < 0.70:
        return "Medium"
    return "High"


def recommendation_text(report):
    if report is None:
        return "VLM did not return a complete structured report."
    items = report["Corrective_Recommendations"]
    lines = []
    for item in items:
        if not isinstance(item, dict):
            continue
        controls = []
        for key in ("engineering_control", "administrative_control"):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                sentence = value.strip()
                controls.append(sentence if sentence.endswith((".", "!", "?")) else sentence + ".")
        if controls:
            source = item.get("source")
            if isinstance(source, str) and source.strip():
                controls.append(f"(Source: {source.strip()})")
            lines.append(" ".join(controls))
    return " ".join(lines) or "No applicable recommendation was reported."


def save_assessment(record):
    path = RESULTS_DIR / f"{record['assessment_id']}.json"
    tmp_path = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            json.dump(record, tmp, ensure_ascii=False, allow_nan=False, indent=2)
            tmp.write("\n")
        tmp_path.replace(path)
        print(f"Assessment {record['status']}: {path}", flush=True)
    except (OSError, ValueError):
        traceback.print_exc()
        gr.Warning("Could not save this assessment to the local results directory.")
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def structured_json_html(data):
    value = json.dumps(data, ensure_ascii=False, indent=2)
    return (
        '<pre class="structured-json-content" tabindex="0" '
        f'aria-label="Structured Results (JSON)">{escape(value)}</pre>'
    )


def prepare_assessment(image, load_kg, fast_mode):
    reset = gr.update(value=START_LABEL, interactive=True)
    if image is None:
        gr.Warning("Upload an image before starting the assessment.")
        yield (*(gr.skip() for _ in range(10)), reset)
        return

    mode = "token" if fast_mode else "entity"
    yield (
        None, structured_json_html({}), None, build_baseline_results_html({}),
        *render_cards(["Assessment in progress…", "", "", ""]),
        status_html("Language entropy", "Pending", "entropy-status"),
        status_html(UNCERTAINTY_TITLE, "Pending", "uncertainty-status"),
        gr.update(value="Running…", interactive=False),
    )
    now = datetime.now().astimezone()
    invalid_load = load_kg is not None and (not math.isfinite(load_kg) or load_kg < 0)
    record = {
        "assessment_id": f"{now:%Y%m%d-%H%M%S}-{uuid4().hex}",
        "started_at": now.isoformat(),
        "load_kg": str(load_kg) if invalid_load else load_kg,
        "mode": mode,
    }
    pose_image = image
    missing = []
    try:
        if invalid_load:
            raise ValueError("Enter a finite, nonnegative handling load.")
        with TemporaryDirectory(prefix="ergo-pose-") as folder:
            pose_path = str(Path(folder) / "input.png")
            if not cv2.imwrite(pose_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
                raise OSError("Could not prepare the pose image.")
            keypoints = get_pose_estimator().predict(pose_path)
        pose_image = draw_pose(image, keypoints)
        evaluator = get_ergo_evaluator()
        missing = evaluator.missing_keypoints(keypoints, evaluator.POSTURE_KEYPOINTS)
        if missing:
            missing = [f"Required posture keypoints missing: {', '.join(missing)}."]
        baseline = evaluator.evaluate_all(keypoints, niosh_params={"load_kg": load_kg} if load_kg is not None else None)
        missing = missing_assessment_data(baseline, load_kg)
        context = build_context(evaluator, baseline)
        if missing:
            context["missing_assessment_data"] = missing
        resized = cv2.resize(image, (768, 768), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(resized, cv2.COLOR_RGB2BGR))
        if not ok:
            raise OSError("Could not prepare the VLM image.")
    except Exception as exc:
        traceback.print_exc()
        failure = {"error": str(exc)}
        summary = "\n".join([*missing, str(exc)])
        level = uncertainty_level(None, fast_mode, missing)
        cards = [summary, "Scoring evidence unavailable.", "Risk sources unavailable.", "Recommendations unavailable."]
        record.update(
            status="pose_or_scoring_failed", error=str(exc),
            finished_at=datetime.now().astimezone().isoformat(),
            missing_assessment_data=missing, uncertainty_level=level,
            review_status="Review required" if missing else "Unavailable", review_reasons=missing,
            displayed_report={title: text for (title, _), text in zip(SECTION_CARDS, cards)},
        )
        save_assessment(record)
        yield (
            pose_image, structured_json_html(failure), None, build_baseline_results_html({}),
            *render_cards(cards),
            status_html("Language entropy", "Unavailable", "entropy-status"),
            status_html(UNCERTAINTY_TITLE, level, "uncertainty-status", missing), reset,
        )
        return

    record.update(status="generating", baseline=baseline, vlm_input=context, missing_assessment_data=missing)
    save_assessment(record)
    yield (
        pose_image, structured_json_html(context), (encoded.tobytes(), record),
        build_baseline_results_html(baseline), *(gr.skip() for _ in SECTION_CARDS),
        status_html("Language entropy", "Calculating…", "entropy-status"),
        status_html(UNCERTAINTY_TITLE, "Pending", "uncertainty-status"), gr.skip(),
    )


def generate_assessment(prepared):
    if prepared is None:
        return tuple(gr.skip() for _ in range(8))

    image_bytes, record = prepared
    reset = gr.update(value=START_LABEL, interactive=True)
    fast_mode = record["mode"] == "token"
    context = record["vlm_input"]
    missing = record.get("missing_assessment_data")
    if missing is None:
        missing = missing_assessment_data(record["baseline"], record.get("load_kg"))
    report = None
    try:
        with TemporaryDirectory(prefix="ergo-report-") as folder:
            vlm_path = Path(folder) / "vlm.jpg"
            vlm_path.write_bytes(image_bytes)
            model, processor = get_vlm_model()
            result = assess(model, processor, vlm_path, context, fast_mode=fast_mode)

        report = result["report"]
        recommendation = recommendation_text(report)
        entropy_label = f"{format_entropy(result['entropy'])} ({record['mode']})"
        level = uncertainty_level(result["entropy"], fast_mode, missing)
        review_details = [*missing, *result["review_reasons"]]
        record.update(
            status="completed" if report is not None else "invalid_report",
            report=report, raw_reports=result["raw_reports"],
            entropy={"unit": "nats", "overall": result["entropy"], "sections": result["sections"],
                     "sample_count": len(result["raw_reports"])},
            uncertainty_level=level,
            review_status="Review required" if review_details else "No review flag",
            review_reasons=review_details,
        )
    except Exception as exc:
        traceback.print_exc()
        recommendation = f"VLM error: {exc}"
        entropy_label = "Unavailable"
        level, review_details = uncertainty_level(None, fast_mode, missing), missing
        record.update(status="vlm_failed", error=str(exc), uncertainty_level=level,
                      review_status="Review required" if missing else "Unavailable", review_reasons=review_details)

    risk_sources = report["Risk_Source_Interpretation"].get("explanations") if report else None
    cards = [
        risk_summary_text(record["baseline"], report, missing),
        scoring_logic_text(record["baseline"]),
        risk_sources.strip() if isinstance(risk_sources, str) and risk_sources.strip() else "Risk source interpretation unavailable.",
        recommendation,
    ]
    record["missing_assessment_data"] = missing
    record["displayed_report"] = {title: text for (title, _), text in zip(SECTION_CARDS, cards)}
    record["finished_at"] = datetime.now().astimezone().isoformat()
    save_assessment(record)
    return (
        *render_cards(cards),
        status_html("Language entropy", entropy_label, "entropy-status"),
        status_html(UNCERTAINTY_TITLE, level, "uncertainty-status", review_details),
        None, reset,
    )

with gr.Blocks(
    title="HCIC Ergonomic Intelligence",
    css="""
    body { background: #f4f7fc; }
    .gradio-container { max-width: 1540px !important; padding-top: 12px !important; }
    .dashboard-panel, .json-panel, .output-shell, .status-card { background: #ffffff; border: 1px solid #d7e1f0; border-radius: 15px; box-shadow: 0 2px 8px rgba(28, 55, 90, .06); padding: 12px; }
    .panel-title { color: #1c2636; font-size: 17px; font-weight: 800; margin: 0 0 8px; }
    .title-dot, .status-dot { display: inline-block; width: 18px; height: 18px; border-radius: 50%; margin-right: 8px; vertical-align: -3px; background: #2563eb; box-shadow: 0 1px 3px rgba(37,99,235,.35); }
    .title-dot.purple { background: #7c3aed; }
    .baseline-metric { min-height: 66px; display: flex; align-items: center; gap: 10px; margin-bottom: 9px; padding: 8px 10px; border: 2px solid; border-radius: 13px; }
    .metric-index { display: inline-flex; align-items: center; justify-content: center; flex: 0 0 31px; width: 31px; height: 31px; border-radius: 50%; color: #fff; font-size: 16px; font-weight: 800; }
    .metric-content { min-width: 0; flex: 1; }
    .metric-content b { display: block; color: #1e293b; font-size: 15px; }
    .metric-content strong { color: #0f766e; font-size: 19px; margin-right: 8px; }
    .metric-content small { color: #64748b; font-size: 11px; }
    .reba-metric { background: #fff7ed; border-color: #fb923c; } .reba-metric .metric-index { background: #f97316; }
    .rula-metric { background: #eff6ff; border-color: #60a5fa; } .rula-metric .metric-index { background: #2563eb; }
    .niosh-metric { background: #f0fdf4; border-color: #4ade80; } .niosh-metric .metric-index { background: #22c55e; }
    #assessment-button, #assessment-button button { min-height: 64px; border-radius: 13px; background: #ff651a; border-color: #ff651a; font-family: Georgia, serif; font-size: 21px; font-weight: 800; box-shadow: 0 3px 8px rgba(234,88,12,.28); }
    #assessment-button:disabled::before, #assessment-button button:disabled::before { content: ""; display: inline-block; width: 15px; height: 15px; margin-right: 8px; border: 2px solid currentColor; border-right-color: transparent; border-radius: 50%; animation: assessment-spin 0.8s linear infinite; }
    @keyframes assessment-spin { to { transform: rotate(360deg); } }
    .control-row { align-items: stretch !important; }
    .control-row > .gr-column { min-height: 0 !important; height: 156px !important; }
    .control-row .dashboard-panel, .control-row .json-panel { box-sizing: border-box; height: 156px !important; min-height: 0 !important; overflow: hidden; }
    .control-row #assessment-button, .control-row #assessment-button button { height: 100% !important; min-height: 0 !important; }
    .control-row .json-panel { flex-wrap: nowrap; gap: 4px; }
    .control-row .json-panel > * { flex-shrink: 0; }
    #structured-results-json { box-sizing: border-box; width: 100%; min-width: 0; }
    .structured-json-content { box-sizing: border-box; width: 100%; height: 84px; margin: 0; padding: 6px 8px; overflow: auto; white-space: pre; background: #f8fafc; color: #1e293b; border: 1px solid #d7e1f0; border-radius: 6px; font-family: monospace; font-size: 12px; line-height: 1.35; }
    .output-label { margin: 14px 0 7px; padding-left: 6px; color: var(--body-text-color); font-family: Georgia, serif; font-size: 17px; font-weight: 800; }
    .output-shell { align-items: stretch !important; }
    .output-shell > .gr-column, .output-shell > .gr-column > .gr-html { display: flex !important; }
    .output-shell > .gr-column > .gr-html { width: 100%; }
    .diagnostic-card { box-sizing: border-box; width: 100%; height: 316px; min-height: 316px; padding: 13px; border: 2px solid; border-radius: 16px; box-shadow: 0 2px 7px rgba(28,55,90,.10); }
    .diagnostic-heading { display: flex; align-items: center; gap: 10px; margin-bottom: 8px; font-family: Georgia, serif; font-size: 15px; }
    .diagnostic-heading span { display: inline-flex; width: 29px; height: 29px; align-items: center; justify-content: center; border-radius: 50%; color: #fff; font-weight: 800; }
    .diagnostic-content { max-height: 245px; overflow-y: auto; white-space: normal; font-size: 12px; line-height: 1.35; }
    .summary-card { background: #eff6ff; border-color: #5f91ff; color: #2563eb; } .summary-card .diagnostic-heading span { background: #2563eb; }
    .logic-card { background: #effdf5; border-color: #49bf78; color: #15803d; } .logic-card .diagnostic-heading span { background: #16a34a; }
    .source-card { background: #faf5ff; border-color: #a855f7; color: #7e22ce; } .source-card .diagnostic-heading span { background: #7c3aed; }
    .recommendation-card { background: #fff7ed; border-color: #fb923c; color: #ea580c; } .recommendation-card .diagnostic-heading span { background: #f97316; }
    .output-shell .diagnostic-card .diagnostic-heading b,
    .output-shell .diagnostic-card .diagnostic-content,
    .status-card b { color: #1e293b; }
    .status-card { display: flex; align-items: center; min-height: 44px; padding: 8px 14px; }
    .status-card b { font-family: Georgia, serif; font-size: 15px; } .status-card small { margin-left: auto; border: 1px solid #94a3b8; border-radius: 6px; padding: 3px 11px; color: #2563eb; font-weight: 700; }
    .entropy-status .status-dot { background: #ef1111; } .uncertainty-status .status-dot { background: #2563eb; }
    @media (max-width: 900px) { .control-row > .gr-column, .control-row .dashboard-panel, .control-row .json-panel { height: auto !important; } .diagnostic-card { height: auto; min-height: 177px; } }
    """,
) as demo:
    prepared_state = gr.State()

    with gr.Row(equal_height=True):
        with gr.Column(scale=4, elem_classes="dashboard-panel"):
            gr.HTML("<div class='panel-title'><span class='title-dot'></span>Input Image</div>")
            image_input = gr.Image(type="numpy", label="", show_label=False, height=265)
        with gr.Column(scale=4, elem_classes="dashboard-panel"):
            gr.HTML("<div class='panel-title'><span class='title-dot'></span>Pose Skeleton Visualization</div>")
            image_output = gr.Image(label="", show_label=False, height=265)
        with gr.Column(scale=4, elem_classes="dashboard-panel"):
            gr.HTML("<div class='panel-title'><span class='title-dot purple'></span>Baseline assessment results</div>")
            baseline_output = gr.HTML("<div class='baseline-metric reba-metric'>Run an assessment to calculate scores.</div>")

    with gr.Row(equal_height=True, elem_classes="control-row"):
        with gr.Column(scale=4, elem_classes="dashboard-panel"):
            load_input = gr.Number(value=5.0, label="Handling load (kg)", precision=2)
        with gr.Column(scale=4, elem_classes="dashboard-panel"):
            run_btn = gr.Button(START_LABEL, variant="primary", elem_id="assessment-button")
        with gr.Column(scale=4, elem_classes="json-panel"):
            gr.HTML("<div class='panel-title'>Structured Results (JSON)</div>")
            json_output = gr.HTML(structured_json_html({}), padding=False, elem_id="structured-results-json")

    with gr.Accordion("Advanced inference options", open=False):
        fast_entropy_checkbox = gr.Checkbox(value=False, label="Fast mode: single-pass token entropy")

    gr.HTML("<div class='output-label'>Output: Structured diagnostic report</div>")
    with gr.Row(equal_height=True, elem_classes="output-shell"):
        report_cards = [
            gr.HTML(card) for card in render_cards(["Run an assessment to view the report.", "", "", ""])
        ]

    with gr.Row():
        entropy_output = gr.HTML(status_html("Language entropy", "Not evaluated", "entropy-status"))
        uncertainty_output = gr.HTML(status_html(UNCERTAINTY_TITLE, "Not evaluated", "uncertainty-status"))
    basic_event = run_btn.click(
        prepare_assessment,
        inputs=[image_input, load_input, fast_entropy_checkbox],
        outputs=[image_output, json_output, prepared_state, baseline_output,
                 *report_cards, entropy_output, uncertainty_output, run_btn],
        concurrency_id="assessment",
        show_progress="hidden",
        show_progress_on=run_btn,
        api_name=False,
    )
    basic_event.success(
        generate_assessment,
        inputs=prepared_state,
        outputs=[*report_cards, entropy_output, uncertainty_output, prepared_state, run_btn],
        concurrency_id="assessment",
        show_progress="hidden",
        show_progress_on=run_btn,
        api_name=False,
    )
