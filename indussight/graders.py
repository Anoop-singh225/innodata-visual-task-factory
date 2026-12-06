"""
Deterministic Answer Graders & Diagnostic Error Taxonomy (`graders.py`).

Grades model predictions 100% programmatically (zero LLM-as-a-judge) and
classifies specific visual failure modes (e.g., Digital Table Bias when a model
copies a drifted PLC readout instead of reading the analog needle, Bridge
Crossing Confusion, or Row/Column Transposition).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

from .scene import SceneSpec
from .tasks import VisualTask


@dataclass
class GradeOutcome:
    passed: bool
    score: float
    extracted_answer: str
    reference_answer: str
    error_mode: str  # 'NONE' | specific diagnostic failure tag
    diagnostic_note: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def extract_final_answer_segment(raw_text: str) -> str:
    """
    Extracts the model's final answer string from structured `FINAL_ANSWER: ...`,
    JSON `{"final_answer": ...}`, `<answer>...</answer>`, or concise raw output.
    """
    if not raw_text:
        return ""
    txt = raw_text.strip()

    # 1. Explicit FINAL_ANSWER tag (last occurrence wins if model reasoned first)
    matches = re.findall(r"FINAL[_\s-]*ANSWER\s*[:=]\s*(.+)", txt, flags=re.IGNORECASE)
    if matches:
        return matches[-1].strip().strip("`*_\"' ")

    # 2. XML <answer>...</answer>
    xml_m = re.findall(r"<answer>(.*?)</answer>", txt, flags=re.IGNORECASE | re.DOTALL)
    if xml_m:
        return xml_m[-1].strip()

    # 3. JSON block containing final_answer / answer
    json_m = re.findall(r"\{[^{}]*\}", txt, flags=re.DOTALL)
    for candidate in reversed(json_m):
        try:
            parsed = json.loads(candidate)
            for k in ("final_answer", "answer", "value"):
                if k in parsed:
                    val = parsed[k]
                    if isinstance(val, list):
                        return ", ".join(str(x) for x in val)
                    return str(val).strip()
        except Exception:
            continue

    # 4. Fallback to last non-empty line
    lines = [ln.strip().strip("`*_\"' ") for ln in txt.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def grade_prediction(
    task: VisualTask,
    raw_prediction: str,
    scene: Optional[SceneSpec] = None,
) -> Tuple[bool, GradeOutcome]:
    """
    Evaluates `raw_prediction` against `task.grader` deterministically.
    Returns `(passed, GradeOutcome)`.
    """
    segment = extract_final_answer_segment(raw_prediction)
    gtype = task.grader.grader_type
    ref = task.grader.reference_answer

    if not segment:
        outcome = GradeOutcome(
            passed=False,
            score=0.0,
            extracted_answer="",
            reference_answer=task.reference_answer_display,
            error_mode="EMPTY_OR_UNPARSEABLE",
            diagnostic_note="Model returned empty output.",
        )
        return False, outcome

    if gtype == "numeric_tolerance":
        nums = re.findall(r"[-+]?\d+(?:\.\d+)?", segment)
        if not nums:
            outcome = GradeOutcome(
                passed=False,
                score=0.0,
                extracted_answer=segment,
                reference_answer=task.reference_answer_display,
                error_mode="FORMAT_NON_NUMERIC",
                diagnostic_note="No numeric value found in final answer.",
            )
            return False, outcome

        pred_val = float(nums[-1])
        ref_val = float(ref)
        tol = float(task.grader.tolerance or 2.5)
        err = abs(pred_val - ref_val)
        passed = err <= tol + 1e-6

        if passed:
            err_mode = "NONE"
            note = f"|{pred_val} - {ref_val}| = {err:.2f} <= tolerance {tol}"
        else:
            # Check if model cheated by reading the faulty Digital PLC value!
            tricked_by_plc = False
            if scene is not None:
                for ch in scene.digital_channels:
                    if ch.linked_gauge_id in task.question and ch.fault_type is not None:
                        if abs(pred_val - ch.displayed_value) <= tol + 1e-6:
                            tricked_by_plc = True
                            break
            if tricked_by_plc:
                err_mode = "DIGITAL_TEXT_SHORTCUT_BIAS"
                note = f"Model copied drifted digital PLC value ({pred_val}) instead of reading analog needle ({ref_val})."
            elif err <= tol * 3.0:
                err_mode = "SUB_TICK_INTERPOLATION_ERROR"
                note = f"Close dial region but off by {err:.1f} units (exceeded ±{tol} minor-tick tolerance)."
            else:
                err_mode = "GROSS_DIAL_MISREAD"
                note = f"Large needle angle misread: predicted {pred_val} vs reference {ref_val} (error={err:.1f})."

        outcome = GradeOutcome(
            passed=passed,
            score=1.0 if passed else 0.0,
            extracted_answer=str(pred_val),
            reference_answer=task.reference_answer_display,
            error_mode=err_mode,
            diagnostic_note=note,
        )
        return passed, outcome

    if gtype == "exact_set_match":
        ref_set = set(str(x).upper() for x in ref)
        if task.task_family == "topological_flow_tracing":
            found = set(re.findall(r"M-[A-Z]", segment.upper()))
            if not found and "NONE" in segment.upper():
                found = set()
        else:
            # Annunciator coordinates R#C#
            found = set(re.findall(r"R\d+C\d+", segment.upper()))

        passed = found == ref_set
        union_n = len(found | ref_set)
        jaccard = 1.0 if union_n == 0 else round(len(found & ref_set) / float(union_n), 3)

        if passed:
            err_mode = "NONE"
            note = f"Exact set match: {sorted(found)}"
        elif not found and ref_set:
            err_mode = "UNPARSEABLE_OR_FALSE_NONE"
            note = f"Predicted empty/NONE vs reference {sorted(ref_set)}."
        elif task.task_family == "annunciator_panel_counting":
            # Detect row/col transposition (e.g., R2C3 instead of R3C2)
            transposed_ref = {f"R{c[3:]}C{c[1]}" for c in ref_set if re.match(r"^R\dC\d$", c)}
            if found == transposed_ref and transposed_ref != ref_set:
                err_mode = "ROW_COL_AXIS_TRANSPOSITION"
                note = f"Model swapped Row and Column indices ({sorted(found)} vs {sorted(ref_set)})."
            elif found - ref_set:
                err_mode = "WARN_CRIT_COLOR_CONFUSION"
                note = f"Included non-CRIT distractor tiles: extra={sorted(found - ref_set)}, missed={sorted(ref_set - found)}."
            else:
                err_mode = "PARTIAL_GRID_RECALL"
                note = f"Missed critical tiles: {sorted(ref_set - found)} (Jaccard={jaccard})."
        else:
            # Flow tracing errors
            extra = found - ref_set
            missed = ref_set - found
            if extra and scene is not None and scene.flow_network.bridge_crossings:
                err_mode = "BRIDGE_CROSSING_HALLUCINATION"
                note = f"False positive flow into {sorted(extra)} (likely mistook non-connecting bridge arc or shut valve)."
            elif extra:
                err_mode = "SHUT_VALVE_LEAK_ERROR"
                note = f"Predicted blocked manifold(s) {sorted(extra)} as active."
            else:
                err_mode = "MISSED_OPEN_FLOW_PATH"
                note = f"Missed valid open path to {sorted(missed)} (Jaccard={jaccard})."

        outcome = GradeOutcome(
            passed=passed,
            score=1.0 if passed else 0.0,
            extracted_answer=", ".join(sorted(found)) if found else "NONE",
            reference_answer=task.reference_answer_display,
            error_mode=err_mode,
            diagnostic_note=note,
        )
        return passed, outcome

    if gtype == "canonical_id_match":
        ref_id = str(ref).upper()
        if ref_id.startswith("CH-"):
            ids = re.findall(r"CH-\d+", segment.upper())
        else:
            ids = re.findall(r"V-\d+", segment.upper())

        pred_id = ids[-1] if ids else segment.upper().strip()
        passed = pred_id == ref_id

        if passed:
            err_mode = "NONE"
            note = f"Exact ID match ({pred_id})."
        elif task.task_family == "cross_modal_sensor_audit":
            err_mode = "CROSS_PANEL_ALIGNMENT_FAILURE"
            note = f"Flagged healthy channel {pred_id} instead of drifted channel {ref_id}."
        else:
            err_mode = "CAUSAL_VALVE_INTERVENTION_ERROR"
            note = f"Selected valve {pred_id} instead of unique causal bottleneck {ref_id}."

        outcome = GradeOutcome(
            passed=passed,
            score=1.0 if passed else 0.0,
            extracted_answer=pred_id,
            reference_answer=ref_id,
            error_mode=err_mode,
            diagnostic_note=note,
        )
        return passed, outcome

    raise ValueError(f"Unsupported grader_type: {gtype}")
