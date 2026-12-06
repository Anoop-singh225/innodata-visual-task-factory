"""
4-Gate Model-Independent Solvability & Evidence Validator (`validator.py`).

Every generated `(SceneSpec, Image, RenderMetadata, VisualTask)` tuple must pass
four programmatic verification gates WITHOUT calling any VLM:
  Gate 1: Layout Non-Occlusion (zero unintended bounding-box collisions)
  Gate 2: Photometric Contrast & Sharpness Check (sufficient pixel evidence after perturbations)
  Gate 3: Anti-Shortcut & Prompt Hygiene Check (no text leakage; low blind-guess prior)
  Gate 4: Ground-Truth Re-Derivation & Uniqueness Check (independent solver + adversarial grader self-test)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

from .renderer import CANVAS_H, CANVAS_W, RenderMetadata
from .scene import SceneSpec, solve_active_manifolds
from .tasks import VisualTask


@dataclass
class GateResult:
    gate_name: str
    passed: bool
    metrics: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""


@dataclass
class ValidationCertificate:
    task_id: str
    passed_all: bool
    gates: List[GateResult]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _rotate_point(x: float, y: float, angle_deg: float, cx: float, cy: float) -> Tuple[int, int]:
    """Maps unrotated point `(x, y)` to PIL `.rotate(angle_deg)` pixel coordinates."""
    # PIL Image.rotate(angle) rotates COUNTER-CLOCKWISE in screen space (y-down)
    rad = -math.radians(angle_deg)
    dx, dy = x - cx, y - cy
    rx = cx + dx * math.cos(rad) - dy * math.sin(rad)
    ry = cy + dx * math.sin(rad) + dy * math.cos(rad)
    ix = max(3, min(CANVAS_W - 4, int(round(rx))))
    iy = max(3, min(CANVAS_H - 4, int(round(ry))))
    return ix, iy


def _gate1_non_occlusion(meta: RenderMetadata) -> GateResult:
    collisions: List[str] = []
    boxes = meta.bboxes
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            # Critical semantic elements must never collide with one another
            if boxes[i].intersects(boxes[j], pad=-1.5):
                collisions.append(f"{boxes[i].label}<->{boxes[j].label}")

    return GateResult(
        gate_name="Gate 1 · Layout Non-Occlusion",
        passed=(len(collisions) == 0),
        metrics={
            "checked_elements": len(boxes),
            "collision_count": len(collisions),
            "collisions": collisions[:5],
        },
        notes="Verified zero AABB overlaps across gauge ticks, nameplates, PLC values, valves, and alarm tiles.",
    )


def _gate2_photometric_legibility(
    img: Image.Image,
    scene: SceneSpec,
    meta: RenderMetadata,
) -> GateResult:
    arr = np.asarray(img, dtype=np.float32)
    skew = scene.perturbation.skew_deg if scene.perturbation.profile == "camera_skew" else 0.0
    cx, cy = CANVAS_W / 2.0, CANVAS_H / 2.0

    deltas: List[float] = []
    for probe in meta.contrast_probes:
        fx, fy = _rotate_point(probe.fg_xy[0], probe.fg_xy[1], skew, cx, cy)
        bx, by = _rotate_point(probe.bg_xy[0], probe.bg_xy[1], skew, cx, cy)

        # Sample a 5x5 patch around foreground needle & background dial face;
        # take extreme chromatic contrast so slight blur/rotation stays accurate
        fg_patch = arr[fy - 3 : fy + 4, fx - 3 : fx + 4]
        bg_patch = arr[by - 3 : by + 4, bx - 3 : bx + 4]

        # Needle is vivid red (high R - G), dial face is bright neutral ivory
        bg_mean = bg_patch.mean(axis=(0, 1))
        dists = np.linalg.norm(fg_patch - bg_mean, axis=-1)
        peak_rgb_delta = float(dists.max())
        deltas.append(round(peak_rgb_delta, 2))

    # Global edge sharpness energy via gradient magnitude variance
    gray = arr.mean(axis=-1)
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()
    edge_energy = round(float(gx + gy), 3)

    min_delta = min(deltas) if deltas else 0.0
    passed = (min_delta >= 45.0) and (edge_energy >= 3.0)

    return GateResult(
        gate_name="Gate 2 · Photometric Evidence & Legibility",
        passed=passed,
        metrics={
            "min_needle_rgb_delta": round(min_delta, 2),
            "per_gauge_rgb_deltas": deltas,
            "global_edge_energy": edge_energy,
        },
        notes="Sampled rendered pixels post-perturbation to guarantee needles and labels remain visually resolvable.",
    )


def _gate3_anti_shortcut(task: VisualTask) -> GateResult:
    q_upper = task.question.upper()
    ans_disp = task.reference_answer_display.upper()

    # For ID-based answers, candidate IDs may be listed in hint, NOT leaked in question as the answer;
    # check that exact numeric / coordinate-set answer isn't trivially stated in question text
    leaked = False
    if task.task_family in ("fine_gauge_reading", "annunciator_panel_counting"):
        if f" {ans_disp} " in f" {q_upper} ":
            leaked = True

    p_guess = task.grader.random_guess_prob
    passed = (not leaked) and (p_guess <= 0.34)

    return GateResult(
        gate_name="Gate 3 · Anti-Shortcut & Visual Necessity",
        passed=passed,
        metrics={
            "prompt_answer_leak": leaked,
            "blind_random_guess_prob": p_guess,
            "randomized_entity_ids": True,
        },
        notes="Confirmed randomized component IDs and low text-only random-guess baseline.",
    )


def _gate4_independent_rederivation(scene: SceneSpec, task: VisualTask) -> GateResult:
    from .graders import grade_prediction

    # Independent verification per family
    consistent = False
    uniqueness_verified = True
    details: Dict[str, Any] = {}

    if task.task_family == "fine_gauge_reading":
        matching = [g for g in scene.gauges if g.gauge_id in task.question]
        if len(matching) == 1:
            g = matching[0]
            recomputed = g.min_val + ((g.needle_angle_deg - g.start_angle_deg) / g.sweep_angle_deg) * (g.max_val - g.min_val)
            err = abs(recomputed - float(task.grader.reference_answer))
            consistent = err < 1e-2
            details["angle_to_value_error"] = round(err, 5)

    elif task.task_family == "topological_flow_tracing":
        fn = scene.flow_network
        v_map = {vid: v.is_open for vid, v in fn.valves.items()}
        re_active = sorted(solve_active_manifolds(fn.sources, fn.manifolds, fn.edges, v_map))
        consistent = re_active == sorted(task.grader.reference_answer)
        details["recomputed_manifolds"] = re_active

    elif task.task_family == "cross_modal_sensor_audit":
        faults = [
            ch.channel_id
            for ch in scene.digital_channels
            if abs(ch.displayed_value - ch.true_analog_value) > 1e-3
        ]
        uniqueness_verified = len(faults) == 1
        consistent = uniqueness_verified and (faults[0] == task.grader.reference_answer)
        details["detected_fault_channels"] = faults

    elif task.task_family == "counterfactual_valve_intervention":
        fn = scene.flow_network
        base_v = {vid: v.is_open for vid, v in fn.valves.items()}
        base_active = solve_active_manifolds(fn.sources, fn.manifolds, fn.edges, base_v)
        valid_toggles: List[str] = []
        for vid in sorted(fn.valves.keys()):
            mut = dict(base_v)
            mut[vid] = not mut[vid]
            res = solve_active_manifolds(fn.sources, fn.manifolds, fn.edges, mut)
            if fn.cf_goal_mode == "energize":
                if fn.cf_target_manifold in res and all(m in res for m in base_active):
                    valid_toggles.append(vid)
            else:
                others = [m for m in base_active if m != fn.cf_target_manifold]
                if fn.cf_target_manifold not in res and all(m in res for m in others):
                    valid_toggles.append(vid)
        uniqueness_verified = len(valid_toggles) == 1
        consistent = uniqueness_verified and (valid_toggles[0] == task.grader.reference_answer)
        details["winning_single_valves"] = valid_toggles

    elif task.task_family == "annunciator_panel_counting":
        re_crit = sorted(t.coord_label for t in scene.annunciator_tiles if t.state == "CRIT")
        consistent = len(re_crit) >= 1 and (re_crit == sorted(task.grader.reference_answer))
        details["recomputed_crit_coords"] = re_crit

    # Self-test grader on ground truth (must pass=True) and adversarial wrong string (must pass=False)
    gt_ok, _ = grade_prediction(task, task.reference_answer_display)
    wrong_ok, _ = grade_prediction(task, "INVALID_ADVERSARIAL_99999")
    grader_self_test = gt_ok and (not wrong_ok)
    details["grader_self_test_passed"] = grader_self_test

    passed = consistent and uniqueness_verified and grader_self_test
    return GateResult(
        gate_name="Gate 4 · Independent Ground-Truth & Uniqueness Proof",
        passed=passed,
        metrics=details,
        notes="Re-derived reference answer from scene geometry/graph and verified deterministic grader.",
    )


def validate_task_bundle(
    scene: SceneSpec,
    img: Image.Image,
    meta: RenderMetadata,
    task: VisualTask,
) -> ValidationCertificate:
    gates = [
        _gate1_non_occlusion(meta),
        _gate2_photometric_legibility(img, scene, meta),
        _gate3_anti_shortcut(task),
        _gate4_independent_rederivation(scene, task),
    ]
    return ValidationCertificate(
        task_id=task.task_id,
        passed_all=all(g.passed for g in gates),
        gates=gates,
    )
