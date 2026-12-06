"""
Visual Capability Task Factory (`tasks.py`).

Generates 5 families of safety-critical visual understanding questions, paired with
model-independent reference answers, deterministic grading specs, and full
mathematical derivation traces.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from .scene import SceneSpec, TASK_FAMILIES, solve_active_manifolds


@dataclass
class GraderSpec:
    grader_type: str  # 'numeric_tolerance' | 'exact_set_match' | 'canonical_id_match'
    reference_answer: Any
    tolerance: Optional[float] = None
    candidate_space: List[str] = field(default_factory=list)
    random_guess_prob: float = 0.0


@dataclass
class VisualTask:
    task_id: str
    seed: int
    task_family: str
    capability_name: str
    difficulty: str
    perturbation_profile: str
    image_filename: str
    question: str
    answer_format_hint: str
    reference_answer_display: str
    grader: GraderSpec
    derivation_trace: List[str]
    real_world_impact: str
    scene_digest: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_task_from_scene(
    scene: SceneSpec,
    task_family: str,
    image_filename: str,
    task_id: Optional[str] = None,
) -> VisualTask:
    if task_family not in TASK_FAMILIES:
        raise ValueError(f"Unknown task_family '{task_family}'. Expected one of {TASK_FAMILIES}")

    rng = random.Random(scene.seed * 31 + TASK_FAMILIES.index(task_family))
    tid = task_id or f"IND-{scene.seed:05d}-{task_family[:6].upper()}"
    digest = scene.state_digest()

    if task_family == "fine_gauge_reading":
        target_g = rng.choice(scene.gauges)
        # Pick a gauge that does NOT match its digital readout if faulty, OR instruct to read Section A dial!
        # Even better: pick the faulty gauge so reading the digital table gives the WRONG answer!
        faulty_gauges = [
            g for g, ch in zip(scene.gauges, scene.digital_channels) if ch.fault_type is not None
        ]
        if faulty_gauges:
            target_g = faulty_gauges[0]

        tol = round(target_g.minor_step * 0.5, 2)
        ans_num = target_g.true_value
        ans_disp = f"{int(ans_num)}" if float(ans_num).is_integer() else f"{ans_num:.1f}"
        n_bins = max(5, int((target_g.max_val - target_g.min_val) / (2.0 * tol)))

        question = (
            f"Inspect the mechanical analog dial labeled '{target_g.gauge_id}' ({target_g.subsystem}) "
            f"in Section A. Do NOT rely on Section B's digital transmitter table, as a transmitter channel "
            f"may be experiencing sensor drift. What numeric pressure/process value in {target_g.unit} "
            f"is indicated by the red needle on analog gauge {target_g.gauge_id}?"
        )
        hint = (
            f"Respond with ONLY the numeric value in {target_g.unit} (e.g., 125 or 72.5). "
            f"Accepted precision tolerance: ±{tol} {target_g.unit}."
        )
        trace = [
            f"Target analog gauge '{target_g.gauge_id}' scale: [{target_g.min_val}, {target_g.max_val}] {target_g.unit} "
            f"(major={target_g.major_step}, minor={target_g.minor_step}).",
            f"True physical needle angle = {target_g.needle_angle_deg}° along 270° clockwise sweep from {target_g.start_angle_deg}°.",
            f"Note: Linked digital channel shows a drifted value, so visual needle interpolation on {target_g.gauge_id} is mandatory.",
            f"Exact ground-truth reading = {ans_disp} {target_g.unit} (±{tol}).",
        ]
        return VisualTask(
            task_id=tid,
            seed=scene.seed,
            task_family=task_family,
            capability_name="Fine-Grained Analog Scale & Sub-Tick Interpolation",
            difficulty=scene.difficulty,
            perturbation_profile=scene.perturbation.profile,
            image_filename=image_filename,
            question=question,
            answer_format_hint=hint,
            reference_answer_display=ans_disp,
            grader=GraderSpec(
                grader_type="numeric_tolerance",
                reference_answer=ans_num,
                tolerance=tol,
                candidate_space=[f"[{target_g.min_val}..{target_g.max_val}] step {tol}"],
                random_guess_prob=round(1.0 / n_bins, 4),
            ),
            derivation_trace=trace,
            real_world_impact=(
                "Autonomous plant-inspection robots reading legacy Bourdon gauges must interpolate needle "
                "angles accurately without being misled by faulty PLC transmitters."
            ),
            scene_digest=digest,
        )

    if task_family == "topological_flow_tracing":
        fn = scene.flow_network
        active = sorted(fn.active_manifolds)
        ans_disp = ", ".join(active) if active else "NONE"
        n_subsets = max(2, (2 ** len(fn.manifolds)) - 1)

        question = (
            f"Trace the pressurized fluid paths in Section C (P&ID Valve-Flow Topology) starting from "
            f"both supply headers ({' and '.join(fn.sources)}) to the output manifolds ({', '.join(fn.manifolds)}). "
            f"Green [OPEN] valves transmit flow, red [SHUT] valves block flow, and yellow semicircular arcs "
            f"indicate non-connecting pipe bridges jumping over intermediate lines. "
            f"Which output manifold(s) currently receive active flow?"
        )
        hint = (
            "Respond with ONLY the comma-separated manifold IDs in alphabetical order "
            "(e.g., M-A, M-C) or NONE if all manifolds are blocked."
        )
        open_vs = sorted(vid for vid, v in fn.valves.items() if v.is_open)
        shut_vs = sorted(vid for vid, v in fn.valves.items() if not v.is_open)
        trace = [
            f"Supply sources pressurized: {fn.sources}.",
            f"Open valves: {open_vs}; Shut valves: {shut_vs}.",
            f"Non-connecting bridge jumps (lanes): {fn.bridge_crossings}.",
            f"Exact BFS graph reachability yields active manifolds: {active}.",
        ]
        return VisualTask(
            task_id=tid,
            seed=scene.seed,
            task_family=task_family,
            capability_name="Multi-Hop Topological Connectivity & Crossing Disambiguation",
            difficulty=scene.difficulty,
            perturbation_profile=scene.perturbation.profile,
            image_filename=image_filename,
            question=question,
            answer_format_hint=hint,
            reference_answer_display=ans_disp,
            grader=GraderSpec(
                grader_type="exact_set_match",
                reference_answer=active,
                candidate_space=list(fn.manifolds),
                random_guess_prob=round(1.0 / n_subsets, 4),
            ),
            derivation_trace=trace,
            real_world_impact=(
                "Misidentifying pressurized lines or mistaking a P&ID bridge jump for a soldered pipe "
                "junction during Lockout/Tagout (LOTO) maintenance risks hazardous line-break releases."
            ),
            scene_digest=digest,
        )

    if task_family == "cross_modal_sensor_audit":
        faulty = [ch for ch in scene.digital_channels if ch.fault_type is not None]
        assert len(faulty) == 1, "SceneSpec must contain exactly 1 faulty digital channel"
        f_ch = faulty[0]
        candidates = [ch.channel_id for ch in scene.digital_channels]

        question = (
            "Cross-check every digital transmitter readout in Section B (PLC Telemetry) against its "
            "linked primary mechanical analog gauge in Section A. Exactly one PLC channel is suffering "
            "from transmitter drift or a stuck-zero fault and disagrees significantly with its analog dial. "
            "Which digital channel ID is faulty?"
        )
        hint = f"Respond with ONLY the faulty channel ID from {{{', '.join(candidates)}}} (e.g., CH-2)."
        trace = [
            f"Audited {len(scene.digital_channels)} paired analog-to-digital channels.",
            *(
                f"{ch.channel_id} ({ch.linked_gauge_id}): Analog={ch.true_analog_value} {ch.unit} vs "
                f"Digital={ch.displayed_value} {ch.unit} -> Δ={ch.discrepancy} ({ch.fault_type or 'HEALTHY'})"
                for ch in scene.digital_channels
            ),
            f"Unique faulty channel = {f_ch.channel_id}.",
        ]
        return VisualTask(
            task_id=tid,
            seed=scene.seed,
            task_family=task_family,
            capability_name="Cross-Panel Visual Consistency & Sensor Fault Auditing",
            difficulty=scene.difficulty,
            perturbation_profile=scene.perturbation.profile,
            image_filename=image_filename,
            question=question,
            answer_format_hint=hint,
            reference_answer_display=f_ch.channel_id,
            grader=GraderSpec(
                grader_type="canonical_id_match",
                reference_answer=f_ch.channel_id,
                candidate_space=candidates,
                random_guess_prob=round(1.0 / len(candidates), 4),
            ),
            derivation_trace=trace,
            real_world_impact=(
                "Detects silent transmitter calibration drift or frozen SCADA readings (e.g. Three Mile Island / "
                "refinery overfill incidents) by cross-verifying digital telemetry against mechanical dials."
            ),
            scene_digest=digest,
        )

    if task_family == "counterfactual_valve_intervention":
        fn = scene.flow_network
        target_m = fn.cf_target_manifold
        mode = fn.cf_goal_mode
        ans_v = fn.cf_unique_valve_id
        v_candidates = sorted(fn.valves.keys())

        if mode == "energize":
            goal_clause = (
                f"deliver active flow to currently unpressurized manifold '{target_m}' "
                f"while keeping all currently active manifolds ({', '.join(fn.active_manifolds)}) supplied"
            )
        else:
            other_active = [m for m in fn.active_manifolds if m != target_m]
            keep_clause = (
                f"while keeping {', '.join(other_active)} supplied"
                if other_active
                else "cutting off flow to that manifold cleanly"
            )
            goal_clause = f"isolate (shut off flow to) currently pressurized manifold '{target_m}' {keep_clause}"

        question = (
            f"Examine the P&ID piping network in Section C. Suppose an operator may toggle the state of "
            f"ONLY ONE valve (OPEN -> SHUT or SHUT -> OPEN). Which single valve ID must be toggled to "
            f"{goal_clause}?"
        )
        hint = f"Respond with ONLY the single valve ID from {{{', '.join(v_candidates)}}} (e.g., {v_candidates[0]})."

        base_state = {vid: v.is_open for vid, v in fn.valves.items()}
        sim_lines = []
        for vid in v_candidates:
            mut = dict(base_state)
            mut[vid] = not mut[vid]
            res = solve_active_manifolds(fn.sources, fn.manifolds, fn.edges, mut)
            sim_lines.append(f"Toggle {vid} -> active manifolds = {res}")

        trace = [
            f"Baseline active manifolds: {fn.active_manifolds}; Counterfactual mode='{mode}' on '{target_m}'.",
            *sim_lines,
            f"Exhaustive single-valve simulation confirms unique winning valve: {ans_v}.",
        ]
        return VisualTask(
            task_id=tid,
            seed=scene.seed,
            task_family=task_family,
            capability_name="Counterfactual & Causal Spatial Diagram Reasoning",
            difficulty=scene.difficulty,
            perturbation_profile=scene.perturbation.profile,
            image_filename=image_filename,
            question=question,
            answer_format_hint=hint,
            reference_answer_display=ans_v,
            grader=GraderSpec(
                grader_type="canonical_id_match",
                reference_answer=ans_v,
                candidate_space=v_candidates,
                random_guess_prob=round(1.0 / len(v_candidates), 4),
            ),
            derivation_trace=trace,
            real_world_impact=(
                "Emergency shutdown & bypass routing requires AI copilots to reason causally about single-point "
                "valve operations without inadvertently starving critical cooling loops."
            ),
            scene_digest=digest,
        )

    if task_family == "annunciator_panel_counting":
        crit_coords = sorted(t.coord_label for t in scene.annunciator_tiles if t.state == "CRIT")
        all_coords = [t.coord_label for t in scene.annunciator_tiles]
        ans_disp = ", ".join(crit_coords)

        question = (
            f"Inspect Section D (Alarm Matrix), which is organized by rows R1..R{scene.annunciator_rows} "
            f"and columns C1..C{scene.annunciator_cols}. Identify the exact grid coordinate(s) (in R#C# format) "
            f"of every alarm tile currently showing status 'CRIT' (critical red alarm). Do not include 'WARN' "
            f"or 'OK' tiles."
        )
        hint = "Respond with ONLY the comma-separated grid coordinates in sorted order (e.g., R1C2, R3C4)."
        trace = [
            f"Grid dimensions: {scene.annunciator_rows}x{scene.annunciator_cols} ({len(all_coords)} total tiles).",
            f"CRIT tiles: {[(t.coord_label, t.code) for t in scene.annunciator_tiles if t.state == 'CRIT']}.",
            f"WARN distractors: {[(t.coord_label, t.code) for t in scene.annunciator_tiles if t.state == 'WARN']}.",
            f"Exact coordinate set = {crit_coords}.",
        ]
        return VisualTask(
            task_id=tid,
            seed=scene.seed,
            task_family=task_family,
            capability_name="Dense Grid Spatial Localization & Conditional Filtering",
            difficulty=scene.difficulty,
            perturbation_profile=scene.perturbation.profile,
            image_filename=image_filename,
            question=question,
            answer_format_hint=hint,
            reference_answer_display=ans_disp,
            grader=GraderSpec(
                grader_type="exact_set_match",
                reference_answer=crit_coords,
                candidate_space=all_coords,
                random_guess_prob=round(1.0 / max(10, 2 ** min(8, len(all_coords))), 4),
            ),
            derivation_trace=trace,
            real_world_impact=(
                "Control-room alarm floods require pinpointing exact row/column coordinates of critical red "
                "trips amid amber warnings without row-column transposition errors."
            ),
            scene_digest=digest,
        )

    raise AssertionError("Unreachable")
