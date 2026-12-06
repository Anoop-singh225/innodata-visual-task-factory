"""
Deterministic Procedural Scene & Physics Engine (`SceneSpec`).

Establishes 100% mathematical ground truth BEFORE any pixel is rendered,
ensuring reference answers are completely independent of any evaluated VLM.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Set, Tuple


DIFFICULTY_LEVELS = ("easy", "medium", "hard")
PERTURBATION_PROFILES = (
    "clean",
    "specular_glare",
    "camera_skew",
    "low_light_grain",
    "motion_defocus",
)
TASK_FAMILIES = (
    "fine_gauge_reading",
    "topological_flow_tracing",
    "cross_modal_sensor_audit",
    "counterfactual_valve_intervention",
    "annunciator_panel_counting",
)


@dataclass
class BBox:
    """Axis-aligned bounding box in final 1x canvas coordinates."""
    x1: float
    y1: float
    x2: float
    y2: float
    label: str = ""
    category: str = ""

    def intersects(self, other: "BBox", pad: float = 0.0) -> bool:
        return not (
            self.x2 + pad <= other.x1
            or other.x2 + pad <= self.x1
            or self.y2 + pad <= other.y1
            or other.y2 + pad <= self.y1
        )


@dataclass
class GaugeSpec:
    gauge_id: str
    subsystem: str
    unit: str
    min_val: int
    max_val: int
    major_step: int
    minor_step: int
    redline_val: int
    true_value: float
    needle_angle_deg: float  # Standard screen-polar or clock convention stored explicitly
    start_angle_deg: float = 135.0   # Bottom-left (PIL angles clockwise from +X: 135 deg)
    sweep_angle_deg: float = 270.0   # Clockwise 270 deg sweep to 45 deg (bottom-right)

    @property
    def is_over_redline(self) -> bool:
        return self.true_value >= self.redline_val


@dataclass
class DigitalChannelSpec:
    channel_id: str
    linked_gauge_id: str
    displayed_value: float
    true_analog_value: float
    unit: str
    fault_type: Optional[str] = None  # None | 'DRIFT_HIGH' | 'DRIFT_LOW' | 'STUCK_ZERO'

    @property
    def discrepancy(self) -> float:
        return round(abs(self.displayed_value - self.true_analog_value), 2)


@dataclass
class ValveNode:
    valve_id: str
    is_open: bool
    row: int
    col: int  # 0 = upper stage, 1 = lower/cross stage


@dataclass
class PipeEdge:
    src: str
    dst: str
    via_valve: Optional[str] = None
    has_bridge_crossing: bool = False


@dataclass
class FlowNetworkSpec:
    sources: List[str]
    manifolds: List[str]
    valves: Dict[str, ValveNode]
    edges: List[PipeEdge]
    bridge_crossings: List[Tuple[int, int]]  # Visual non-connecting cross-overs (lane_a, lane_b)
    active_manifolds: List[str] = field(default_factory=list)
    # Counterfactual task metadata (guaranteed unique single-valve intervention)
    cf_target_manifold: str = ""
    cf_goal_mode: str = ""  # 'energize' or 'isolate'
    cf_unique_valve_id: str = ""


@dataclass
class AnnunciatorTile:
    row: int
    col: int
    coord_label: str  # e.g. R2C3
    code: str         # e.g. PMP-4
    state: str        # 'OK' | 'WARN' | 'CRIT' | 'OFF'


@dataclass
class PerturbationSpec:
    profile: str
    glare_intensity: float = 0.0
    glare_angle_deg: float = 32.0
    skew_deg: float = 0.0
    perspective_factor: float = 0.0
    noise_sigma: float = 0.0
    brightness_scale: float = 1.0
    blur_radius: float = 0.0


@dataclass
class SceneSpec:
    seed: int
    difficulty: str
    perturbation: PerturbationSpec
    panel_serial: str
    gauges: List[GaugeSpec]
    digital_channels: List[DigitalChannelSpec]
    flow_network: FlowNetworkSpec
    annunciator_rows: int
    annunciator_cols: int
    annunciator_tiles: List[AnnunciatorTile]

    def state_digest(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def solve_active_manifolds(
    sources: List[str],
    manifolds: List[str],
    edges: List[PipeEdge],
    valve_states: Dict[str, bool],
) -> List[str]:
    """Exact BFS reachability over open valves (100% deterministic physics solver)."""
    adj: Dict[str, List[str]] = {}
    for e in edges:
        if e.via_valve is not None and not valve_states.get(e.via_valve, False):
            continue
        adj.setdefault(e.src, []).append(e.dst)

    visited: Set[str] = set(sources)
    queue: List[str] = list(sources)
    while queue:
        curr = queue.pop(0)
        for nxt in adj.get(curr, []):
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)

    return [m for m in manifolds if m in visited]


def _build_flow_network(rng: random.Random, difficulty: str) -> FlowNetworkSpec:
    """
    Constructs a multi-lane P&ID piping topology with non-connecting bridge crossings
    and guarantees a unique single-valve counterfactual solution.
    """
    num_lanes = 3 if difficulty == "easy" else 4
    sources = [f"SRC-{i + 1}" for i in range(2)]
    manifold_tags = rng.sample(["M-A", "M-B", "M-C", "M-D", "M-E", "M-F"], num_lanes)
    manifold_tags.sort()

    # Create unique valve IDs so models cannot memorize positions by fixed numbers
    valve_nums = sorted(rng.sample(range(11, 89), num_lanes * 2))
    v_ids = [f"V-{n}" for n in valve_nums]

    # Try deterministic candidate topologies until we get both:
    # 1) Non-trivial active manifold subset (at least 1 active, at least 1 inactive)
    # 2) Provably UNIQUE single-valve counterfactual solution
    for _attempt in range(80):
        valves: Dict[str, ValveNode] = {}
        edges: List[PipeEdge] = []
        bridge_crossings: List[Tuple[int, int]] = []

        # Stage 1: Primary lane valves (one per lane from header sources)
        for lane in range(num_lanes):
            src = sources[0] if lane < (num_lanes // 2 + num_lanes % 2) else sources[1]
            junc = f"J-{lane}"
            v1_id = v_ids[lane]
            is_open_1 = rng.choice([True, False, True])
            valves[v1_id] = ValveNode(valve_id=v1_id, is_open=is_open_1, row=lane, col=0)
            edges.append(PipeEdge(src=src, dst=junc, via_valve=v1_id))

        # Cross-tie bridge(s) between adjacent or non-adjacent junctions (visual complexity!)
        cross_pairs: List[Tuple[int, int]] = []
        if difficulty in ("medium", "hard"):
            a = rng.randrange(0, num_lanes - 1)
            b = min(num_lanes - 1, a + (2 if difficulty == "hard" and num_lanes >= 4 else 1))
            cross_pairs.append((a, b))
            if abs(b - a) == 2:
                # Non-connecting pipe bridge over the middle lane!
                bridge_crossings.append((a, b))

        # Stage 2: Downstream isolation valves into output manifolds (+ optional cross-tie)
        for lane in range(num_lanes):
            junc = f"J-{lane}"
            v2_id = v_ids[num_lanes + lane]
            is_open_2 = rng.choice([True, False])
            valves[v2_id] = ValveNode(valve_id=v2_id, is_open=is_open_2, row=lane, col=1)
            edges.append(PipeEdge(src=junc, dst=manifold_tags[lane], via_valve=v2_id))

        for (la, lb) in cross_pairs:
            # Bidirectional unvalved header tie between J-la and J-lb BEFORE stage-2 valves
            # OR one-way bypass depending on pressure header
            edges.append(PipeEdge(src=f"J-{la}", dst=f"J-{lb}", via_valve=None, has_bridge_crossing=(abs(lb - la) > 1)))
            edges.append(PipeEdge(src=f"J-{lb}", dst=f"J-{la}", via_valve=None, has_bridge_crossing=(abs(lb - la) > 1)))

        base_state = {vid: v.is_open for vid, v in valves.items()}
        active = solve_active_manifolds(sources, manifold_tags, edges, base_state)

        if not (1 <= len(active) < num_lanes):
            continue

        # Search for a counterfactual goal with a STRICTLY UNIQUE single-valve toggle
        inactive = [m for m in manifold_tags if m not in active]
        found_cf = None

        # Check 'energize' goal on each inactive manifold
        for target_m in inactive:
            winners = []
            for vid in valves:
                mutated = dict(base_state)
                mutated[vid] = not mutated[vid]
                new_active = solve_active_manifolds(sources, manifold_tags, edges, mutated)
                # Must energize target_m without cutting off already-active manifolds
                if target_m in new_active and all(m in new_active for m in active):
                    winners.append(vid)
            if len(winners) == 1:
                found_cf = (target_m, "energize", winners[0])
                break

        # Or check 'isolate' goal on each active manifold
        if found_cf is None:
            for target_m in active:
                other_active = [m for m in active if m != target_m]
                winners = []
                for vid in valves:
                    mutated = dict(base_state)
                    mutated[vid] = not mutated[vid]
                    new_active = solve_active_manifolds(sources, manifold_tags, edges, mutated)
                    if target_m not in new_active and all(m in new_active for m in other_active):
                        winners.append(vid)
                if len(winners) == 1:
                    found_cf = (target_m, "isolate", winners[0])
                    break

        if found_cf is not None:
            return FlowNetworkSpec(
                sources=sources,
                manifolds=manifold_tags,
                valves=valves,
                edges=edges,
                bridge_crossings=bridge_crossings,
                active_manifolds=active,
                cf_target_manifold=found_cf[0],
                cf_goal_mode=found_cf[1],
                cf_unique_valve_id=found_cf[2],
            )

    # Deterministic fallback with guaranteed unique intervention
    valves = {
        v_ids[0]: ValveNode(v_ids[0], True, 0, 0),
        v_ids[1]: ValveNode(v_ids[1], True, 1, 0),
        v_ids[2]: ValveNode(v_ids[2], False, 2, 0),
        v_ids[num_lanes]: ValveNode(v_ids[num_lanes], True, 0, 1),
        v_ids[num_lanes + 1]: ValveNode(v_ids[num_lanes + 1], False, 1, 1),
        v_ids[num_lanes + 2]: ValveNode(v_ids[num_lanes + 2], True, 2, 1),
    }
    edges = [
        PipeEdge(sources[0], "J-0", v_ids[0]),
        PipeEdge(sources[0], "J-1", v_ids[1]),
        PipeEdge(sources[1], "J-2", v_ids[2]),
        PipeEdge("J-0", manifold_tags[0], v_ids[num_lanes]),
        PipeEdge("J-1", manifold_tags[1], v_ids[num_lanes + 1]),
        PipeEdge("J-2", manifold_tags[2], v_ids[num_lanes + 2]),
    ]
    base_state = {vid: v.is_open for vid, v in valves.items()}
    active = solve_active_manifolds(sources, manifold_tags[:3], edges, base_state)
    return FlowNetworkSpec(
        sources=sources,
        manifolds=manifold_tags[:3],
        valves=valves,
        edges=edges,
        bridge_crossings=[],
        active_manifolds=active,
        cf_target_manifold=manifold_tags[1],
        cf_goal_mode="energize",
        cf_unique_valve_id=v_ids[num_lanes + 1],
    )


def _build_perturbation(rng: random.Random, profile: str, difficulty: str) -> PerturbationSpec:
    scale = 0.7 if difficulty == "easy" else (1.0 if difficulty == "medium" else 1.25)
    if profile == "clean":
        return PerturbationSpec(profile="clean")
    if profile == "specular_glare":
        return PerturbationSpec(
            profile="specular_glare",
            glare_intensity=min(0.42, round(0.24 * scale, 3)),
            glare_angle_deg=round(rng.uniform(22.0, 52.0), 1),
        )
    if profile == "camera_skew":
        return PerturbationSpec(
            profile="camera_skew",
            skew_deg=round(rng.choice([-1, 1]) * rng.uniform(1.8, 3.4) * scale, 2),
            perspective_factor=round(0.025 * scale, 4),
        )
    if profile == "low_light_grain":
        return PerturbationSpec(
            profile="low_light_grain",
            noise_sigma=round(9.5 * scale, 2),
            brightness_scale=round(max(0.76, 0.88 - 0.05 * (scale - 1.0)), 3),
        )
    if profile == "motion_defocus":
        return PerturbationSpec(
            profile="motion_defocus",
            blur_radius=round(min(1.45, 0.85 * scale), 2),
        )
    raise ValueError(f"Unknown perturbation profile: {profile}")


def generate_scene(
    seed: int,
    difficulty: str = "medium",
    perturbation_profile: str = "clean",
) -> SceneSpec:
    """
    Deterministically synthesizes a complete industrial control panel & P&ID state
    from `seed`, `difficulty`, and `perturbation_profile`.
    """
    if difficulty not in DIFFICULTY_LEVELS:
        raise ValueError(f"difficulty must be one of {DIFFICULTY_LEVELS}")
    if perturbation_profile not in PERTURBATION_PROFILES:
        raise ValueError(f"perturbation_profile must be one of {PERTURBATION_PROFILES}")

    rng = random.Random(seed)
    panel_serial = f"IND-{rng.randint(1000, 9999)}-{difficulty[:3].upper()}"

    # 1. Generate 3 or 4 Analog Gauges with distinct scale ranges
    num_gauges = 3 if difficulty == "easy" else 4
    scale_catalog = [
        ("PSI", 0, 100, 20, 5, 80),
        ("PSI", 0, 200, 40, 10, 160),
        ("kPa", 0, 300, 50, 10, 240),
        ("BAR", 0, 160, 20, 5, 130),
        ("PSI", 0, 400, 50, 10, 320),
    ]
    chosen_scales = rng.sample(scale_catalog, num_gauges)
    subsystems = rng.sample(
        ["BOILER LOOP", "COOLANT HDR", "TURBINE INLET", "PURGE LINE", "REACTOR JACKET", "FEED PUMP"],
        num_gauges,
    )
    gauge_nums = sorted(rng.sample(range(101, 499), num_gauges))

    gauges: List[GaugeSpec] = []
    for idx in range(num_gauges):
        unit, mn, mx, maj, mnr, red = chosen_scales[idx]
        gid = f"G-{gauge_nums[idx]}"
        # Pick clean minor-tick multiples for easy/medium, half-minor-tick interpolation for hard!
        step_quantum = mnr if difficulty != "hard" else (mnr / 2.0)
        total_steps = int((mx - mn) / step_quantum)
        # Avoid hugging exact 0 or max extreme so needle is clearly visible inside dial
        chosen_step = rng.randint(2, total_steps - 2)
        val = round(mn + chosen_step * step_quantum, 1)
        if val.is_integer():
            val = float(int(val))

        frac = (val - mn) / float(mx - mn)
        start_deg = 135.0
        sweep_deg = 270.0
        needle_deg = round(start_deg + frac * sweep_deg, 3)

        gauges.append(
            GaugeSpec(
                gauge_id=gid,
                subsystem=subsystems[idx],
                unit=unit,
                min_val=mn,
                max_val=mx,
                major_step=maj,
                minor_step=mnr,
                redline_val=red,
                true_value=val,
                needle_angle_deg=needle_deg,
                start_angle_deg=start_deg,
                sweep_angle_deg=sweep_deg,
            )
        )

    # 2. Digital Telemetry PLC Table — inject EXACTLY ONE clear sensor discrepancy fault!
    fault_idx = rng.randrange(num_gauges)
    fault_kind = rng.choice(["DRIFT_HIGH", "DRIFT_LOW", "STUCK_ZERO"])
    digital_channels: List[DigitalChannelSpec] = []
    for idx, g in enumerate(gauges):
        ch_id = f"CH-{idx + 1}"
        if idx == fault_idx:
            span = g.max_val - g.min_val
            delta = max(g.major_step * 1.5, round(span * 0.24))
            if fault_kind == "STUCK_ZERO" and g.true_value >= g.major_step * 1.5:
                disp = 0.0
                actual_fault = "STUCK_ZERO"
            elif fault_kind == "DRIFT_HIGH" and (g.true_value + delta) <= g.max_val:
                disp = round(g.true_value + delta, 1)
                actual_fault = "DRIFT_HIGH"
            else:
                disp = round(max(0.0, g.true_value - delta), 1)
                if abs(disp - g.true_value) < g.major_step:
                    disp = round(min(float(g.max_val), g.true_value + delta), 1)
                    actual_fault = "DRIFT_HIGH"
                else:
                    actual_fault = "DRIFT_LOW"
        else:
            disp = g.true_value
            actual_fault = None

        digital_channels.append(
            DigitalChannelSpec(
                channel_id=ch_id,
                linked_gauge_id=g.gauge_id,
                displayed_value=disp,
                true_analog_value=g.true_value,
                unit=g.unit,
                fault_type=actual_fault,
            )
        )

    # 3. Piping & Valve Flow Topology
    flow_net = _build_flow_network(rng, difficulty)

    # 4. Annunciator Alarm Matrix
    a_rows = 3 if difficulty == "easy" else 4
    a_cols = 4 if difficulty != "hard" else 5
    code_prefixes = ["PMP", "VLV", "TMP", "PRS", "FLW", "GEN", "aux", "UPS"]
    used_codes: Set[str] = set()
    tiles: List[AnnunciatorTile] = []

    # Guarantee distinct non-zero counts of CRIT and WARN for rich conditional questions
    states_pool = ["OK", "OK", "OK", "WARN", "CRIT", "OFF"]
    for r in range(1, a_rows + 1):
        for c in range(1, a_cols + 1):
            while True:
                cand = f"{rng.choice(code_prefixes).upper()}-{rng.randint(1, 9)}"
                if cand not in used_codes:
                    used_codes.add(cand)
                    break
            st = rng.choice(states_pool)
            tiles.append(
                AnnunciatorTile(
                    row=r,
                    col=c,
                    coord_label=f"R{r}C{c}",
                    code=cand,
                    state=st,
                )
            )

    # Ensure at least 1 CRIT and 1 WARN tile exist
    if not any(t.state == "CRIT" for t in tiles):
        tiles[0].state = "CRIT"
    if not any(t.state == "WARN" for t in tiles):
        tiles[-1].state = "WARN"

    perturbation = _build_perturbation(rng, perturbation_profile, difficulty)

    return SceneSpec(
        seed=seed,
        difficulty=difficulty,
        perturbation=perturbation,
        panel_serial=panel_serial,
        gauges=gauges,
        digital_channels=digital_channels,
        flow_network=flow_net,
        annunciator_rows=a_rows,
        annunciator_cols=a_cols,
        annunciator_tiles=tiles,
    )
