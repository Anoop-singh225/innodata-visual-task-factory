"""
Automated Dataset Generation & Validation Pipeline (`pipeline.py`).

Generates stratified synthetic benchmark packs covering all 5 visual capability
families, 3 difficulty tiers, and 5 industrial visual perturbations, while
enforcing 100% pass rate across all 4 model-independent validation gates.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from .renderer import render_scene
from .scene import DIFFICULTY_LEVELS, PERTURBATION_PROFILES, TASK_FAMILIES, generate_scene
from .tasks import build_task_from_scene
from .validator import validate_task_bundle


def generate_single_validated_item(
    seed: int,
    task_family: str,
    difficulty: str,
    perturbation_profile: str,
    output_dir: Path,
    index: int,
) -> Dict[str, Any]:
    """Generates one synthetic image + question + answer and enforces all 4 validation gates."""
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    # Deterministic retry loop if an extreme perturbation ever clips a contrast gate
    for attempt in range(10):
        eff_seed = seed + attempt * 10007
        scene = generate_scene(
            seed=eff_seed,
            difficulty=difficulty,
            perturbation_profile=perturbation_profile,
        )
        rel_img = f"images/task_{index:03d}_s{eff_seed}_{task_family[:6]}.png"
        abs_img = output_dir / rel_img
        img, meta = render_scene(scene, output_path=abs_img)
        task = build_task_from_scene(
            scene=scene,
            task_family=task_family,
            image_filename=rel_img,
            task_id=f"IND-{index:03d}-{task_family[:4].upper()}",
        )
        cert = validate_task_bundle(scene, img, meta, task)
        if cert.passed_all:
            img_sha256 = hashlib.sha256(abs_img.read_bytes()).hexdigest()[:16]
            return {
                "index": index,
                "image_sha256": img_sha256,
                "task": task.to_dict(),
                "validation": cert.to_dict(),
                "scene_summary": {
                    "panel_serial": scene.panel_serial,
                    "gauges": [asdict(g) for g in scene.gauges],
                    "digital_channels": [asdict(c) for c in scene.digital_channels],
                    "active_manifolds": scene.flow_network.active_manifolds,
                    "cf_unique_valve_id": scene.flow_network.cf_unique_valve_id,
                },
            }

    raise RuntimeError(
        f"Failed to pass 4 validation gates after 10 deterministic retries for seed={seed}, family={task_family}"
    )


def generate_benchmark_pack(
    output_dir: Path,
    count: int = 25,
    base_seed: int = 2026,
) -> Dict[str, Any]:
    """
    Generates a stratified benchmark pack of `count` validated visual tasks,
    writes `manifest.json`, `tasks.jsonl`, and `validation_summary.json`.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    items: List[Dict[str, Any]] = []
    for i in range(count):
        family = TASK_FAMILIES[i % len(TASK_FAMILIES)]
        difficulty = DIFFICULTY_LEVELS[(i // len(TASK_FAMILIES)) % len(DIFFICULTY_LEVELS)]
        perturbation = PERTURBATION_PROFILES[(i * 2 + i // 5) % len(PERTURBATION_PROFILES)]
        item_seed = base_seed + i * 137

        record = generate_single_validated_item(
            seed=item_seed,
            task_family=family,
            difficulty=difficulty,
            perturbation_profile=perturbation,
            output_dir=output_dir,
            index=i + 1,
        )
        items.append(record)

    passed_count = sum(1 for x in items if x["validation"]["passed_all"])
    manifest_digest = hashlib.sha256(
        json.dumps([x["image_sha256"] + x["task"]["scene_digest"] for x in items]).encode("utf-8")
    ).hexdigest()[:16]

    manifest = {
        "benchmark_name": "IndusSight Safety-Critical Industrial Visual Benchmark",
        "version": "1.0.0",
        "base_seed": base_seed,
        "total_tasks": len(items),
        "validated_tasks": passed_count,
        "validation_pass_rate": round(passed_count / float(max(1, len(items))), 4),
        "repeatability_digest": manifest_digest,
        "task_families": list(TASK_FAMILIES),
        "difficulty_levels": list(DIFFICULTY_LEVELS),
        "perturbation_profiles": list(PERTURBATION_PROFILES),
        "items": items,
    }

    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with (output_dir / "tasks.jsonl").open("w", encoding="utf-8") as f_jsonl:
        for x in items:
            f_jsonl.write(json.dumps(x["task"]) + "\n")

    return manifest
