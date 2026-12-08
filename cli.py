"""
Command-Line Interface for IndusSight Visual Task Factory (`cli.py`).

Commands:
  python cli.py generate --count 25 --seed 2026 --out data/benchmark_v1
  python cli.py verify-repeatability --seed 2026
  python cli.py evaluate --dataset data/benchmark_v1 --provider calibration_baseline --model blind_text_only_prior
  python cli.py evaluate --dataset data/benchmark_v1 --provider gemini --model gemini-3.5-flash-lite --api-key YOUR_KEY
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

from indussight.evaluator import PROVIDER_MODEL_PRESETS, evaluate_dataset
from indussight.pipeline import generate_benchmark_pack
from indussight.renderer import render_scene
from indussight.scene import PERTURBATION_PROFILES, TASK_FAMILIES, generate_scene
from indussight.tasks import build_task_from_scene


def cmd_generate(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    print(f"[IndusSight] Generating {args.count} stratified tasks (seed={args.seed}) -> {out_dir} ...")
    manifest = generate_benchmark_pack(output_dir=out_dir, count=args.count, base_seed=args.seed)
    print(f"[OK] Generated {manifest['total_tasks']} tasks | 4-Gate Validation Pass Rate: {manifest['validation_pass_rate'] * 100:.1f}%")
    print(f"[OK] Repeatability Digest: {manifest['repeatability_digest']}")
    print(f"[OK] Manifest saved to: {out_dir / 'manifest.json'}")


def cmd_verify_repeatability(args: argparse.Namespace) -> None:
    print(f"[IndusSight] Running bit-for-bit repeatability audit across all {len(PERTURBATION_PROFILES)} perturbation profiles (seed={args.seed})...")
    for idx, prof in enumerate(PERTURBATION_PROFILES):
        fam = TASK_FAMILIES[idx % len(TASK_FAMILIES)]
        s1 = generate_scene(args.seed + idx, difficulty="hard", perturbation_profile=prof)
        img1, _ = render_scene(s1)
        t1 = build_task_from_scene(s1, fam, "mem.png")

        s2 = generate_scene(args.seed + idx, difficulty="hard", perturbation_profile=prof)
        img2, _ = render_scene(s2)
        t2 = build_task_from_scene(s2, fam, "mem.png")

        b1, b2 = io.BytesIO(), io.BytesIO()
        img1.save(b1, format="PNG")
        img2.save(b2, format="PNG")
        h1 = hashlib.sha256(b1.getvalue()).hexdigest()[:16]
        h2 = hashlib.sha256(b2.getvalue()).hexdigest()[:16]

        if h1 != h2 or t1.to_dict() != t2.to_dict():
            print(f"[FAIL] Non-deterministic mismatch on profile={prof}!")
            sys.exit(1)
        print(f"  [PASS] profile={prof:<16} | task={fam:<32} | png_sha256={h1} == {h2}")
    print("[SUCCESS] 100% deterministic pixel-level and ground-truth repeatability verified.")


def cmd_evaluate(args: argparse.Namespace) -> None:
    ds_dir = Path(args.dataset)
    if not (ds_dir / "manifest.json").exists():
        print(f"[ERROR] Dataset manifest not found at {ds_dir / 'manifest.json'}. Run `python cli.py generate` first.")
        sys.exit(1)

    print(f"[IndusSight] Evaluating provider='{args.provider}' model='{args.model}' on {ds_dir} ...")
    summary = evaluate_dataset(
        dataset_dir=ds_dir,
        provider=args.provider,
        model=args.model,
        api_key=args.api_key,
        limit=args.limit,
        inter_call_delay_s=args.delay,
    )
    print("\n=== BENCHMARK EVALUATION SUMMARY ===")
    print(f"Provider / Model : {summary.provider} / {summary.model}")
    print(f"Overall Accuracy : {summary.correct_tasks}/{summary.total_tasks} ({summary.overall_accuracy * 100:.1f}%)")
    print(f"Avg Latency      : {summary.avg_latency_ms:.1f} ms")
    print("\nAccuracy by Visual Capability:")
    for cap, st in summary.accuracy_by_capability.items():
        print(f"  - {cap:<34}: {st['correct']}/{st['total']} ({st['accuracy'] * 100:.1f}%)")
    print("\nAccuracy by Visual Perturbation:")
    for pert, st in summary.accuracy_by_perturbation.items():
        print(f"  - {pert:<20}: {st['correct']}/{st['total']} ({st['accuracy'] * 100:.1f}%)")
    if summary.error_taxonomy:
        print("\nDiagnostic Error Taxonomy:")
        for mode, cnt in sorted(summary.error_taxonomy.items(), key=lambda kv: -kv[1]):
            print(f"  - {mode:<34}: {cnt}")


def main() -> None:
    parser = argparse.ArgumentParser(description="IndusSight Visual Task Factory CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="Generate a validated synthetic benchmark dataset")
    p_gen.add_argument("--count", type=int, default=25, help="Number of stratified tasks to generate")
    p_gen.add_argument("--seed", type=int, default=2026, help="Base deterministic RNG seed")
    p_gen.add_argument("--out", type=str, default="data/benchmark_v1", help="Output dataset directory")
    p_gen.set_defaults(func=cmd_generate)

    p_rep = sub.add_parser("verify-repeatability", help="Verify pixel-exact deterministic repeatability")
    p_rep.add_argument("--seed", type=int, default=2026, help="Seed to test")
    p_rep.set_defaults(func=cmd_verify_repeatability)

    p_eval = sub.add_parser("evaluate", help="Evaluate a VLM or calibration baseline on a dataset")
    p_eval.add_argument("--dataset", type=str, default="data/benchmark_v1", help="Dataset directory")
    p_eval.add_argument("--provider", type=str, default="calibration_baseline", choices=list(PROVIDER_MODEL_PRESETS.keys()))
    p_eval.add_argument("--model", type=str, default="blind_text_only_prior", help="Model ID")
    p_eval.add_argument("--api-key", type=str, default=None, help="API key (or set GEMINI_API_KEY / OPENROUTER_API_KEY)")
    p_eval.add_argument("--limit", type=int, default=None, help="Optional max tasks to evaluate")
    p_eval.add_argument("--delay", type=float, default=0.0, help="Delay in seconds between API calls (for free rate limits)")
    p_eval.set_defaults(func=cmd_evaluate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
