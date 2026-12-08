"""
Interactive FastAPI Web Studio for IndusSight Visual Task Factory (`app.py`).

Launch with:
  python app.py
Opens at http://127.0.0.1:8000
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from indussight.evaluator import PROVIDER_MODEL_PRESETS, call_vision_model, evaluate_dataset
from indussight.graders import grade_prediction
from indussight.pipeline import generate_benchmark_pack, generate_single_validated_item
from indussight.scene import DIFFICULTY_LEVELS, PERTURBATION_PROFILES, TASK_FAMILIES, generate_scene
from indussight.tasks import GraderSpec, VisualTask


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data" / "benchmark_v1"
LIVE_DIR = ROOT_DIR / "data" / "live_sandbox"
STATIC_DIR = ROOT_DIR / "static"

app = FastAPI(title="IndusSight Visual Task Factory Studio", version="1.0.0")


def _ensure_default_pack() -> None:
    if not (DATA_DIR / "manifest.json").exists():
        generate_benchmark_pack(output_dir=DATA_DIR, count=25, base_seed=2026)
        # Pre-compute the two non-visual calibration baselines out of the box
        evaluate_dataset(DATA_DIR, "calibration_baseline", "blind_text_only_prior")
        evaluate_dataset(DATA_DIR, "calibration_baseline", "ocr_shortcut_no_geometry")


class CustomSynthRequest(BaseModel):
    seed: int = 4040
    task_family: str = "fine_gauge_reading"
    difficulty: str = "medium"
    perturbation_profile: str = "clean"


class SingleProbeRequest(BaseModel):
    source: str = "benchmark"  # 'benchmark' or 'live'
    task_dict: dict
    provider: str = "gemini"
    model: str = "gemini-3.5-flash-lite"
    api_key: Optional[str] = None


class BatchEvalRequest(BaseModel):
    provider: str = "gemini"
    model: str = "gemini-3.5-flash-lite"
    api_key: Optional[str] = None
    limit: int = 15
    delay: float = 0.5


class RegeneratePackRequest(BaseModel):
    count: int = 25
    base_seed: int = 2026


@app.on_event("startup")
def on_startup() -> None:
    _ensure_default_pack()
    LIVE_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/config")
def get_config() -> dict:
    return {
        "task_families": list(TASK_FAMILIES),
        "difficulty_levels": list(DIFFICULTY_LEVELS),
        "perturbation_profiles": list(PERTURBATION_PROFILES),
        "provider_presets": PROVIDER_MODEL_PRESETS,
        "configured_providers": {
            "groq": bool(os.environ.get("GROQ_API_KEY")),
            "gemini": bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
            "openrouter": bool(os.environ.get("OPENROUTER_API_KEY")),
            "openai": bool(os.environ.get("OPENAI_API_KEY")),
        },
    }


@app.get("/api/dataset")
def get_dataset() -> dict:
    _ensure_default_pack()
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    eval_dir = DATA_DIR / "evaluations"
    evals = []
    if eval_dir.exists():
        for p in sorted(eval_dir.glob("eval_*.json")):
            evals.append(json.loads(p.read_text(encoding="utf-8")))
    return {"manifest": manifest, "evaluations": evals}


@app.post("/api/regenerate")
def regenerate_pack(req: RegeneratePackRequest) -> dict:
    count = max(5, min(100, req.count))
    manifest = generate_benchmark_pack(output_dir=DATA_DIR, count=count, base_seed=req.base_seed)
    evaluate_dataset(DATA_DIR, "calibration_baseline", "blind_text_only_prior")
    evaluate_dataset(DATA_DIR, "calibration_baseline", "ocr_shortcut_no_geometry")
    return {"status": "ok", "manifest": manifest}


@app.post("/api/synthesize")
def synthesize_one(req: CustomSynthRequest) -> dict:
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    idx = abs(req.seed) % 999 + 1
    item = generate_single_validated_item(
        seed=req.seed,
        task_family=req.task_family,
        difficulty=req.difficulty,
        perturbation_profile=req.perturbation_profile,
        output_dir=LIVE_DIR,
        index=idx,
    )
    return {"item": item, "image_url": f"/live-media/{item['task']['image_filename']}"}


@app.post("/api/probe")
def probe_single_task(req: SingleProbeRequest) -> dict:
    try:
        t_dict = req.task_dict
        grader = GraderSpec(**t_dict["grader"])
        task = VisualTask(**{**t_dict, "grader": grader})
        base_dir = LIVE_DIR if req.source == "live" else DATA_DIR
        img_path = base_dir / task.image_filename
        if not img_path.exists():
            raise HTTPException(status_code=404, detail=f"Image not found at {img_path}")

        scene = generate_scene(task.seed, task.difficulty, task.perturbation_profile)
        raw_resp, lat_ms = call_vision_model(
            provider=req.provider,
            model=req.model,
            image_path=img_path,
            task=task,
            api_key=req.api_key,
            scene=scene,
        )
        _, outcome = grade_prediction(task, raw_resp, scene=scene)
        return {
            "provider": req.provider,
            "model": req.model,
            "latency_ms": lat_ms,
            "raw_response": raw_resp,
            "grade": outcome.to_dict(),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/evaluate-batch")
def run_batch_eval(req: BatchEvalRequest) -> dict:
    try:
        has_user_key = bool((req.api_key or "").strip())
        max_cap = 100 if (req.provider == "calibration_baseline" or has_user_key) else 10
        summary = evaluate_dataset(
            dataset_dir=DATA_DIR,
            provider=req.provider,
            model=req.model,
            api_key=req.api_key,
            limit=max(1, min(max_cap, req.limit)),
            inter_call_delay_s=max(0.0, req.delay),
        )
        return {"summary": summary.to_dict()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/dataset-media/{subpath:path}")
def serve_dataset_media(subpath: str):
    target = (DATA_DIR / subpath).resolve()
    if not str(target).startswith(str(DATA_DIR.resolve())) or not target.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(target)


@app.get("/live-media/{subpath:path}")
def serve_live_media(subpath: str):
    target = (LIVE_DIR / subpath).resolve()
    if not str(target).startswith(str(LIVE_DIR.resolve())) or not target.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(target)


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    print(f"\n[IndusSight Studio] Starting server at http://{host}:{port} ...")
    uvicorn.run(app, host=host, port=port)
