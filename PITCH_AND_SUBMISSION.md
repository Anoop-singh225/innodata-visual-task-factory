# IndusSight — Hackathon Pitch Deck & Hack2skill Submission Guide

> **Track:** Innodata Frontier AI Hackathon · Visual Task Factory  
> **Project:** IndusSight: Safety-Critical Industrial Visual Task Factory  
> **Live Studio URL (Local):** `http://127.0.0.1:8000`

---

## 1. 2-Minute Live Demo Script

Use this step-by-step walkthrough when recording your demo video or presenting live to judges:

### `[0:00 – 0:25]` Hook & Real-World Problem
* **Show:** Web Studio **Tab 1 (`Task Factory & Validator`)** displaying a generated `1360×900` industrial control panel (`task_001`).
* **Say:**  
  *"Frontier VLMs look great on internet photos, but industrial inspection robots and plant copilots fail silently on safety-critical visual precision: reading analog Bourdon dials, tracing P&ID pipe bridges, catching drifted PLC sensors, and locating critical alarms. If a model reads the drifted digital PLC table instead of the physical needle, it can cause an overpressure failure."*

### `[0:25 – 0:55]` Live Procedural Synthesis & Independent Ground Truth
* **Action:** Change **Seed** (e.g., `4040`), select **Task Family** = `topological_flow_tracing` (or `counterfactual_valve_intervention`), **Difficulty** = `hard`, **Perturbation** = `specular_glare`, and click **`Synthesize New Task`**.
* **Show:** The newly rendered image with glare + non-connecting yellow pipe jump arcs, plus the **Model-Independent Reference Answer** and **Derivation Trace**.
* **Say:**  
  *"IndusSight establishes 100% mathematical ground truth before a single pixel is rendered—using dial trigonometry and exact BFS graph reachability—completely independent of any evaluated VLM. The same seed always produces a bit-for-bit identical PNG (`SHA-256` verified)."*

### `[0:55 – 1:25]` 4-Gate Model-Independent Validation Certificate
* **Action:** Scroll to the **4-Gate Model-Independent Validation Certificate** panel on the right.
* **Highlight each gate:**
  1. **Gate 1 · Layout Non-Occlusion:** Zero AABB bounding-box collisions across ticks, nameplates, valves, and alarm tiles.
  2. **Gate 2 · Photometric Evidence & Legibility:** Samples rendered pixels post-perturbation (glare/skew/grain/blur) to confirm needles remain visually resolvable (`min_needle_rgb_delta >= 45.0`).
  3. **Gate 3 · Anti-Shortcut & Visual Necessity:** Randomized entity IDs + zero prompt leakage + low blind-guess prior.
  4. **Gate 4 · Independent Ground-Truth & Uniqueness Proof:** Re-derives the reference answer and proves strict single-valve uniqueness (`len(winning_valves) == 1`) plus deterministic grader self-test.

### `[1:25 – 2:00]` Benchmark Suite, Non-Visual Baselines & Error Taxonomy
* **Action:** Switch to **Tab 2 (`Frontier VLM Benchmark Suite`)**.
* **Show:** Leaderboard comparing `blind_text_only_prior` (**8.0%**), `ocr_shortcut_no_geometry` (**24.0%**), and your evaluated Frontier VLM(s) (e.g., `gemini-2.5-flash`), plus **Capability Breakdown** and **Diagnostic Error Taxonomy** bars.
* **Say:**  
  *"Blind text-only guessing scores just 8.0% and OCR-only without geometry scores 24.0%—proving genuine visual understanding is mandatory. Instead of opaque pass/fail, our deterministic graders diagnose exact failure modes like `DIGITAL_TEXT_SHORTCUT_BIAS`, `BRIDGE_CROSSING_HALLUCINATION`, and `ROW_COL_AXIS_TRANSPOSITION`."*

---

## 2. Copy-Paste Hack2skill Submission Form Answers

### Project Title
`IndusSight: Safety-Critical Industrial Visual Task Factory`

### Problem Statement & Chosen Visual Capabilities
Industrial control rooms, refineries, power substations, and legacy manufacturing plants rely on physical instrumentation and P&ID schematics where visual errors carry severe safety and Lockout/Tagout (LOTO) risks. Frontier multimodal models frequently appear competent via text/OCR shortcuts while failing on fine-grained geometry and causal spatial reasoning.

IndusSight targets **five mission-critical visual capabilities** across three difficulty tiers (`easy`, `medium`, `hard`) and five real-world optical/imaging perturbations (`clean`, `specular_glare`, `camera_skew`, `low_light_grain`, `motion_defocus`):
1. **Fine-Grained Analog Scale & Sub-Tick Interpolation (`fine_gauge_reading`)**: Reading mechanical Bourdon needles under precision tolerances while ignoring drifted digital PLC readouts.
2. **Multi-Hop Topological Connectivity & Crossing Disambiguation (`topological_flow_tracing`)**: Tracing pressurized pipe paths through open/shut valves and distinguishing non-connecting bridge jump arcs from soldered junctions.
3. **Cross-Panel Visual Consistency & Sensor Fault Auditing (`cross_modal_sensor_audit`)**: Detecting a single drifted or stuck-zero digital PLC transmitter channel by cross-checking against primary analog gauges.
4. **Counterfactual & Causal Spatial Diagram Reasoning (`counterfactual_valve_intervention`)**: Identifying the unique single-valve toggle that isolates or energizes a target manifold without starving parallel loops.
5. **Dense Grid Spatial Localization & Conditional Filtering (`annunciator_panel_counting`)**: Extracting exact `R#C#` coordinates of critical red (`CRIT`) tiles amidst amber (`WARN`) distractors.

### Solution Architecture & Model-Independent Ground Truth
Instead of using diffusion models or LLM-as-a-judge pipelines—which suffer from visual hallucinations and circular bias—IndusSight uses a **physics-first, seed-deterministic procedural generator (`SceneSpec`)**:
1. A deterministic seed drives `indussight/scene.py` to sample dial angles, inject a single verifiable PLC drift fault, construct a P&ID topology with a provably unique single-valve intervention, and populate an alarm matrix.
2. `indussight/renderer.py` renders `2×` supersampled (`2720×1800` → Lanczos `1360×900`) high-contrast control panels with controlled physical perturbations.
3. `indussight/validator.py` enforces **4 programmatic, VLM-free validation gates** (Layout Non-Occlusion, Post-Perturbation Photometric Contrast, Anti-Shortcut Hygiene, and Independent Ground-Truth Re-derivation + Grader Self-Test).
4. `indussight/graders.py` evaluates model predictions deterministically and tags failure mechanisms (`DIGITAL_TEXT_SHORTCUT_BIAS`, `BRIDGE_CROSSING_HALLUCINATION`, `ROW_COL_AXIS_TRANSPOSITION`, etc.).

### Repeatability & Validation Evidence
* **Automated Unit & Pipeline Test Suite:** `4/4` tests passed (`python -m unittest discover -s tests -v`).
* **Pixel-Exact Repeatability:** Verified identical PNG `SHA-256` digests and `SceneSpec` state digests across all 5 perturbation profiles (`clean`, `specular_glare`, `camera_skew`, `low_light_grain`, `motion_defocus`) via `python cli.py verify-repeatability --seed 2026`.
* **Stratified Benchmark Validation:** `25/25` generated tasks (`100.0%`) passed all 4 independent validation gates (`repeatability_digest: 7ad08b05440046ad`).
* **Empirical Anti-Shortcut Proof:** On the 25-task benchmark (`data/benchmark_v1`), a blind text-only prior achieves **`8.0%` (`2/25`)** and a non-geometric OCR-shortcut heuristic achieves **`24.0%` (`6/25`)**—confirming tasks cannot be solved without genuine visual geometry and cross-panel reasoning.

### Practical Impact
IndusSight provides a zero-cost, infinitely extensible, audit-certified benchmark and synthetic data factory for robotics teams, industrial AI copilots, and frontier VLM evaluation teams (via CLI and interactive FastAPI Web Studio supporting Gemini, OpenRouter, and OpenAI-compatible endpoints).

---

## 3. 6-Slide Pitch Deck Outline (Mapped to Judging Rubric)

| Slide | Title | Key Points & Evidence to Show | Judging Criterion |
| :---: | :--- | :--- | :---: |
| **1** | **Title & Why Visual Precision Matters** | **IndusSight** — Safety-critical industrial panels & P&IDs. Explain why `DIGITAL_TEXT_SHORTCUT_BIAS` and LOTO pipe-tracing mistakes cause real-world hazards. | Practical Impact & Communication (`15%`) |
| **2** | **5 Core Visual Capabilities & Controlled Perturbations** | Visual breakdown of the 4 panel sections (`A: Analog Gauges`, `B: PLC Table`, `C: P&ID Valves`, `D: Alarm Matrix`) + `3` difficulty tiers × `5` optical perturbations (`glare`, `skew`, `grain`, `defocus`, `clean`). | Meaningful Variation (`20%`) |
| **3** | **Seed-Deterministic Architecture (Math → Pixels)** | Architecture diagram: `Seed → SceneSpec (Trig/BFS) → 2× Supersampled Renderer → Task & Grader → 4-Gate Validator`. Show bit-for-bit `SHA-256` repeatability proof. | Implementation & Repeatability (`25%`) |
| **4** | **4-Gate Model-Independent Validation** | Detail Gates 1–4 (AABB Non-Occlusion, Post-Perturbation Photometric Contrast, Anti-Shortcut Guard, Independent Re-derivation & Uniqueness). Show `25/25 (100%)` pass rate. | Validity & Validation Evidence (`25%`) |
| **5** | **Calibration Baselines & Diagnostic Error Taxonomy** | Show `8.0%` Blind Prior vs. `24.0%` OCR-Shortcut vs. Frontier VLM results (`gemini-2.5-flash`, etc.) + error breakdown (`DIGITAL_TEXT_SHORTCUT_BIAS`, `BRIDGE_CROSSING_HALLUCINATION`). | Original Approach & Engineering Judgement (`15%`) |
| **6** | **Live Studio, CLI & Extensibility** | Highlight one-command CLI (`generate`, `verify-repeatability`, `evaluate`), FastAPI Web Studio (`http://127.0.0.1:8000`), and how new industrial domains plug into `SceneSpec`. | Practical Impact & Communication (`15%`) |
