# IndusSight: Safety-Critical Industrial Visual Task Factory

> **Innodata Frontier AI Hackathon — Track: Visual Task Factory**  
> *An automated, seed-deterministic synthetic benchmark pipeline for evaluating whether frontier multimodal models possess the visual precision required in safety-critical industrial operations.*

---

## 1. Problem Statement & Real-World Impact

### Which Visual Capabilities Matter Most in Real-World Applications?
While frontier Vision-Language Models (VLMs) excel at high-level scene captioning and OCR, enterprise deployment in **industrial inspection, energy substations, chemical/refinery plants, and ICU/aviation telemetry** hinges on five fine-grained visual capabilities where current models routinely fail:

1. **Fine-Grained Analog Scale & Sub-Tick Interpolation (`fine_gauge_reading`)**: Reading mechanical Bourdon pressure/temperature dials where needles fall between major ticks—without relying on digital text shortcuts.
2. **Multi-Hop Topological Connectivity & Crossing Disambiguation (`topological_flow_tracing`)**: Tracing pressurized P&ID pipe paths across open (`[OPEN]`) vs. shut (`[SHUT]`) valves while distinguishing **non-connecting pipe jump arcs (bridges)** from soldered T-junctions.
3. **Cross-Panel Visual Consistency & Sensor Fault Auditing (`cross_modal_sensor_audit`)**: Cross-verifying digital PLC transmitter readouts against primary mechanical analog dials to catch silent transmitter drift or stuck-zero SCADA faults.
4. **Counterfactual & Causal Spatial Reasoning (`counterfactual_valve_intervention`)**: Determining which **unique single valve** toggle isolates a hazardous manifold or restores flow without starving parallel loops.
5. **Dense Grid Spatial Localization & Conditional Filtering (`annunciator_panel_counting`)**: Pinpointing exact `(Row, Column)` coordinates (`R#C#`) of critical red `CRIT` trip alarms amidst amber `WARN` distractors without row-column transposition errors.

### Why Errors Matter
In legacy industrial plants, offshore rigs, and substations, autonomous inspection robots (e.g., quadruped/drone visual patrols) and operator AI copilots inspect physical control panels that lack digital IoT retrofits:
- **Digital Shortcut Bias**: Trusting a drifted digital PLC channel over a mechanical Bourdon dial has historically contributed to catastrophic overfill and overpressure accidents (e.g., Three Mile Island / Texas City refinery incidents).
- **Bridge vs. Junction Confusion**: Mistaking a non-connecting P&ID pipe bridge for a connected header during Lockout/Tagout (LOTO) isolation exposes maintenance crews to live pressurized lines.

---

## 2. How Reference Answers Are Established & Validated Independently of Any VLM

Unlike diffusion-generated or LLM-annotated benchmarks—which suffer from visual hallucinations and circular model bias—**IndusSight establishes 100% mathematical ground truth *before* a single pixel is rendered**:

```
Seed (int) ──► SceneSpec Physics & Graph Solver (Pure Python Math / BFS)
                    │
                    ├──► 2x Supersampled Procedural Renderer (2720×1800 -> 1360×900 PNG)
                    │         + Controlled Perturbations (Glare, Skew, Grain, Defocus)
                    │
                    ├──► Task & Deterministic Grader Generator + Derivation Trace
                    │
                    └──► 4-Gate Model-Independent Validation Engine (Zero VLM Involvement)
```

### The 4 Automated Model-Independent Validation Gates (`indussight/validator.py`)
Every generated task must pass all 4 programmatic gates before entering a benchmark pack:
- **Gate 1 · Layout Non-Occlusion**: Axis-aligned bounding-box (AABB) collision check across all rendered gauge ticks, nameplates, PLC digits, valve pills, and alarm tiles (`collision_count == 0`).
- **Gate 2 · Photometric Evidence & Legibility**: Samples rendered post-perturbation RGB patches around needle midpoints vs. dial backgrounds (accounting for camera-skew rotation angles) and checks global edge energy to guarantee visual evidence survives glare, blur, and low-light grain (`min_needle_rgb_delta >= 45.0`).
- **Gate 3 · Anti-Shortcut & Visual Necessity**: Enforces randomized component IDs (`G-xxx`, `V-xx`), checks zero prompt answer leakage, and bounds blind random-guess probability (`p_guess <= 0.34`, typically `2%–16%`). Furthermore, `fine_gauge_reading` intentionally targets gauges whose digital PLC channel is drifted—so **an OCR-only model that reads the digital table instead of the analog needle is guaranteed to fail (`DIGITAL_TEXT_SHORTCUT_BIAS`)**!
- **Gate 4 · Independent Ground-Truth Re-Derivation & Uniqueness Proof**: Re-solves gauge trigonometry, BFS pipe reachability, and exhaustive single-valve counterfactual toggles from scratch to prove **strict solution uniqueness** (`len(winning_valves) == 1`), and self-tests the deterministic grader on both the reference answer (`1.0`) and adversarial inputs (`0.0`).

---

## 3. Quickstart (CLI + Interactive Web Studio)

### Prerequisites
Python 3.10+ with `Pillow`, `numpy`, `fastapi`, `uvicorn`, `httpx`:
```bash
pip install -r requirements.txt
```

### A. Launch the Interactive Web Studio (Recommended for Demo)
```bash
python app.py
```
Open **http://127.0.0.1:8000** to:
1. Browse stratified benchmark items or **synthesize custom tasks live** across any Seed, Capability Family, Difficulty (`easy` / `medium` / `hard`), and Perturbation (`clean`, `specular_glare`, `camera_skew`, `low_light_grain`, `motion_defocus`).
2. Inspect each item's **4-Gate Validation Certificate** and **Mathematical Derivation Trace**.
3. Paste a free **Google AI Studio (Gemini)** key (`gemini-3.5-flash-lite` / `gemini-flash-lite-latest`) or **OpenRouter** key (`qwen/qwen2.5-vl-72b-instruct:free`, `google/gemma-3-27b-it:free`, etc.) to run **single-image live probes** or **full batch evaluations** with automated diagnostic error-mode charts.

### B. Reproducible CLI Workflow
```bash
# 1. Generate a 25-task stratified, 4-gate-validated benchmark pack
python cli.py generate --count 25 --seed 2026 --out data/benchmark_v1

# 2. Prove 100% pixel-exact SHA-256 repeatability across independent runs
python cli.py verify-repeatability --seed 2026

# 3. Run Non-Visual Calibration Baselines (proves tasks require real visual geometry!)
python cli.py evaluate --dataset data/benchmark_v1 --provider calibration_baseline --model blind_text_only_prior
python cli.py evaluate --dataset data/benchmark_v1 --provider calibration_baseline --model ocr_shortcut_no_geometry

# 4. Evaluate Frontier Multimodal Models (Google Gemini or OpenRouter)
python cli.py evaluate --dataset data/benchmark_v1 --provider gemini --model gemini-3.5-flash-lite --api-key YOUR_GEMINI_KEY --delay 0.5
python cli.py evaluate --dataset data/benchmark_v1 --provider openrouter --model qwen/qwen2.5-vl-72b-instruct:free --api-key YOUR_OPENROUTER_KEY --delay 1.0

# 5. Run Automated Unit & Validation Test Suite
python -m unittest discover -s tests -v
```

---

## 4. Diagnostic Error Taxonomy (`indussight/graders.py`)
Instead of opaque pass/fail scores, IndusSight's deterministic graders automatically classify VLM failure mechanisms:
- `DIGITAL_TEXT_SHORTCUT_BIAS`: Model ignored the mechanical analog needle and copied the drifted digital PLC number.
- `SUB_TICK_INTERPOLATION_ERROR` vs. `GROSS_DIAL_MISREAD`: Quantifies fine scale interpolation error vs. major quadrant misread.
- `BRIDGE_CROSSING_HALLUCINATION`: Model treated a non-connecting P&ID semicircular pipe jump as an active fluid junction.
- `CAUSAL_VALVE_INTERVENTION_ERROR`: Model toggled a downstream/upstream valve that either failed to isolate the target manifold or starved an active loop.
- `ROW_COL_AXIS_TRANSPOSITION` & `WARN_CRIT_COLOR_CONFUSION`: Pinpoints coordinate swap (`R2C3` vs `R3C2`) vs. amber/red alarm confusion.
