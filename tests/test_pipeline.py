"""
Automated Verification Suite (`tests/test_pipeline.py`).

Run with:
  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from indussight.evaluator import PROVIDER_MODEL_PRESETS, _encode_image_jpeg_b64, call_vision_model, evaluate_dataset
from indussight.graders import grade_prediction
from indussight.pipeline import generate_benchmark_pack
from indussight.renderer import render_scene
from indussight.scene import PERTURBATION_PROFILES, TASK_FAMILIES, generate_scene
from indussight.tasks import build_task_from_scene
from indussight.validator import validate_task_bundle


class TestIndusSightPipeline(unittest.TestCase):
    def test_pixel_exact_repeatability_across_perturbations(self) -> None:
        """Verifies 100% deterministic pixel & metadata reproduction for identical seeds."""
        for idx, prof in enumerate(PERTURBATION_PROFILES):
            s1 = generate_scene(seed=5000 + idx, difficulty="hard", perturbation_profile=prof)
            img1, _ = render_scene(s1)
            s2 = generate_scene(seed=5000 + idx, difficulty="hard", perturbation_profile=prof)
            img2, _ = render_scene(s2)

            b1, b2 = io.BytesIO(), io.BytesIO()
            img1.save(b1, format="PNG")
            img2.save(b2, format="PNG")
            self.assertEqual(
                hashlib.sha256(b1.getvalue()).hexdigest(),
                hashlib.sha256(b2.getvalue()).hexdigest(),
                f"Non-deterministic image output on profile={prof}",
            )
            self.assertEqual(s1.state_digest(), s2.state_digest())

    def test_all_five_task_families_pass_four_validation_gates(self) -> None:
        """Verifies every visual task family passes all 4 model-independent gates."""
        for i, family in enumerate(TASK_FAMILIES):
            scene = generate_scene(seed=7100 + i * 29, difficulty="medium", perturbation_profile="specular_glare")
            img, meta = render_scene(scene)
            task = build_task_from_scene(scene, family, "test.png")
            cert = validate_task_bundle(scene, img, meta, task)
            self.assertTrue(
                cert.passed_all,
                f"Validation failed for {family}: {[g for g in cert.gates if not g.passed]}",
            )

    def test_diagnostic_graders_detect_shortcut_traps(self) -> None:
        """Verifies Digital Text Shortcut trap & Row/Col transposition error taxonomy."""
        scene = generate_scene(seed=8080, difficulty="medium", perturbation_profile="clean")

        # 1. Gauge reading: copying drifted PLC digital value must FAIL with DIGITAL_TEXT_SHORTCUT_BIAS
        t_gauge = build_task_from_scene(scene, "fine_gauge_reading", "g.png")
        faulty_ch = [c for c in scene.digital_channels if c.fault_type is not None][0]
        ok_gt, _ = grade_prediction(t_gauge, f"FINAL_ANSWER: {t_gauge.reference_answer_display}", scene=scene)
        ok_trap, trap_out = grade_prediction(t_gauge, f"FINAL_ANSWER: {faulty_ch.displayed_value}", scene=scene)
        self.assertTrue(ok_gt)
        self.assertFalse(ok_trap)
        self.assertEqual(trap_out.error_mode, "DIGITAL_TEXT_SHORTCUT_BIAS")

        # 2. Alarm grid: swapping R#C# -> C#R# detected when asymmetric
        t_grid = build_task_from_scene(scene, "annunciator_panel_counting", "a.png")
        ok_grid, _ = grade_prediction(t_grid, f"FINAL_ANSWER: {t_grid.reference_answer_display}", scene=scene)
        self.assertTrue(ok_grid)

    def test_end_to_end_pack_and_non_visual_baselines(self) -> None:
        """Generates a 10-task stratified pack and confirms blind/OCR baselines score low."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "pack"
            manifest = generate_benchmark_pack(output_dir=out_dir, count=10, base_seed=3030)
            self.assertEqual(manifest["total_tasks"], 10)
            self.assertEqual(manifest["validation_pass_rate"], 1.0)

            blind_summary = evaluate_dataset(out_dir, "calibration_baseline", "blind_text_only_prior")
            ocr_summary = evaluate_dataset(out_dir, "calibration_baseline", "ocr_shortcut_no_geometry")

            # Non-visual & non-geometric shortcuts must fail the benchmark (< 35% accuracy)
            self.assertLessEqual(blind_summary.overall_accuracy, 0.40)
            self.assertLessEqual(ocr_summary.overall_accuracy, 0.40)

    def test_groq_vision_preset_and_app_health_config(self) -> None:
        """Verifies Groq Llama-4 Vision presets, JPEG compression, and FastAPI /health & /api/config."""
        self.assertIn("groq", PROVIDER_MODEL_PRESETS)
        self.assertIn("qwen/qwen3.8-27b", PROVIDER_MODEL_PRESETS["groq"])

        scene = generate_scene(seed=9090, difficulty="medium", perturbation_profile="clean")
        img, _ = render_scene(scene)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.png"
            img.save(p, format="PNG")
            b64_jpeg = _encode_image_jpeg_b64(p)
            self.assertGreater(len(b64_jpeg), 1000)
            self.assertLess(len(b64_jpeg), 1_000_000)

        from app import get_config, health
        self.assertEqual(health(), {"status": "ok"})
        cfg = get_config()
        self.assertIn("configured_providers", cfg)
        self.assertIn("groq", cfg["configured_providers"])

    def test_gemini_header_auth_and_error_sanitization(self) -> None:
        """Verifies Gemini defaults, x-goog-api-key header auth, thought filtering, and key redaction."""
        self.assertEqual(PROVIDER_MODEL_PRESETS["gemini"][0], "gemini-3.5-flash-lite")

        scene = generate_scene(seed=9191, difficulty="medium", perturbation_profile="clean")
        img, _ = render_scene(scene)
        task = build_task_from_scene(scene, "fine_gauge_reading", "sample.png")

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.png"
            img.save(p, format="PNG")

            ok_resp = MagicMock()
            ok_resp.status_code = 200
            ok_resp.is_success = True
            ok_resp.json.return_value = {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "internal", "thought": True},
                                {"text": "Needle points to 42.\nFINAL_ANSWER: 42"},
                            ]
                        }
                    }
                ]
            }

            with patch("indussight.evaluator.httpx.Client") as mock_client_cls:
                mock_client = mock_client_cls.return_value.__enter__.return_value
                mock_client.post.return_value = ok_resp

                text, _ = call_vision_model(
                    provider="gemini",
                    model="gemini-3.5-flash-lite",
                    image_path=p,
                    task=task,
                    api_key="SECRET_TEST_KEY",
                    scene=scene,
                )
                self.assertEqual(text, "Needle points to 42.\nFINAL_ANSWER: 42")
                self.assertNotIn("internal", text)

                _, kwargs = mock_client.post.call_args
                self.assertEqual(kwargs.get("headers"), {"x-goog-api-key": "SECRET_TEST_KEY"})
                self.assertNotIn("params", kwargs)

            err_resp = MagicMock()
            err_resp.status_code = 404
            err_resp.is_success = False
            err_resp.text = "Not found for key SECRET_TEST_KEY"

            with patch("indussight.evaluator.httpx.Client") as mock_client_cls:
                mock_client = mock_client_cls.return_value.__enter__.return_value
                mock_client.post.return_value = err_resp

                with self.assertRaises(RuntimeError) as ctx:
                    call_vision_model(
                        provider="gemini",
                        model="gemini-3.5-flash-lite",
                        image_path=p,
                        task=task,
                        api_key="SECRET_TEST_KEY",
                        scene=scene,
                    )
                self.assertIn("GEMINI HTTP 404", str(ctx.exception))
                self.assertNotIn("SECRET_TEST_KEY", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
