"""CPU-only integrity checks; actual GPU/pixel checks run at startup on the server."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

import experiment as ex
import summarize


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        self.plan = ex.read(ex.HERE / "plan.json")

    def test_uniform_all_budgets(self):
        self.assertEqual(ex.uniform_indices(28, 8), [0, 4, 8, 12, 15, 19, 23, 27])
        for k in range(2, 29):
            mask = ex.uniform_indices(28, k)
            self.assertEqual(len(mask), k)
            self.assertEqual(mask, sorted(set(mask)))
            self.assertEqual((mask[0], mask[-1]), (0, 27))

    def test_registered_equal_budgets_and_time_coordinates(self):
        self.assertEqual(len(self.plan["fresh_config_ids"]) * len(self.plan["samples"]), 200)
        self.assertEqual(len(self.plan["reused_config_ids"]) * len(self.plan["samples"]), 40)
        for sample in self.plan["samples"]:
            for threshold in ("04", "08"):
                budget = ex.spec(self.plan, "tea" + threshold + "-r0", sample)["full_step_indices"]
                low = ex.spec(self.plan, "euler" + threshold, sample)
                self.assertEqual(low["steps"], len(budget))
                for order in range(3):
                    config = ex.spec(self.plan, "tea" + threshold + "-r" + str(order), sample)
                    self.assertEqual(config["full_step_indices"], budget)
                    self.assertTrue(all(a > b for a, b in zip(config["timesteps"], config["timesteps"][1:])))
            self.assertEqual(len(ex.spec(self.plan, "uniform04-r2", sample)["full_step_indices"]), ex.spec(self.plan, "euler04", sample)["steps"])

    def test_bad_trace_is_rejected(self):
        config = ex.spec(self.plan, "tea08-r0", self.plan["samples"][0])
        row = dict(full_step_indices=config["full_step_indices"], full_steps=8, timesteps=config["timesteps"])
        ex.check_trace(row, config)
        row["full_step_indices"] = list(range(8))
        with self.assertRaises(RuntimeError):
            ex.check_trace(row, config)

    def test_resume_detects_image_corruption_and_wrong_signature(self):
        from PIL import Image
        sample, method = self.plan["samples"][0], "tea08-r0"
        config = ex.spec(self.plan, method, sample)
        record = dict(full_step_indices=config["full_step_indices"], full_steps=8, timesteps=config["timesteps"])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            ex.save_image(output, method, sample, Image.new("RGB", (2, 2)), record, "test", "test")
            self.assertIsNotNone(ex.valid_saved(output, method, sample, config, "test"))
            with self.assertRaises(RuntimeError):
                ex.valid_saved(output, method, sample, config, "other-experiment")
            image = output / "images" / method / (sample["id"] + ".png")
            image.write_bytes(b"corrupt")
            with self.assertRaises(RuntimeError):
                ex.valid_saved(output, method, sample, config, "test")

    def test_evaluation_export_and_paired_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            ex.write(output / "plan.json", self.plan)
            records = {}
            for mi, method in enumerate(self.plan["fresh_config_ids"] + self.plan["reused_config_ids"]):
                for sample in self.plan["samples"]:
                    config = ex.spec(self.plan, method, sample)
                    row = dict(method=method, prompt_id=sample["id"], seed=sample["seed"], seconds=10.,
                               full_steps=len(config["full_step_indices"]), inference_steps=config["steps"],
                               full_step_indices=config["full_step_indices"], peak_allocated_gib=34., timing_origin="test")
                    records[method, sample["id"]] = row
                    ex.write(output / "images" / method / (sample["id"] + ".json"), row)
                path = output / "evaluation/quality" / ("flux_ext1__" + method)
                path.mkdir(parents=True)
                for metric in (["clip"] if method == "baseline28" else ["clip", "lpips"]):
                    name = "clip_scores.jsonl" if metric == "clip" else "lpips_scores__flux_ext1__baseline28.jsonl"
                    rows = [dict(prompt_id=s["id"], seed=s["seed"], clip_score=.35, lpips=.01 * mi, ssim=.8, psnr=20.) for s in self.plan["samples"]]
                    (path / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
            ex.export_metrics(output, self.plan, records)
            exported = summarize.rows(output / "evaluation/metrics.jsonl")
            self.assertEqual(len(exported), 240)
            self.assertTrue(all(r["steps"] == 8 for r in exported if r["config_id"].endswith("euler08")))
            self.assertTrue(all(r["steps"] == 28 for r in exported if r["config_id"].endswith("tea08-r0")))
            with contextlib.redirect_stdout(io.StringIO()):
                summarize.main(output)
            report = ex.read(output / "analysis/report.json")
            self.assertEqual(len(report["summary"]), 12)
            self.assertEqual(len(report["comparisons"]), 14)
            self.assertTrue(all(r["pairs"] == 20 for r in report["comparisons"]))
            self.assertEqual(report["comparisons"][0]["worsened"], 20)
            bad = output / "evaluation/quality/flux_ext1__euler08/clip_scores.jsonl"
            bad.write_text(bad.read_text().splitlines()[0] + "\n")
            with self.assertRaises(RuntimeError):
                summarize.main(output)


if __name__ == "__main__":
    unittest.main()
