import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.caches.deepcache_adapter import CacheAdapter
from src.config import load_yaml, make_job
from src.pipeline_factory import create_pipeline
from src.scheduler_registry import create_scheduler
from src.seeding import make_generator


def main():
    parser = argparse.ArgumentParser(description="Check deterministic generation and DeepCache state reset")
    parser.add_argument("--prompt", default="a photo of a cat")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    model = load_yaml("configs/models/sd15.yaml")
    if args.local_files_only:
        model["local_files_only"] = True
    pipe = create_pipeline(model)
    pipe.set_progress_bar_config(disable=True)
    job = make_job({"scheduler": "ddim", "steps": args.steps, "cache": "none"})
    pipe.scheduler = create_scheduler(pipe, job["scheduler"])
    adapter = CacheAdapter(pipe)

    def generate():
        adapter.reset()
        output = pipe(
            args.prompt,
            negative_prompt="",
            num_inference_steps=args.steps,
            guidance_scale=7.5,
            eta=0.0,
            generator=make_generator(args.seed, model["device"]),
        )
        return np.asarray(output.images[0])

    no_cache = make_job({"scheduler": "ddim", "steps": args.steps, "cache": "none"})["cache"]
    interval_one = make_job(
        {"scheduler": "ddim", "steps": args.steps, "cache": "deepcache_moderate", "cache_interval": 1}
    )["cache"]
    adapter.configure(no_cache)
    baseline = generate()
    baseline_repeated = generate()
    adapter.configure(interval_one)
    wrapped = generate()
    wrapped_repeated = generate()
    adapter.close()
    checks = {
        "no_cache_repeat_identical": np.array_equal(baseline, baseline_repeated),
        "cache_repeat_identical": np.array_equal(wrapped, wrapped_repeated),
        "interval_1_matches_original": np.array_equal(baseline, wrapped),
    }
    for name, passed in checks.items():
        print(f"{name}: {passed}")
    if not all(checks.values()):
        raise SystemExit("Correctness check failed")
    print("All correctness checks passed")


if __name__ == "__main__":
    main()
