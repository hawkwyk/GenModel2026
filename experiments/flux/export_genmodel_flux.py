"""Export the FLUX batch to the GenModel2026 evaluator input format."""

import argparse
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def export(source, destination):
    if destination.exists():
        raise FileExistsError(destination)
    config = read_json(source / "run-config.json")
    scheduler = "flowmatch_euler"
    steps = config["steps"]
    if config["modes"].get("baseline", 0) is not None:
        raise ValueError("Expected a no-cache baseline")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        output = Path(directory) / "run"
        output.mkdir()
        configs = {}
        with (output / "metrics.jsonl").open("w", encoding="utf-8") as metrics, (
            output / "cache_events.jsonl"
        ).open("w", encoding="utf-8") as events:
            for mode, threshold in config["modes"].items():
                cache = "none" if threshold is None else mode
                method = "none" if threshold is None else "teacache"
                config_id = f"{scheduler}__steps-{steps}__{cache}"
                configs[mode] = config_id
                images = output / "images" / config_id
                images.mkdir(parents=True)
                for sample in config["samples"]:
                    prompt_id = sample["id"]
                    if not re.fullmatch(r"[a-zA-Z0-9_-]+", prompt_id):
                        raise ValueError(f"Invalid prompt ID: {prompt_id}")
                    seed = sample["seed"]
                    record_path = source / mode / f"{prompt_id}.json"
                    record = read_json(record_path)
                    identity = {"config_id": config_id, "prompt_id": prompt_id, "seed": seed, "repetition": 0}
                    if (record["prompt_id"], record["seed"], record["prompt"]) != (
                        prompt_id, seed, sample["prompt"]
                    ):
                        raise ValueError(f"Prompt or seed mismatch: {record_path}")
                    full = set(record["full_step_indices"])
                    timesteps = record["timesteps"]
                    if (
                        len(timesteps) != steps
                        or not full <= set(range(steps))
                        or len(full) != record["full_steps"]
                        or steps - len(full) != record["cached_steps"]
                        or (threshold is None and len(full) != steps)
                    ):
                        raise ValueError(f"Invalid step trace: {record_path}")
                    target = images / f"{prompt_id}__seed-{seed}.png"
                    shutil.copyfile(record_path.with_suffix(".png"), target)
                    row = {
                        **identity, "status": "ok", "model": "FLUX.1-dev",
                        "scheduler": scheduler, "steps": steps, "nominal_steps": steps,
                        "cache": cache, "cache_method": method, "cache_threshold": threshold,
                        "prompt": sample["prompt"], "image_path": target.relative_to(output).as_posix(),
                        "latency_seconds": record["seconds"],
                        "peak_vram_bytes": round(record["peak_allocated_gib"] * 2**30),
                        "full_transformer_calls": len(full),
                        "full_unet_calls": len(full),  # Compatibility field for upstream analysis.
                        "cache_hits": steps - len(full), "cache_hit_rate": (steps - len(full)) / steps,
                    }
                    metrics.write(json.dumps(row) + "\n")
                    for index, timestep in enumerate(timesteps):
                        events.write(json.dumps({
                            **identity, "step_index": index, "timestep": timestep,
                            "event": "full" if index in full else "cache_hit",
                        }) + "\n")
        (output / "flux_run_metadata.json").write_text(json.dumps({
            "source_config": config, "config_ids": configs,
            "baseline_config_id": configs["baseline"],
            "full_unet_calls_meaning": "For this FLUX run, counts full Transformer computations, not U-Net calls.",
            "phase_times": "Only end-to-end latency was recorded in the source run.",
        }, indent=2) + "\n", encoding="utf-8")
        output.rename(destination)
    for mode, config_id in configs.items():
        print(f"{mode}: {config_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.source, args.output)
