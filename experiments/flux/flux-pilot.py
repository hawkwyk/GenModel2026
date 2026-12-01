import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re
from statistics import median
from time import perf_counter
from types import MethodType

PILOT_PROMPT = "A red bicycle beside a blue door"
STEPS = 28
SIZE = 1024
GUIDANCE = 3.5
THRESHOLDS = (0.25, 0.4, 0.6, 0.8)


def load_teacache_forward(source):
    code, separator, _ = source.read_text().partition(
        "FluxTransformer2DModel.forward = teacache_forward"
    )
    if not separator:
        raise ValueError("Expected the upstream TeaCache4FLUX example")
    namespace = {}
    exec(compile(code, str(source), "exec"), namespace)
    return namespace["teacache_forward"]


def load_prompts(path):
    samples = []
    seen = set()
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"{path}:{line_number}: expected a JSON object")
        prompt_id, prompt, seed = (item.get(key) for key in ("id", "prompt", "seed"))
        if not isinstance(prompt_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", prompt_id):
            raise ValueError(f"{path}:{line_number}: invalid prompt ID")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{path}:{line_number}: expected a nonempty prompt")
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError(f"{path}:{line_number}: invalid seed")
        if prompt_id in seen:
            raise ValueError(f"{path}:{line_number}: duplicate ID {prompt_id}")
        seen.add(prompt_id)
        samples.append({"id": prompt_id, "prompt": prompt, "seed": seed})
    if not samples:
        raise ValueError(f"No prompts in {path}")
    return samples


def write_json(path, value):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def save_sample(path, image, metrics):
    tmp = path.with_suffix(".png.tmp")
    image.save(tmp, format="PNG")
    path.with_suffix(".json").unlink(missing_ok=True)
    tmp.replace(path.with_suffix(".png"))
    write_json(path.with_suffix(".json"), metrics)


def run(args, samples, modes):
    import diffusers
    import torch

    from diffusers import FluxPipeline

    warmups = args.warmups if args.warmups is not None else (3 if args.manifest else 1)
    gpu = torch.cuda.get_device_name()
    if args.manifest:
        config = {
            "model": args.model,
            "model_path": str(Path(args.model).resolve()),
            "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "tea_source_sha256": hashlib.sha256(args.teacache_source.read_bytes()).hexdigest(),
            "gpu": gpu,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "diffusers": diffusers.__version__,
            "dtype": "bfloat16",
            "steps": STEPS,
            "size": SIZE,
            "guidance": GUIDANCE,
            "warmups": warmups,
            "modes": modes,
            "samples": samples,
        }
        config_path = args.output / "run-config.json"
        if config_path.exists():
            if json.loads(config_path.read_text()) != config:
                raise ValueError("Run configuration differs from the saved configuration. Use a new output directory.")
        else:
            write_json(config_path, config)

    pipe = FluxPipeline.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    if args.manifest and type(pipe.scheduler).__name__ != "FlowMatchEulerDiscreteScheduler":
        raise ValueError(f"Unexpected scheduler: {type(pipe.scheduler).__name__}")
    transformer = pipe.transformer
    original_forward = transformer.forward
    cached_forward = MethodType(load_teacache_forward(args.teacache_source), transformer)
    full_step_indices = []
    step_index = 0

    def count_full_call(*_):
        full_step_indices.append(step_index)

    def finish_step(_pipe, index, _timestep, callback_kwargs):
        nonlocal step_index
        step_index = index + 1
        return callback_kwargs

    def generate(prompt, seed):
        nonlocal step_index
        full_step_indices.clear()
        step_index = 0
        if transformer.forward is cached_forward:
            transformer.cnt = 0
            transformer.accumulated_rel_l1_distance = 0
            transformer.previous_modulated_input = None
            transformer.previous_residual = None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        image = pipe(
            prompt,
            height=SIZE,
            width=SIZE,
            num_inference_steps=STEPS,
            guidance_scale=GUIDANCE,
            generator=torch.Generator("cpu").manual_seed(seed),
            callback_on_step_end=finish_step,
        ).images[0]
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        full = len(full_step_indices)
        if step_index != STEPS or not 0 < full <= STEPS or len(set(full_step_indices)) != full:
            raise RuntimeError(f"Invalid step trace: {step_index} steps, full steps {full_step_indices}")
        return image, {
            "seconds": elapsed,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "full_steps": full,
            "cached_steps": STEPS - full,
            "seed": seed,
            "full_step_indices": list(full_step_indices),
            "timesteps": pipe.scheduler.timesteps.tolist(),
        }

    counter = transformer.transformer_blocks[0].register_forward_pre_hook(count_full_call)
    try:
        for mode, threshold in modes.items():
            transformer.forward = original_forward if threshold is None else cached_forward
            if threshold is not None:
                transformer.enable_teacache = True
                transformer.num_steps = STEPS
                transformer.rel_l1_thresh = threshold

            directory = args.output / mode if args.manifest else args.output
            directory.mkdir(exist_ok=True)
            pending = []
            for sample in samples:
                path = directory / (sample["id"] if args.manifest else mode)
                complete = path.with_suffix(".json").is_file() and path.with_suffix(".png").is_file()
                if not args.manifest or not complete:
                    pending.append((sample, path))
            if pending:
                for index in range(warmups):
                    generate(samples[0]["prompt"], 4242 + index)
            for sample, path in pending:
                image, metrics = generate(sample["prompt"], sample["seed"])
                if threshold is None and metrics["full_steps"] != STEPS:
                    raise RuntimeError(f"Baseline recomputed {metrics['full_steps']} of {STEPS} steps")
                if threshold is not None and (
                    full_step_indices[0] != 0 or full_step_indices[-1] != STEPS - 1
                ):
                    raise RuntimeError("TeaCache must recompute the first and last steps")
                if not args.manifest and threshold is not None and not metrics["cached_steps"]:
                    raise RuntimeError("Pilot expected at least one cached step")
                metrics.update(mode=mode, gpu=gpu)
                if args.manifest:
                    metrics.update(prompt_id=sample["id"], prompt=sample["prompt"], threshold=threshold)
                save_sample(path, image, metrics)
                print(json.dumps(metrics), flush=True)
    finally:
        transformer.forward = original_forward
        counter.remove()


def summarize(output, samples, modes):
    baselines = {
        sample["id"]: json.loads((output / "baseline" / f"{sample['id']}.json").read_text())
        for sample in samples
    }
    summary = {}
    for mode in modes:
        records = [
            json.loads((output / mode / f"{sample['id']}.json").read_text())
            for sample in samples
        ]
        summary[mode] = {
            "images": len(records),
            "median_seconds": median(row["seconds"] for row in records),
            "median_paired_speedup": median(
                baselines[sample["id"]]["seconds"] / row["seconds"]
                for sample, row in zip(samples, records)
            ),
            "mean_full_steps": sum(row["full_steps"] for row in records) / len(records),
            "mean_cached_steps": sum(row["cached_steps"] for row in records) / len(records),
            "max_peak_allocated_gib": max(row["peak_allocated_gib"] for row in records),
        }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--teacache-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="JSONL rows with id, prompt, and seed")
    parser.add_argument("--warmups", type=int, help="Warmup generations per configuration")
    args = parser.parse_args()
    if args.warmups is not None and args.warmups < 0:
        parser.error("--warmups must be nonnegative")
    if args.manifest:
        samples = load_prompts(args.manifest)
        modes = {"baseline": None, **{f"teacache-{t:g}": t for t in THRESHOLDS}}
    else:
        samples = [{"id": "pilot", "prompt": PILOT_PROMPT, "seed": 42}]
        modes = {"baseline": None, "teacache": 0.4}
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("An experiment is already writing to that output directory")
        run(args, samples, modes)
        if args.manifest:
            summarize(args.output, samples, modes)


if __name__ == "__main__":
    main()
