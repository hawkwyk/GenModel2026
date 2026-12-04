"""Offline FLUX extension: sampler steps, cache schedule and extrapolation order."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter
from types import MethodType

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def uniform_indices(steps, budget):
    if not 2 <= budget <= steps:
        raise ValueError("Invalid refresh budget")
    denominator = 2 * (budget - 1)
    values = [(2 * i * (steps - 1) + budget - 1) // denominator for i in range(budget)]
    assert len(set(values)) == budget and values[0] == 0 and values[-1] == steps - 1
    return values


def spec(plan, method, sample):
    schedules = plan["schedules"][sample["id"]]
    result = dict(method=method, steps=plan["steps"], order=None, threshold=None,
                  timesteps=None, full_step_indices=None)
    if method == "baseline28":
        result["full_step_indices"] = list(range(plan["steps"]))
    elif method.startswith("euler"):
        threshold = "0.4" if method == "euler04" else "0.8"
        result["steps"] = len(schedules[threshold]["full_step_indices"])
        result["full_step_indices"] = list(range(result["steps"]))
    else:
        threshold = "0.8" if method.startswith("tea08") else "0.4"
        result.update(order=int(method[-1]), threshold=float(threshold), **schedules[threshold])
        if method.startswith("uniform"):
            result["full_step_indices"] = uniform_indices(plan["steps"], len(result["full_step_indices"]))
    return result


def image_equal(first, second):
    from PIL import Image
    with Image.open(first) as a, Image.open(second) as b:
        return a.size == b.size and a.convert("RGB").tobytes() == b.convert("RGB").tobytes()


def check_trace(record, configuration):
    if record["full_step_indices"] != configuration["full_step_indices"]:
        raise RuntimeError("Full-computation step positions differ from the registered schedule")
    if len(record["timesteps"]) != configuration["steps"]:
        raise RuntimeError("Wrong number of actual scheduler timesteps")
    if configuration["timesteps"] is not None and record["timesteps"] != configuration["timesteps"]:
        raise RuntimeError("Actual scheduler timesteps differ from the source trajectory")
    if record["full_steps"] != len(configuration["full_step_indices"]):
        raise RuntimeError("Incorrect transformer computation count")


def valid_saved(output, method, sample, configuration, signature):
    stem = output / "images" / method / sample["id"]
    if not stem.with_suffix(".json").is_file():
        return None
    row = read(stem.with_suffix(".json"))
    if row.get("signature") != signature or row.get("prompt") != sample["prompt"] or row.get("seed") != sample["seed"]:
        raise RuntimeError(f"Saved sample belongs to a different experiment: {stem}")
    check_trace(row, configuration)
    if not stem.with_suffix(".png").is_file() or sha(stem.with_suffix(".png")) != row["image_sha256"]:
        raise RuntimeError(f"Saved image is missing or damaged: {stem}")
    return row


def save_image(output, method, sample, image, record, signature, timing_origin):
    stem = output / "images" / method / sample["id"]
    stem.parent.mkdir(parents=True, exist_ok=True)
    temp = stem.with_name(stem.name + ".png.tmp")
    image.save(temp, format="PNG")
    temp.replace(stem.with_suffix(".png"))
    record.update(method=method, prompt_id=sample["id"], prompt=sample["prompt"], seed=sample["seed"],
                  signature=signature, timing_origin=timing_origin, image_sha256=sha(stem.with_suffix(".png")))
    write(stem.with_suffix(".json"), record)
    return record


def load_replay(project):
    module_spec = importlib.util.spec_from_file_location("original_residual_replay", project / "flux-replay.py")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def preflight(project, output, model, plan, signature):
    import torch
    if torch.__version__.split("+")[0] != "2.8.0" or torch.version.cuda != "12.8":
        raise RuntimeError("Use the existing working .venv: expected torch 2.8.0 CUDA 12.8. No automatic installation.")
    for package, version in {"diffusers": "0.32.2", "transformers": "4.49.0", "lpips": "0.1.4", "torchvision": "0.23.0"}.items():
        if metadata.version(package).split("+")[0] != version:
            raise RuntimeError(f"Unexpected {package} version; do not modify the working environment blindly")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU supporting BF16 is required")
    if torch.cuda.mem_get_info()[0] < 40 * 2**30:
        raise RuntimeError("Less than 40 GiB free GPU memory; another task may be running")
    if shutil.disk_usage(project).free < 2 * 2**30:
        raise RuntimeError("Less than 2 GiB free disk space; stop before generating or archiving")
    if sha(project / "teacache_upstream.py") != plan["tea_source_sha256"]:
        raise RuntimeError("Original TeaCache source hash mismatch")
    if sha(project / "flux-replay.py") != plan["replay_runner_sha256"]:
        raise RuntimeError("Original replay source hash mismatch")
    required = ["model_index.json", "scheduler/scheduler_config.json", "transformer/config.json",
                "text_encoder/config.json", "text_encoder/model.safetensors", "text_encoder_2/config.json",
                "vae/config.json", "vae/diffusion_pytorch_model.safetensors"]
    for relative in required:
        if not (model / relative).is_file():
            raise RuntimeError(f"Missing mounted model file: {model / relative}")
    for folder, index in [("transformer", "diffusion_pytorch_model.safetensors.index.json"),
                          ("text_encoder_2", "model.safetensors.index.json")]:
        for shard in set(read(model / folder / index)["weight_map"].values()):
            if not (model / folder / shard).is_file() or (model / folder / shard).stat().st_size < 1024:
                raise RuntimeError(f"Missing or empty mounted weight shard: {folder}/{shard}")
    clip = project / "evaluation-models/clip-vit-base-patch32"
    for relative in ["config.json", "preprocessor_config.json", "tokenizer_config.json", "vocab.json", "merges.txt", "pytorch_model.bin"]:
        if not (clip / relative).is_file():
            raise RuntimeError(f"Missing previously cached CLIP file: {clip / relative}")
    if sha(clip / "pytorch_model.bin") != "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f":
        raise RuntimeError("CLIP weight checksum differs from the main experiment")
    alex = project / "evaluation-cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth"
    if not alex.is_file() or not sha(alex).startswith("7be5be79"):
        raise RuntimeError("Previously cached AlexNet is missing or damaged")
    source = project / "batch-20/run-config.json"
    if read(source)["samples"] != plan["samples"]:
        raise RuntimeError("Original prompt manifest differs from the extension plan")
    for sample in plan["samples"]:
        for mode in ["baseline", "teacache-0.4"]:
            base = project / "batch-20" / mode / sample["id"]
            if not base.with_suffix(".png").is_file():
                raise RuntimeError(f"Missing original reference image: {base}")
        if read(project / "batch-20/teacache-0.4" / (sample["id"] + ".json"))["full_step_indices"] != spec(plan, "tea04-r0", sample)["full_step_indices"]:
            raise RuntimeError("0.4 schedule differs from the handoff")
    event_rows = [json.loads(line) for line in (HERE / "source-cache-events.jsonl").read_text().splitlines() if line.strip()]
    for sample in plan["samples"]:
        for threshold in ("0.4", "0.8"):
            selected = sorted((r for r in event_rows if r["prompt_id"] == sample["id"] and r["seed"] == sample["seed"] and r["config_id"].endswith("teacache-" + threshold)), key=lambda r: r["step_index"])
            expected = plan["schedules"][sample["id"]][threshold]
            if [r["step_index"] for r in selected] != list(range(28)) or [r["timestep"] for r in selected] != expected["timesteps"] or [r["step_index"] for r in selected if r["event"] == "full"] != expected["full_step_indices"]:
                raise RuntimeError("Registered schedule differs from the original cache event log")
    environment = {
        "signature": signature, "python": sys.version, "executable": sys.executable,
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "packages": {p: metadata.version(p) for p in ["diffusers", "transformers", "accelerate", "torchvision", "lpips", "scikit-image", "numpy"]},
        "model": str(model), "model_configs_sha256": {p: sha(model / p) for p in required if p.endswith("json")},
        "clip_weight_sha256": sha(clip / "pytorch_model.bin"), "alexnet_sha256": sha(alex),
    }
    fingerprint = output / "environment.json"
    if fingerprint.exists() and read(fingerprint) != environment:
        raise RuntimeError("Environment changed since this extension began; inspect before resuming")
    write(fingerprint, environment)
    subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=(output / "environment-freeze.txt").open("w"), check=True)
    print("PREFLIGHT_OK: mounted model, existing CUDA environment and cached evaluation weights verified", flush=True)


class Generator:
    def __init__(self, project, model, plan):
        import torch
        from diffusers import FluxPipeline
        self.torch, self.plan = torch, plan
        self.replay_module = load_replay(project)
        self.pipe = FluxPipeline.from_pretrained(str(model), torch_dtype=torch.bfloat16, local_files_only=True).to("cuda")
        self.pipe.set_progress_bar_config(disable=True)
        self.original_forward = self.pipe.transformer.forward
        source = (project / "teacache_upstream.py").read_text(encoding="utf-8")
        namespace = {}
        exec(self.replay_module.replay_code(source), namespace)
        self.fixed_forward = MethodType(namespace["teacache_forward"], self.pipe.transformer)
        namespace = {}
        exec(compile(source.split("FluxTransformer2DModel.forward = teacache_forward")[0], "original TeaCache", "exec"), namespace)
        self.dynamic_forward = MethodType(namespace["teacache_forward"], self.pipe.transformer)

    def generate(self, sample, configuration, dynamic=False):
        torch, pipe, plan = self.torch, self.pipe, self.plan
        transformer = pipe.transformer
        # Drop state owned by the preceding image/method before allocating history.
        transformer.residual_replay = None
        transformer.previous_modulated_input = None
        transformer.previous_residual = None
        replay = None
        if dynamic:
            transformer.forward = self.dynamic_forward
            transformer.enable_teacache = True
            transformer.num_steps = configuration["steps"]
            transformer.rel_l1_thresh = configuration["threshold"]
            transformer.cnt = 0
            transformer.accumulated_rel_l1_distance = 0
            transformer.previous_modulated_input = None
            transformer.previous_residual = None
        elif configuration["order"] is None:
            transformer.forward = self.original_forward
        else:
            transformer.forward = self.fixed_forward
            transformer.enable_teacache = True
            replay = self.replay_module.ResidualReplay(configuration["timesteps"], configuration["full_step_indices"], configuration["order"])
            transformer.residual_replay = replay
        full, step = [], 0

        def finish(_pipe, index, _timestep, kwargs):
            nonlocal step
            step = index + 1
            return kwargs

        hook = transformer.transformer_blocks[0].register_forward_pre_hook(lambda *_: full.append(step))
        try:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            image = pipe(sample["prompt"], height=plan["size"], width=plan["size"],
                         num_inference_steps=configuration["steps"], guidance_scale=plan["guidance"],
                         generator=torch.Generator("cpu").manual_seed(sample["seed"]), callback_on_step_end=finish).images[0]
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            peak = torch.cuda.max_memory_allocated() / 2**30
        finally:
            hook.remove()
        if step != configuration["steps"] or len(full) != len(set(full)):
            raise RuntimeError("Invalid transformer/callback step trace")
        record = dict(seconds=elapsed, peak_allocated_gib=peak, full_steps=len(full),
                      cached_steps=configuration["steps"] - len(full), full_step_indices=full,
                      timesteps=pipe.scheduler.timesteps.tolist(), inference_steps=configuration["steps"],
                      prediction_order=configuration["order"], threshold=configuration["threshold"],
                      effective_prediction_orders=replay.effective_orders if replay else None)
        check_trace(record, configuration)
        return image, record

    def close(self):
        import gc
        self.pipe.transformer.forward = self.original_forward
        del self.pipe, self.original_forward, self.fixed_forward, self.dynamic_forward
        gc.collect()
        self.torch.cuda.empty_cache()


def progress(output, records, phase):
    counts = {}
    for method, _ in records:
        counts[method] = counts.get(method, 0) + 1
    write(output / "progress.json", dict(phase=phase, completed=len(records), total=240,
                                        completed_by_method=counts, updated_at=datetime.now(timezone.utc).isoformat()))
    (output.parent / "extension-1.status").write_text(phase + "\n", encoding="utf-8")


def generate_all(project, output, model, plan, signature):
    records = {}
    old = project / "results-20261203-112626/replay-60"
    for method in plan["reused_config_ids"]:
        for sample in plan["samples"]:
            configuration = spec(plan, method, sample)
            row = valid_saved(output, method, sample, configuration, signature)
            if row is None:
                source = old / ("teacache-replay-" + method[-1]) / sample["id"]
                row = read(source.with_suffix(".json"))
                check_trace(row, configuration)
                if row["seed"] != sample["seed"] or row["prompt"] != sample["prompt"]:
                    raise RuntimeError("Earlier formal sample has a different prompt/seed")
                # Keep the archive self contained without duplicating disk blocks.
                destination = output / "images" / method / (sample["id"] + ".png")
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    if sha(destination) != sha(source.with_suffix(".png")):
                        raise RuntimeError("Existing reused image differs from the earlier run")
                else:
                    try:
                        os.link(source.with_suffix(".png"), destination)
                    except OSError:
                        shutil.copy2(source.with_suffix(".png"), destination)
                row.update(signature=signature, method=method, timing_origin="earlier-formal-20261203-112626",
                           inference_steps=28, source=str(source), image_sha256=sha(destination))
                write(destination.with_suffix(".json"), row)
            records[method, sample["id"]] = row
    for method in plan["fresh_config_ids"]:
        for sample in plan["samples"]:
            row = valid_saved(output, method, sample, spec(plan, method, sample), signature)
            if row is not None:
                records[method, sample["id"]] = row
    progress(output, records, "VALIDATING")
    needs_generation = len(records) < 240
    validation_file = output / "validation.json"
    validation = read(validation_file) if validation_file.exists() else {}
    if not needs_generation and len(validation) == len(plan["validation_prompt_ids"]):
        return records
    runner = Generator(project, model, plan)
    cohort = datetime.now(timezone.utc).isoformat()
    warmed = set()

    def generate_method(method, sample):
        configuration = spec(plan, method, sample)
        if method not in warmed:
            for index in range(plan["warmups"]):
                runner.generate(dict(sample, seed=4242 + index), configuration)
            warmed.add(method)
        image, row = runner.generate(sample, configuration)
        reference = None
        if method in ("baseline28", "tea04-r0"):
            mode = "baseline" if method == "baseline28" else "teacache-0.4"
            reference = project / "batch-20" / mode / (sample["id"] + ".png")
            from PIL import Image
            with Image.open(reference) as old_image:
                if image.convert("RGB").tobytes() != old_image.convert("RGB").tobytes():
                    raise RuntimeError(f"Strict original image consistency failed: {method}/{sample['id']}; no tolerance bypass")
            row["original_pixel_equal"] = True
        row = save_image(output, method, sample, image, row, signature, cohort)
        records[method, sample["id"]] = row
        progress(output, records, "GENERATING")
        print(f"IMAGE_OK {len(records)}/240 {method}/{sample['id']} {row['seconds']:.3f}s full={row['full_steps']}", flush=True)

    try:
        for prompt_id in plan["validation_prompt_ids"]:
            sample = next(s for s in plan["samples"] if s["id"] == prompt_id)
            # Establish original baseline/0.4 equivalence before the main matrix.
            for method in ("baseline28", "tea04-r0", "tea08-r0"):
                if (method, prompt_id) not in records:
                    generate_method(method, sample)
            if prompt_id not in validation:
                configuration = spec(plan, "tea08-r0", sample)
                image, trace = runner.generate(sample, configuration, dynamic=True)
                dynamic_dir = output / "validation-dynamic08"
                dynamic_dir.mkdir(exist_ok=True)
                temp = dynamic_dir / (prompt_id + ".png")
                image.save(temp)
                if not image_equal(temp, output / "images/tea08-r0" / (prompt_id + ".png")):
                    raise RuntimeError(f"0.8 fixed order-0 differs from dynamic original TeaCache for {prompt_id}")
                validation[prompt_id] = dict(dynamic08_pixel_equal=True, trace=trace)
                write(validation_file, validation)
                print("VALIDATION_OK", prompt_id, flush=True)
        print("SMOKE_PASSED: all 3 original baseline/0.4 checks and dynamic 0.8 replay checks passed", flush=True)
        methods = plan["fresh_config_ids"]
        for index, sample in enumerate(plan["samples"]):
            rotated = methods[index % len(methods):] + methods[:index % len(methods)]
            for method in rotated:
                if (method, sample["id"]) not in records:
                    generate_method(method, sample)
    finally:
        runner.close()
    assert len(records) == 240
    progress(output, records, "GENERATED")
    return records


def export_metrics(output, plan, records):
    rows = []
    for method in plan["fresh_config_ids"] + plan["reused_config_ids"]:
        for sample in plan["samples"]:
            row = records[method, sample["id"]]
            rows.append(dict(config_id="flux_ext1__" + method, prompt_id=sample["id"], seed=sample["seed"], repetition=0,
                             status="ok", scheduler="flowmatch_euler", steps=row["inference_steps"],
                             cache_method="none" if method == "baseline28" or method.startswith("euler") else "fixed_residual",
                             prompt=sample["prompt"], image_path=f"../images/{method}/{sample['id']}.png",
                             latency_seconds=row["seconds"], peak_vram_bytes=int(row["peak_allocated_gib"] * 2**30),
                             full_transformer_calls=row["full_steps"], timing_origin=row["timing_origin"],
                             full_step_indices=row["full_step_indices"]))
    directory = output / "evaluation"
    directory.mkdir(exist_ok=True)
    (directory / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    write(output / "generation-index.json", list(records.values()))


def score(project, output, plan):
    evaluation = output / "evaluation"
    baseline = "flux_ext1__baseline28"
    methods = plan["fresh_config_ids"] + plan["reused_config_ids"]
    for method in methods:
        config = "flux_ext1__" + method
        base = [sys.executable, "-u"]
        directory = evaluation / "quality" / config
        for metric in (["clip"] if method == "baseline28" else ["clip", "lpips"]):
            suffix = "" if metric == "clip" else "__" + baseline
            summary = directory / (metric + suffix + ".json")
            scores = directory / (metric + "_scores" + suffix + ".jsonl")
            if summary.is_file() and scores.is_file() and read(summary).get("count") == len(plan["samples"]) and len(scores.read_text().splitlines()) == len(plan["samples"]):
                print("SCORE_RESUMED", method, metric, flush=True)
                continue
            command = base + [str(HERE / "quality/scripts" / ("evaluate_" + metric + ".py")), str(evaluation), "--config-id", config]
            if metric == "clip":
                command += ["--model", str(project / "evaluation-models/clip-vit-base-patch32"), "--local-files-only", "--batch-size", "8", "--device", "cuda"]
            else:
                command += ["--reference", baseline, "--net", "alex", "--batch-size", "1", "--device", "cuda"]
            subprocess.run(command, check=True)
            if read(summary)["count"] != len(plan["samples"]):
                raise RuntimeError("Incomplete paired evaluation")
        if method != "baseline28":
            path = directory / ("lpips__" + baseline + ".json")
            summary = read(path)
            summary["reference"] = "28-step no-cache BF16 FLUX, same prompt and seed; generated Euler step count may be smaller"
            write(path, summary)
        print("SCORE_OK", method, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("/.autodl-model/data/black-forest-labs/FLUX.1-dev"))
    args = parser.parse_args()
    project = args.project.resolve()
    output = project / "extension-1"
    output.mkdir(exist_ok=True)
    plan = read(HERE / "plan.json")
    signature = sha(HERE / "plan.json") + ":" + sha(Path(__file__))
    if (output / "plan.json").exists() and read(output / "plan.json") != plan:
        raise RuntimeError("Output directory already contains a different plan")
    write(output / "plan.json", plan)
    preflight(project, output, args.model, plan, signature)
    records = generate_all(project, output, args.model, plan, signature)
    export_metrics(output, plan, records)
    progress(output, records, "SCORING")
    score(project, output, plan)
    subprocess.run([sys.executable, str(HERE / "summarize.py"), str(output)], check=True)
    progress(output, records, "SCORED")


if __name__ == "__main__":
    main()
