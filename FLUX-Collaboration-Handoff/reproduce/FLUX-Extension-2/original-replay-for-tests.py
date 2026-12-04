"""Replay TeaCache refresh steps and compare residual prediction orders on FLUX."""

import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter
from types import MethodType


class ResidualReplay:
    def __init__(self, timesteps, full_indices, order):
        self.timesteps = tuple(timesteps)
        self.full_indices = set(full_indices)
        self.order = order
        if order not in (0, 1, 2) or not self.timesteps:
            raise ValueError("Expected prediction order 0, 1, or 2 and a nonempty schedule")
        if not all(math.isfinite(t) for t in self.timesteps) or any(
            a <= b for a, b in zip(self.timesteps, self.timesteps[1:])
        ):
            raise ValueError("Expected strictly decreasing finite FlowMatchEuler timesteps")
        if not {0, len(self.timesteps) - 1} <= self.full_indices <= set(range(len(self.timesteps))):
            raise ValueError("The refresh schedule must include the first and last steps")
        self.start()

    def start(self):
        self.position = -1
        self.history = deque(maxlen=self.order + 1)
        self.effective_orders = [0, 0, 0]

    def next_step(self):
        self.position += 1
        if self.position >= len(self.timesteps):
            raise RuntimeError("Transformer called beyond the recorded schedule")
        return self.position in self.full_indices

    def record(self, residual):
        self.history.append((self.timesteps[self.position], residual.detach()))

    def predict(self):
        if not self.history:
            raise RuntimeError("Cannot reuse before the first complete forward")
        effective_order = len(self.history) - 1
        self.effective_orders[effective_order] += 1
        t = self.timesteps[self.position]
        t0, residual = self.history[-1]
        if effective_order == 0:
            return residual
        t1, previous = self.history[-2]
        current_fp32 = residual.float()
        previous_fp32 = previous.float()
        slope = (current_fp32 - previous_fp32) / (t0 - t1)
        prediction = current_fp32 + (t - t0) * slope
        if effective_order == 2:
            t2, oldest = self.history[-3]
            previous_slope = (previous_fp32 - oldest.float()) / (t1 - t2)
            curvature = (slope - previous_slope) / (t0 - t2)
            prediction = prediction + (t - t0) * (t - t1) * curvature
        return prediction.to(dtype=residual.dtype)


def replay_code(source):
    source, marker, _ = source.partition("FluxTransformer2DModel.forward = teacache_forward")
    if not marker:
        raise ValueError("Expected the upstream TeaCache4FLUX example")
    start = source.index("        if self.enable_teacache:\n            inp =")
    end = source.index("        if self.enable_teacache:\n            if not should_calc:", start + 1)
    source = source[:start] + "        should_calc = self.residual_replay.next_step()\n\n" + source[end:]
    for old, new in (
        ("hidden_states += self.previous_residual", "hidden_states += self.residual_replay.predict()"),
        ("self.previous_residual = hidden_states - ori_hidden_states",
         "self.residual_replay.record(hidden_states - ori_hidden_states)"),
    ):
        if source.count(old) != 1:
            raise ValueError("TeaCache forward layout changed")
        source = source.replace(old, new)
    return compile(source, "TeaCache4FLUX replay forward", "exec")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def generate(pipe, torch, sample, config, replay):
    replay.start()
    transformer = pipe.transformer
    transformer.residual_replay = replay
    full_indices = []
    hook = transformer.transformer_blocks[0].register_forward_pre_hook(
        lambda *_: full_indices.append(replay.position)
    )
    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        output = pipe(
            sample["prompt"], height=config["size"], width=config["size"],
            num_inference_steps=config["steps"], guidance_scale=config["guidance"],
            generator=torch.Generator("cpu").manual_seed(sample["seed"]),
        ).images[0]
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        peak = torch.cuda.max_memory_allocated() / 2**30
    finally:
        hook.remove()
    if full_indices != sorted(replay.full_indices) or replay.position != config["steps"] - 1:
        raise RuntimeError("Actual full-computation steps differ from the replay schedule")
    if tuple(pipe.scheduler.timesteps.tolist()) != replay.timesteps:
        raise RuntimeError("Actual FlowMatchEuler timesteps differ from the source experiment")
    return output, {
        "seconds": elapsed, "peak_allocated_gib": peak, "seed": sample["seed"],
        "full_steps": len(full_indices), "cached_steps": config["steps"] - len(full_indices),
        "full_step_indices": full_indices, "timesteps": replay.timesteps,
        "effective_prediction_orders": replay.effective_orders,
    }


def run(args):
    import torch
    from diffusers import FluxPipeline
    from PIL import Image, ImageChops

    config = read_json(args.source_run / "run-config.json")
    source = args.teacache_source.read_bytes()
    if hashlib.sha256(source).hexdigest() != config["tea_source_sha256"]:
        raise ValueError("TeaCache source differs from the source experiment")
    modes = config["modes"]
    threshold = modes[args.schedule]
    if threshold is None:
        raise ValueError("Use a recorded TeaCache mode as the replay schedule")
    by_id = {sample["id"]: sample for sample in config["samples"]}
    samples = [by_id[prompt_id] for prompt_id in args.prompt_id]
    if len({sample["id"] for sample in samples}) != len(samples):
        raise ValueError("Prompt IDs must be unique")
    output = args.output
    if output.exists():
        raise FileExistsError(output)
    namespace = {}
    exec(replay_code(source.decode()), namespace)

    pipe = FluxPipeline.from_pretrained(
        str(args.model), torch_dtype=torch.bfloat16, local_files_only=True,
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    if type(pipe.scheduler).__name__ != "FlowMatchEulerDiscreteScheduler":
        raise RuntimeError("Expected FlowMatchEulerDiscreteScheduler")
    pipe.transformer.forward = MethodType(namespace["teacache_forward"], pipe.transformer)
    pipe.transformer.enable_teacache = True
    source_schedules = {
        sample["id"]: read_json(args.source_run / args.schedule / f'{sample["id"]}.json')
        for sample in samples
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        stage = Path(directory) / "run"
        shutil.copytree(
            args.source_run / "baseline", stage / "baseline",
            ignore=lambda _dir, names: [
                name for name in names if Path(name).stem not in {sample["id"] for sample in samples}
            ],
        )
        replay_modes = {f"teacache-replay-{order}": threshold for order in range(3)}
        for order, mode in enumerate(replay_modes):
            destination = stage / mode
            destination.mkdir()
            for warmup in range(args.warmups):
                sample = dict(samples[0], seed=4242 + warmup)
                trace = source_schedules[sample["id"]]
                generate(pipe, torch, sample, config, ResidualReplay(
                    trace["timesteps"], trace["full_step_indices"], order
                ))
            for sample in samples:
                trace = source_schedules[sample["id"]]
                image, result = generate(pipe, torch, sample, config, ResidualReplay(
                    trace["timesteps"], trace["full_step_indices"], order
                ))
                if order == 0:
                    reference = args.source_run / args.schedule / f'{sample["id"]}.png'
                    with Image.open(reference) as prior:
                        if ImageChops.difference(prior.convert("RGB"), image.convert("RGB")).getbbox():
                            raise RuntimeError(f"Order-0 replay differs from original TeaCache for {sample['id']}")
                result.update(
                    mode=mode, gpu=torch.cuda.get_device_name(), prompt_id=sample["id"],
                    prompt=sample["prompt"], threshold=threshold, prediction_order=order,
                    cache_policy="fixed_replay", replay_source=args.schedule,
                )
                image.save(destination / f'{sample["id"]}.png')
                write_json(destination / f'{sample["id"]}.json', result)
                print(json.dumps(result), flush=True)
        write_json(stage / "run-config.json", {
            **config, "samples": samples, "modes": {"baseline": None, **replay_modes},
            "replay_source": args.schedule, "replay_warmups": args.warmups,
            "gpu": torch.cuda.get_device_name(),
        })
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--teacache-source", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--schedule", default="teacache-0.4")
    parser.add_argument("--prompt-id", action="append")
    parser.add_argument("--warmups", type=int, default=2)
    args = parser.parse_args()
    if args.warmups < 0:
        parser.error("--warmups must be nonnegative")
    if not args.prompt_id:
        args.prompt_id = ["color-01", "rel-02", "detail-04"]
    run(args)

