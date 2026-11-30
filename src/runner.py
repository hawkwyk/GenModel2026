import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from .caches.deepcache_adapter import CacheAdapter
from .config import dump_yaml, load_yaml
from .instrumentation import (
    append_jsonl,
    collect_environment,
    read_jsonl,
    write_json,
)
from .pipeline_factory import create_pipeline
from .prompts import iter_jobs
from .scheduler_registry import create_scheduler
from .seeding import make_generator


def synchronize(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return json_value(value.detach().cpu().tolist())
    return value


class SD15Runner:
    def __init__(
        self,
        model_config: dict[str, Any],
        output_dir: str | Path,
        quiet: bool = False,
    ):
        self.model_config = model_config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = model_config.get("device", "cuda")
        self.pipe = create_pipeline(model_config)
        self.pipe.set_progress_bar_config(disable=quiet)
        self.cache_adapter = CacheAdapter(self.pipe)
        self.job: dict[str, Any] | None = None
        self._events: list[dict[str, Any]] = []
        self._phase_times: dict[str, float] = {}
        self._denoising_start: float | None = None
        self._timestep_indices: dict[float, int] = {}
        self._install_instrumentation()
        write_json(collect_environment(), self.output_dir / "environment.json")

    def _install_instrumentation(self) -> None:
        original_encode = self.pipe.encode_prompt
        original_decode = self.pipe.vae.decode

        def timed_encode(*args, **kwargs):
            synchronize(self.device)
            start = time.perf_counter()
            result = original_encode(*args, **kwargs)
            synchronize(self.device)
            self._phase_times["text_encoding_seconds"] = time.perf_counter() - start
            return result

        def timed_decode(*args, **kwargs):
            synchronize(self.device)
            start = time.perf_counter()
            result = original_decode(*args, **kwargs)
            synchronize(self.device)
            self._phase_times["vae_decoding_seconds"] = time.perf_counter() - start
            return result

        self.pipe.encode_prompt = timed_encode
        self.pipe.vae.decode = timed_decode

        def unet_pre_hook(_module, inputs):
            timestep = float(inputs[1].detach().cpu().item())
            step_index = self._timestep_indices[timestep]
            if step_index == 0:
                self._denoising_start = time.perf_counter()
            cache = self.job["cache"]
            interval = int(cache.get("cache_interval", 1))
            start = int(cache.get("cache_start_step", 0))
            end = int(cache.get("cache_end_step", self.job["steps"]))
            is_full = (
                cache["method"] == "none"
                or step_index < start
                or step_index >= end
                or (step_index - start) % interval == 0
            )
            self._events.append(
                {
                    "step_index": step_index,
                    "timestep": timestep,
                    "event": "full" if is_full else "cache_hit",
                }
            )

        self.pipe.unet.register_forward_pre_hook(unet_pre_hook)

    def configure(self, job: dict[str, Any]) -> None:
        self.cache_adapter.close()
        self.pipe.scheduler = create_scheduler(self.pipe, job["scheduler"])
        self.pipe.scheduler.set_timesteps(job["steps"], device=self.device)
        timesteps = self.pipe.scheduler.timesteps.detach().cpu().tolist()
        self._timestep_indices = {float(value): index for index, value in enumerate(timesteps)}
        if len(self._timestep_indices) != len(timesteps):
            raise ValueError("Scheduler produced duplicate timesteps")
        self.job = job
        self.cache_adapter.configure(job["cache"])
        job["resolved_scheduler_config"] = json_value(dict(self.pipe.scheduler.config))
        job["timesteps"] = timesteps

    def generate(
        self,
        prompt_record: dict[str, Any],
        seed: int,
        repetition: int = 0,
        measure: bool = True,
        save_image: bool = True,
    ) -> dict[str, Any]:
        if self.job is None:
            raise RuntimeError("Call configure before generate")
        self.cache_adapter.reset()
        self._events = []
        self._phase_times = {}
        self._denoising_start = None
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        generator = make_generator(seed, self.device)
        job = self.job
        steps = job["steps"]

        def callback(_pipe, step_index, _timestep, callback_kwargs):
            if step_index == steps - 1:
                synchronize(self.device)
                if self._denoising_start is not None:
                    self._phase_times["denoising_seconds"] = (
                        time.perf_counter() - self._denoising_start
                    )
            return callback_kwargs

        synchronize(self.device)
        start = time.perf_counter()
        output = self.pipe(
            prompt=prompt_record["prompt"],
            negative_prompt=self.model_config.get("negative_prompt", ""),
            height=int(self.model_config.get("height", 512)),
            width=int(self.model_config.get("width", 512)),
            num_inference_steps=steps,
            guidance_scale=float(self.model_config.get("guidance_scale", 7.5)),
            eta=float(self.model_config.get("eta", 0.0)),
            generator=generator,
            callback_on_step_end=callback,
            output_type="pil",
        )
        synchronize(self.device)
        latency = time.perf_counter() - start
        image = output.images[0]

        config_id = job["config_id"]
        image_name = f"{prompt_record['prompt_id']}__seed-{seed}.png"
        image_path = self.output_dir / "images" / config_id / image_name
        if measure and save_image:
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(image_path, format="PNG")
        full_calls = sum(event["event"] == "full" for event in self._events)
        cache_hits = sum(event["event"] == "cache_hit" for event in self._events)
        metric = {
            "status": "ok",
            "config_id": config_id,
            "scheduler": job["scheduler_name"],
            "steps": steps,
            "cache": job["cache"]["name"],
            "cache_method": job["cache"]["method"],
            "cache_interval": job["cache"].get("cache_interval"),
            "cache_branch_id": job["cache"].get("cache_branch_id"),
            "cache_start_step": job["cache"].get("cache_start_step"),
            "cache_end_step": job["cache"].get("cache_end_step"),
            "prompt_id": prompt_record["prompt_id"],
            "image_id": prompt_record.get("image_id"),
            "caption_id": prompt_record.get("caption_id"),
            "prompt": prompt_record["prompt"],
            "seed": seed,
            "repetition": repetition,
            "image_path": str(image_path.relative_to(self.output_dir)) if save_image else None,
            "latency_seconds": latency,
            **self._phase_times,
            "peak_vram_bytes": (
                torch.cuda.max_memory_allocated() if self.device.startswith("cuda") else 0
            ),
            "nominal_steps": steps,
            "unet_invocations": len(self._events),
            "full_unet_calls": full_calls,
            "cache_hits": cache_hits,
            "cache_hit_rate": cache_hits / len(self._events) if self._events else 0.0,
            "nsfw_content_detected": output.nsfw_content_detected,
        }
        if measure:
            append_jsonl(metric, self.output_dir / "metrics.jsonl")
            for event in self._events:
                append_jsonl(
                    {
                        "config_id": config_id,
                        "prompt_id": prompt_record["prompt_id"],
                        "seed": seed,
                        "repetition": repetition,
                        **event,
                    },
                    self.output_dir / "cache_events.jsonl",
                )
        return metric

    def run(
        self,
        jobs: list[dict[str, Any]],
        prompts: list[dict[str, Any]],
        warmups: int = 0,
        repetitions: int = 1,
        resume: bool = True,
        progress: Callable[[dict[str, Any], int, int], None] | None = None,
    ) -> None:
        existing = read_jsonl(self.output_dir / "metrics.jsonl") if resume else []
        completed = {
            (row["config_id"], row["prompt_id"], row["seed"], row.get("repetition", 0))
            for row in existing
            if row.get("status") == "ok"
        }
        if not prompts:
            raise ValueError("No prompts selected")
        samples_per_job = sum(len(record.get("seeds", [0])) for record in prompts)
        total = len(jobs) * samples_per_job * repetitions
        current = 0
        try:
            for job in jobs:
                self.configure(job)
                resolved_path = self.output_dir / "resolved_config.yaml"
                resolved_jobs = {}
                if resume and resolved_path.exists():
                    for existing_job in load_yaml(resolved_path).get("jobs", []):
                        resolved_jobs[existing_job["config_id"]] = existing_job
                for configured_job in jobs:
                    resolved_jobs[configured_job["config_id"]] = configured_job
                dump_yaml(
                    json_value(
                        {
                            "model": self.model_config,
                            "jobs": list(resolved_jobs.values()),
                            "warmups": warmups,
                            "repetitions": repetitions,
                        }
                    ),
                    resolved_path,
                )
                for warmup_index in range(warmups):
                    record, seed = next(iter_jobs(prompts[:1], [0]))
                    self.generate(record, seed + warmup_index, measure=False, save_image=False)
                for repetition in range(repetitions):
                    for prompt_record, seed in iter_jobs(prompts):
                        key = (
                            job["config_id"],
                            prompt_record["prompt_id"],
                            seed,
                            repetition,
                        )
                        if key in completed:
                            current += 1
                            continue
                        metric = self.generate(prompt_record, seed, repetition)
                        current += 1
                        if progress:
                            progress(metric, current, total)
        finally:
            self.cache_adapter.close()

    def close(self) -> None:
        self.cache_adapter.close()


def run_experiment(
    experiment: dict[str, Any],
    prompts: list[dict[str, Any]],
    output_dir: str | Path,
    model_config_path: str | Path | None = None,
    model_overrides: dict[str, Any] | None = None,
    quiet: bool = False,
    progress: Callable[[dict[str, Any], int, int], None] | None = None,
) -> None:
    model_path = model_config_path or experiment.get("model", "configs/models/sd15.yaml")
    model_config = load_yaml(model_path)
    model_config.update(model_overrides or {})
    generation = experiment.get("generation", {})
    runner = SD15Runner(model_config, output_dir, quiet=quiet)
    try:
        runner.run(
            experiment["jobs"],
            prompts,
            warmups=int(generation.get("warmups", 0)),
            repetitions=int(generation.get("repetitions", 1)),
            resume=generation.get("resume", True),
            progress=progress,
        )
    finally:
        runner.close()
