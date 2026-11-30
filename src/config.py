from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_yaml(path: str | Path) -> dict[str, Any]:
    with resolve_path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return data


def dump_yaml(data: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, allow_unicode=True, sort_keys=False)


def load_scheduler(name: str) -> dict[str, Any]:
    return load_yaml(ROOT / "configs" / "schedulers" / f"{name}.yaml")


def load_cache(name: str) -> dict[str, Any]:
    return load_yaml(ROOT / "configs" / "caches" / f"{name}.yaml")


def make_job(spec: dict[str, Any], defaults: dict[str, Any] | None = None) -> dict[str, Any]:
    merged = dict(defaults or {})
    merged.update(spec)
    scheduler_name = merged["scheduler"]
    cache_name = merged.get("cache", "none")
    scheduler = load_scheduler(scheduler_name)
    cache = load_cache(cache_name)
    for key in (
        "cache_interval",
        "cache_branch_id",
        "skip_mode",
        "cache_start_step",
        "cache_end_step",
    ):
        if key in merged:
            cache[key] = merged[key]
    if cache["method"] == "deepcache" and (
        "cache_interval" in merged or "cache_branch_id" in merged
    ):
        cache["name"] = (
            f"deepcache_i{cache['cache_interval']}_b{cache['cache_branch_id']}"
        )
    if cache["method"] == "deepcache" and (
        "cache_start_step" in merged or "cache_end_step" in merged
    ):
        start = int(cache.get("cache_start_step", 0))
        end = int(cache.get("cache_end_step", merged["steps"]))
        cache["name"] = f"{cache['name']}_s{start}_e{end}"
    steps = int(merged["steps"])
    if steps < 1:
        raise ValueError("steps must be positive")
    if cache["method"] == "deepcache":
        if int(cache["cache_interval"]) < 1:
            raise ValueError("cache_interval must be positive")
        if int(cache["cache_branch_id"]) not in (0, 1):
            raise ValueError("Mainline A supports cache_branch_id 0 or 1")
        if cache.get("skip_mode", "uniform") != "uniform":
            raise ValueError("Only uniform DeepCache skipping is supported")
        start = int(cache.get("cache_start_step", 0))
        end = int(cache.get("cache_end_step", steps))
        if start < 0 or end > steps or start >= end:
            raise ValueError("DeepCache range must satisfy 0 <= start < end <= steps")
    config_id = merged.get("name") or (
        f"{scheduler_name}__steps-{steps}__{cache['name']}"
    )
    return {
        "config_id": config_id,
        "scheduler_name": scheduler_name,
        "scheduler": scheduler,
        "steps": steps,
        "cache": cache,
    }


def load_experiment(path: str | Path) -> dict[str, Any]:
    experiment = load_yaml(path)
    defaults = experiment.get("defaults", {})
    jobs = [make_job(spec, defaults) for spec in experiment["matrix"]]
    config_ids = [job["config_id"] for job in jobs]
    if len(config_ids) != len(set(config_ids)):
        raise ValueError("Experiment contains duplicate config_id values")
    experiment["jobs"] = jobs
    return experiment
