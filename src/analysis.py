import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .instrumentation import read_jsonl, write_json


def percentile(values: list[float], quantile: float) -> float:
    return float(np.percentile(values, quantile)) if values else math.nan


def load_quality(run_dir: Path) -> dict[str, dict[str, Any]]:
    quality = defaultdict(dict)
    for path in (run_dir / "quality").glob("*/*.json"):
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        config_id = data["config_id"]
        if "clip_score_cosine" == data.get("metric"):
            quality[config_id]["clip_score"] = data["mean"]
        elif data.get("metric") == "fid":
            quality[config_id]["fid"] = data["value"]
        if "lpips_mean" in data:
            quality[config_id]["lpips"] = data["lpips_mean"]
            quality[config_id]["psnr"] = data["psnr_mean"]
            quality[config_id]["ssim"] = data["ssim_mean"]
    return quality


def summarize(run_dir: str | Path) -> list[dict[str, Any]]:
    run_dir = Path(run_dir)
    rows = [row for row in read_jsonl(run_dir / "metrics.jsonl") if row.get("status") == "ok"]
    if not rows:
        raise ValueError(f"No completed generations in {run_dir}")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["config_id"]].append(row)
    quality = load_quality(run_dir)
    summaries = []
    for config_id, items in sorted(grouped.items()):
        latencies = [row["latency_seconds"] for row in items]
        first = items[0]
        summaries.append(
            {
                "config_id": config_id,
                "scheduler": first["scheduler"],
                "steps": first["steps"],
                "cache": first["cache"],
                "cache_method": first["cache_method"],
                "count": len(items),
                "latency_mean": statistics.fmean(latencies),
                "latency_median": statistics.median(latencies),
                "latency_std": statistics.stdev(latencies) if len(latencies) > 1 else 0.0,
                "latency_p95": percentile(latencies, 95),
                "denoising_median": statistics.median(row.get("denoising_seconds", math.nan) for row in items),
                "text_encoding_median": statistics.median(row.get("text_encoding_seconds", math.nan) for row in items),
                "vae_decoding_median": statistics.median(row.get("vae_decoding_seconds", math.nan) for row in items),
                "full_unet_calls_mean": statistics.fmean(row["full_unet_calls"] for row in items),
                "cache_hit_rate_mean": statistics.fmean(row["cache_hit_rate"] for row in items),
                "peak_vram_mib_max": max(row["peak_vram_bytes"] for row in items) / 1024**2,
                **quality.get(config_id, {}),
            }
        )
    by_key = {(row["scheduler"], row["steps"], row["cache_method"]): row for row in summaries}
    baseline = by_key.get(("ddim", 50, "none"))
    for row in summaries:
        no_cache = by_key.get((row["scheduler"], row["steps"], "none"))
        row["total_speedup"] = baseline["latency_median"] / row["latency_median"] if baseline else math.nan
        row["cache_local_speedup"] = (
            no_cache["latency_median"] / row["latency_median"]
            if no_cache and row["cache_method"] != "none" else math.nan
        )
        if no_cache and baseline and row["cache_method"] != "none":
            scheduler_speedup = baseline["latency_median"] / no_cache["latency_median"]
            row["scheduler_speedup"] = scheduler_speedup
            row["theoretical_combined_speedup"] = scheduler_speedup * row["cache_local_speedup"]
            row["combination_efficiency"] = row["total_speedup"] / row["theoretical_combined_speedup"]
        else:
            row["scheduler_speedup"] = math.nan
            row["theoretical_combined_speedup"] = math.nan
            row["combination_efficiency"] = math.nan
    report_dir = run_dir / "reports" / "tables"
    report_dir.mkdir(parents=True, exist_ok=True)
    write_json(summaries, report_dir / "summary.json")
    fieldnames = list(dict.fromkeys(key for row in summaries for key in row))
    with (report_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)
    return summaries


def make_comparison_grid(run_dir: Path, summaries: list[dict[str, Any]]) -> None:
    records = [row for row in read_jsonl(run_dir / "metrics.jsonl") if row.get("repetition", 0) == 0]
    indexed = {(row["config_id"], row["prompt_id"], row["seed"]): row for row in records}
    preferred = [
        "ddim__steps-50__none",
        "dpm_solver_pp_2m__steps-20__none",
        "unipc__steps-20__none",
        "ddim__steps-20__deepcache_moderate",
        "dpm_solver_pp_2m__steps-20__deepcache_moderate",
        "unipc__steps-20__deepcache_moderate",
    ]
    available = {row["config_id"] for row in summaries}
    config_ids = [config_id for config_id in preferred if config_id in available]
    if len(config_ids) < 2:
        indices = np.linspace(0, len(summaries) - 1, min(6, len(summaries)), dtype=int)
        config_ids = [summaries[index]["config_id"] for index in indices]
    if len(config_ids) < 2:
        return
    common = None
    for row in records:
        key = (row["prompt_id"], row["seed"])
        if all((config_id, *key) in indexed for config_id in config_ids):
            common = key
            break
    if common is None:
        return
    images = [Image.open(run_dir / indexed[(config_id, *common)]["image_path"]).convert("RGB") for config_id in config_ids]
    thumb_size = 256
    label_height = 54
    columns = 3
    rows = math.ceil(len(images) / columns)
    canvas = Image.new("RGB", (columns * thumb_size, rows * (thumb_size + label_height)), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (config_id, image) in enumerate(zip(config_ids, images)):
        x = index % columns * thumb_size
        y = index // columns * (thumb_size + label_height)
        canvas.paste(image.resize((thumb_size, thumb_size)), (x, y))
        label = config_id.replace("__", "\n")
        draw.multiline_text((x + 4, y + thumb_size + 3), label, fill="black", spacing=2)
    output = run_dir / "reports" / "figures" / "comparison_grid.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def make_plots(run_dir: Path, summaries: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = run_dir / "reports" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    no_cache = [row for row in summaries if row["cache_method"] == "none"]
    for metric, filename, ylabel in (
        ("latency_median", "scheduler_steps_latency.png", "Median latency (s/image)"),
        ("clip_score", "scheduler_steps_clip.png", "CLIPScore (cosine)"),
    ):
        if not any(metric in row for row in no_cache):
            continue
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for scheduler in sorted({row["scheduler"] for row in no_cache}):
            points = sorted((row for row in no_cache if row["scheduler"] == scheduler and metric in row), key=lambda row: row["steps"])
            ax.plot([row["steps"] for row in points], [row[metric] for row in points], marker="o", label=scheduler)
        ax.set(xlabel="Inference steps", ylabel=ylabel)
        ax.legend()
        fig.tight_layout()
        fig.savefig(figure_dir / filename, dpi=180)
        plt.close(fig)

    quality_metric = "clip_score" if any("clip_score" in row for row in summaries) else None
    if quality_metric:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for scheduler in sorted({row["scheduler"] for row in summaries}):
            points = [row for row in summaries if row["scheduler"] == scheduler and quality_metric in row]
            for row in points:
                ax.scatter(row["latency_median"], row[quality_metric], label=f"{scheduler}/{row['cache']}")
        ax.set(xlabel="Median latency (s/image)", ylabel="CLIPScore (cosine)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(figure_dir / "speed_quality_pareto.png", dpi=180)
        plt.close(fig)

    cached = [row for row in summaries if row["cache_method"] != "none"]
    if cached:
        caches = sorted({row["cache"] for row in cached})
        conditions = sorted({(row["scheduler"], row["steps"]) for row in cached})
        matrix = np.full((len(conditions), len(caches)), np.nan)
        for row in cached:
            matrix[conditions.index((row["scheduler"], row["steps"])), caches.index(row["cache"])] = row["total_speedup"]
        fig, ax = plt.subplots(figsize=(max(6, len(caches) * 2), max(5, len(conditions) * 0.45)))
        image = ax.imshow(matrix, aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(caches)), caches, rotation=25, ha="right")
        ax.set_yticks(range(len(conditions)), [f"{scheduler}/{steps}" for scheduler, steps in conditions])
        ax.set_title("Total speedup vs. DDIM-50 no-cache")
        for row_index in range(matrix.shape[0]):
            for column_index in range(matrix.shape[1]):
                if np.isfinite(matrix[row_index, column_index]):
                    ax.text(column_index, row_index, f"{matrix[row_index, column_index]:.2f}", ha="center", va="center", color="white", fontsize=8)
        fig.colorbar(image, ax=ax, label="Speedup")
        fig.tight_layout()
        fig.savefig(figure_dir / "speedup_heatmap.png", dpi=180)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4.5))
        x = np.arange(len(cached))
        ax.bar(x - 0.2, [row["theoretical_combined_speedup"] for row in cached], 0.4, label="Scheduler x cache")
        ax.bar(x + 0.2, [row["total_speedup"] for row in cached], 0.4, label="Actual")
        ax.set_xticks(x, [row["config_id"] for row in cached], rotation=75, ha="right", fontsize=7)
        ax.set_ylabel("Speedup")
        ax.legend()
        fig.tight_layout()
        fig.savefig(figure_dir / "combined_speedup.png", dpi=180)
        plt.close(fig)

    histograms = defaultdict(lambda: np.zeros(20, dtype=int))
    schedulers = {row["config_id"]: row["scheduler"] for row in summaries}
    for event in read_jsonl(run_dir / "cache_events.jsonl"):
        if event["event"] != "cache_hit":
            continue
        scheduler = schedulers.get(event["config_id"])
        if scheduler:
            bin_index = min(int(event["timestep"] / 1000 * 20), 19)
            histograms[scheduler][bin_index] += 1
    if histograms:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        bins = np.linspace(0, 1000, 21)
        for scheduler, counts in histograms.items():
            ax.step(bins[:-1], counts, where="post", label=scheduler)
        ax.set(xlabel="Timestep", ylabel="Cache hits", yscale="log")
        ax.legend()
        fig.tight_layout()
        fig.savefig(figure_dir / "cache_hit_timesteps.png", dpi=180)
        plt.close(fig)


def analyze(run_dir: str | Path) -> list[dict[str, Any]]:
    run_dir = Path(run_dir)
    summaries = summarize(run_dir)
    make_plots(run_dir, summaries)
    make_comparison_grid(run_dir, summaries)
    return summaries
