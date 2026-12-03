import csv
import json
import math
import statistics
import textwrap
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib.lines import Line2D

from .instrumentation import read_jsonl, write_json

SCHEDULER_LABELS = {
    "ddim": "DDIM",
    "dpm_solver_pp_2m": "DPM-Solver++ 2M",
    "unipc": "UniPC",
}
SCHEDULER_COLORS = {
    "ddim": "#2563EB",
    "dpm_solver_pp_2m": "#EA580C",
    "unipc": "#059669",
}
CACHE_LABELS = {
    "none": "No cache",
    "deepcache_moderate": "DeepCache moderate",
    "deepcache_aggressive": "DeepCache aggressive",
}
CACHE_MARKERS = {
    "none": "o",
    "deepcache_moderate": "s",
    "deepcache_aggressive": "^",
}
PREFERRED_GRID_CONFIGS = [
    "ddim__steps-50__none",
    "dpm_solver_pp_2m__steps-20__none",
    "dpm_solver_pp_2m__steps-20__deepcache_moderate",
    "unipc__steps-20__none",
    "unipc__steps-20__deepcache_moderate",
    "ddim__steps-50__deepcache_moderate",
]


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
                "latency_q25": percentile(latencies, 25),
                "latency_q75": percentile(latencies, 75),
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
            if no_cache and row["cache_method"] != "none"
            else math.nan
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


def configure_plots() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#CBD5E1",
            "grid.alpha": 0.45,
            "grid.linewidth": 0.7,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def scheduler_label(name: str) -> str:
    return SCHEDULER_LABELS.get(name, name.replace("_", " "))


def cache_label(name: str) -> str:
    if name in CACHE_LABELS:
        return CACHE_LABELS[name]
    return (
        name.replace("deepcache", "DeepCache")
        .replace("_i", " · interval ")
        .replace("_b", " · branch ")
        .replace("_s", " · steps ")
        .replace("_e", "–")
    )


def config_label(row: dict[str, Any]) -> str:
    return f"{scheduler_label(row['scheduler'])}\n{row['steps']} steps · {cache_label(row['cache'])}"


def compact_config_label(row: dict[str, Any]) -> str:
    short_schedulers = {"ddim": "DDIM", "dpm_solver_pp_2m": "DPM", "unipc": "UniPC"}
    short_caches = {"none": "off", "deepcache_moderate": "mod", "deepcache_aggressive": "agg"}
    cache = short_caches.get(row["cache"], row["cache"].replace("deepcache_", ""))
    return f"{short_schedulers.get(row['scheduler'], row['scheduler'])}-{row['steps']} / {cache}"


def save_figure(fig, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def plot_scheduler_curves(figure_dir: Path, summaries: list[dict[str, Any]]) -> None:
    no_cache = [row for row in summaries if row["cache_method"] == "none"]
    if not no_cache:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for scheduler in sorted({row["scheduler"] for row in no_cache}):
        points = sorted(
            (row for row in no_cache if row["scheduler"] == scheduler),
            key=lambda row: row["steps"],
        )
        x = [row["steps"] for row in points]
        y = np.array([row["latency_median"] for row in points])
        lower = y - np.array([row["latency_q25"] for row in points])
        upper = np.array([row["latency_q75"] for row in points]) - y
        color = SCHEDULER_COLORS.get(scheduler)
        ax.errorbar(
            x,
            y,
            yerr=np.vstack([lower, upper]),
            marker="o",
            markersize=6,
            linewidth=2,
            capsize=4,
            color=color,
            label=scheduler_label(scheduler),
        )
        for row in points:
            ax.annotate(f"{row['latency_median']:.2f}s", (row["steps"], row["latency_median"]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, color=color)
    ax.set(
        title="Scheduler cost (no cache)",
        xlabel="Inference steps",
        ylabel="Median latency (s/image)",
        xticks=sorted({row["steps"] for row in no_cache}),
    )
    ax.legend(title="Scheduler")
    fig.text(0.99, 0.01, "Error bars: interquartile range", ha="right", fontsize=8, color="#64748B")
    save_figure(fig, figure_dir / "scheduler_steps_latency.png")

    metrics = [
        ("clip_score", "CLIPScore ↑", "Higher is better"),
        ("fid", "FID ↓", "Lower is better"),
    ]
    available = [item for item in metrics if any(item[0] in row for row in no_cache)]
    if not available:
        return
    fig, axes = plt.subplots(1, len(available), figsize=(6.4 * len(available), 4.6), squeeze=False)
    for ax, (metric, ylabel, direction) in zip(axes[0], available):
        for scheduler in sorted({row["scheduler"] for row in no_cache}):
            points = sorted(
                (row for row in no_cache if row["scheduler"] == scheduler and metric in row),
                key=lambda row: row["steps"],
            )
            if not points:
                continue
            ax.plot(
                [row["steps"] for row in points],
                [row[metric] for row in points],
                marker="o",
                linewidth=2,
                color=SCHEDULER_COLORS.get(scheduler),
                label=scheduler_label(scheduler),
            )
        ax.set(title=f"{ylabel} vs. steps", xlabel="Inference steps", ylabel=ylabel)
        ax.text(0.98, 0.03, direction, transform=ax.transAxes, ha="right", fontsize=8, color="#64748B")
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Scheduler quality (no cache)", y=1.10, fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, figure_dir / "scheduler_steps_quality.png")
    if any(metric == "clip_score" for metric, _, _ in available):
        clip_fig, clip_ax = plt.subplots(figsize=(7.2, 4.8))
        for scheduler in sorted({row["scheduler"] for row in no_cache}):
            points = sorted((row for row in no_cache if row["scheduler"] == scheduler and "clip_score" in row), key=lambda row: row["steps"])
            if points:
                clip_ax.plot([row["steps"] for row in points], [row["clip_score"] for row in points], marker="o", linewidth=2, color=SCHEDULER_COLORS.get(scheduler), label=scheduler_label(scheduler))
        clip_ax.set(title="Scheduler text–image alignment (no cache)", xlabel="Inference steps", ylabel="CLIPScore (cosine) ↑")
        clip_ax.legend(title="Scheduler")
        save_figure(clip_fig, figure_dir / "scheduler_steps_clip.png")


def pareto_frontier(points: list[dict[str, Any]], metric: str, maximize: bool) -> list[dict[str, Any]]:
    frontier = []
    best = -math.inf if maximize else math.inf
    for row in sorted(points, key=lambda item: (item["latency_median"], -item[metric] if maximize else item[metric])):
        value = row[metric]
        if (maximize and value > best) or (not maximize and value < best):
            frontier.append(row)
            best = value
    return frontier


def plot_pareto(figure_dir: Path, summaries: list[dict[str, Any]], metric: str, filename: str, ylabel: str, maximize: bool) -> None:
    points = [row for row in summaries if metric in row and np.isfinite(row[metric]) and np.isfinite(row["latency_median"])]
    if metric == "lpips":
        points = [row for row in points if row["cache_method"] != "none"]
    if not points:
        return
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    schedulers = sorted({row["scheduler"] for row in points})
    caches = sorted({row["cache"] for row in points})
    for row in points:
        ax.scatter(
            row["latency_median"],
            row[metric],
            s=62 + row["steps"],
            color=SCHEDULER_COLORS.get(row["scheduler"], "#64748B"),
            marker=CACHE_MARKERS.get(row["cache"], "D"),
            edgecolor="white",
            linewidth=0.8,
            alpha=0.9,
            zorder=3,
        )
        annotation = str(row["steps"]) if row["cache"] in CACHE_LABELS else cache_label(row["cache"]).replace("DeepCache ", "")
        ax.annotate(annotation, (row["latency_median"], row[metric]), xytext=(5, 4), textcoords="offset points", fontsize=7, color="#334155")
    frontier = pareto_frontier(points, metric, maximize)
    if len(frontier) > 1:
        ax.plot(
            [row["latency_median"] for row in frontier],
            [row[metric] for row in frontier],
            color="#0F172A",
            linestyle="--",
            linewidth=1.6,
            alpha=0.75,
            zorder=2,
        )
    scheduler_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=SCHEDULER_COLORS.get(name, "#64748B"), markersize=8, label=scheduler_label(name))
        for name in schedulers
    ]
    cache_handles = [
        Line2D([0], [0], marker=CACHE_MARKERS.get(name, "D"), color="#475569", linestyle="none", markersize=7, label=cache_label(name))
        for name in caches
    ]
    frontier_handle = Line2D([0], [0], color="#0F172A", linestyle="--", label="Pareto frontier")
    first_legend = ax.legend(handles=scheduler_handles, title="Scheduler", loc="upper left")
    ax.add_artist(first_legend)
    ax.legend(handles=[*cache_handles, frontier_handle], title="Cache / frontier", loc="lower right", fontsize=8)
    ax.set(
        title=f"Speed–quality trade-off ({len(points)} evaluated configurations)",
        xlabel="Median latency (s/image) ↓",
        ylabel=ylabel,
    )
    fig.text(0.99, 0.01, "Point labels denote inference steps; marker area increases with steps", ha="right", fontsize=8, color="#64748B")
    save_figure(fig, figure_dir / filename)


def plot_speedup_heatmap(figure_dir: Path, summaries: list[dict[str, Any]], metric: str, filename: str, title: str) -> None:
    cached = [row for row in summaries if row["cache_method"] != "none" and np.isfinite(row.get(metric, math.nan))]
    if not cached:
        return
    caches = sorted({row["cache"] for row in cached})
    conditions = sorted({(row["scheduler"], row["steps"]) for row in cached})
    matrix = np.full((len(conditions), len(caches)), np.nan)
    for row in cached:
        matrix[conditions.index((row["scheduler"], row["steps"])), caches.index(row["cache"])] = row[metric]
    fig, ax = plt.subplots(figsize=(max(6.5, len(caches) * 2.6), max(4.8, len(conditions) * 0.43 + 1.5)))
    finite = matrix[np.isfinite(matrix)]
    image = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=float(finite.min()), vmax=float(finite.max()))
    ax.set_xticks(range(len(caches)), [cache_label(cache).replace("DeepCache ", "DC ") for cache in caches], rotation=20, ha="right")
    ax.set_yticks(range(len(conditions)), [f"{scheduler_label(scheduler)} · {steps} steps" for scheduler, steps in conditions])
    ax.set_title(title)
    ax.grid(False)
    midpoint = (float(finite.min()) + float(finite.max())) / 2
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]
            if np.isfinite(value):
                ax.text(column_index, row_index, f"{value:.2f}×", ha="center", va="center", color="white" if value < midpoint else "#0F172A", fontsize=9, fontweight="bold")
            else:
                ax.text(column_index, row_index, "—", ha="center", va="center", color="#94A3B8")
    fig.colorbar(image, ax=ax, label="Speedup ×", shrink=0.85)
    fig.tight_layout()
    save_figure(fig, figure_dir / filename)


def plot_combined_speedup(figure_dir: Path, summaries: list[dict[str, Any]]) -> None:
    points = [
        row
        for row in summaries
        if np.isfinite(row["theoretical_combined_speedup"]) and np.isfinite(row["total_speedup"])
    ]
    if not points:
        return
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    limit = max(max(row["theoretical_combined_speedup"] for row in points), max(row["total_speedup"] for row in points)) * 1.12
    ax.plot([0, limit], [0, limit], linestyle="--", color="#64748B", linewidth=1.4, label="Ideal multiplicative speedup")
    for row in points:
        ax.scatter(
            row["theoretical_combined_speedup"],
            row["total_speedup"],
            s=75,
            marker=CACHE_MARKERS.get(row["cache"], "D"),
            color=SCHEDULER_COLORS.get(row["scheduler"], "#64748B"),
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        ax.annotate(compact_config_label(row), (row["theoretical_combined_speedup"], row["total_speedup"]), xytext=(5, 4), textcoords="offset points", fontsize=7)
    ax.set(
        title="Combined speedup: actual vs. theoretical product",
        xlabel="Scheduler speedup × cache-local speedup",
        ylabel="Measured total speedup vs. DDIM-50",
        xlim=(0, limit),
        ylim=(0, limit),
    )
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left")
    save_figure(fig, figure_dir / "combined_speedup.png")


def plot_cache_hits(figure_dir: Path, run_dir: Path, summaries: list[dict[str, Any]]) -> None:
    config_info = {row["config_id"]: row for row in summaries if row["cache_method"] != "none"}
    hits = defaultdict(lambda: np.zeros(20, dtype=float))
    totals = defaultdict(lambda: np.zeros(20, dtype=float))
    for event in read_jsonl(run_dir / "cache_events.jsonl"):
        info = config_info.get(event["config_id"])
        if info is None:
            continue
        bin_index = min(max(int(event["timestep"] / 1000 * 20), 0), 19)
        scheduler = info["scheduler"]
        totals[scheduler][bin_index] += 1
        if event["event"] == "cache_hit":
            hits[scheduler][bin_index] += 1
    if not totals:
        return
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    centers = (np.arange(20) + 0.5) * 5
    for scheduler in sorted(totals):
        nonzero = totals[scheduler] > 0
        ax.plot(centers[nonzero], (hits[scheduler][nonzero] / totals[scheduler][nonzero]) * 100, marker="o", markersize=4, linewidth=2, color=SCHEDULER_COLORS.get(scheduler), label=scheduler_label(scheduler))
    ax.set(
        title="Where DeepCache reuses features",
        xlabel="Normalized timestep (%)",
        ylabel="Cache hit rate (%)",
        xlim=(0, 100),
        ylim=(-2, 102),
    )
    ax.legend(title="Scheduler")
    save_figure(fig, figure_dir / "cache_hit_timesteps.png")


def make_plots(run_dir: Path, summaries: list[dict[str, Any]]) -> None:
    configure_plots()
    figure_dir = run_dir / "reports" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    plot_scheduler_curves(figure_dir, summaries)
    plot_pareto(figure_dir, summaries, "clip_score", "speed_quality_pareto.png", "CLIPScore (cosine) ↑", True)
    plot_pareto(figure_dir, summaries, "fid", "speed_fid_pareto.png", "FID ↓", False)
    plot_pareto(figure_dir, summaries, "lpips", "speed_lpips_pareto.png", "LPIPS vs. same-trajectory reference ↓", False)
    plot_speedup_heatmap(figure_dir, summaries, "total_speedup", "speedup_heatmap.png", "Total speedup vs. DDIM-50 without cache")
    plot_speedup_heatmap(figure_dir, summaries, "cache_local_speedup", "cache_speedup_heatmap.png", "Cache-local speedup at fixed scheduler and steps")
    plot_combined_speedup(figure_dir, summaries)
    plot_cache_hits(figure_dir, run_dir, summaries)


def choose_grid_configs(summaries: list[dict[str, Any]], requested: list[str] | None) -> list[str]:
    available = {row["config_id"] for row in summaries}
    if requested:
        missing = set(requested) - available
        if missing:
            raise ValueError(f"Grid configurations have no completed generations: {sorted(missing)}")
        return list(dict.fromkeys(requested))
    selected = [config_id for config_id in PREFERRED_GRID_CONFIGS if config_id in available]
    for row in summaries:
        if len(selected) >= min(6, len(summaries)):
            break
        if row["config_id"] not in selected:
            selected.append(row["config_id"])
    return selected


def choose_grid_samples(
    indexed: dict[tuple[str, str, int], dict[str, Any]],
    config_ids: list[str],
    prompt_ids: list[str] | None,
    num_prompts: int,
    seed: int,
) -> list[tuple[str, int]]:
    common = None
    for config_id in config_ids:
        keys = {
            (prompt_id, sample_seed)
            for config, prompt_id, sample_seed in indexed
            if config == config_id and sample_seed == seed
        }
        common = keys if common is None else common & keys
    common = common or set()
    if prompt_ids:
        missing = set(prompt_ids) - {prompt_id for prompt_id, _ in common}
        if missing:
            raise ValueError(f"Prompts missing for seed {seed} in one or more grid configurations: {sorted(missing)}")
        return [(prompt_id, seed) for prompt_id in prompt_ids]
    ordered = sorted(common)
    if not ordered:
        raise ValueError(f"No common prompt/seed pairs for the grid at seed {seed}")
    if num_prompts < 1:
        raise ValueError("Grid prompt count must be positive")
    if len(ordered) <= num_prompts:
        return ordered
    indices = np.linspace(0, len(ordered) - 1, num_prompts, dtype=int)
    return [ordered[index] for index in dict.fromkeys(indices)]


def make_comparison_grid(
    run_dir: Path,
    summaries: list[dict[str, Any]],
    config_ids: list[str] | None = None,
    prompt_ids: list[str] | None = None,
    num_prompts: int = 6,
    seed: int = 0,
    image_size: int = 256,
) -> Path:
    configure_plots()
    records = [
        row
        for row in read_jsonl(run_dir / "metrics.jsonl")
        if row.get("status") == "ok" and row.get("repetition", 0) == 0 and row.get("image_path")
    ]
    indexed = {(row["config_id"], row["prompt_id"], row["seed"]): row for row in records}
    config_ids = choose_grid_configs(summaries, config_ids)
    samples = choose_grid_samples(indexed, config_ids, prompt_ids, num_prompts, seed)
    summary_by_id = {row["config_id"]: row for row in summaries}
    if image_size < 1:
        raise ValueError("Grid image size must be positive")
    n_rows, n_columns = len(config_ids), len(samples)
    cell_size = image_size / 220
    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(n_columns * cell_size + 2.1, n_rows * (cell_size + 0.32) + 0.85),
        squeeze=False,
        constrained_layout=True,
    )
    for row_index, config_id in enumerate(config_ids):
        for column_index, sample in enumerate(samples):
            ax = axes[row_index][column_index]
            record = indexed[(config_id, *sample)]
            with Image.open(run_dir / record["image_path"]) as image:
                ax.imshow(np.asarray(image.convert("RGB")))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_xlabel(f"Time: {record['latency_seconds']:.3f} s", fontsize=9, color="#334155", labelpad=5)
            if row_index == 0:
                prompt = textwrap.fill(record["prompt"], width=max(10, image_size // 18), max_lines=4, placeholder="…")
                ax.set_title(prompt, fontsize=9, fontweight="normal", pad=8)
            if column_index == 0:
                ax.set_ylabel(config_label(summary_by_id[config_id]), rotation=0, ha="right", va="center", fontsize=9, fontweight="bold", labelpad=12)
    fig.suptitle(f"Qualitative comparison · identical prompts and seed {seed}", fontsize=13, fontweight="bold")
    output = run_dir / "reports" / "figures" / "comparison_grid.png"
    save_figure(fig, output)
    return output


def analyze(
    run_dir: str | Path,
    grid_config_ids: list[str] | None = None,
    grid_prompt_ids: list[str] | None = None,
    grid_prompts: int = 6,
    grid_seed: int = 0,
    grid_image_size: int = 256,
) -> list[dict[str, Any]]:
    run_dir = Path(run_dir)
    summaries = summarize(run_dir)
    make_plots(run_dir, summaries)
    make_comparison_grid(
        run_dir,
        summaries,
        config_ids=grid_config_ids,
        prompt_ids=grid_prompt_ids,
        num_prompts=grid_prompts,
        seed=grid_seed,
        image_size=grid_image_size,
    )
    return summaries
