"""Aggregate paired metrics without changing the upstream scoring definitions."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path


BASELINE = "flowmatch_euler__steps-28__none"


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def index_rows(rows):
    result = {(row["prompt_id"], row["seed"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate prompt/seed pair")
    return result


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    metrics = [row for row in read_rows(args.run / "metrics.jsonl") if row["status"] == "ok"]
    grouped = {}
    for row in metrics:
        grouped.setdefault(row["config_id"], []).append(row)
    ids = [BASELINE] + [f"flowmatch_euler__steps-28__teacache-replay-{order}" for order in range(3)]
    if set(grouped) != set(ids):
        raise ValueError("Expected exactly baseline and orders 0/1/2")
    keys = set(index_rows(grouped[BASELINE]))
    if len(keys) != 20:
        raise ValueError("Expected 20 prompt/seed pairs")
    clips = {}
    distances = {}
    records = {}
    summaries = []
    for config_id in ids:
        rows = grouped[config_id]
        records[config_id] = index_rows(rows)
        clips[config_id] = index_rows(read_rows(args.run / "quality" / config_id / "clip_scores.jsonl"))
        if set(records[config_id]) != keys or set(clips[config_id]) != keys:
            raise ValueError("CLIP or image pairs do not match")
        if config_id != BASELINE:
            distances[config_id] = index_rows(read_rows(
                args.run / "quality" / config_id / f"lpips_scores__{BASELINE}.jsonl"
            ))
            if set(distances[config_id]) != keys:
                raise ValueError("LPIPS pairs do not match")
            if any(row["reference_config_id"] != BASELINE for row in distances[config_id].values()):
                raise ValueError("Unexpected LPIPS reference")
        lpips_values = [row["lpips"] for row in distances.get(config_id, {}).values()]
        clip_values = [row["clip_score"] for row in clips[config_id].values()]
        if not all(math.isfinite(value) for value in [*lpips_values, *clip_values]):
            raise ValueError("Non-finite quality score")
        summaries.append({
            "method": "baseline_historical" if config_id == BASELINE else config_id.rsplit("-", 1)[-1] + "_order",
            "config_id": config_id,
            "count": len(rows),
            "median_seconds": statistics.median(row["latency_seconds"] for row in rows),
            "mean_full_steps": statistics.mean(row["full_transformer_calls"] for row in rows),
            "mean_clip_cosine": statistics.mean(clip_values),
            "mean_lpips": statistics.mean(lpips_values) if lpips_values else 0.0,
            "max_vram_gib": max(row["peak_vram_bytes"] for row in rows) / 2**30,
            "timing_origin": "teammate_historical" if config_id == BASELINE else "current_formal_run",
        })
    paired = []
    for key in sorted(keys):
        row = {"prompt_id": key[0], "seed": key[1], "category": key[0].split("-")[0]}
        row["prompt"] = records[BASELINE][key]["prompt"]
        row["baseline_clip"] = clips[BASELINE][key]["clip_score"]
        full_counts = []
        for order, config_id in enumerate(ids[1:]):
            record = records[config_id][key]
            full_counts.append(record["full_transformer_calls"])
            row[f"lpips_order{order}"] = distances[config_id][key]["lpips"]
            row[f"clip_order{order}"] = clips[config_id][key]["clip_score"]
            row[f"seconds_order{order}"] = record["latency_seconds"]
        if len(set(full_counts)) != 1:
            raise ValueError("Full computation counts differ: " + key[0])
        row["full_steps"] = full_counts[0]
        row["lpips_improvement_1_vs_0"] = row["lpips_order0"] - row["lpips_order1"]
        row["lpips_improvement_2_vs_0"] = row["lpips_order0"] - row["lpips_order2"]
        row["lpips_improvement_2_vs_1"] = row["lpips_order1"] - row["lpips_order2"]
        paired.append(row)
    comparisons = {}
    for name in ["1_vs_0", "2_vs_0", "2_vs_1"]:
        values = [row["lpips_improvement_" + name] for row in paired]
        comparisons[name] = {
            "mean_lpips_reduction": statistics.mean(values),
            "improved": sum(value > 0 for value in values),
            "worsened": sum(value < 0 for value in values),
            "unchanged": sum(value == 0 for value in values),
            "count": len(values),
        }
    reference = Path(__file__).parent / "reference"
    reference_clip = index_rows(read_rows(reference / "baseline-clip-scores.jsonl"))
    reference_lpips = index_rows(read_rows(reference / "teacache04-lpips-scores.jsonl"))
    if set(reference_clip) != keys or set(reference_lpips) != keys:
        raise ValueError("Historical reference pair mismatch")
    check = {
        "baseline_clip_max_abs_difference": max(
            abs(clips[BASELINE][key]["clip_score"] - reference_clip[key]["clip_score"]) for key in keys
        ),
        "order0_lpips_max_abs_difference": max(
            abs(distances[ids[1]][key]["lpips"] - reference_lpips[key]["lpips"]) for key in keys
        ),
        "note": "Compare identical images to the teammate's recorded metrics; inspect differences above 0.001.",
    }
    categories = []
    for category in sorted({row["category"] for row in paired}):
        rows = [row for row in paired if row["category"] == category]
        categories.append({
            "category": category, "count": len(rows),
            **{f"mean_lpips_order{order}": statistics.mean(row[f"lpips_order{order}"] for row in rows) for order in range(3)},
            "mean_reduction_2_vs_0": statistics.mean(row["lpips_improvement_2_vs_0"] for row in rows),
            "order2_improved_vs_order0": sum(row["lpips_improvement_2_vs_0"] > 0 for row in rows),
        })
    ranked = sorted(paired, key=lambda row: row["lpips_improvement_2_vs_0"], reverse=True)
    report = {
        "summaries": summaries, "comparisons": comparisons,
        "historical_metric_check": check,
        "cases": {"largest_delta_2_vs_0": ranked[0], "smallest_delta_2_vs_0": ranked[-1]},
        "notes": [
            "Positive LPIPS reduction means closer to the no-cache reference.",
            "Baseline timing is historical; comparisons among orders 0/1/2 use this run.",
            "CLIP is raw cosine; LPIPS uses AlexNet and original 1024x1024 images.",
            "Twenty development prompts, one seed; this is not a population-level quality claim.",
        ],
    }
    write_csv(output / "summary.csv", summaries)
    write_csv(output / "per-image.csv", paired)
    write_csv(output / "category-summary.csv", categories)
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in summaries:
        print(f"{row['method']}: median={row['median_seconds']:.4f}s, CLIP={row['mean_clip_cosine']:.6f}, LPIPS={row['mean_lpips']:.6f}")
    print(json.dumps(comparisons, indent=2))
    print("HISTORICAL_METRIC_CHECK", json.dumps(check))
    print("QUALITY_SUMMARY_READY", flush=True)


if __name__ == "__main__":
    main()
