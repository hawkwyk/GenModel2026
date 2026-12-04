"""Paired, descriptive summaries. The original 20 prompts are development data."""
import csv
import json
from pathlib import Path
from statistics import mean, median
import sys


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_csv(path, data):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def main(output):
    plan = read(output / "plan.json")
    methods = plan["fresh_config_ids"] + plan["reused_config_ids"]
    baseline = "flux_ext1__baseline28"
    per_image, index = [], {}
    for method in methods:
        directory = output / "evaluation/quality" / ("flux_ext1__" + method)
        clip = {r["prompt_id"]: r for r in rows(directory / "clip_scores.jsonl")}
        lpips = {} if method == "baseline28" else {r["prompt_id"]: r for r in rows(directory / ("lpips_scores__" + baseline + ".jsonl"))}
        expected = {s["id"] for s in plan["samples"]}
        if set(clip) != expected or (method != "baseline28" and set(lpips) != expected):
            raise RuntimeError("Evaluation does not contain exactly the registered prompt set")
        for sample in plan["samples"]:
            record = read(output / "images" / method / (sample["id"] + ".json"))
            score = lpips.get(sample["id"], dict(lpips=0., ssim=1., psnr=None))
            if clip[sample["id"]]["seed"] != sample["seed"] or (sample["id"] in lpips and lpips[sample["id"]]["seed"] != sample["seed"]):
                raise RuntimeError("Quality record has an unexpected seed")
            row = dict(method=method, prompt_id=sample["id"], category=sample["id"].split("-")[0], seed=sample["seed"],
                       seconds=record["seconds"], full_steps=record["full_steps"], inference_steps=record["inference_steps"],
                       peak_allocated_gib=record["peak_allocated_gib"], clip_score=clip[sample["id"]]["clip_score"],
                       lpips=score["lpips"], ssim=score["ssim"], psnr=score["psnr"], timing_origin=record["timing_origin"])
            per_image.append(row)
            index[method, sample["id"]] = row
    summary = []
    for method in methods:
        selected = [r for r in per_image if r["method"] == method]
        summary.append(dict(method=method, count=len(selected), median_seconds=median(r["seconds"] for r in selected),
                            median_paired_speedup=median(index["baseline28", r["prompt_id"]]["seconds"] / r["seconds"] for r in selected),
                            mean_full_steps=mean(r["full_steps"] for r in selected), mean_lpips=mean(r["lpips"] for r in selected),
                            mean_clip_score=mean(r["clip_score"] for r in selected), mean_ssim=mean(r["ssim"] for r in selected),
                            mean_psnr=None if method == "baseline28" else mean(r["psnr"] for r in selected),
                            max_peak_allocated_gib=max(r["peak_allocated_gib"] for r in selected),
                            reused_earlier_timing=method in plan["reused_config_ids"]))
    pairs = [("tea04-r0", "euler04"), ("tea08-r0", "euler08"),
             ("tea04-r1", "tea04-r0"), ("tea04-r2", "tea04-r0"), ("tea04-r2", "tea04-r1"),
             ("tea08-r1", "tea08-r0"), ("tea08-r2", "tea08-r0"), ("tea08-r2", "tea08-r1"),
             ("uniform04-r1", "uniform04-r0"), ("uniform04-r2", "uniform04-r0"),
             ("uniform04-r2", "uniform04-r1"), ("uniform04-r0", "tea04-r0"),
             ("uniform04-r1", "tea04-r1"), ("uniform04-r2", "tea04-r2")]
    comparisons = []
    case_rows = []
    for candidate, reference in pairs:
        changes = []
        for sample in plan["samples"]:
            a, b = index[candidate, sample["id"]], index[reference, sample["id"]]
            if a["full_steps"] != b["full_steps"]:
                raise RuntimeError("An equal-budget comparison has unequal full-computation counts")
            change = a["lpips"] - b["lpips"]
            changes.append(change)
            case_rows.append(dict(candidate=candidate, reference=reference, prompt_id=sample["id"],
                                  lpips_candidate=a["lpips"], lpips_reference=b["lpips"], delta_lpips=change,
                                  delta_seconds=a["seconds"] - b["seconds"], full_steps=a["full_steps"]))
        comparisons.append(dict(candidate=candidate, reference=reference, pairs=len(changes), mean_delta_lpips=mean(changes),
                                median_delta_lpips=median(changes), improved=sum(x < -1e-6 for x in changes),
                                worsened=sum(x > 1e-6 for x in changes), ties=sum(abs(x) <= 1e-6 for x in changes),
                                lower_delta_is_better=True,
                                timing_uses_earlier_batch=candidate in plan["reused_config_ids"] or reference in plan["reused_config_ids"]))
    analysis = output / "analysis"
    analysis.mkdir(exist_ok=True)
    write_csv(analysis / "summary.csv", summary)
    write_csv(analysis / "per-image.csv", per_image)
    write_csv(analysis / "paired-comparisons.csv", comparisons)
    write_csv(analysis / "paired-cases.csv", case_rows)
    report = dict(summary=summary, comparisons=comparisons, notes=[
        "All fidelity metrics refer to the same 28-step no-cache image for each prompt and seed.",
        "Euler04 uses each prompt's TeaCache-0.4 full-call count as its entire sampler step count; Euler08 does the same for 0.8.",
        "Equal full transformer calls do not imply equal wall-clock time: cached runs still execute all 28 cheap partial steps.",
        "Uniform means evenly spaced inference-step indices, not evenly spaced FlowMatch timesteps.",
        "Tea04-r1/r2 reuse earlier images and timings; timing comparisons involving them are descriptive across batches.",
        "Fresh methods rotate order across prompts after two warmups each; one timed observation per image is insufficient for millisecond claims.",
        "These are the original 20 development prompts, one seed each; no held-out generalization or universal quality claim.",
        "LPIPS measures deviation from a reference, not aesthetic quality; CLIPScore is raw cosine similarity.",
        "No oracle residuals are used; extrapolation history only records actual complete forwards on each method's own trajectory.",
    ])
    (analysis / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
