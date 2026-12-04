"""Development results and exploratory mechanism diagnostics, kept separate."""
import csv
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median
import sys


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate_diagnostics(output, plan, analysis):
    groups = defaultdict(list)
    all_errors, trajectories = [], []
    files = sorted((output / "diagnostics").glob("*.json"))
    if len(files) != len(plan["diagnostic_prompt_ids"]) * 7:
        raise RuntimeError("Expected 3 teacher traces plus 18 method traces")
    for path in files:
        data = read(path)
        if not data["pixel_equal_formal"] or not data["oracle_never_updates_history"]:
            raise RuntimeError("Diagnostic integrity check failed")
        for row in data["errors"]:
            row = dict(row, prompt_id=data["prompt_id"], seed=data["seed"])
            all_errors.append(row)
            groups[row["prompt_id"], row["trajectory"], row["threshold"], row["order"]].append(row)
        for row in data["latent_trajectory"]:
            trajectories.append(dict(prompt_id=data["prompt_id"], trajectory=data["trajectory"], threshold=data["threshold"],
                                     order=data["order"], step_index=row["step_index"], latent_drift_nrmse=row["latent_drift_nrmse"]))
    fields = sorted(set().union(*(row.keys() for row in all_errors)))
    write_csv(analysis / "residual-errors.csv", [{key: row.get(key) for key in fields} for row in all_errors])
    write_csv(analysis / "latent-drift.csv", trajectories)
    summaries = []
    for (prompt_id, trajectory, threshold, order), selected in sorted(groups.items()):
        summaries.append(dict(prompt_id=prompt_id, trajectory=trajectory, threshold=threshold, order=order,
                              cached_steps=len(selected), mean_prediction_nrmse=mean(r["prediction_nrmse"] for r in selected),
                              mean_reuse_nrmse=mean(r["reuse_nrmse"] for r in selected),
                              prediction_better_steps=sum(r["prediction_nrmse"] < r["reuse_nrmse"] - 1e-9 for r in selected),
                              mean_correction_over_true_rms=mean(r["correction_over_true_rms"] for r in selected),
                              mean_prediction_cosine=mean(r["prediction_cosine"] for r in selected),
                              mean_lagrange_amplification=mean(r["lagrange_amplification"] for r in selected)))
    write_csv(analysis / "diagnostics-summary.csv", summaries)
    return summaries


def main(output):
    plan = read(output / "plan.json")
    methods = plan["fresh_config_ids"] + plan["reused_config_ids"]
    index, per_image = {}, []
    expected = {(s["id"], s["seed"]) for s in plan["samples"]}
    for method in methods:
        directory = output / "evaluation/quality" / ("flux_ext1__" + method)
        clip = lines(directory / "clip_scores.jsonl")
        if len(clip) != 20 or {(r["prompt_id"], r["seed"]) for r in clip} != expected:
            raise RuntimeError("CLIP prompt/seed coverage differs from the plan")
        clip = {r["prompt_id"]: r["clip_score"] for r in clip}
        if method == "baseline28":
            lpips = {s["id"]: dict(lpips=0., ssim=1.) for s in plan["samples"]}
        else:
            scored = lines(directory / "lpips_scores__flux_ext1__baseline28.jsonl")
            if len(scored) != 20 or {(r["prompt_id"], r["seed"]) for r in scored} != expected:
                raise RuntimeError("LPIPS pairing differs from the plan")
            lpips = {r["prompt_id"]: r for r in scored}
        for sample in plan["samples"]:
            record = read(output / "images" / method / (sample["id"] + ".json"))
            row = dict(method=method, prompt_id=sample["id"], seed=sample["seed"], full_steps=record["full_steps"],
                       seconds=record["seconds"], lpips=lpips[sample["id"]]["lpips"], ssim=lpips[sample["id"]]["ssim"],
                       clip_score=clip[sample["id"]], strength=record["strength"], timing_origin=record["timing_origin"])
            index[method, sample["id"]] = row
            per_image.append(row)
    summary = []
    for method in methods:
        selected = [r for r in per_image if r["method"] == method]
        summary.append(dict(method=method, count=len(selected), mean_lpips=mean(r["lpips"] for r in selected),
                            mean_clip_score=mean(r["clip_score"] for r in selected), mean_ssim=mean(r["ssim"] for r in selected),
                            median_seconds=median(r["seconds"] for r in selected), mean_full_steps=mean(r["full_steps"] for r in selected),
                            reused_earlier_timing=method in plan["reused_config_ids"]))
    comparisons, cases = [], []
    for method in plan["fresh_config_ids"]:
        for reference in ("tea04-r0", "tea04-r" + method.split("-r")[1][0]):
            selected = []
            for sample in plan["samples"]:
                a, b = index[method, sample["id"]], index[reference, sample["id"]]
                if a["full_steps"] != b["full_steps"]:
                    raise RuntimeError("Unequal complete-computation budget")
                delta = a["lpips"] - b["lpips"]
                selected.append(delta)
                cases.append(dict(candidate=method, reference=reference, prompt_id=sample["id"], seed=sample["seed"], delta_lpips=delta,
                                  candidate_lpips=a["lpips"], reference_lpips=b["lpips"]))
            comparisons.append(dict(candidate=method, reference=reference, mean_delta_lpips=mean(selected), median_delta_lpips=median(selected),
                                    improved=sum(d < -1e-6 for d in selected), worsened=sum(d > 1e-6 for d in selected),
                                    ties=sum(abs(d) <= 1e-6 for d in selected), count=len(selected)))
    by_method = {r["method"]: r for r in summary}
    winner = min(plan["fresh_config_ids"], key=lambda m: (by_method[m]["mean_lpips"], m))
    selection = dict(selected_damped_method=winner, selection_rule="Minimum mean LPIPS on the 20 existing development prompts; lexical tie break",
                     development_mean_lpips=by_method[winner]["mean_lpips"], reuse_mean_lpips=by_method["tea04-r0"]["mean_lpips"],
                     beats_reuse_on_development_mean=by_method[winner]["mean_lpips"] < by_method["tea04-r0"]["mean_lpips"],
                     holdout_not_run=True, development_selection_is_not_an_unbiased_test=True)
    analysis = output / "analysis"
    analysis.mkdir(exist_ok=True)
    write_csv(analysis / "summary.csv", summary)
    write_csv(analysis / "per-image.csv", per_image)
    write_csv(analysis / "paired-comparisons.csv", comparisons)
    write_csv(analysis / "paired-cases.csv", cases)
    diagnostics = aggregate_diagnostics(output, plan, analysis)
    report = dict(summary=summary, comparisons=comparisons, selection=selection, diagnostics=diagnostics, notes=[
        "Damping shrinks the entire first/second-order correction in FP32 before casting to BF16.",
        "All formal methods use the same recorded TeaCache-0.4 complete-forward positions and true-residual histories.",
        "Lambda=0 and lambda=1 endpoints must exactly reproduce the earlier images on three validation prompts.",
        "Formal speed measurements contain no oracle forwards or residual error calculations.",
        "Diagnostic images must exactly match their already completed formal counterparts; all oracle forwards are counted separately.",
        "Teacher trajectories only add residuals to history at the registered refresh positions, although all teacher steps are complete forwards.",
        "Own-trajectory oracle residuals never update prediction history, counters or residual caches.",
        "Residual error is measured before final normalization/projection, in the same hidden representation cached by TeaCache.",
        "Diagnostic prompts were selected after viewing earlier results: count-02 (0.4 improvement), count-03 (0.4 failure), rel-01 (0.8 failure). They are exploratory cases.",
        "Teacher/own differences and latent drift help characterize feedback; they are not a complete causal decomposition of final image error.",
        "All 20 prompts are development data. A selected damping strength must be frozen before testing new prompts/seeds.",
        "Baseline and undamped comparisons reuse earlier timings; no claim about millisecond speed differences across batches.",
    ])
    (analysis / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (analysis / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print("DEVELOPMENT_SELECTION", json.dumps(selection), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
