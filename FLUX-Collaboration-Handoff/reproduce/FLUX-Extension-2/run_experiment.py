"""Development-only damping sweep, with passive residual diagnostics."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import ext1
from predictor import make_predictor

HERE = Path(__file__).resolve().parent
read, write, sha = ext1.read, ext1.write, ext1.sha


def configuration(plan, method, sample):
    if method.startswith("damped04"):
        match = re.fullmatch(r"damped04-r([12])-l(025|050)", method)
        if not match:
            raise ValueError(method)
        order, level = match.groups()
        config = ext1.spec(plan, "tea04-r" + order, sample)
        config.update(method=method, strength=int(level) / 100)
    else:
        config = ext1.spec(plan, method, sample)
        config["strength"] = 1.0
    return config


def status(project, output, records, phase):
    counts = {m: sum(k[0] == m for k in records) for m in sorted({k[0] for k in records})}
    write(output / "progress.json", dict(phase=phase, completed=len(records), total=160, completed_by_method=counts,
                                        updated_at=datetime.now(timezone.utc).isoformat()))
    (project / "extension-2.status").write_text(phase + "\n", encoding="utf-8")


def reuse(project, output, plan, signature):
    records = {}
    for method in plan["reused_config_ids"]:
        for sample in plan["samples"]:
            config = configuration(plan, method, sample)
            row = ext1.valid_saved(output, method, sample, config, signature)
            if row is None:
                source = project / "extension-1/images" / method / sample["id"]
                row = read(source.with_suffix(".json"))
                ext1.check_trace(row, config)
                if row["prompt"] != sample["prompt"] or row["seed"] != sample["seed"] or sha(source.with_suffix(".png")) != row["image_sha256"]:
                    raise RuntimeError("Earlier reference file is inconsistent")
                destination = output / "images" / method / (sample["id"] + ".png")
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    if sha(destination) != row["image_sha256"]:
                        raise RuntimeError("Reused destination image is damaged")
                else:
                    try:
                        os.link(source.with_suffix(".png"), destination)
                    except OSError:
                        shutil.copy2(source.with_suffix(".png"), destination)
                row.update(signature=signature, method=method, strength=1.0,
                           timing_origin="reused-extension-1:" + row["timing_origin"], source=str(source))
                write(destination.with_suffix(".json"), row)
            records[method, sample["id"]] = row
    for method in plan["fresh_config_ids"]:
        for sample in plan["samples"]:
            row = ext1.valid_saved(output, method, sample, configuration(plan, method, sample), signature)
            if row is not None:
                records[method, sample["id"]] = row
    return records


def prepare_runner(project, model, plan):
    runner = ext1.Generator(project, model, plan)
    runner.Predictor = make_predictor(runner.replay_module.ResidualReplay)
    runner.strength = 1.

    def create(timesteps, full_indices, order):
        return runner.Predictor(timesteps, full_indices, order, runner.strength)

    runner.replay_module.ResidualReplay = create
    return runner


def validate(runner, project, output, plan, signature):
    path = output / "validation.json"
    checked = read(path) if path.exists() else {}
    if checked and checked.get("signature") != signature:
        raise RuntimeError("Validation belongs to different code")
    checked.setdefault("signature", signature)
    for prompt_id in plan["validation_prompt_ids"]:
        sample = next(s for s in plan["samples"] if s["id"] == prompt_id)
        for order, strength, original in [(2, 0., "tea04-r0"), (1, 1., "tea04-r1"), (2, 1., "tea04-r2")]:
            key = f"{prompt_id}-p{order}-lambda{strength}"
            png = output / "validation" / (key + ".png")
            reference = project / "extension-1/images" / original / (prompt_id + ".png")
            if key in checked:
                if not png.is_file() or sha(png) != checked[key]["sha256"] or not ext1.image_equal(png, reference):
                    raise RuntimeError("Saved validation image is inconsistent")
                continue
            config = ext1.spec(plan, "tea04-r" + str(order), sample)
            runner.strength = strength
            image, row = runner.generate(sample, config)
            png.parent.mkdir(exist_ok=True)
            image.save(png)
            if not ext1.image_equal(png, reference):
                raise RuntimeError(f"Damping endpoint does not reproduce the original: {key}")
            checked[key] = dict(pixel_equal=True, sha256=sha(png), full_step_indices=row["full_step_indices"])
            write(path, checked)
            print("VALIDATION_OK", key, flush=True)
    print("DAMPING_SMOKE_PASSED: lambda=0 matches reuse; lambda=1 matches original orders 1 and 2", flush=True)


def generate(runner, project, output, plan, records, signature):
    warmed = set()
    cohort = datetime.now(timezone.utc).isoformat()
    methods = plan["fresh_config_ids"]
    for index, sample in enumerate(plan["samples"]):
        rotated = methods[index % len(methods):] + methods[:index % len(methods)]
        for method in rotated:
            if (method, sample["id"]) in records:
                continue
            config = configuration(plan, method, sample)
            runner.strength = config["strength"]
            if method not in warmed:
                for i in range(plan["warmups"]):
                    runner.generate(dict(sample, seed=4242 + i), config)
                warmed.add(method)
            image, row = runner.generate(sample, config)
            row["strength"] = config["strength"]
            row = ext1.save_image(output, method, sample, image, row, signature, cohort)
            records[method, sample["id"]] = row
            status(project, output, records, "GENERATING")
            print(f"IMAGE_OK {len(records)}/160 {method}/{sample['id']} {row['seconds']:.3f}s", flush=True)
    if len(records) != 160:
        raise RuntimeError("Incomplete development sweep")


def export_and_score(project, output, plan, records):
    # Keep the evaluator's config-id prefix unchanged to reuse its verified pairing logic.
    ext1.export_metrics(output, plan, records)
    ext1.score(project, output, plan)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("/.autodl-model/data/black-forest-labs/FLUX.1-dev"))
    args = parser.parse_args()
    project = args.project.resolve()
    output = project / "extension-2"
    output.mkdir(exist_ok=True)
    plan = read(HERE / "plan.json")
    signature = sha(HERE / "SHA256SUMS")
    if (output / "plan.json").exists() and read(output / "plan.json") != plan:
        raise RuntimeError("Output directory contains a different plan")
    if read(project / "extension-1/progress.json")["phase"] != "SCORED":
        raise RuntimeError("The completed first extension is required")
    write(output / "plan.json", plan)
    ext1.preflight(project, output, args.model, plan, signature)
    records = reuse(project, output, plan, signature)
    status(project, output, records, "VALIDATING")
    runner = prepare_runner(project, args.model, plan)
    try:
        validate(runner, project, output, plan, signature)
        from diagnose import run_diagnostics
        status(project, output, records, "DIAGNOSING_PROBE")
        run_diagnostics(runner, project, output, dict(plan, diagnostic_prompt_ids=plan["diagnostic_prompt_ids"][:1]), signature)
        print("DIAGNOSTIC_PROBE_PASSED: oracle observations preserve the first case's formal images", flush=True)
        generate(runner, project, output, plan, records, signature)
        status(project, output, records, "DIAGNOSING")
        run_diagnostics(runner, project, output, plan, signature)
    finally:
        runner.close()
    status(project, output, records, "SCORING")
    export_and_score(project, output, plan, records)
    subprocess.run([sys.executable, str(HERE / "summarize.py"), str(output)], check=True)
    status(project, output, records, "SCORED")


if __name__ == "__main__":
    main()
