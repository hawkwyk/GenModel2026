import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_experiment, resolve_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run generation, quality evaluation, analysis and visualization in one reproducible pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python scripts/run_pipeline.py --config configs/experiments/e3_sd15_combination.yaml --limit 500 --seeds 0\n"
            "  python scripts/run_pipeline.py --config configs/experiments/e3_sd15_combination.yaml --stages evaluate analyze\n"
            "  python scripts/run_pipeline.py --config configs/experiments/e0_smoke.yaml --dry-run"
        ),
    )
    parser.add_argument("--config", required=True, help="Experiment YAML")
    parser.add_argument("--stages", nargs="+", choices=["generate", "evaluate", "analyze"], default=["generate", "evaluate", "analyze"])
    parser.add_argument("--metrics", nargs="+", choices=["fid", "clip", "lpips"], default=["fid", "clip", "lpips"])
    parser.add_argument("--prompts")
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--run-id")
    parser.add_argument("--config-id", action="append", help="Generate/evaluate only this matrix entry; repeat as needed")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--warmups", type=int)
    parser.add_argument("--repetitions", type=int)
    parser.add_argument("--device")
    parser.add_argument("--dtype", choices=["float16", "float32", "bfloat16"])
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--real-dir", default="data/val2017")
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--lpips-net", choices=["alex", "vgg", "squeeze"], default="alex")
    parser.add_argument("--fid-batch-size", type=int, default=32)
    parser.add_argument("--clip-batch-size", type=int, default=32)
    parser.add_argument("--lpips-batch-size", type=int, default=8)
    parser.add_argument("--recompute-quality", action="store_true", help="Recompute quality even when a complete summary exists")
    parser.add_argument("--grid-config-id", action="append", help="Configuration row in the image grid; repeat as needed")
    parser.add_argument("--grid-prompt-id", action="append", help="Prompt column in the image grid; repeat as needed")
    parser.add_argument("--grid-prompts", type=int, default=6)
    parser.add_argument("--grid-seed", type=int, default=0)
    parser.add_argument("--grid-image-size", type=int, default=256)
    parser.add_argument("--dry-run", action="store_true", help="Print all commands without running them")
    return parser.parse_args()


def run_command(command: list[str], dry_run: bool) -> None:
    print(f"\n$ {shlex.join(command)}", flush=True)
    if not dry_run:
        subprocess.run(command, cwd=ROOT, check=True)


def read_metrics(run_dir: Path) -> list[dict]:
    path = run_dir / "metrics.jsonl"
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def quality_is_current(run_dir: Path, config_id: str, metric: str, count: int, reference: str | None = None) -> bool:
    suffix = f"__{reference}" if reference else ""
    path = run_dir / "quality" / config_id / f"{metric}{suffix}.json"
    if not path.exists():
        return False
    try:
        with path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return False
    measured_count = summary.get("generated_count") if metric == "fid" else summary.get("count")
    if measured_count != count:
        return False
    return metric != "lpips" or summary.get("reference_config_id") == reference


def selected_jobs(args, experiment: dict) -> list[dict]:
    jobs = experiment["jobs"]
    if not args.config_id:
        return jobs
    requested = set(args.config_id)
    selected = [job for job in jobs if job["config_id"] in requested]
    missing = requested - {job["config_id"] for job in selected}
    if missing:
        raise SystemExit(f"Unknown config_id values: {sorted(missing)}")
    return selected


def generation_command(args, config_path: Path) -> list[str]:
    command = [sys.executable, str(ROOT / "scripts" / "run_matrix.py"), "--config", str(config_path), "--output", str(resolve_path(args.output))]
    for name in ("run_id", "prompts", "limit", "warmups", "repetitions", "device", "dtype"):
        value = getattr(args, name)
        if value is not None:
            command.extend([f"--{name.replace('_', '-')}", str(value)])
    for config_id in args.config_id or []:
        command.extend(["--config-id", config_id])
    if args.seeds:
        command.extend(["--seeds", *map(str, args.seeds)])
    for flag in ("local_files_only", "no_resume", "quiet"):
        if getattr(args, flag):
            command.append(f"--{flag.replace('_', '-')}")
    return command


def evaluation_commands(args, run_dir: Path, jobs: list[dict], all_jobs: list[dict]) -> list[list[str]]:
    records = [row for row in read_metrics(run_dir) if row.get("status") == "ok" and row.get("repetition", 0) == 0]
    records_by_config = {}
    for row in records:
        records_by_config.setdefault(row["config_id"], []).append(row)
    references = {}
    for job in jobs:
        if job["cache"]["method"] == "none":
            continue
        candidates = [
            candidate["config_id"]
            for candidate in all_jobs
            if candidate["scheduler_name"] == job["scheduler_name"]
            and candidate["steps"] == job["steps"]
            and candidate["cache"]["method"] == "none"
        ]
        if len(candidates) != 1:
            raise ValueError(f"Cannot infer a unique no-cache reference for {job['config_id']}: {candidates}")
        references[job["config_id"]] = candidates[0]
    commands = []
    for job in jobs:
        config_id = job["config_id"]
        if not args.dry_run and config_id not in records_by_config:
            raise ValueError(f"No completed repetition-0 generations for {config_id} in {run_dir}")
        count = len(records_by_config.get(config_id, []))
        for metric in args.metrics:
            if metric == "lpips" and job["cache"]["method"] == "none":
                continue
            reference = references.get(config_id)
            if not args.dry_run and metric == "lpips" and reference not in records_by_config:
                raise ValueError(f"Generate the no-cache reference {reference} before evaluating {config_id}")
            if not args.dry_run and not args.recompute_quality and quality_is_current(run_dir, config_id, metric, count, reference):
                print(f"Quality is up to date, skipping: {config_id} / {metric}", flush=True)
                continue
            command = [sys.executable, str(ROOT / "scripts" / f"evaluate_{metric}.py"), str(run_dir), "--config-id", config_id]
            if args.device:
                command.extend(["--device", args.device])
            if metric == "fid":
                command.extend(["--real-dir", str(resolve_path(args.real_dir)), "--batch-size", str(args.fid_batch_size)])
            elif metric == "clip":
                command.extend(["--model", args.clip_model, "--batch-size", str(args.clip_batch_size)])
                if args.local_files_only:
                    command.append("--local-files-only")
            else:
                command.extend(["--reference", reference, "--net", args.lpips_net, "--batch-size", str(args.lpips_batch_size)])
            commands.append(command)
    return commands


def analysis_command(args, run_dir: Path) -> list[str]:
    command = [
        sys.executable,
        str(ROOT / "scripts" / "analyze_results.py"),
        str(run_dir),
        "--grid-prompts",
        str(args.grid_prompts),
        "--grid-seed",
        str(args.grid_seed),
        "--grid-image-size",
        str(args.grid_image_size),
    ]
    for config_id in args.grid_config_id or []:
        command.extend(["--grid-config-id", config_id])
    for prompt_id in args.grid_prompt_id or []:
        command.extend(["--grid-prompt-id", prompt_id])
    return command


def main():
    args = parse_args()
    config_path = resolve_path(args.config)
    experiment = load_experiment(config_path)
    jobs = selected_jobs(args, experiment)
    run_id = args.run_id or experiment.get("name", config_path.stem)
    run_dir = resolve_path(args.output) / run_id
    if "generate" in args.stages:
        run_command(generation_command(args, config_path), args.dry_run)
    if "evaluate" in args.stages:
        for command in evaluation_commands(args, run_dir, jobs, experiment["jobs"]):
            run_command(command, args.dry_run)
    if "analyze" in args.stages:
        run_command(analysis_command(args, run_dir), args.dry_run)
    print(f"\nPipeline finished: {run_dir}")


if __name__ == "__main__":
    main()
