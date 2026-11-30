import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_experiment
from src.prompts import read_jsonl
from src.runner import run_experiment


def parse_args():
    parser = argparse.ArgumentParser(description="Run a reproducible SD 1.5 experiment matrix")
    parser.add_argument("--config", required=True)
    parser.add_argument("--prompts")
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--run-id")
    parser.add_argument("--config-id", action="append", help="Run only the selected matrix entry")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--warmups", type=int)
    parser.add_argument("--repetitions", type=int)
    parser.add_argument("--device")
    parser.add_argument("--dtype", choices=["float16", "float32", "bfloat16"])
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    experiment = load_experiment(args.config)
    if args.config_id:
        selected = set(args.config_id)
        experiment["jobs"] = [job for job in experiment["jobs"] if job["config_id"] in selected]
        missing = selected - {job["config_id"] for job in experiment["jobs"]}
        if missing:
            raise SystemExit(f"Unknown config_id values: {sorted(missing)}")
    prompt_path = args.prompts or experiment["prompts"]
    prompts = read_jsonl(ROOT / prompt_path)
    if args.limit is not None:
        prompts = prompts[: args.limit]
    if args.seeds:
        for prompt in prompts:
            prompt["seeds"] = args.seeds
    generation = experiment.setdefault("generation", {})
    for key in ("warmups", "repetitions"):
        value = getattr(args, key)
        if value is not None:
            generation[key] = value
    if args.no_resume:
        generation["resume"] = False
    run_id = args.run_id or experiment.get("name", Path(args.config).stem)
    output = Path(args.output) / run_id
    overrides = {key: value for key, value in {"device": args.device, "dtype": args.dtype}.items() if value}
    if args.local_files_only:
        overrides["local_files_only"] = True

    def progress(metric, current, total):
        print(
            f"[{current}/{total}] {metric['config_id']} {metric['prompt_id']} "
            f"seed={metric['seed']} {metric['latency_seconds']:.3f}s "
            f"full={metric['full_unet_calls']} cache={metric['cache_hits']}",
            flush=True,
        )

    run_experiment(
        experiment,
        prompts,
        output,
        model_overrides=overrides,
        quiet=args.quiet,
        progress=progress,
    )
    print(f"Saved run to {output.resolve()}")


if __name__ == "__main__":
    main()
