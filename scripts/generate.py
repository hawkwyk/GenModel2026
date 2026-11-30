import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_yaml, make_job
from src.prompts import read_jsonl
from src.runner import run_experiment


def parse_args():
    parser = argparse.ArgumentParser(description="Generate SD 1.5 images with a scheduler/cache configuration")
    parser.add_argument("--prompt", action="append", help="Prompt text; can be supplied more than once")
    parser.add_argument("--prompts", help="JSONL prompt manifest")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--scheduler", default="ddim", choices=["ddim", "dpm_solver_pp_2m", "unipc"])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--cache", default="none", choices=["none", "deepcache_moderate", "deepcache_aggressive"])
    parser.add_argument("--cache-interval", type=int)
    parser.add_argument("--cache-branch-id", type=int, choices=[0, 1])
    parser.add_argument("--cache-start-step", type=int)
    parser.add_argument("--cache-end-step", type=int)
    parser.add_argument("--model-config", default="configs/models/sd15.yaml")
    parser.add_argument("--output", default="outputs/single")
    parser.add_argument("--run-id")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--warmups", type=int, default=0)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--device")
    parser.add_argument("--dtype", choices=["float16", "float32", "bfloat16"])
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.prompt and not args.prompts:
        raise SystemExit("Supply --prompt or --prompts")
    if args.prompts:
        prompts = read_jsonl(ROOT / args.prompts)
    else:
        prompts = [
            {"prompt_id": f"manual_{index:06d}", "prompt": prompt, "seeds": args.seeds}
            for index, prompt in enumerate(args.prompt, 1)
        ]
    if args.seeds:
        for prompt in prompts:
            prompt["seeds"] = args.seeds
    if args.limit is not None:
        prompts = prompts[: args.limit]
    spec = {"scheduler": args.scheduler, "steps": args.steps, "cache": args.cache}
    if args.cache_interval is not None:
        spec["cache_interval"] = args.cache_interval
    if args.cache_branch_id is not None:
        spec["cache_branch_id"] = args.cache_branch_id
    if args.cache != "none":
        if args.cache_start_step is not None:
            spec["cache_start_step"] = args.cache_start_step
        if args.cache_end_step is not None:
            spec["cache_end_step"] = args.cache_end_step
    job = make_job(spec)
    output = Path(args.output)
    if args.run_id:
        output = output / args.run_id
    overrides = {key: value for key, value in {"device": args.device, "dtype": args.dtype}.items() if value}
    if args.local_files_only:
        overrides["local_files_only"] = True
    experiment = {
        "jobs": [job],
        "generation": {
            "warmups": args.warmups,
            "repetitions": args.repetitions,
            "resume": not args.no_resume,
        },
    }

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
        model_config_path=args.model_config,
        model_overrides=overrides,
        quiet=args.quiet,
        progress=progress,
    )
    print(f"Saved run to {output.resolve()}")


if __name__ == "__main__":
    main()
