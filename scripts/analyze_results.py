import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis import analyze


def main():
    parser = argparse.ArgumentParser(description="Summarize latency, speedup, quality and cache behavior")
    parser.add_argument("run_dir")
    parser.add_argument("--grid-config-id", action="append", help="Configuration row to show; repeat to select several")
    parser.add_argument("--grid-prompt-id", action="append", help="Prompt column to show; repeat to select several")
    parser.add_argument("--grid-prompts", type=int, default=6, help="Number of automatically selected prompt columns")
    parser.add_argument("--grid-seed", type=int, default=0)
    parser.add_argument("--grid-image-size", type=int, default=256, help="Approximate displayed image size in pixels")
    args = parser.parse_args()
    summaries = analyze(
        args.run_dir,
        grid_config_ids=args.grid_config_id,
        grid_prompt_ids=args.grid_prompt_id,
        grid_prompts=args.grid_prompts,
        grid_seed=args.grid_seed,
        grid_image_size=args.grid_image_size,
    )
    print(f"Summarized {len(summaries)} configurations in {Path(args.run_dir).resolve()}")


if __name__ == "__main__":
    main()
