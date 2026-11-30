import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis import analyze


def main():
    parser = argparse.ArgumentParser(description="Summarize latency, speedup, quality and cache behavior")
    parser.add_argument("run_dir")
    args = parser.parse_args()
    summaries = analyze(args.run_dir)
    print(f"Summarized {len(summaries)} configurations in {Path(args.run_dir).resolve()}")


if __name__ == "__main__":
    main()
