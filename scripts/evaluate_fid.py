import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from src.evaluation_common import quality_paths, save_summary, select_records
from src.fid_utils import compute_cleanfid


def parse_args():
    parser = argparse.ArgumentParser(description="Compute CleanFID between one generated configuration and COCO images")
    parser.add_argument("run_dir")
    parser.add_argument("--config-id")
    parser.add_argument("--real-dir", default="data/val2017")
    parser.add_argument("--mode", choices=["clean", "legacy_tensorflow", "legacy_pytorch"], default="clean")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    run_dir, config_id, records = select_records(args.run_dir, args.config_id)
    generated_files = [str((run_dir / row["image_path"]).resolve()) for row in records]
    real_dir = Path(args.real_dir)
    if not real_dir.is_absolute():
        real_dir = ROOT / real_dir
    value, real_count = compute_cleanfid(
        generated_files=generated_files,
        real_dir=real_dir,
        cache_dir=run_dir / "quality" / "reference_stats",
        mode=args.mode,
        batch_size=args.batch_size,
        device=args.device,
    )
    summary = {
        "config_id": config_id,
        "metric": "fid",
        "implementation": "clean-fid",
        "mode": args.mode,
        "value": float(value),
        "generated_count": len(records),
        "real_count": real_count,
        "real_dir": str(real_dir),
        "note": "FID-5K is not directly comparable with FID-30K",
    }
    summary_path, scores_path = quality_paths(run_dir, config_id, "fid")
    save_summary(summary_path, summary, [], scores_path)


if __name__ == "__main__":
    main()
