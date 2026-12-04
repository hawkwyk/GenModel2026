import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lpips
import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm

from src.evaluation_common import quality_paths, save_summary, select_records
from src.instrumentation import read_jsonl


def parse_args():
    parser = argparse.ArgumentParser(description="Compare cached images with same-trajectory no-cache references")
    parser.add_argument("run_dir")
    parser.add_argument("--config-id")
    parser.add_argument("--reference", help="No-cache config_id; inferred from scheduler and steps by default")
    parser.add_argument("--net", choices=["alex", "vgg", "squeeze"], default="alex")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_image(path: Path):
    image = Image.open(path).convert("RGB")
    array = np.asarray(image, dtype=np.uint8)
    tensor = torch.from_numpy(array.copy()).permute(2, 0, 1).float() / 127.5 - 1
    return array, tensor


@torch.no_grad()
def main():
    args = parse_args()
    run_dir, config_id, records = select_records(args.run_dir, args.config_id)
    reference = args.reference
    if reference is None:
        first = records[0]
        candidates = {
            row["config_id"]
            for row in read_jsonl(run_dir / "metrics.jsonl")
            if row["scheduler"] == first["scheduler"]
            and row["steps"] == first["steps"]
            and row["cache_method"] == "none"
        }
        if len(candidates) != 1:
            raise ValueError(f"Specify --reference; candidates: {sorted(candidates)}")
        reference = candidates.pop()
    _, _, references = select_records(run_dir, reference)
    reference_index = {(row["prompt_id"], row["seed"]): row for row in references}
    pairs = []
    for row in records:
        key = (row["prompt_id"], row["seed"])
        if key in reference_index:
            pairs.append((row, reference_index[key]))
    if not pairs:
        raise ValueError("No prompt/seed pairs match the reference")
    loss_fn = lpips.LPIPS(net=args.net, verbose=False).to(args.device).eval()
    scores = []
    for start in tqdm(range(0, len(pairs), args.batch_size), desc="LPIPS"):
        batch = pairs[start : start + args.batch_size]
        loaded = [
            (load_image(run_dir / row["image_path"]), load_image(run_dir / ref["image_path"]))
            for row, ref in batch
        ]
        generated = torch.stack([item[0][1] for item in loaded]).to(args.device)
        reference_images = torch.stack([item[1][1] for item in loaded]).to(args.device)
        values = loss_fn(generated, reference_images).flatten().float().cpu().tolist()
        for (row, ref), ((generated_array, _), (reference_array, _)), value in zip(batch, loaded, values):
            scores.append(
                {
                    "prompt_id": row["prompt_id"],
                    "seed": row["seed"],
                    "reference_config_id": ref["config_id"],
                    "lpips": float(value),
                    "psnr": float(peak_signal_noise_ratio(reference_array, generated_array, data_range=255)),
                    "ssim": float(structural_similarity(reference_array, generated_array, channel_axis=2, data_range=255)),
                }
            )
    summary = {"config_id": config_id, "reference_config_id": reference, "network": args.net, "count": len(scores)}
    for metric in ("lpips", "psnr", "ssim"):
        values = [row[metric] for row in scores]
        summary[f"{metric}_mean"] = float(np.mean(values))
        summary[f"{metric}_std"] = float(np.std(values))
    summary["reference"] = "Same model, scheduler, steps, prompt and seed without cache"
    summary_path, scores_path = quality_paths(run_dir, config_id, "lpips", reference)
    save_summary(summary_path, summary, scores, scores_path)


if __name__ == "__main__":
    main()
