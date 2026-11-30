import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

from src.evaluation_common import quality_paths, save_summary, select_records


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate CLIPScore as normalized image-text cosine similarity")
    parser.add_argument("run_dir")
    parser.add_argument("--config-id")
    parser.add_argument("--model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    run_dir, config_id, records = select_records(args.run_dir, args.config_id)
    model = AutoModel.from_pretrained(args.model, local_files_only=args.local_files_only).to(args.device).eval()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=args.local_files_only)
    scores = []
    for start in tqdm(range(0, len(records), args.batch_size), desc="CLIPScore"):
        batch = records[start : start + args.batch_size]
        images = [Image.open(run_dir / row["image_path"]).convert("RGB") for row in batch]
        inputs = processor(
            text=[row["prompt"] for row in batch],
            images=images,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(args.device)
        image_features = model.get_image_features(pixel_values=inputs.pixel_values)
        text_features = model.get_text_features(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
        )
        if not isinstance(image_features, torch.Tensor):
            image_features = image_features.pooler_output
        if not isinstance(text_features, torch.Tensor):
            text_features = text_features.pooler_output
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        values = (image_features * text_features).sum(dim=-1).float().cpu().tolist()
        scores.extend(
            {"prompt_id": row["prompt_id"], "seed": row["seed"], "clip_score": value}
            for row, value in zip(batch, values)
        )
    values = [row["clip_score"] for row in scores]
    summary = {
        "config_id": config_id,
        "metric": "clip_score_cosine",
        "model": args.model,
        "count": len(values),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "note": "Raw cosine similarity; no multiplication by 2.5 or 100",
    }
    summary_path, scores_path = quality_paths(run_dir, config_id, "clip")
    save_summary(summary_path, summary, scores, scores_path)


if __name__ == "__main__":
    main()
