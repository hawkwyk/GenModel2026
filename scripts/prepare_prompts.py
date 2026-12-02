import argparse
import json
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMAGES_URL = "http://images.cocodataset.org/zips/val2017.zip"


def parse_args():
    parser = argparse.ArgumentParser(description="Build deterministic COCO 2017 validation prompt manifests")
    parser.add_argument("--annotations", default="data/annotations/captions_val2017.json")
    parser.add_argument("--images", default="data/val2017")
    parser.add_argument("--output", default="data/prompts")
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--dev-size", type=int, default=200)
    parser.add_argument("--dev-seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--eval-seed", type=int, default=0)
    return parser.parse_args()


def ensure_annotations(path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    archive = path.parent / "annotations_trainval2017.zip"
    if not archive.exists():
        print(f"Downloading {ANNOTATIONS_URL}", flush=True)
        urllib.request.urlretrieve(ANNOTATIONS_URL, archive)
    with zipfile.ZipFile(archive) as bundle:
        member = "annotations/captions_val2017.json"
        with bundle.open(member) as source, path.open("wb") as target:
            target.write(source.read())
    archive.unlink(missing_ok=True)


def ensure_images(image_dir: Path) -> None:
    """Download and extract COCO 2017 val2017 images if not already present."""
    if image_dir.exists() and len(list(image_dir.glob("*.jpg"))) >= 5000:
        return
    image_dir.parent.mkdir(parents=True, exist_ok=True)
    archive = image_dir.parent / "val2017.zip"
    if not archive.exists():
        print(f"Downloading {IMAGES_URL}", flush=True)
        urllib.request.urlretrieve(IMAGES_URL, archive)
    print(f"Extracting {archive} -> {image_dir.parent}", flush=True)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(image_dir.parent)
    archive.unlink(missing_ok=True)


def write_jsonl(records, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    args = parse_args()
    annotation_path = ROOT / args.annotations
    image_dir = ROOT / args.images
    ensure_annotations(annotation_path)
    ensure_images(image_dir)
    with annotation_path.open("r", encoding="utf-8") as handle:
        coco = json.load(handle)
    images = {image["id"]: image for image in coco["images"]}
    selected = {}
    for annotation in sorted(coco["annotations"], key=lambda item: (item["image_id"], item["id"])):
        selected.setdefault(annotation["image_id"], annotation)
    records = []
    for image_id in sorted(selected):
        image = images[image_id]
        image_path = image_dir / image["file_name"]
        if not image_path.exists():
            raise FileNotFoundError(f"Missing COCO image: {image_path}")
        annotation = selected[image_id]
        records.append(
            {
                "prompt_id": f"coco_{image_id:012d}_{annotation['id']}",
                "image_id": image_id,
                "caption_id": annotation["id"],
                "prompt": annotation["caption"],
                "image_file_name": image["file_name"],
                "seeds": [args.eval_seed],
            }
        )
        if len(records) == args.limit:
            break
    output = ROOT / args.output
    write_jsonl(records, output / "coco5k.jsonl")
    dev_records = []
    for record in records[: args.dev_size]:
        dev_records.append({**record, "seeds": args.dev_seeds})
    write_jsonl(dev_records, output / "dev.jsonl")
    selection = {
        "source": "COCO 2017 captions_val2017",
        "selection": "sort by image_id; choose the caption with the smallest annotation id per image",
        "eval_seed": args.eval_seed,
        "dev_seeds": args.dev_seeds,
        "num_eval": len(records),
        "num_dev": len(dev_records),
    }
    with (output / "selection.json").open("w", encoding="utf-8") as handle:
        json.dump(selection, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(f"Wrote {len(records)} evaluation prompts and {len(dev_records)} development prompts")


if __name__ == "__main__":
    main()