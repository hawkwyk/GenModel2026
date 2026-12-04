"""Fetch the recorded CLIP revision; reuse a verified shared weight when possible."""
import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    target = args.target.resolve()
    target.mkdir(parents=True, exist_ok=True)
    repo = "openai/clip-vit-base-patch32"
    info = HfApi(token=False).model_info(repo, revision="3d74acf", files_metadata=True)
    if not info.sha.startswith("3d74acf"):
        raise RuntimeError("Unexpected CLIP revision")
    siblings = {item.rfilename: item for item in info.siblings}
    weight = "model.safetensors" if "model.safetensors" in siblings else "pytorch_model.bin"
    configs = [name for name in [
        "config.json", "preprocessor_config.json", "tokenizer_config.json",
        "special_tokens_map.json", "tokenizer.json", "vocab.json", "merges.txt",
    ] if name in siblings]
    if not {"config.json", "preprocessor_config.json", "vocab.json", "merges.txt"} <= set(configs):
        raise RuntimeError("CLIP repository is missing processor files")
    item = siblings[weight]
    lfs = item.lfs
    expected_hash = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
    destination = target / weight
    source = "huggingface_snapshot"
    reused = False
    if destination.is_file() and expected_hash and sha256(destination) == expected_hash:
        reused = True
        source = "existing_verified_weight"
    if not reused and not destination.exists() and expected_hash:
        for folder in [
            Path("/.autodl-model/data/openai/clip-vit-base-patch32"),
            Path("/.autodl/openai/clip-vit-base-patch32"),
        ]:
            candidate = folder / weight
            if candidate.is_file() and candidate.stat().st_size == item.size:
                print("Checking shared CLIP weight:", candidate, flush=True)
                if sha256(candidate) == expected_hash:
                    destination.symlink_to(candidate)
                    reused = True
                    source = str(candidate)
                    break
    print("CLIP revision:", info.sha, flush=True)
    print("CLIP weight source:", source, flush=True)
    snapshot_download(
        repo_id=repo, revision=info.sha, token=False, local_dir=str(target),
        allow_patterns=configs if reused else [*configs, weight], max_workers=2,
    )
    for name in [*configs, weight]:
        path = target / name
        if not path.is_file():
            raise RuntimeError("CLIP download missing " + name)
        expected_size = siblings[name].size
        if expected_size is not None and path.stat().st_size != expected_size:
            raise RuntimeError("CLIP file size mismatch: " + name)
    actual_hash = sha256(destination)
    if expected_hash and actual_hash != expected_hash:
        raise RuntimeError("CLIP weight SHA256 mismatch")
    metadata = {
        "repo_id": repo, "revision": info.sha, "weight_file": weight,
        "weight_sha256": actual_hash, "source": source,
    }
    (target / "download-source.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("CLIP_VERIFIED", flush=True)


if __name__ == "__main__":
    main()
