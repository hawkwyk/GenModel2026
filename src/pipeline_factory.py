from pathlib import Path
from typing import Any

import torch
from diffusers import StableDiffusionPipeline
from huggingface_hub import hf_hub_download

DTYPES = {
    "float16": torch.float16,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


def create_pipeline(config: dict[str, Any]) -> StableDiffusionPipeline:
    device = config.get("device", "cuda")
    dtype_name = config.get("dtype", "float16")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by this configuration but is unavailable")
    if dtype_name not in DTYPES:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    if device == "cpu" and dtype_name == "float16":
        raise ValueError("Use float32 for CPU inference")
    model_index = hf_hub_download(
        repo_id=config["model_id"],
        filename="model_index.json",
        revision=config.get("revision"),
        local_files_only=config.get("local_files_only", False),
    )
    parts = Path(model_index).parts
    if "snapshots" in parts:
        config["resolved_revision"] = parts[parts.index("snapshots") + 1]
    pipe = StableDiffusionPipeline.from_pretrained(
        config["model_id"],
        revision=config.get("revision"),
        dtype=DTYPES[dtype_name],
        local_files_only=config.get("local_files_only", False),
    )
    pipe.to(device)
    if config.get("attention_slicing", False):
        pipe.enable_attention_slicing()
    if config.get("xformers", False):
        pipe.enable_xformers_memory_efficient_attention()
    return pipe
