import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from cleanfid import fid
from cleanfid.features import build_feature_extractor
from cleanfid.inception_torchscript import InceptionV3W
from scipy import linalg


def frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)
    if mu1.shape != mu2.shape or sigma1.shape != sigma2.shape:
        raise ValueError("FID statistics have incompatible shapes")
    difference = mu1 - mu2
    covariance_mean = linalg.sqrtm(sigma1.dot(sigma2))
    if not np.isfinite(covariance_mean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covariance_mean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covariance_mean):
        if not np.allclose(np.diagonal(covariance_mean).imag, 0, atol=1e-3):
            raise ValueError(f"Imaginary component {np.max(np.abs(covariance_mean.imag))}")
        covariance_mean = covariance_mean.real
    return float(
        difference.dot(difference)
        + np.trace(sigma1)
        + np.trace(sigma2)
        - 2 * np.trace(covariance_mean)
    )


def reference_files(real_dir: Path) -> list[str]:
    extensions = {extension.lower() for extension in fid.EXTENSIONS}
    files = {
        str(path.resolve())
        for path in real_dir.rglob("*")
        if path.is_file() and path.suffix.lower().lstrip(".") in extensions
    }
    return sorted(files)


def reference_key(real_dir: Path, files: list[str], mode: str) -> str:
    digest = hashlib.sha256(str(real_dir.resolve()).encode("utf-8"))
    digest.update(mode.encode("utf-8"))
    for filename in files:
        path = Path(filename)
        stat = path.stat()
        digest.update(str(path.relative_to(real_dir.resolve())).encode("utf-8"))
        digest.update(f":{stat.st_size}:{stat.st_mtime_ns}".encode("ascii"))
    return digest.hexdigest()


def compute_cleanfid(
    generated_files: list[str],
    real_dir: str | Path,
    cache_dir: str | Path,
    mode: str = "clean",
    batch_size: int = 32,
    device: str = "cuda",
) -> tuple[float, int]:
    if len(generated_files) < 2:
        raise ValueError("FID requires at least two generated images; use the full evaluation subset for reporting")
    real_dir = Path(real_dir).resolve()
    real_files = reference_files(real_dir)
    if len(real_files) < 2:
        raise ValueError("FID requires at least two reference images")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = reference_key(real_dir, real_files, mode)
    cache_path = cache_dir / f"reference_{key[:20]}.npz"
    torch_device = torch.device(device)
    if mode in ("clean", "legacy_tensorflow"):
        model_dir = cache_dir / "inception"
        model_dir.mkdir(parents=True, exist_ok=True)
        inception = InceptionV3W(
            f"{model_dir}{os.sep}",
            download=True,
            resize_inside=mode == "legacy_tensorflow",
        ).to(torch_device).eval()

        def model(batch):
            return inception(batch)
    else:
        model = build_feature_extractor(mode, torch_device, use_dataparallel=False)
    generated_features = fid.get_files_features(
        generated_files,
        model=model,
        num_workers=0,
        batch_size=batch_size,
        device=torch_device,
        mode=mode,
        description="FID generated",
    )
    if cache_path.exists():
        with np.load(cache_path) as cached:
            if str(cached["key"]) != key:
                raise ValueError(f"Invalid reference statistics cache: {cache_path}")
            reference_mean = cached["mu"]
            reference_sigma = cached["sigma"]
    else:
        reference_features = fid.get_files_features(
            real_files,
            model=model,
            num_workers=0,
            batch_size=batch_size,
            device=torch_device,
            mode=mode,
            description="FID COCO reference",
        )
        reference_mean = np.mean(reference_features, axis=0)
        reference_sigma = np.cov(reference_features, rowvar=False)
        np.savez(cache_path, key=key, mu=reference_mean, sigma=reference_sigma)
    generated_mean = np.mean(generated_features, axis=0)
    generated_sigma = np.cov(generated_features, rowvar=False)
    value = frechet_distance(generated_mean, generated_sigma, reference_mean, reference_sigma)
    return value, len(real_files)
