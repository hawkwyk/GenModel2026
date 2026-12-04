# FLUX formal replay quality evaluation

This package evaluates the existing 60 generated images and 20 historical references. It does not regenerate FLUX images or modify the generation scripts.

- Upstream evaluator commit: `be2f291a6b493ceaba7ad5a37e90b84c0e99eb76` of `hawkwyk/GenModel2026`.
- `scripts/` and `src/` retain the upstream scoring implementation.
- CLIP: `openai/clip-vit-base-patch32`, pinned revision prefix `3d74acf`, raw cosine. The resolved revision and weight SHA256 are saved.
- LPIPS: version 0.1.4, AlexNet, full 1024x1024 RGB images, paired prompt and seed. Batch size 1.
- Baseline latency is historical; method latencies come from the current generation records.
- `reference/` stores the teammate's original baseline CLIP and TeaCache-0.4 LPIPS scores to check metric consistency on identical images.

Extract this directory inside `/root/flux-experiment/FLUX-Replay-60`, then run `bash FLUX-Quality-Kit/run-quality.sh` from that project. Generation must already have `current.status` equal to `COMPLETE`.

Runtime status is written to `quality.status`. Final outputs are `analysis/summary.csv`, `analysis/per-image.csv`, `analysis/category-summary.csv`, and `analysis/report.json` under the current result directory. Positive paired LPIPS reduction means improvement. The final archive is `FLUX-Replay-60-scored-results.tar.gz`.

Only evaluation dependencies and CLIP/AlexNet evaluation weights may need downloading. Existing verified shared CLIP weights are reused when available. The large FLUX weights are never downloaded by this package.
