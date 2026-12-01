# FLUX.1-dev / TeaCache 实验同步

本次适配使用 GenModel2026 提交 `74a155e076650eddfa603977c86f7e47cbf58144` 的评测脚本。20 条自编开发提示词、seed 42，五个配置共 100 张图。运行配置为单张 RTX 6000D、BF16、1024×1024、FlowMatchEuler 28 步。

- CLIPScore 使用 OpenAI CLIP ViT-B/32 的原始余弦相似度。
- LPIPS 使用 AlexNet 和 1024×1024 原图，与同 prompt、seed、调度器和步数的无缓存结果配对。无缓存行的配对质量字段留空。
- 局部加速比为无缓存中位耗时除以当前配置中位耗时。延迟是端到端推理时间。历史实验的分阶段计时字段留空。
- 在兼容包中，`full_unet_calls` 字段记录 FLUX 的完整 Transformer 前向次数。汇总表使用 `full_transformer_calls_mean`。
- `reports/flux/metrics.jsonl` 的图片相对路径可由导出脚本生成。100 张原图保存在原始 `flux-batch-20-results.tar` 中。

## 从原图归档生成评测目录

先解包原始归档。从 GenModel2026 仓库根目录运行以下命令，路径按本机环境填写。

```bash
python experiments/flux/export_genmodel_flux.py /path/to/batch-20 outputs/flux_dev20
python scripts/evaluate_clip.py outputs/flux_dev20 --config-id flowmatch_euler__steps-28__teacache-0.4
python scripts/evaluate_lpips.py outputs/flux_dev20 --config-id flowmatch_euler__steps-28__teacache-0.4 --reference flowmatch_euler__steps-28__none
```

五档结果见 `reports/flux/summary.csv`。二阶预测回放沿用同一评测口径。 [回放结果与复现命令](../../reports/flux/replay/README.md)
