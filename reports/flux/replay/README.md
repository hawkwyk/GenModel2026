# FLUX.1-dev 固定刷新步回放

2026-12-01 在单张 RTX 6000D 上运行。三条提示词均使用 seed 42、BF16、1024×1024 和 FlowMatchEuler 28 步。逐提示词重放原 TeaCache 阈值 0.4 的刷新步，在其余步骤分别使用最近残差、一次外推和二次外推。每档预热两次，正式出图各三张。三张无缓存图和对应计时来自先前同配置批次。

| 配置 | 中位耗时（秒） | 相对无缓存 | CLIP 余弦 ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: |
| 无缓存参考 | 17.593 | 1.000× | 0.3756 | — |
| 0 阶 | 8.302 | 2.119× | 0.3687 | 0.3728 |
| 1 阶 | 8.287 | 2.123× | 0.3799 | 0.3851 |
| 2 阶 | 8.286 | 2.123× | 0.3698 | 0.4075 |

三档在各提示词上的实际 Transformer 完整计算步一致，依次为 13、12、13 步。0 阶三张图均与原 TeaCache 0.4 图逐像素一致，重算的逐图评分也与原记录一致。2 阶相对 0 阶中位耗时减少约 0.017 秒，三张图的 LPIPS 均升高。本次三条提示词、单种子结果适用于开发集对照。

## 评分与复现

CLIP 使用 OpenAI CLIP ViT-B/32（版本 `3d74acf`）的原始图文余弦。LPIPS 使用 AlexNet 对原尺寸图与同提示词、同种子的无缓存参考图配对。逐图表包含各实际预测阶数的缓存步计数，以及 LPIPS、PSNR 和 SSIM。 [评测版本](https://github.com/hawkwyk/GenModel2026/commit/74a155e076650eddfa603977c86f7e47cbf58144)

- [配对图](paired-grid.jpg)
- [逐图评分](per-image.csv)和[汇总表](summary.csv)
- [运行配置与归档哈希](run_metadata.json)

原分辨率的 9 张回放图、3 张参考图及逐步轨迹在实验归档 `replay-20261201-183039.tar` 中。解包后可用以下命令重建评测输入，包括 `metrics.jsonl` 中引用的原图路径。

```bash
tar -xf /path/to/replay-20261201-183039.tar
python experiments/flux/export_genmodel_flux.py replay-20261201-183039 outputs/flux_replay

baseline=flowmatch_euler__steps-28__none
python scripts/evaluate_clip.py outputs/flux_replay --config-id "$baseline"
for order in 0 1 2; do
    config_id="flowmatch_euler__steps-28__teacache-replay-${order}"
    python scripts/evaluate_clip.py outputs/flux_replay --config-id "$config_id"
    python scripts/evaluate_lpips.py outputs/flux_replay --config-id "$config_id" --reference "$baseline"
done
```

重新生成需准备原 `batch-20` 目录、对应的 TeaCache 上游示例、模型文件和 Python 环境。启动器会先检查依赖，完成回放后核对刷新步及配对文件，再写入归档。

```bash
bash experiments/flux/run-flux-replay.sh /path/to/flux-b
```
