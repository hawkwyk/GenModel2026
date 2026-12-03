# SD 1.5 Scheduler × DeepCache 详细 Tutorial

实现 `assets/OUTLINE.md` 的主线 A：Stable Diffusion v1.5 上的 DDIM、DPM-Solver++ 2M、UniPC 与 DeepCache 组合评测。默认固定为 512×512、FP16、batch 1、CFG 7.5、空 negative prompt，DDIM 的 `eta=0`。

## 1. 环境、数据与正确性检查

目前使用 Python 3.12、CUDA 13.0。安装 PyTorch 和其他依赖：

```bash
pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

如果 Hugging Face 连接不稳定，可以挂 Clash。

下载 COCO 2017 val2017 图像到 `data/val2017`（约 1 GB），然后准备固定的 prompt manifest。脚本会在标注不存在时下载官方标注（约 250 MB）：

```bash
python scripts/prepare_prompts.py
```

输出包括：

- `data/prompts/coco5k.jsonl`：5,000 个主评测 prompt，固定 seed 0。
- `data/prompts/dev.jsonl`：前 200 个 prompt，固定 seeds 0、1。
- `data/prompts/selection.json`：确定性的样本选择规则和数量。

正式生成前先检查 Cache 关闭等价性、跨 prompt 状态重置等问题：

```bash
python scripts/check_correctness.py --steps 50
```

## 2. 一键运行：生成 + 评估 + 可视化

推荐使用统一入口 `scripts/run_pipeline.py`：

```bash
python scripts/run_pipeline.py \
  --config configs/experiments/e0_smoke.yaml \
  --limit 20 --seeds 0 \
  --metrics clip lpips \
  --grid-prompts 6
```

它依次调用：

1. `scripts/run_matrix.py`：生成所有矩阵配置；
2. `scripts/evaluate_fid.py`、`evaluate_clip.py`、`evaluate_lpips.py`：按 config 自动批量评估；
3. `scripts/analyze_results.py`：汇总指标并生成所有图表。

LPIPS 只对 Cache 配置运行，并自动选择同 Scheduler、同步数的无缓存参考。E1 没有 Cache 配置，因此应使用 `--metrics fid clip`。开发集上不建议把 FID-20/FID-200 当成可靠结论，故 E0/E2/E5 通常使用 `--metrics clip lpips`。

常用参数：

- `--config-id CONFIG`：只运行指定配置，可重复传入；生成和评估共用该选择。
- `--stages generate`：只生成；`--stages evaluate analyze`：复用已有图片，只评估和绘图；`--stages analyze`：只重新汇总和绘图。
- `--metrics fid clip lpips`：选择质量指标，可去掉不需要的指标。
- `--run-id NAME`：修改 `outputs/<run-id>` 的目录名，避免不同样本规模或参数混在同一 run。
- `--dry-run`：只打印将执行的全部命令，不运行实验。
- `--recompute-quality`：强制重算已有质量结果。
- `--no-resume`：不使用生成断点续跑；通常不需要，修改配置后更推荐换一个新的 `--run-id`。

生成默认按 `config_id + prompt_id + seed + repetition` 断点续跑。质量文件在图片数与当前 `repetition=0` 记录数一致时自动复用；从 500 扩到 5,000 张后不会因旧 summary 存在而误跳过评估。任一命令失败时流程立即停止，不会把不完整结果当成完整实验。

也可以只运行生成矩阵：

```bash
python scripts/run_matrix.py \
  --config configs/experiments/e3_sd15_combination.yaml \
  --limit 500 --seeds 0
```

## 3. 正式实验推荐顺序

不要直接对所有配置跑 COCO-5K。以下流程与 `assets/OUTLINE.md` 一致：先验证，再在开发集/500 张主表上筛选，最后只把 6～8 个代表配置扩展到 5,000 张。

### E0：冒烟与基线检查

6 个配置 × 20 prompt，共 120 张图：

```bash
python scripts/run_pipeline.py \
  --config configs/experiments/e0_smoke.yaml \
  --limit 20 --seeds 0 \
  --metrics clip lpips
```

检查图片是否正常、`full_unet_calls` 与 Cache 命中是否符合预期、重复运行延迟是否稳定。

### E2：DeepCache 参数搜索

矩阵包含一个 DPM-Solver++ 20 步无缓存参考，以及 `interval {2,3,5,10} × branch {0,1}` 的 8 个配置。开发集 200 prompt、固定 seed 0，共 1,800 张图：

```bash
python scripts/run_pipeline.py \
  --config configs/experiments/e2_deepcache_sweep.yaml \
  --limit 200 --seeds 0 \
  --metrics clip lpips
```

根据整体的速度、CLIPScore、LPIPS 和失败案例选择 moderate/aggressive，而不是只看单张图片。若搜索结果不同于当前起点，修改 `configs/caches/deepcache_moderate.yaml` 和 `deepcache_aggressive.yaml`，然后固定参数再运行 E3。

### E1：纯 Scheduler 筛选

3 种 Scheduler × 4 档步数，先用 500 个固定 prompt，共 6,000 张图：

```bash
python scripts/run_pipeline.py \
  --config configs/experiments/e1_schedulers.yaml \
  --limit 500 --seeds 0 \
  --metrics fid clip
```

这里用于比较 steps—latency—quality 趋势；FID-500 只用于内部筛选，不应写成正式 FID-5K。若报告需要 30 steps 的正式 5K 曲线，可对 E1 全矩阵另跑 `--run-id e1_schedulers_coco5k --limit 5000`（60,000 张，计算量较大）；否则正式 5K 只报告所选代表配置。

### E3：Scheduler × Cache 核心组合主表

3 Scheduler × 3 步数 × 3 Cache，共 27 个配置；500 prompt、seed 0，共 13,500 张图：

```bash
python scripts/run_pipeline.py \
  --config configs/experiments/e3_sd15_combination.yaml \
  --limit 500 --seeds 0 \
  --metrics fid clip lpips \
  --grid-prompts 6
```

该 run 给出核心组合主表、局部/总加速比和 Scheduler–Cache 交互结果。FID-500 仍只是主表筛选指标。

### E5：缓存阶段消融

DPM-Solver++ 20 步下比较无缓存、前期、中期和后期缓存；开发集 200 prompt，共 800 张图：

```bash
python scripts/run_pipeline.py \
  --config configs/experiments/e5_deepcache_ablation.yaml \
  --limit 200 --seeds 0 \
  --metrics clip lpips \
  --grid-prompts 4
```

E2 覆盖 interval/branch 消融，E3 覆盖采样步数消融，E5 覆盖缓存起止阶段消融。

### 最终 COCO-5K：只扩展代表配置

从 E1/E2/E3 选择 6～8 个代表配置，至少包含：统一基线、最优 Scheduler、最优 Cache、最优组合和一个激进配置。以下示例选择 7 个配置；应根据实际结果替换，而不是默认这些一定最优：

```bash
python scripts/run_pipeline.py \
  --config configs/experiments/e3_sd15_combination.yaml \
  --run-id e3_coco5k \
  --limit 5000 --seeds 0 \
  --config-id ddim__steps-50__none \
  --config-id dpm_solver_pp_2m__steps-20__none \
  --config-id unipc__steps-20__none \
  --config-id dpm_solver_pp_2m__steps-20__deepcache_moderate \
  --config-id dpm_solver_pp_2m__steps-20__deepcache_aggressive \
  --config-id unipc__steps-20__deepcache_moderate \
  --config-id unipc__steps-10__none \
  --metrics fid clip lpips \
  --grid-prompts 6
```

使用新的 `run-id` 是为了避免同一 summary 混有 500 和 5,000 张的 FID。7 个配置对应 35,000 次生成。只有这个明确使用 5,000 个固定 prompt 的 run 才报告为 FID-5K；它仍不能与论文的 FID-30K 直接比较。

如需更严格的延迟统计，可对代表配置单独运行计时实验，固定相同硬件与生成参数，预热 5 次，并在 20 个 prompt 上重复 3 轮（每配置 60 次测量）：

```bash
python scripts/run_pipeline.py \
  --config configs/experiments/e3_sd15_combination.yaml \
  --run-id e3_timing \
  --prompts data/prompts/dev.jsonl \
  --limit 20 --seeds 0 --warmups 5 --repetitions 3 \
  --stages generate analyze \
  --config-id ddim__steps-50__none \
  --config-id dpm_solver_pp_2m__steps-20__none \
  --config-id dpm_solver_pp_2m__steps-20__deepcache_moderate
```

正式对比时不要中途改变 GPU、精度、分辨率、offload、attention 实现或其他生成参数。

## 4. 可视化与结果文件

每次分析写入 `outputs/<run-id>/reports/tables/summary.csv` 和 `summary.json`，以及 `reports/figures/`：

| 文件 | 内容 |
|---|---|
| `comparison_grid.png` | prompt 为列、config 为行；相同 seed，逐图标注实际耗时 |
| `scheduler_steps_latency.png` | Scheduler 步数—延迟曲线，误差棒为四分位距 |
| `scheduler_steps_quality.png` | CLIPScore/FID 随步数变化（仅绘制已评估指标） |
| `speed_quality_pareto.png` | 延迟—CLIPScore 散点及真实 Pareto 前沿 |
| `speed_fid_pareto.png` | 延迟—FID Pareto 前沿 |
| `speed_lpips_pareto.png` | 延迟—Cache 保真度 Pareto 前沿 |
| `speedup_heatmap.png` | 相对 DDIM-50 无缓存的总加速比 |
| `cache_speedup_heatmap.png` | 固定 Scheduler 和步数的 Cache 局部加速比 |
| `combined_speedup.png` | 实际组合加速比与理论乘积的对角线比较 |
| `cache_hit_timesteps.png` | 不同 Scheduler 在归一化 timestep 上的缓存命中率 |

未评估的指标不会虚构为零；缺少统一基线时也不绘制误导性的总加速比。Pareto 图中颜色表示 Scheduler、形状表示 Cache，数字表示步数。LPIPS 只比较同 Scheduler、同步数、同 prompt/seed 的无缓存轨迹，不用于判断不同 Scheduler 的绝对生成质量。

默认自动选择最多 6 个代表配置和 6 个均匀分布的公共 prompt。可精确指定网格的行和列，例如：

```bash
python scripts/analyze_results.py outputs/e0_smoke \
  --grid-config-id ddim__steps-50__none \
  --grid-config-id dpm_solver_pp_2m__steps-20__none \
  --grid-config-id dpm_solver_pp_2m__steps-20__deepcache_moderate \
  --grid-prompt-id coco_000000000139_372891 \
  --grid-prompt-id coco_000000000632_301804 \
  --grid-seed 0
```

`--grid-config-id` 和 `--grid-prompt-id` 都可重复；顺序就是图中的行/列顺序。所有选中配置必须包含这些 prompt 和 seed。也可用 `--grid-prompts 9 --grid-image-size 256` 自动控制列数和图像大小。统一入口支持同名参数。

## 5. 单配置生成与复现信息

```bash
python main.py \
  --prompt "a photo of a cat" \
  --scheduler dpm_solver_pp_2m \
  --steps 20 \
  --cache deepcache_moderate \
  --output outputs/example
```

可用 `--cache-interval 3 --cache-branch-id 0` 覆盖 DeepCache 参数。`--cache-start-step` 与 `--cache-end-step` 采用左闭右开区间，可限制缓存阶段。

每次运行保存：

- `resolved_config.yaml`：模型、Scheduler 全参数、Cache 参数及实际 timestep。
- `environment.json`：依赖版本、Git commit 与 GPU 环境。
- `metrics.jsonl`：端到端/去噪/文本编码/VAE 时间、峰值显存、完整 U-Net 前向与命中次数。
- `cache_events.jsonl`：每一步的 timestep 和完整计算/缓存复用事件。
- `images/<config_id>/`：PNG 图像。
- `quality/`：FID、CLIPScore、LPIPS/PSNR/SSIM 汇总及逐图结果。

计时不包含模型加载和图像写盘，但包含文本编码与 VAE 解码；预热不计入正式结果。总加速比统一相对 DDIM-50 无缓存，Cache 局部加速比固定 Scheduler 和步数。DeepCache 官方适配器只负责模块包装，本项目在每张图生成前清空特征和 timestep 状态，避免跨 prompt 污染。
