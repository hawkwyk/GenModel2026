# SD 1.5 Scheduler × DeepCache 实验框架

实现 `assets/OUTLINE.md` 的主线 A：Stable Diffusion v1.5 上的 DDIM、DPM-Solver++ 2M、UniPC 与 DeepCache 组合评测。默认固定为 512×512、FP16、batch 1、CFG 7.5、空 negative prompt，DDIM 的 `eta=0`。

## 使用方法
运行时可能需要开一下Clash，不然huggingface可能有网络问题。

```./config```文件夹包含了模型id、cache的参数配置、scheduler的参数配置、实验的组合配置，去对应文件夹可以修改；
```./outputs```文件夹包含了各组实验（如```e0_smoke```）。其中包含实验生成的图片（在```images```文件夹）、评估指标（在```quality```文件夹）、可视化（在```reports```文件夹）
- **配置环境**：目前使用 Python 3.12，CUDA 13.0。对应的 Pytorch 下载链接如下：
```bash
pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu130
```
运行以下命令安装其它环境：
```bash
pip install requirements.txt
```

- **准备数据集**：（包括图像集MSCOCO 2017 Val 5K，约1GB，和annotations，200多MB）。下载到```data/val2017```和```data/annotations```目录，之后运行得到```data/prompts```：
```bash
python scripts/prepare_prompts.py
```

- **测试生成pipeline是否正常**：--prompts参数为prompt的文件读取位置，--limit参数为prompt数量，后面的依次是scheduler种类、采样步数、cache种类、输出的文件夹位置。具体可选参数参见```scripts/generate.py```第13-36行。第一次运行时会下载Stable Diffusion 1.5（约5GB）到本地。
```bash
python main.py --prompts data/prompts/dev.jsonl --limit 20 --scheduler dpm_solver_pp_2m --steps 20 --cache deepcache_moderate --output outputs/example
```

- **进行实验**：其中e0_smoke.yaml在正式实验时换成该同文件夹下的其它实验方案```.yaml```文件。
```bash
python scripts/run_matrix.py --config configs/experiments/e0_smoke.yaml --limit 20 --seeds 0
```
正式实验运行（参数待定）：
```bash
python scripts/run_matrix.py --config configs/experiments/e3_sd15_combination.yaml --limit 500 --seeds 0
```

- **评估**：依次计算FID、CLIP、LPIPS（含PSNR和SSIM）。正式实验时```e0_smoke```换成```outputs```文件夹里的对应实验及其--config-id。
```bash
python scripts/evaluate_fid.py outputs/e0_smoke --config-id ddim__steps-50__none
python scripts/evaluate_clip.py outputs/e0_smoke --config-id ddim__steps-50__none
python scripts/evaluate_lpips.py outputs/e0_smoke --config-id ddim__steps-50__deepcache_moderate
```

- **可视化**：正式实验时```e0_smoke```换成```outputs```文件夹里的对应实验。目前可视化效果并不好，待改进
```bash
python scripts/analyze_results.py outputs/e0_smoke
```

---

下面是更细节的流程，帮助理解这个项目的结构和各部分怎么使用：
## 1. 准备固定提示词

已有 `data/val2017` 中的 5,000 张 COCO 2017 validation 图像时运行：

```bash
python scripts/prepare_prompts.py
```

脚本只在标注不存在时下载官方 COCO 标注，按 `image_id` 排序，并为每张图选择 caption ID 最小的标注。输出：

- `data/prompts/coco5k.jsonl`：5,000 个主评测 prompt，固定 seed 0。
- `data/prompts/dev.jsonl`：前 200 个 prompt，固定 seeds 0、1。
- `data/prompts/selection.json`：选择规则与数量。

## 2. 单配置生成

```bash
python main.py \
  --prompt "a photo of a cat" \
  --scheduler dpm_solver_pp_2m \
  --steps 20 \
  --cache deepcache_moderate \
  --output outputs/example
```

也可以直接用 `--cache-interval 3 --cache-branch-id 0` 覆盖 DeepCache 参数，或用 `--prompts data/prompts/dev.jsonl --limit 20` 批量生成。`--cache-start-step` 与 `--cache-end-step` 采用左闭右开区间，可限制只在指定采样阶段缓存。每次运行保存：

- `resolved_config.yaml`：模型、Scheduler 全参数、Cache 参数及实际 timestep。
- `environment.json`：依赖版本、Git commit 与 GPU 环境。
- `metrics.jsonl`：端到端/去噪/文本编码/VAE 时间、峰值显存、完整 U-Net 前向与命中次数。
- `cache_events.jsonl`：每一步的 timestep 和完整计算/缓存复用事件。
- `images/<config_id>/`：PNG 图像。

重复执行默认按 `config_id + prompt_id + seed + repetition` 断点续跑。计时不包含图像写盘；预热也不计入正式结果。

## 3. 实验矩阵

先用 20 个开发 prompt 做正确性检查：

```bash
python scripts/run_matrix.py \
  --config configs/experiments/e0_smoke.yaml \
  --limit 20 --seeds 0
```

像素级正确性与缓存重置检查（默认用 5 步快速执行，正式检查可改为 50 步）：

```bash
python scripts/check_correctness.py --steps 50
```

然后按需运行：

```bash
# E1：3 种 Scheduler × 4 档步数
python scripts/run_matrix.py --config configs/experiments/e1_schedulers.yaml

# E2：DeepCache interval × branch 参数搜索（开发集）
python scripts/run_matrix.py --config configs/experiments/e2_deepcache_sweep.yaml

# E3：3 Scheduler × 3 步数 × 3 Cache 的 27 组核心矩阵
python scripts/run_matrix.py --config configs/experiments/e3_sd15_combination.yaml

# E5：前期 / 中期 / 后期缓存消融（配合 E1/E2/E3 覆盖其余消融）
python scripts/run_matrix.py --config configs/experiments/e5_deepcache_ablation.yaml
```

`--config-id` 可只跑某一组，`--limit 500 --seeds 0` 可运行大纲建议的组合主表。`deepcache_moderate`（interval 3）和 `deepcache_aggressive`（interval 5）只是统一的搜索起点，最终命名应由开发集结果决定。

## 4. 质量评测

对某个 run 中的一个配置执行：

```bash
python scripts/evaluate_fid.py outputs/e3_sd15_combination --config-id ddim__steps-50__none
python scripts/evaluate_clip.py outputs/e3_sd15_combination --config-id ddim__steps-50__none
python scripts/evaluate_lpips.py outputs/e3_sd15_combination \
  --config-id ddim__steps-50__deepcache_moderate
```

FID 使用 CleanFID 的 `clean` 模式，参考集默认为 `data/val2017`，严格按 metrics 中的生成文件列表计算；真实集统计在同一 run 内缓存复用。CLIPScore 是 CLIP ViT-B/32 图像与文本 embedding 的原始余弦相似度，不乘 2.5 或 100。LPIPS 自动查找同 Scheduler、同步数、同 prompt/seed 的无缓存结果，同时输出 PSNR 和 SSIM。

## 5. 汇总与绘图

```bash
python scripts/analyze_results.py outputs/e3_sd15_combination
```

结果写入 `reports/tables/summary.csv` 和 `reports/figures/`，包括 Scheduler 曲线、速度—质量图、加速比热力图、缓存 timestep 分布、组合加速比和同 prompt/seed 视觉网格。总加速比统一相对 DDIM-50 无缓存，Cache 局部加速比则固定 Scheduler 和步数。

DeepCache 官方适配器只负责模块包装；本项目在每张图生成前单独清空特征和 timestep 状态，避免跨 prompt 污染。缓存命中统计基于实际 scheduler step 索引，而不是名义步数估算。
