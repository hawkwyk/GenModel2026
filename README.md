# SD 1.5 Scheduler × DeepCache 实验框架

实现 `assets/OUTLINE.md` 的主线 A：Stable Diffusion v1.5 上的 DDIM、DPM-Solver++ 2M、UniPC 与 DeepCache 组合评测。默认固定为 512×512、FP16、batch 1、CFG 7.5、空 negative prompt，DDIM 的 `eta=0`。

## Quickstart（更详细的见```assets/README.md```）
运行时可能需要开一下Clash，不然huggingface可能有网络问题。

```./config```文件夹包含了模型id、cache的参数配置、scheduler的参数配置、实验的组合配置，去对应文件夹可以修改；
```./outputs```文件夹包含了各组实验（如```e0_smoke```）。其中包含实验生成的图片（在```images```文件夹）、评估指标（在```quality```文件夹）、可视化（在```reports```文件夹）
- **配置环境**：目前使用 Python 3.12，CUDA 13.0。对应的 Pytorch 下载链接如下：
```bash
pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu130
```
运行以下命令安装其它环境：
```bash
pip install -r requirements.txt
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

- **评估**：依次计算FID、CLIP、LPIPS（含PSNR和SSIM）。正式实验时```e0_smoke```换成```outputs```文件夹里的对应实验及其--config-id。
```bash
python scripts/evaluate_fid.py outputs/e0_smoke --config-id ddim__steps-50__none
python scripts/evaluate_clip.py outputs/e0_smoke --config-id ddim__steps-50__none
python scripts/evaluate_lpips.py outputs/e0_smoke --config-id ddim__steps-50__deepcache_moderate
```

- **可视化**：正式实验时```e0_smoke```换成```outputs```文件夹里的对应实验。
```bash
python scripts/analyze_results.py outputs/e0_smoke
```