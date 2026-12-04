# 复现说明

## A. 无GPU检查数值与交接目录

```bash
python tools/verify_bundle.py
```

只校验本目录文件与现有数值，不访问网络、不生成图片、不安装包。标准库即可检查哈希和均值；如果已安装NumPy，还会重算独立验证的提示词分组bootstrap区间。诊断原始完整记录及逐图运行记录使用gzip JSONL，可通过标准库`gzip.open(path, 'rt', encoding='utf-8')`读取。

## B. 准备完整图像资料

本目录不是所有PNG的替代。完整资料清单见`provenance.json`，本机原归档在本目录相邻的`flux-results/`：

- `FLUX-Replay-60-Handoff.tar.gz`：原handoff，含batch-20、旧参考图与基线轨迹；此包位于原工作区根目录。
- `FLUX-Replay-60-scored-results.tar.gz`：首次20提示词正式回放及评分。
- `FLUX-Extension-1-results.tar.gz`：240条结果（200新图+40复用）。
- `FLUX-Extension-2-results.tar.gz`：160条正式结果与诊断（80新图+80复用）。
- `FLUX-Extension-3-results.tar.gz`：480条独立验证、80条校准及评分。

队友需要通过队内文件共享取得这些归档；本次PR不上传这些大文件，也没有虚构下载地址。先核对SHA256，再解压。不要把包含现有结果的同名输出目录当作一份全新的实验。

## C. 重新生成全部实验

需要有权使用的完整FLUX.1-dev Diffusers模型，含transformer、两个text encoder、VAE、tokenizer和scheduler，而不只是根目录单文件权重。原实例挂载在`/.autodl-model/data/black-forest-labs/FLUX.1-dev`。

原成功环境：Python3.12.3、torch2.8.0+cu128、torchvision0.23.0、diffusers0.32.2、transformers4.49.0、accelerate1.4.0、lpips0.1.4、scikit-image0.25.2。更多版本见各轮环境记录。不是根目录第一组requirements的环境。先保留已验证环境，不运行本说明之外的盲目升级。

1. 将原handoff解压到一个新的实验工作目录，例如`/root/flux-experiment/FLUX-Replay-60`。原`batch-20`中必须有20张baseline图、20张teacache-0.4图和逐图JSON。
2. 从本交接目录安装相同代码到该工作目录。此工具遇到内容不同的现有文件会停止，不覆盖旧实验：

```bash
python tools/install_code.py --workspace /root/flux-experiment/FLUX-Replay-60
```

3. 在实验工作目录准备原`.venv`，并准备评分缓存：`evaluation-models/clip-vit-base-patch32`（固定权重SHA见环境文件）及`evaluation-cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth`。上游评分与准备脚本位于`FLUX-Quality-Kit`。历史`run-quality.sh`依赖原current.status/current-output.txt，不是空工作目录的一键入口；不要在空目录直接运行它。
4. 先跑首次60图。其输出目录名为后续历史脚本的依赖路径，请保留：

```bash
cd /root/flux-experiment/FLUX-Replay-60
bash run-replay-60.sh /.autodl-model/data/black-forest-labs/FLUX.1-dev results-20261203-112626/replay-60
```

5. 再依次运行扩展，每轮状态COMPLETE后才启动下一轮。每个start自身后台运行，SSH断开不影响；不要同时启动各轮。

```bash
bash FLUX-Extension-1/start.sh
tail -n 30 -f extension-1.log
```

确认`extension-1.status`为COMPLETE后：

```bash
bash FLUX-Extension-2/start.sh
tail -n 30 -f extension-2.log
```

确认`extension-2.status`为COMPLETE后：

```bash
bash FLUX-Extension-3/start.sh
tail -n 30 -f extension-3.log
```

Ctrl+C只退出tail。四阶段代码保留历史路径、签名和完整图检查；若换目录、模型路径、软件版本或算法，先有意识地改代码并重新生成签名，作为新实验，不混入旧结果。本原实例代码默认挂载路径固定，迁移时不能只改一处环境变量就假定全部脚本会自动跟随。

可以通过解压现有完整结果恢复依赖后只重跑后续轮次，但应校验模型、环境和图像哈希。脚本会对逐图结果、刷新位置与输出签名进行检查；失败时保留日志排错，不去掉一致性检查。

## D. 评分口径

所有LPIPS均与相同prompt/seed的28步无缓存图配对，AlexNet，原1024分辨率。原项目evaluator保留在各kit的quality目录。CLIP是固定ViT-B/32原始余弦。独立集主对比在运行前固定，置信区间按40条prompt分组、保留每组两个种子，100000次bootstrap，随机种子20261203。

附带配置ID中保留`flux_ext1__`前缀是沿用评分助手的命名；各轮输出目录独立，不代表第二、三轮结果来自第一轮。
