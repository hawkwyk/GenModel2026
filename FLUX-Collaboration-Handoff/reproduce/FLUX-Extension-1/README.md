# FLUX 扩展实验第一批

本包只使用服务器现有的 `.venv`、FLUX 挂载模型和评分模型，不安装依赖、不访问网络、不改旧实验。

| 方法 | 新生成 | 目的 |
| --- | ---: | --- |
| baseline28 | 20 | 重测无缓存计时，逐像素核对队友基线 |
| euler04 / euler08 | 40 | 把采样步数直接减少到对应 TeaCache 的完整计算次数 |
| tea04-r0 | 20 | 同一批重测直接复用，逐像素核对队友结果 |
| tea08-r0/r1/r2 | 60 | 更激进缓存下的阶数对照 |
| uniform04-r0/r1/r2 | 60 | 相同完整计算次数，改为均匀分布刷新位置 |
| tea04-r1/r2 | 复用40 | 复用之前正式实验的图片和记录，单独标记旧批次耗时 |

共生成200张正式图，连同复用的40张形成240张评分表。三个提示词另做原始动态TeaCache0.8对照，检查完整计算位置、时间步与0阶像素完全一致。该验证只保证适配实现正确，不等于重新获得队友原0.8图片的逐像素验证。

`plan.json` 的0.8位置来自队友分支提交 `be2f291a6b493ceaba7ad5a37e90b84c0e99eb76` 的 `reports/flux/cache_events.jsonl`。0.4位置同时与本机handoff逐图JSON核对。所有方法用同一提示词、种子42、BF16、1024×1024、guidance3.5、FlowMatchEuler；缓存方法保持28次迭代。预测使用原实验相同的实际时间步Newton外推，只记录真实完整前向残差。

均匀位置按 `round_half_up(i*27/(K-1))` 计算，含第0、27步。这里均匀的是迭代步索引。少步Euler方法是K次完整Euler迭代，其实际时间步由原FlowMatchEuler调度器产生；K按每条提示词对应原缓存预算确定，所以euler04不同提示词可能使用不同K。

同完整Transformer次数不等于同实际耗时。缓存方法仍有28次轻量运算。所有LPIPS/SSIM/PSNR都与28步无缓存图配对；CLIP是原始余弦相似度。原20条仅是开发集，本批不作独立泛化验证。

## 启动

把目录放到 `/root/flux-experiment/FLUX-Replay-60/FLUX-Extension-1` 后执行：

```bash
cd /root/flux-experiment/FLUX-Replay-60
bash FLUX-Extension-1/start.sh
tail -n 40 -f extension-1.log
```

Ctrl+C只退出tail，不停止后台任务。中断后重跑start.sh会核对已存PNG哈希、配置签名和实际步位置，跳过完整样本；不会忽略一致性失败。若状态FAILED，先查看日志再处理，不要删结果重跑。

原实验要求路径 `results-20261203-112626/replay-60`、`batch-20` 与评分缓存保持原位。至少2GiB磁盘空闲，至少40GiB显存空闲。脚本不保存大张量；复用图片优先硬链接。预计40–60分钟，但挂载读取速度可能延长加载时间。

## 输出

- `extension-1/progress.json`：240条正式记录的完成数，含40条复用。
- `extension-1/validation.json`：三条原动态0.8与固定0阶的一致性证据。
- `extension-1/images/方法/提示词.{png,json}`：原图、耗时、真实完整计算位置、时间步、哈希。
- `extension-1/analysis/summary.csv`：12种方法汇总。
- `extension-1/analysis/paired-comparisons.csv`：相同完整计算次数的LPIPS差值、改善/恶化张数。
- `extension-1/analysis/paired-cases.csv`：逐图配对差值，便于选改善和失败案例。
- `extension-1/analysis/per-image.csv`、`report.json`：逐图指标和口径。
- `FLUX-Extension-1-results.tar.gz` 及 `.sha256`：评分完成后的自包含结果，不含模型或环境。

新方法按提示词轮换执行顺序，每配置先热身2次，每图只计时一次。旧tea04-r1/r2耗时来自上一轮，不能据此比较毫秒级差异。需要正式速度结论时后续另做重复计时。本批结果用于决定阻尼预测、机制诊断和独立新提示词验证的下一步配置。
