#!/usr/bin/env bash
set -Eeuo pipefail

kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project=$(dirname -- "$kit")
cd -- "$project"
exec 9>quality.lock
if ! flock -n 9; then
    echo "A quality job is already running."
    exit 0
fi
trap 'printf "FAILED\n" > quality.status' ERR
python="$project/.venv/bin/python"
output=$(cat current-output.txt)
test "$(cat current.status)" = COMPLETE
test -f "$output/evaluated-replay60/metrics.jsonl"
printf 'INSTALLING\n' > quality.status

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
printf 'torch==2.8.0\ntorchvision==0.23.0\n' > "$kit/constraints.txt"
"$python" -m pip install --no-cache-dir --timeout 30 --retries 2 \
    --index-url https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple \
    --constraint "$kit/constraints.txt" --requirement "$kit/requirements-eval.txt"

export HF_HOME="$project/evaluation-cache/huggingface"
export TORCH_HOME="$project/evaluation-cache/torch"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=120
export PYTHONUNBUFFERED=1
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_ENDPOINT
printf 'PREPARING_MODELS\n' > quality.status
if [ -f /etc/network_turbo ]; then
    set +u
    source /etc/network_turbo
    set -u
fi
"$python" -u "$kit/prepare_clip.py" "$project/evaluation-models/clip-vit-base-patch32"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
"$python" -u - <<'PY'
import torch
from torchvision.models import alexnet, AlexNet_Weights
assert torch.__version__.split('+')[0] == '2.8.0'
assert torch.cuda.is_available()
model = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1)
print('ALEXNET_READY', flush=True)
PY

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
printf 'SCORING\n' > quality.status
run="$output/evaluated-replay60"
baseline=flowmatch_euler__steps-28__none

"$python" -u "$kit/scripts/evaluate_clip.py" "$run" \
    --config-id "$baseline" --model "$project/evaluation-models/clip-vit-base-patch32" \
    --local-files-only --batch-size 8 --device cuda

for order in 0 1 2; do
    config="flowmatch_euler__steps-28__teacache-replay-$order"
    "$python" -u "$kit/scripts/evaluate_clip.py" "$run" \
        --config-id "$config" --model "$project/evaluation-models/clip-vit-base-patch32" \
        --local-files-only --batch-size 8 --device cuda
    "$python" -u "$kit/scripts/evaluate_lpips.py" "$run" \
        --config-id "$config" --reference "$baseline" --net alex --batch-size 1 --device cuda
done

"$python" -u "$kit/summarize.py" "$run" "$output/analysis"
cp "$project/evaluation-models/clip-vit-base-patch32/download-source.json" "$output/analysis/clip-model-source.json"
"$python" -m pip freeze > "$output/evaluation-environment.txt"
cp current.log "$output/generation.log"
cp quality.log "$output/quality.log"
tar -czf FLUX-Replay-60-scored-results.tar.gz "$output" FLUX-Quality-Kit
sha256sum FLUX-Replay-60-scored-results.tar.gz > FLUX-Replay-60-scored-results.sha256
printf 'COMPLETE\n' > quality.status
printf '\nQUALITY_COMPLETE: FLUX-Replay-60-scored-results.tar.gz\n'
