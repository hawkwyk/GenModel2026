#!/usr/bin/env bash
set -Eeuo pipefail
kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project=$(dirname -- "$kit")
cd -- "$project"
(cd -- "$kit" && sha256sum --quiet -c SHA256SUMS)
exec 9>extension-1.lock
exec 8>current.lock
exec 7>quality.lock
if ! flock -n 9 || ! flock -n 8 || ! flock -n 7; then
    echo 'Another experiment or evaluation job holds the GPU lock. This job did not start.'
    exit 1
fi
trap 'printf "FAILED\n" > extension-1.status' ERR
printf 'PREFLIGHT\n' > extension-1.status
export HF_HOME="$project/evaluation-cache/huggingface"
export TORCH_HOME="$project/evaluation-cache/torch"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
python="$project/.venv/bin/python"
test -x "$python"
"$python" -u "$kit/experiment.py" --project "$project"
printf 'PACKAGING\n' > extension-1.status
cp extension-1.log extension-1/run.log
tar -czf FLUX-Extension-1-results.tar.gz extension-1 FLUX-Extension-1
sha256sum FLUX-Extension-1-results.tar.gz | cut -d ' ' -f 1 > FLUX-Extension-1-results.sha256
printf 'COMPLETE\n' > extension-1.status
printf '\nEXTENSION_COMPLETE: %s/FLUX-Extension-1-results.tar.gz\n' "$project"
