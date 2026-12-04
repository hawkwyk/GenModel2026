#!/usr/bin/env bash
set -Eeuo pipefail
kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project=$(dirname -- "$kit")
cd -- "$project"
(cd -- "$kit" && sha256sum --quiet -c SHA256SUMS)
exec 9>extension-3.lock
exec 8>current.lock
exec 7>quality.lock
exec 6>extension-1.lock
exec 5>extension-2.lock
if ! flock -n 9 || ! flock -n 8 || ! flock -n 7 || ! flock -n 6 || ! flock -n 5; then
    echo 'Another experiment holds the GPU lock. This job did not start.'
    exit 1
fi
trap 'printf "FAILED\n" > extension-3.status' ERR
printf 'PREFLIGHT\n' > extension-3.status
export HF_HOME="$project/evaluation-cache/huggingface"
export TORCH_HOME="$project/evaluation-cache/torch"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
python="$project/.venv/bin/python"
test -x "$python"
"$python" -u "$kit/run_experiment.py" --project "$project"
printf 'PACKAGING\n' > extension-3.status
cp extension-3.log extension-3/run.log
tar --exclude='__pycache__' -czf FLUX-Extension-3-results.tar.gz extension-3 FLUX-Extension-3
sha256sum FLUX-Extension-3-results.tar.gz | cut -d ' ' -f 1 > FLUX-Extension-3-results.sha256
printf 'COMPLETE\n' > extension-3.status
printf '\nEXTENSION_3_COMPLETE: %s/FLUX-Extension-3-results.tar.gz\n' "$project"
