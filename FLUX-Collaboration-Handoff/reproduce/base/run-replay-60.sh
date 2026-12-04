#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 || $# > 2 )); then
    echo "Usage: bash run-replay-60.sh /absolute/path/to/FLUX.1-dev [output-directory]" >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
model=$1
output=${2:-replay-60}
python=.venv/bin/python
prompt_ids=$("$python" -c '
import json
from pathlib import Path

samples = json.loads(Path("batch-20/run-config.json").read_text())["samples"]
assert len(samples) == len({sample["id"] for sample in samples}) == 20
print("\n".join(sample["id"] for sample in samples))
')
prompt_args=()
while IFS= read -r id; do
    prompt_args+=(--prompt-id "$id")
done <<< "$prompt_ids"

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$python" -u flux-replay.py \
    --model "$model" --teacache-source teacache_upstream.py --source-run batch-20 \
    --output "$output" "${prompt_args[@]}"
