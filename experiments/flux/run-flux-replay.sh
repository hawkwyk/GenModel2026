#!/usr/bin/env bash
set -euo pipefail

run_root="${1:-/root/flux-b}"
runner_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$run_root"
umask 077
run_stamp=$(date +%Y%m%d-%H%M%S)
log_file="replay-$run_stamp.log"
status_file="replay-$run_stamp.status"
output="replay-$run_stamp"
archive="replay-$run_stamp.tar"
printf '%s\n' "STATUS=$status_file" "LOG=$log_file" "ARCHIVE=$archive"
printf 'PREFLIGHT\n' > "$status_file"
trap 'printf "FAILED (%s)\n" "$?" > "$status_file"' ERR

{
    test -x .venv/bin/python
    test -r models/flux-dev/model_index.json
    test -r teacache_upstream.py
    test -r batch-20/run-config.json
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    printf 'RUNNING\n' > "$status_file"
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 timeout -k 10s 12m .venv/bin/python -u         "$runner_dir/flux-replay.py" --model models/flux-dev         --teacache-source teacache_upstream.py --source-run batch-20 --output "$output"
    .venv/bin/python - "$output" <<'PY'
import json
import sys
from pathlib import Path
from PIL import Image

run = Path(sys.argv[1])
config = json.loads((run / 'run-config.json').read_text())
assert len(config['samples']) == 3 and len(config['modes']) == 4
for sample in config['samples']:
    mask = None
    for mode in config['modes']:
        path = run / mode / sample['id']
        with Image.open(path.with_suffix('.png')) as image:
            assert image.size == (1024, 1024)
            image.verify()
        row = json.loads(path.with_suffix('.json').read_text())
        assert (row['prompt_id'], row['seed']) == (sample['id'], sample['seed'])
        if mode == 'baseline':
            continue
        steps = row['full_step_indices']
        if mask is None:
            mask = steps
        assert steps == mask and sum(row['effective_prediction_orders']) == row['cached_steps']
        print(sample['id'], mode, row['seconds'], row['effective_prediction_orders'])
print('Verified 9 replay images, 3 references, and all matched refresh masks')
PY
    tar -cf "$archive.tmp" "$output"
    mv "$archive.tmp" "$archive"
    sha256sum "$archive"
    printf 'COMPLETE\n' > "$status_file"
} >> "$log_file" 2>&1
