#!/usr/bin/env bash
set -Eeuo pipefail
kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project=$(dirname -- "$kit")
cd -- "$project"
(cd -- "$kit" && sha256sum --quiet -c SHA256SUMS)
bash -n "$kit/run.sh"
if [ -f extension-3.pid ] && kill -0 "$(cat extension-3.pid)" 2>/dev/null; then
    echo 'Extension 3 is already running. No duplicate launch.'
    exit 0
fi
if [ "$(cat extension-3.status 2>/dev/null || true)" = COMPLETE ]; then
    echo 'Extension 3 already completed. Existing results were preserved.'
    exit 0
fi
if [ -f extension-3.log ]; then
    cp extension-3.log "extension-3-previous-$(date +%Y%m%d-%H%M%S).log"
fi
printf 'STARTING\n' > extension-3.status
nohup bash "$kit/run.sh" > extension-3.log 2>&1 < /dev/null &
printf '%s\n' "$!" > extension-3.pid
echo 'EXTENSION_3_STARTED: 80 calibration cases, 480 formal images, frozen parameters and offline scoring.'
