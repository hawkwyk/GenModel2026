#!/usr/bin/env bash
set -Eeuo pipefail
kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project=$(dirname -- "$kit")
cd -- "$project"
(cd -- "$kit" && sha256sum --quiet -c SHA256SUMS)
bash -n "$kit/run.sh"
if [ -f extension-2.pid ] && kill -0 "$(cat extension-2.pid)" 2>/dev/null; then
    echo 'Extension 2 is already running. No duplicate launch.'
    exit 0
fi
if [ "$(cat extension-2.status 2>/dev/null || true)" = COMPLETE ]; then
    echo 'Extension 2 already completed. Existing results were preserved.'
    exit 0
fi
if [ -f extension-2.log ]; then
    cp extension-2.log "extension-2-previous-$(date +%Y%m%d-%H%M%S).log"
fi
printf 'STARTING\n' > extension-2.status
nohup bash "$kit/run.sh" > extension-2.log 2>&1 < /dev/null &
printf '%s\n' "$!" > extension-2.pid
echo 'EXTENSION_2_STARTED: 80 new damping images, 80 reused controls, passive diagnostics and offline scoring.'
