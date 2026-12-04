#!/usr/bin/env bash
set -Eeuo pipefail
kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project=$(dirname -- "$kit")
cd -- "$project"
(cd -- "$kit" && sha256sum --quiet -c SHA256SUMS)
bash -n "$kit/run.sh"
if [ -f extension-1.pid ] && kill -0 "$(cat extension-1.pid)" 2>/dev/null; then
    echo 'Extension process is already running. No duplicate launch.'
    exit 0
fi
if [ "$(cat extension-1.status 2>/dev/null || true)" = COMPLETE ]; then
    echo 'This batch already completed. Results were preserved.'
    exit 0
fi
if [ -f extension-1.log ]; then
    cp extension-1.log "extension-1-previous-$(date +%Y%m%d-%H%M%S).log"
fi
printf 'STARTING\n' > extension-1.status
nohup bash "$kit/run.sh" > extension-1.log 2>&1 < /dev/null &
printf '%s\n' "$!" > extension-1.pid
echo 'EXTENSION_STARTED: existing model/environment; automatic resume, scoring and archive.'
echo "Log: $project/extension-1.log"
