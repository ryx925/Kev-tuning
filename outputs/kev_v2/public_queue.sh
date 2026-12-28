#!/bin/bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_PROGRESS_BARS=1
exec 9>/tmp/ryx_kev_sft.lock
flock 9
date -Iseconds
test -f run/reload.json
for name in prepare nli kev qwen e1 e2 ; do
  echo "$(date -Iseconds) start public $name"
  python -B public_run.py "$name"
done
echo "$(date -Iseconds) finished"