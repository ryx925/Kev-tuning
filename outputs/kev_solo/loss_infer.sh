#!/bin/bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_PROGRESS_BARS=1
exec 9>/tmp/ryx_kev_sft.lock
flock 9
date -Iseconds
test -f loss/e2.json
python -B select_dev.py --partial
for e in 1 2 ; do
  python -B solo_train.py loss "$e"
done
date -Iseconds