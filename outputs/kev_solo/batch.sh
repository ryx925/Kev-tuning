#!/bin/bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_PROGRESS_BARS=1
exec 9>/tmp/ryx_kev_sft.lock
flock 9
date -Iseconds
python -B build_solo.py
for name in hard layers ; do
  echo "$(date -Iseconds) training $name"
  python -B solo_train.py "$name" > "$name.log" 2>&1
  python -B select_dev.py --partial
done
python -B select_dev.py
python -B reload_selected.py
date -Iseconds