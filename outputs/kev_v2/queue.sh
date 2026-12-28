#!/bin/bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_PROGRESS_BARS=1
exec 9>/tmp/ryx_kev_sft.lock
flock 9
date -Iseconds
python -B prepare_round.py > prep.log
for name in kev nli qwen ; do
  echo "$(date -Iseconds) start external $name"
  python -B baseline_gpu.py "$name" > "external_$name.log" 2>&1
done
echo "$(date -Iseconds) start train"
python -B train_round.py > train.log 2>&1
echo "$(date -Iseconds) start freeze"
python -B select_round.py > select.log 2>&1
python -B train_round.py --reload > reload.log 2>&1
echo "$(date -Iseconds) finished"

