#!/bin/bash
set -eu
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_PROGRESS_BARS=1
exec 9>/tmp/ryx_kev_sft.lock
flock 9
date -Iseconds
for arg in "$@"; do
 echo "$(date -Iseconds) starting $arg"
 if [[ $arg == cross ]]; then
  python -B ../sft_cross_genre/infer.py > ../sft_cross_genre/resume.log 2>&1
 else
  python -B experiment.py "$arg" > "$arg.log" 2>&1
 fi
 echo "$(date -Iseconds) finished $arg"
done
