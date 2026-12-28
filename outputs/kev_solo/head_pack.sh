#!/bin/bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_PROGRESS_BARS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec 9>/tmp/ryx_kev_sft.lock
flock 9
date -Iseconds
test -f details.csv
test -f head/locked.json
python -B score_head.py
python -B export_head.py
python -B check_export.py
for p in head_main head_tight; do
 if [ ! -s "cli_$p.jsonl" ]; then
   python -B "export/$p/judge.py" --input cli_demo_input.jsonl --output "cli_$p.jsonl"
 fi
 python -B check_export.py "$p"
done
date -Iseconds