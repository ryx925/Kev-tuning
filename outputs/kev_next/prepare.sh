set -euo pipefail
exec 9>/tmp/ryx_kev_sft.lock
flock 9
date
python -B select_dev.py
python -B sftdata/extract.py
python -B -c "import json;assert json.load(open('sftdata/extract.json'))['remaining']==0"
python -B engine.py
for ep in $(python -B -c "import json;print(*sorted(set(r['E1']['step'] for r in json.load(open('base_freeze.json')).values())))"); do
  python -B solo_train.py E1 "$ep"
done
date
echo done