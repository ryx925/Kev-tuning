set -euo pipefail
exec 9>/tmp/ryx_kev_sft.lock
flock 9
date
python -B train_grid.py
python -B export_model.py
python -B check_export.py verify
echo done
date