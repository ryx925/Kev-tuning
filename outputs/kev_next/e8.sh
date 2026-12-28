set -euo pipefail
exec 9>/tmp/ryx_kev_sft.lock
flock 9
python -B e8_train.py
python -B e8_export.py
python -B e8_verify.py verify
echo Done