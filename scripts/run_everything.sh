#!/usr/bin/env bash
# Train every condition to 10 seeds, one condition at a time (parallel runs slow each other
# down a lot), then redo the analysis, exports and explorer data on the results.
#
#   nohup scripts/run_everything.sh > runs/queue.log 2>&1 &
#   tail -f runs/queue.log
#
# Finished seeds are skipped and interrupted ones resume, so it's safe to stop and rerun.
# A condition that fails is reported and the queue moves on.
set -u -o pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python

# Most important first: the training-length control, then conditions with few seeds.
CONDITIONS=(split_long logprob explore resets generalize hard bottleneck iterated_4gen
            ceiling default candidates8)
# Folder prefix under runs/ for each config (where it differs from the config name).
declare -A PREFIX=([iterated_4gen]=iterated [iterated]=iterated_extended)

stamp() { date "+%Y-%m-%d %H:%M:%S"; }

for c in "${CONDITIONS[@]}"; do
  echo "[$(stamp)] === train $c"
  $PY -m invented_speech_project.train --config "configs/$c.yaml" 2>&1 | grep -vE "^step " \
    || echo "[$(stamp)] !!! $c failed"
done

echo "[$(stamp)] === analysis"
for c in split split_long logprob explore resets generalize hard bottleneck iterated_4gen \
         iterated ceiling default candidates8; do
  p=${PREFIX[$c]:-$c}
  ls runs/${p}_seed*/checkpoint.pt >/dev/null 2>&1 || { echo "skip $p (no finished runs)"; continue; }
  echo "[$(stamp)] analyze $p"
  $PY -m invented_speech_project.analyze runs/${p}_seed* --out runs/analysis/$p 2>&1 | tail -3 \
    || echo "[$(stamp)] !!! analyze $p failed"
done

echo "[$(stamp)] === exports + explorer data"
$PY notebooks/export_language.py runs/split_seed* runs/split_long_seed* runs/logprob_seed* \
  runs/explore_seed* runs/resets_seed* runs/generalize_seed* runs/hard_seed* \
  runs/bottleneck_seed* runs/iterated_seed* runs/iterated_extended_seed* runs/ceiling_seed* \
  2>&1 | tail -2
$PY notebooks/build_explorer_data.py 2>&1 | tail -3
$PY presentation/prepare_assets.py 2>&1 | tail -3
echo "[$(stamp)] === all done"
