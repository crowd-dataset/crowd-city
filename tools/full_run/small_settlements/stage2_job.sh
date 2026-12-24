#!/bin/bash
# One second-stage run of analysis.py (stage2_run.py) in its own folder, detached in tmux.
# Usage: stage2_job.sh WORK MAPPING PARQUET_ROOT   (WORK gets app/, checkpoints/, seg/, run.log, END)
# A dedicated ssh-agent lives only inside this job (key file of this account; nothing printed); it ends with the job.
set -u
WORK=$1; MAPPING=$2; PARQUET=$3
S=$HOME/crowd-city/small2; SPIKE=$HOME/crowd-city/spike/crowd-city
mkdir -p "$WORK/checkpoints" && rm -rf "$WORK/app" && cp -r "$S/code" "$WORK/app" && cd "$WORK/app" || exit 1
echo '[]' > "$WORK/cities.json"
eval "$(ssh-agent -s)" > /dev/null && ssh-add -q "${SSH_KEY:?set SSH_KEY to the key file for the video host}" 2>/dev/null
trap 'ssh-agent -k > /dev/null 2>&1' EXIT
export HF_HOME=$SPIKE/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CROWD_REPO=$HOME/crowd-city/small1/crowd_repo
export CROWD_BATCH_CHECKPOINTS=$WORK/checkpoints CROWD_CSV_WORKERS=${CSV_WORKERS:-8} VIDEO_HOST=${VIDEO_HOST:?set VIDEO_HOST} VIDEO_USER=${VIDEO_USER:?set VIDEO_USER}
export STAGE2_DATA=$S/empty_data STAGE2_PARQUET_DATA=$PARQUET STAGE2_WAYMO_DATASET_PATH=$SPIKE/fin/base/waymo_dataset
echo "$(date '+%F %T') start" >> "$WORK/run.log"
nice -n 10 .venv/bin/python -u tools/full_run/small_settlements/stage2_run.py "$SPIKE/fin/base/config.lin5080" \
  "$MAPPING" "$WORK/cities.json" "$S/videos.tsv" "$WORK" >> "$WORK/run.log" 2>&1
code=$?
cp -p results.pickle "$WORK/" 2>/dev/null; cp -rp _output "$WORK/_output" 2>/dev/null
echo "$(date '+%F %T') exit $code" >> "$WORK/run.log"; echo "$code" > "$WORK/END"
