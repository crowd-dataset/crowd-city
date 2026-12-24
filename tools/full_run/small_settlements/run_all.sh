#!/bin/bash
# Box-only pass of the small-settlement extension on this machine (docs/protocol_small_settlements.md).
# Waits for the copy of the new box files, checks it, runs the new segments, then the main sample, merges the
# per-track tables and runs the comparability check (main sample only). CPU only, niced.
# Writes BASE/run.log and BASE/run.END ("exit N").
BASE=${BASE:-$HOME/crowd-city/small1}; W=$BASE/work; CODE=$BASE/code; PY=$CODE/.venv/bin/python
S=$HOME/crowd-city/spike/crowd-city
MODEL=$S/master/waymo_dataset/waymo_processed/calibration_v32/crowd_waymo_pipeline_model.json
WORKERS=${WORKERS:-12}
export CROWD_REPO=$BASE/crowd_repo
rm -f $BASE/run.END
fail() { echo "FAILED: $1 $(date -u +%FT%TZ)"; echo "exit 1" > $BASE/run.END; exit 1; }
cd $CODE || fail "no code folder"
{
echo "start $(date -u +%FT%TZ) host $(hostname) workers $WORKERS"
while [ ! -f $BASE/copy.END ]; do sleep 60; done
grep -q "exit 0" $BASE/copy.END || fail "copy ended with $(cat $BASE/copy.END)"
$PY - <<PYEOF || fail "copy check"
import os, pandas as pd
s = pd.read_csv("$W/selection_segments.csv.gz"); s = s[s.has_box_file]
bad = [r.stem for r in s.itertuples() if not os.path.exists(f"$BASE/boxes/{r.stem}.csv")
       or os.path.getsize(f"$BASE/boxes/{r.stem}.csv") != int(r.bbox_bytes)]
print(f"copy check: {len(s)} files listed, {len(bad)} missing or of another size than in the listing", bad[:10])
raise SystemExit(1 if len([b for b in bad if not os.path.exists(f"$BASE/boxes/{b}.csv")]) else 0)
PYEOF
echo "new segments $(date -u +%FT%TZ)"
nice -n 10 $PY -m tools.full_run.small_settlements.box_pass run --segments $W/new_segments.csv.gz --boxes $BASE/boxes \
    --out $W/new --model $MODEL --rate name --workers $WORKERS || fail "new pass"
nice -n 10 $PY -m tools.full_run.small_settlements.box_pass merge --segments $W/new_segments.csv.gz --out $W/new \
    --table $W/tracks_new.csv.gz || fail "new merge"
echo "main sample $(date -u +%FT%TZ)"
nice -n 10 $PY -m tools.full_run.small_settlements.box_pass run --segments $W/main_segments.csv.gz \
    --boxes $S/vlm/base/parquet/bbox --out $W/main --model $MODEL --rate name --workers $WORKERS || fail "main pass"
nice -n 10 $PY -m tools.full_run.small_settlements.box_pass merge --segments $W/main_segments.csv.gz --out $W/main \
    --table $W/tracks_main.csv.gz || fail "main merge"
$PY -c "
import pandas as pd
pd.concat([pd.read_csv('$W/tracks_new.csv.gz'), pd.read_csv('$W/tracks_main.csv.gz')]).to_csv('$W/tracks_box_only.csv.gz', index=False, float_format='%.6g')
" || fail "joined table"
$PY -m tools.full_run.small_settlements.comparability --box $W/tracks_main.csv.gz --tracks-v2 $W/tracks_v2.csv.gz \
    --out $W/comparability.csv || fail "comparability"
sha256sum $W/tracks_new.csv.gz $W/tracks_main.csv.gz $W/tracks_box_only.csv.gz
echo "job crowd-city-small1-run ended $(date -u +%FT%TZ)"
echo "exit 0" > $BASE/run.END
} >> $BASE/run.log 2>&1
