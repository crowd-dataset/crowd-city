#!/bin/bash
# Queue of the expansion run on this machine: chunks in the order of CHUNKS_CSV (columns chunk,tier), each a finished
# unit in BASE/chunks/NAME (segments.csv.gz, mapping.csv, copy_list.txt for tiers 1 and 3).
# Per chunk: (tiers 1, 3) copy its box files from the file server (one rsync reader, niced, retried) and run the box
# pass (box rule, step frequency, conversion to Parquet); (tier 2) link the Parquet files of stage 1; then analysis.py
# with the second stage's code and settings up to the crossing-speed report (expand_run.py; figures off), video
# windows read over SFTP (at most 2 readers). Counts of the chunk go to BASE/counts.csv (no speeds).
# A chunk is done when NAME/DONE exists; a restart resumes (copy, box pass and analysis.py skip finished work).
# BASE/STOP ends the queue after the current chunk. A tier's last chunk writes BASE/TIER<k>_DONE, the whole queue
# BASE/ALL_DONE; a chunk that fails after its retries writes BASE/FAILED and the queue stops.
# Usage: expand_queue.sh BASE CHUNKS_CSV   (E/env.sh sets VIDEO_HOST, VIDEO_USER, SSH_KEY, BOX_SOURCE)
# Environment (defaults: the first expansion run): EXPAND_HOME (E: code and env.sh), EXPAND_MAPPING (the mapping the
# chunks were planned on), EXPAND_LISTING (video files of the file host), EXPAND_ROOM (folders whose finished chunks'
# box CSV copies may be deleted when the disk is below MIN_FREE_GB; default: none besides the current chunk's).
set -u
BASE=$1; LIST=$2
E=${EXPAND_HOME:-$HOME/crowd-city/expand1}; S1=$HOME/crowd-city/small1; S2=$HOME/crowd-city/small2; SPIKE=$HOME/crowd-city/spike/crowd-city
CODE=$E/code; PY=$CODE/.venv/bin/python
MODEL=$SPIKE/master/waymo_dataset/waymo_processed/calibration_v32/crowd_waymo_pipeline_model.json
MAPPING=${EXPAND_MAPPING:-$E/mapping_e32f96dc.csv}
LISTING=${EXPAND_LISTING:-$E/lists/videos_2026-12-24.tsv}
ROOM=${EXPAND_ROOM:-}
MIN_FREE_GB=250; WORKERS=${WORKERS:-12}
LOG=$BASE/queue.log
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
. "$E/env.sh"
export VIDEO_HOST VIDEO_USER BOX_SOURCE CROWD_REPO=$S1/crowd_repo   # CROWD timing helper (box_frames.py)
exec 9> "$BASE/queue.lock"; flock -n 9 || { log "another queue driver holds the lock; exit"; exit 0; }
eval "$(ssh-agent -s)" > /dev/null && ssh-add -q "$SSH_KEY" 2>/dev/null
trap 'ssh-agent -k > /dev/null 2>&1' EXIT

host_up() {  # wait until the file server answers (up to 12 h)
    local i
    for i in $(seq 1 144); do
        ssh -n -o BatchMode=yes -o ConnectTimeout=20 "${BOX_SOURCE%%:*}" true 2>/dev/null && return 0
        [ "$i" = 1 ] && log "file server not reachable; waiting"
        sleep 300
    done
    return 1
}
free_gb() { df -BG --output=avail "$BASE" | tail -1 | tr -dc 0-9; }
fail() { log "FAILED chunk $1: $2"; echo "$1 $2 $(date '+%F %T')" > "$BASE/FAILED"; exit 1; }

copy_boxes() {  # copy_boxes CHUNKDIR
    local C=$1 a rc
    mkdir -p "$C/boxes"
    for a in $(seq 1 30); do
        host_up || return 1
        nice -n 10 rsync -a --partial --timeout=600 --files-from="$C/copy_list.txt" \
            --rsync-path="nice -n 19 ionice -c2 -n7 rsync" "$BOX_SOURCE" "$C/boxes/" >> "$C/copy.log" 2>&1
        rc=$?
        echo "attempt $a rsync exit $rc $(date '+%F %T')" >> "$C/copy.log"
        [ $rc -eq 0 ] && return 0
        if [ $rc -eq 23 ]; then   # some files are no longer on the server: run the chunk without them
            ( cd "$C/boxes" && while read -r f; do [ -s "$f" ] || echo "$f"; done < ../copy_list.txt ) > "$C/missing_boxes.txt"
            [ -s "$C/missing_boxes.txt" ] && return 0
        fi
        sleep 300
    done
    return 1
}

leave_out() {  # leave_out CHUNKDIR NAME: drop the segments listed in missing_boxes.txt; mapping restricted again
    local C=$1
    [ -s "$C/missing_boxes.txt" ] || return 0
    "$PY" - "$C" <<'PYEOF' || fail "$2" "segment list without missing box files"
import sys, pandas as pd
C = sys.argv[1]
gone = {l.strip()[:-4] for l in open(f"{C}/missing_boxes.txt") if l.strip()}
s = pd.read_csv(f"{C}/segments.csv.gz"); s[~s.stem.isin(gone)].to_csv(f"{C}/segments_run.csv.gz", index=False)
print("left out (box file gone or unreadable):", len(gone))
PYEOF
    ( cd "$CODE" && "$PY" tools/full_run/small_settlements/stage2_mapping.py "$MAPPING" \
        "$C/segments_run.csv.gz" "$C/mapping_run.csv" >> "$LOG" 2>&1 ) || fail "$2" "mapping without missing box files"
    MAP=$C/mapping_run.csv
    log "chunk $2: $(wc -l < "$C/missing_boxes.txt") box files gone from the file server or unreadable, left out"
}

unreadable() {  # unreadable CHUNKDIR: add box files that failed to parse to missing_boxes.txt; at most 5, no other error
    local C=$1 f n=0
    for f in "$C"/box/errors/*.txt; do
        [ -f "$f" ] && grep -q '_convert_one' "$f" && grep -q '^polars.exceptions.ComputeError: could not parse' "$f" || return 1
        n=$((n + 1))
    done
    [ $n -ge 1 ] && [ $n -le 5 ] || return 1
    for f in "$C"/box/errors/*.txt; do echo "$(basename "$f" .txt).csv" >> "$C/missing_boxes.txt"; done
    mkdir -p "$C/box/unreadable" && mv "$C"/box/errors/*.txt "$C/box/unreadable/"
}

box_pass() {  # box_pass CHUNKDIR
    local C=$1
    ( cd "$CODE" && nice -n 10 "$PY" -m tools.full_run.small_settlements.box_pass run --segments "$C/segments_run.csv.gz" \
        --boxes "$C/boxes" --out "$C/box" --model "$MODEL" --rate name --workers "$WORKERS" >> "$C/box.log" 2>&1 &&
      nice -n 10 "$PY" -m tools.full_run.small_settlements.box_pass merge --segments "$C/segments_run.csv.gz" \
        --out "$C/box" --table "$C/tracks_box.csv.gz" >> "$C/box.log" 2>&1 )
}

run_analysis() {  # run_analysis CHUNKDIR MAPPING
    local C=$1 M=$2 W=$1/run code
    mkdir -p "$W/checkpoints" && rm -rf "$W/app" && cp -r "$CODE" "$W/app" || return 1
    echo '[]' > "$W/cities.json"
    ( cd "$W/app" &&
      export HF_HOME=$SPIKE/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CROWD_REPO=$S1/crowd_repo \
             CROWD_BATCH_CHECKPOINTS=$W/checkpoints CROWD_CSV_WORKERS=8 \
             STAGE2_DATA=$S2/empty_data STAGE2_PARQUET_DATA=$C/pq STAGE2_WAYMO_DATASET_PATH=$SPIKE/fin/base/waymo_dataset &&
      echo "$(date '+%F %T') start" >> "$W/run.log" &&
      nice -n 10 .venv/bin/python -u tools/full_run/small_settlements/expand_run.py "$SPIKE/fin/base/config.lin5080" \
          "$M" "$W/cities.json" "$LISTING" "$W" >> "$W/run.log" 2>&1 )
    code=$?
    echo "$(date '+%F %T') exit $code" >> "$W/run.log"
    cp -p "$W/app/results.pickle" "$W/" 2>/dev/null; rm -rf "$W/_output"; cp -rp "$W/app/_output" "$W/_output" 2>/dev/null
    [ -f "$W/SPEED_REPORT_DONE" ] && [ -f "$W/_output/crossing_speed/crowd_crossing_speed_tracks.csv" ] && return 0
    # analysis.py's own end for a run without any crossing (small chunks only): a finished chunk with no crossing
    if [ $code -eq 0 ] && tail -n "+$(grep -n ' start$' "$W/run.log" | tail -1 | cut -d: -f1)" "$W/run.log" |
            grep -q 'No speed and time data to analyse.'; then
        date '+%F %T' > "$W/NO_CROSSINGS"; return 0
    fi
    return 1
}

make_room() {  # box CSV copies of finished chunks (DONE) in the ROOM folders, oldest first, until MIN_FREE_GB + 30
    local d
    [ -n "$ROOM" ] || return 0
    for d in $(for r in $ROOM; do ls -dtr "$r"/chunks/*/boxes 2>/dev/null; done); do
        [ "$(free_gb)" -ge $((MIN_FREE_GB + 30)) ] && return 0
        [ -f "$(dirname "$d")/DONE" ] || continue
        rm -rf "$d" && log "box CSV copies of finished chunk $d deleted (disk)"
    done
}

counts() {  # counts CHUNK TIER CHUNKDIR: counts only
    "$PY" - "$1" "$2" "$3" "$BASE/counts.csv" <<'PYEOF'
import json, os, sys, pandas as pd
name, tier, C, out = sys.argv[1:5]
seg = pd.read_csv(f"{C}/segments_run.csv.gz")
f = f"{C}/run/_output/crossing_speed/crowd_crossing_speed_tracks.csv"
t = (pd.read_csv(f, usecols=["source_id", "speed_status"]) if os.path.exists(f) and not os.path.exists(f"{C}/run/NO_CROSSINGS")
     else pd.DataFrame(columns=["source_id", "speed_status"]))
r = {"chunk": name, "tier": int(tier), "segments": len(seg), "hours": round(seg.duration_s.sum() / 3600, 2),
     "localities": seg.locality_id.nunique(), "road_rule_picks": len(t), "valid_crossings": int((t.speed_status == "valid").sum()),
     "segments_with_valid_crossing": int(t[t.speed_status == "valid"].source_id.nunique())}
if os.path.exists(f"{C}/tracks_box.csv.gz"):
    b = pd.read_csv(f"{C}/tracks_box.csv.gz", usecols=["valid", "box_rule_crosser"])
    r.update({"person_tracks": len(b), "valid_step_frequency_name_rate": int(b.valid.sum()),
              "box_rule_crossers": int(b.box_rule_crosser.sum())})
import re
log = open(f"{C}/run/run.log", errors="replace").read()
for k in ("videos_unresolved", "videos_fps_unprobed", "rejected_unverifiable"):
    v = re.findall(rf"diagnostic: {k}=(\d+)", log)
    r[k] = int(v[-1]) if v else 0
json.dump(r, open(f"{C}/counts.json", "w"), indent=1)
pd.DataFrame([r]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
print(r)
PYEOF
}

log "queue start: $LIST (pid $$)"
while IFS=, read -r -u 3 NAME TIER REST; do   # list on fd 3: ssh and rsync inside read stdin
    C=$BASE/chunks/$NAME
    [ -f "$C/DONE" ] && continue
    if [ -f "$BASE/STOP" ]; then log "STOP file found: queue ends before $NAME"; exit 0; fi
    log "chunk $NAME (tier $TIER) start"
    cp "$C/segments.csv.gz" "$C/segments_run.csv.gz" 2>/dev/null; MAP=$C/mapping.csv
    rm -f "$C/run/SPEED_REPORT_DONE" "$C/run/NO_CROSSINGS"
    if [ "$TIER" != 2 ]; then
        make_room
        copy_boxes "$C" || fail "$NAME" "copy of box files"
        leave_out "$C" "$NAME"
        if ! box_pass "$C"; then   # box files that cannot be parsed (damaged on the file server): left out, once
            unreadable "$C" || fail "$NAME" "box pass"
            leave_out "$C" "$NAME"
            box_pass "$C" || fail "$NAME" "box pass"
        fi
        SRC=$C/box/parquet
    else
        SRC=$S1/work/new/parquet
    fi
    mkdir -p "$C/pq/bbox"
    "$PY" -c "
import os, sys, pandas as pd
src, dst = sys.argv[1], sys.argv[2]
n = 0
for s in pd.read_csv(sys.argv[3]).stem:
    a, b = f'{src}/{s}.parquet', f'{dst}/{s}.parquet'
    if os.path.exists(a) and not os.path.exists(b):
        os.link(a, b); n += 1
print('linked', n)" "$SRC" "$C/pq/bbox" "$C/segments_run.csv.gz" >> "$LOG" 2>&1 || fail "$NAME" "Parquet links"
    ok=0
    for a in 1 2 3 4 5 6; do
        host_up || fail "$NAME" "file server unreachable for 12 h"
        if run_analysis "$C" "$MAP"; then
            # a file server lost during the run: run again (finished road labels and checkpoints are reused)
            if ssh -n -o BatchMode=yes -o ConnectTimeout=20 "$VIDEO_USER@$VIDEO_HOST" true 2>/dev/null; then ok=1; break; fi
            log "chunk $NAME: file server lost at the end of attempt $a; run again"
            rm -f "$C/run/SPEED_REPORT_DONE"
        else
            log "chunk $NAME: analysis attempt $a failed (see $C/run/run.log)"
        fi
        sleep 600
    done
    [ $ok = 1 ] || fail "$NAME" "analysis.py after 6 attempts"
    counts "$NAME" "$TIER" "$C" >> "$LOG" 2>&1 || fail "$NAME" "counts"
    rm -rf "$C/run/app"
    if [ "$(free_gb)" -lt "$MIN_FREE_GB" ] && [ -d "$C/boxes" ]; then rm -rf "$C/boxes"; log "chunk $NAME: box CSV copies deleted (disk)"; fi
    date '+%F %T' > "$C/DONE"
    log "chunk $NAME done"
    last=$(awk -F, -v t="$TIER" 'NR > 1 && $2 == t {c = $1} END {print c}' "$LIST")
    [ "$NAME" = "$last" ] && { date '+%F %T' > "$BASE/TIER${TIER}_DONE"; log "tier $TIER done"; }
done 3< <(tail -n +2 "$LIST")
if [ ! -f "$BASE/STOP" ] && [ ! -f "$BASE/FAILED" ]; then
    all=1; for c in $(tail -n +2 "$LIST" | cut -d, -f1); do [ -f "$BASE/chunks/$c/DONE" ] || all=0; done
    [ $all = 1 ] && { date '+%F %T' > "$BASE/ALL_DONE"; log "queue done"; }
fi
