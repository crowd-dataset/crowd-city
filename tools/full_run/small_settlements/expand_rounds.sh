#!/bin/bash
# Further rounds of the expansion run (docs/protocol_expansion.md, continuation points 7 to 9), run by cron every
# 10 minutes on the run machine; a plain shell loop, it reads counts only.
#
# X = ~/crowd-city/expand2 (code/, env.sh, crowd.git, rounds/R<nn>/). Each call:
#   - does nothing unless X/ENABLED exists, and nothing while X/STOP or a FAILED file of any round exists;
#   - waits for the first run (expand1/ALL_DONE) and runs one queue at a time (tmux crowd-city-expand2);
#   - restarts the current round's queue if it is unfinished and its tmux session is gone;
#   - when the last round is finished (or none exists), at most once a day: fetches the CROWD mapping (newest commit,
#     public repository, no login), lists the box files and the video files of the file host (one niced reader each),
#     plans round n+1 (expand_round.py: same selection rule, every earlier run counted as processed by time overlap)
#     and starts it if at least MIN_HOURS are ready; otherwise the plan is dropped and logged.
# Log: X/rounds.log (counts only). The queue of a round is expand_queue.sh with this round's mapping and listing.
# Tests: DRY_RUN=1 (no queue started), LISTINGS_FROM=DIR (listings copied from DIR), EXPAND1, EXPAND2 (folders).
set -u
X=${EXPAND2:-$HOME/crowd-city/expand2}
E1=${EXPAND1:-$HOME/crowd-city/expand1}
MIN_HOURS=${MIN_HOURS:-20}
REPO_URL=https://github.com/crowd-dataset/crowd.git
SESSION=${EXPAND2_SESSION:-crowd-city-expand2}
LOG=$X/rounds.log
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }

[ -f "$X/ENABLED" ] || exit 0
[ -f "$X/STOP" ] && exit 0
[ -f "$X/FAILED" ] && exit 0
ls "$X"/rounds/*/FAILED > /dev/null 2>&1 && exit 0
[ -f "$E1/ALL_DONE" ] || exit 0
exec 8> "$X/rounds.lock"; flock -n 8 || exit 0
tmux has-session -t "=$SESSION" 2>/dev/null && exit 0
tmux has-session -t "=${EXPAND1_SESSION:-crowd-city-expand1}" 2>/dev/null && exit 0

PY=$X/code/.venv/bin/python
. "$X/env.sh"
start() {  # start ROUNDDIR
    local R=$1 rooms
    if [ -n "${DRY_RUN:-}" ]; then log "DRY_RUN: queue of $(basename "$R") not started"; return 0; fi
    rooms="$E1 $(ls -d "$X"/rounds/R* 2>/dev/null | tr '\n' ' ')"
    tmux new-session -d -s "$SESSION" "EXPAND_HOME=$X EXPAND_MAPPING=$R/mapping.csv EXPAND_LISTING=$R/videos.tsv \
        EXPAND_ROOM='$rooms' bash $X/code/tools/full_run/small_settlements/expand_queue.sh $R $R/chunks.csv"
    log "queue of $(basename "$R") started"
}

last=$(ls -d "$X"/rounds/R[0-9][0-9] 2>/dev/null | sort | tail -1)
if [ -n "$last" ] && [ ! -f "$last/ALL_DONE" ]; then
    start "$last"; exit 0
fi

today=$(date +%F)
[ "$(cat "$X/last_plan" 2>/dev/null)" = "$today" ] && exit 0
echo "$today" > "$X/last_plan"
n=2; [ -n "$last" ] && n=$((10#$(basename "$last" | tr -dc 0-9) + 1))
R=$X/rounds/$(printf 'R%02d' "$n"); T=$R.plan
rm -rf "$T"; mkdir -p "$T"
G=$X/crowd.git
if [ ! -d "$G" ]; then
    git init -q --bare "$G" && git --git-dir="$G" remote add origin "$REPO_URL" &&
        git --git-dir="$G" config remote.origin.promisor true &&
        git --git-dir="$G" config remote.origin.partialclonefilter blob:none
fi
if ! timeout 900 git --git-dir="$G" fetch -q --filter=blob:none origin HEAD 2>> "$LOG"; then
    log "plan $(basename "$R"): mapping fetch failed; next try tomorrow"; rm -rf "$T"; exit 0
fi
commit=$(git --git-dir="$G" rev-parse FETCH_HEAD)
timeout 900 git --git-dir="$G" show "$commit:mapping.csv" > "$T/mapping.csv" 2>> "$LOG" ||
    { log "plan $(basename "$R"): mapping.csv of $commit not read"; rm -rf "$T"; exit 0; }
BOXDIR=${BOX_SOURCE#*:}
if [ -n "${LISTINGS_FROM:-}" ]; then   # test only: listings copied from a folder, the file host is not read
    cp "$LISTINGS_FROM/bbox_listing.txt.gz" "$LISTINGS_FROM/videos.tsv" "$T/"
else
timeout 1800 ssh -n -i "$SSH_KEY" -o BatchMode=yes "${BOX_SOURCE%%:*}" \
    "nice -n 19 ionice -c2 -n7 find ${BOXDIR%/} -maxdepth 1 -name '*.csv' -printf '%f\n'" 2>> "$LOG" |
    gzip > "$T/bbox_listing.txt.gz"
[ "${PIPESTATUS[0]}" = 0 ] || { log "plan $(basename "$R"): box listing failed"; rm -rf "$T"; exit 0; }
timeout 1800 ssh -n -i "$SSH_KEY" -o BatchMode=yes "${BOX_SOURCE%%:*}" "for d in crowd-tue-3 crowd-tue-4 crowd-tue-5 TraffCOCO; do \
    nice -n 19 ionice -c2 -n7 find /media/salam/\$d/pedestrians-in-youtube/videos -maxdepth 1 -name '*.mp4' \
    -printf '%p\t%s\n'; done" > "$T/videos.tsv" 2>> "$LOG" ||
    { log "plan $(basename "$R"): video listing failed"; rm -rf "$T"; exit 0; }
fi
earlier="$E1$(for r in $(ls -d "$X"/rounds/R[0-9][0-9] 2>/dev/null | sort); do printf ',%s' "$r"; done)"
( cd "$X/code" && nice -n 10 "$PY" -m tools.full_run.small_settlements.expand_round --round "$n" \
    --mapping "$T/mapping.csv" --mapping-commit "$commit" --bbox-listing "$T/bbox_listing.txt.gz" \
    --video-listing "$T/videos.tsv" --repo "$X/stored" --earlier "$earlier" --out "$T" > "$T/plan.log" 2>&1 ) ||
    { log "plan $(basename "$R"): planner failed (see $T/plan.log)"; echo "plan $(date '+%F %T')" > "$X/FAILED"; exit 1; }
hours=$("$PY" -c "import json; print(json.load(open('$T/summary.json'))['round']['hours'])")
line=$("$PY" -c "import json; s=json.load(open('$T/summary.json')); r=s['round']; w=s['clean_without_box_file_below_cap']
print(f\"{r['segments']} segments, {r['hours']} h, {r['localities']} localities ({r['new_localities']} new), \
{r['countries']} countries, {r['chunks']} chunks; waiting for box files {w['hours']} h\")")
if "$PY" -c "import sys; sys.exit(0 if $hours >= $MIN_HOURS else 1)"; then
    mv "$T" "$R" && ln -s ../../code "$R/code" && cp "$X/env.sh" "$R/env.sh"
    log "round $(basename "$R") planned on CROWD $commit: $line"
    start "$R"
else
    log "no round today (under $MIN_HOURS h ready) on CROWD $commit: $line"
    mkdir -p "$X/plans" && cp "$T/summary.json" "$X/plans/$(basename "$R")_$today.json"; rm -rf "$T"
fi
