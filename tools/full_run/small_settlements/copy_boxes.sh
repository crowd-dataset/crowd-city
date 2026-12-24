#!/bin/bash
# Copy the box files of the small-settlement extension from the file server's drive (lin4080) to this machine.
# Copy only: one rsync reader, low CPU and disk priority on the file server, resumable (complete files are skipped),
# retried until it succeeds. Usage: copy_boxes.sh LIST DEST   (LIST: one box-file name per line)
# Writes DEST/../copy.log, DEST/../copy.END ("exit N") when it stops.
LIST="$1"; DEST="$2"; SRC="${BOX_SOURCE:?set BOX_SOURCE to host:/path/of/the/box/files/}"
BASE="$(dirname "$DEST")"; mkdir -p "$DEST"; rm -f "$BASE/copy.END"
for attempt in $(seq 1 50); do
    echo "attempt $attempt start $(date -u +%FT%TZ)" >> "$BASE/copy.log"
    nice -n 10 rsync -a --partial --timeout=600 --files-from="$LIST" \
        --rsync-path="nice -n 19 ionice -c2 -n7 rsync" "$SRC" "$DEST/" >> "$BASE/copy.log" 2>&1
    rc=$?
    echo "attempt $attempt rsync exit $rc $(date -u +%FT%TZ)" >> "$BASE/copy.log"
    [ $rc -eq 0 ] && break
    sleep 120
done
echo "exit $rc" > "$BASE/copy.END"
