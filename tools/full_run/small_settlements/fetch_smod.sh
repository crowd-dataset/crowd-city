#!/bin/bash
# Fetch the GHS-SMOD grid (R2023A, epoch 2020, 1 km, Mollweide; European Commission, JRC; public) into DEST,
# retrying every 15 min while the JRC server is unavailable (at most 3 days). Writes DEST/fetch.log and
# DEST/fetch.END ("exit 0" when the zip is complete and unpacks and the class of every locality is in
# DEST/locality_smod.csv). The lookup uses DEST/.venv (rasterio, pyproj, pandas).
DEST=${1:-$HOME/crowd-city/small1/smod}
URL=https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_SMOD_GLOBE_R2023A/GHS_SMOD_E2020_GLOBE_R2023A_54009_1000/V2-0/GHS_SMOD_E2020_GLOBE_R2023A_54009_1000_V2_0.zip
ZIP=$DEST/$(basename $URL)
mkdir -p $DEST; rm -f $DEST/fetch.END
for i in $(seq 1 288); do
    code=$(curl -s -o /dev/null -w "%{http_code}" -I -m 60 "$URL")
    echo "$(date -u +%FT%TZ) try $i head $code" >> $DEST/fetch.log
    if [ "$code" = "200" ]; then
        curl -sS -fL -C - -m 3600 -o "$ZIP" "$URL" >> $DEST/fetch.log 2>&1
        if unzip -tq "$ZIP" >> $DEST/fetch.log 2>&1; then
            (cd $DEST && unzip -oq "$ZIP" && sha256sum "$(basename $ZIP)" > zip.sha256)
            TIF=$(ls $DEST/*.tif | head -1)
            $DEST/.venv/bin/python $HOME/crowd-city/small1/code/tools/full_run/small_settlements/smod_classes.py \
                --grid "$TIF" --mapping $HOME/crowd-city/spike/crowd-city/vlm/base/mapping-2026-10-28.csv \
                --out $DEST/locality_smod.csv >> $DEST/fetch.log 2>&1 || { echo "exit 2" > $DEST/fetch.END; exit 2; }
            echo "exit 0" > $DEST/fetch.END; exit 0
        fi
    fi
    sleep 900
done
echo "exit 1" > $DEST/fetch.END
