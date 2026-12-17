"""List the Argoverse 2 Sensor train/val logs; fetch annotations, poses, calibration (small); list ring_front_center
images (count, bytes); count pedestrian tracks in the front-centre camera's view for >= 3 s. No images fetched.
Out: RUN/argoverse2/meta/<split>/<log>/*.feather, RUN/argoverse2/listing.csv."""
from pathlib import Path
import csv
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import RUN  # noqa: E402
B = "https://argoverse.s3.us-east-1.amazonaws.com"
OUT = RUN / "argoverse2"
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def get(url, tries=5):
    for t in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception:
            if t == tries - 1:
                raise
            time.sleep(2 * (t + 1))


def listing(prefix, delimiter=None):
    keys, prefixes, token = [], [], None
    while True:
        u = f"{B}/?list-type=2&prefix={prefix}" + (f"&delimiter={delimiter}" if delimiter else "")
        if token:
            u += "&continuation-token=" + urllib.parse.quote(token)
        x = ET.fromstring(get(u))
        keys += [(c.find(NS + "Key").text, int(c.find(NS + "Size").text)) for c in x.findall(NS + "Contents")]
        prefixes += [p.find(NS + "Prefix").text for p in x.findall(NS + "CommonPrefixes")]
        if x.find(NS + "IsTruncated").text != "true":
            return keys, prefixes
        token = x.find(NS + "NextContinuationToken").text


def quat_to_R(qw, qx, qy, qz):
    return np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                     [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                     [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def one(split, logp):
    log = logp.rstrip("/").split("/")[-1]
    d = f"{OUT}/meta/{split}/{log}"
    os.makedirs(d, exist_ok=True)
    for rel in ("annotations.feather", "city_SE3_egovehicle.feather", "calibration/egovehicle_SE3_sensor.feather",
                "calibration/intrinsics.feather"):
        f = f"{d}/{rel.split('/')[-1]}"
        if not os.path.exists(f):
            open(f + ".part", "wb").write(get(f"{B}/{logp}{rel}"))
            os.replace(f + ".part", f)
    imgs, _ = listing(f"{logp}sensors/cameras/ring_front_center/")
    maps, _ = listing(f"{logp}map/")
    city = next((re.search(r"____([A-Z]{3})_city", k).group(1) for k, _ in maps if "log_map_archive" in k), "")
    pd.DataFrame({"key": [k for k, _ in imgs], "size": [s for _, s in imgs]}).to_csv(f"{d}/front_center_images.csv",
                                                                                     index=False)
    a = pd.read_feather(f"{d}/annotations.feather")
    ext = pd.read_feather(f"{d}/egovehicle_SE3_sensor.feather").set_index("sensor_name").loc["ring_front_center"]
    K = pd.read_feather(f"{d}/intrinsics.feather").set_index("sensor_name").loc["ring_front_center"]
    Rs = quat_to_R(ext.qw, ext.qx, ext.qy, ext.qz)
    ts = np.array([ext.tx_m, ext.ty_m, ext.tz_m])
    p = a[a.category == "PEDESTRIAN"]
    n3 = 0
    nped = p.track_uuid.nunique()
    if len(p):
        xyz = p[["tx_m", "ty_m", "tz_m"]].to_numpy()
        cam = (xyz - ts) @ Rs  # ego -> camera (R maps camera to ego)
        z = cam[:, 2]
        u = K.fx_px * cam[:, 0] / np.where(z > 0, z, np.nan) + K.cx_px
        v = K.fy_px * cam[:, 1] / np.where(z > 0, z, np.nan) + K.cy_px
        vis = (z > 0.5) & (u >= 0) & (u < K.width_px) & (v >= 0) & (v < K.height_px)
        times = p.loc[vis, "timestamp_ns"].groupby(p.loc[vis, "track_uuid"])
        span = (times.max() - times.min()) / 1e9
        cnt = times.size()
        n3 = int(((span >= 3.0) & (cnt >= 30)).sum())
    return {"split": split, "log": log, "city": city, "front_images": len(imgs), "front_bytes": sum(s for _,
                                                                                                    s in imgs),
            "ped_tracks": int(nped), "ped_tracks_front_3s": n3, "sweeps": int(a.timestamp_ns.nunique())}


rows = []
for split in ("train", "val"):
    _, logs = listing(f"datasets/av2/sensor/{split}/", "/")
    print(split, len(logs), flush=True)
    with ThreadPoolExecutor(8) as ex:
        for i, r in enumerate(ex.map(lambda lg: one(split, lg), logs)):
            rows.append(r)
            if i % 50 == 0:
                print(split, i, r, flush=True)
with open(f"{OUT}/listing.csv", "w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
df = pd.DataFrame(rows)
print("logs", len(df), "with_ped3s", int((df.ped_tracks_front_3s > 0).sum()), "ped3s",
      int(df.ped_tracks_front_3s.sum()), "bytes_all", int(df.front_bytes.sum()), "bytes_with_ped",
      int(df.loc[df.ped_tracks_front_3s > 0, "front_bytes"].sum()))
