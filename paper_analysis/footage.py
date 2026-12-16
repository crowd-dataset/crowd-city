"""Footage per drive, from the lists of the mapping."""
import ast
from collections import defaultdict


def parse_list(text):
    if isinstance(text, list):
        return text
    text = str(text).strip()
    if not text.startswith("["):
        return []
    try:
        return list(ast.literal_eval(text))
    except (ValueError, SyntaxError):
        return [item.strip() for item in text.strip("[]").split(",") if item.strip()]


def drive_hours(mapping):
    """{video: (drive, hours)}: a drive is one channel's videos uploaded on one day.

    A video's length is the end of its last segment in the mapping (a polars DataFrame with the list columns)."""
    lengths, drive_of = {}, {}
    for r in mapping.iter_rows(named=True):
        videos = [str(v) for v in parse_list(r["videos"])]
        channels = [str(v) for v in parse_list(r.get("channel"))]
        uploads = [str(v) for v in parse_list(r.get("upload_date"))]
        ends = parse_list(r.get("end_time"))
        for i, video in enumerate(videos):
            if i >= len(ends) or not ends[i]:
                continue
            end = ends[i] if isinstance(ends[i], list) else parse_list(ends[i])
            if not end:
                continue
            lengths[video] = max(float(x) for x in end) / 3600
            drive_of[video] = (channels[i] if i < len(channels) else video, uploads[i] if i < len(uploads) else "")
    totals = defaultdict(float)
    for video, drive in drive_of.items():
        totals[drive] += lengths[video]
    return {video: (drive, totals[drive]) for video, drive in drive_of.items()}
