"""The localities and the three measures: crossing speed, and the step frequency of people crossing the road and of
people on footpaths, one row per pedestrian track."""
import ast
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from utils.city_size.regression import SlopeModel

MEASURES = {"P_speed": "Crossing speed", "sf_v2_crossers": "Step frequency, crossers",
            "sf_v2_footpath": "Step frequency, footpaths"}
DRIVE_LIMIT_HOURS = 4.5        # tracks of longer drives are left out (a drive is one channel's uploads of one day)
MINIMUM_TRACKS = 50            # a locality enters with at least this many tracks
LOWER_MINIMUM_TRACKS, HIGHER_MINIMUM_TRACKS = 30, 100
SPLIT_HALVES = 200          # random splits of the videos of a locality into halves (reliability)


def split_list(text):
    """Items of a list of bare words as the mapping stores them, e.g. "[a,b]"."""
    text = str(text).strip()
    return [x.strip() for x in text.strip("[]").split(",") if x.strip()] if text.startswith("[") else []


def split_nested(text):
    """Numbers of a nested list, e.g. "[[1,2],[3]]"."""
    return [[float(v) for v in g.split(",") if v.strip()] for g in re.findall(r"\[([^\[\]]*)\]", str(text)[1:-1])]


def _parse_list(text):
    text = str(text).strip()
    if not text.startswith("["):
        return []
    try:
        return list(ast.literal_eval(text))
    except (ValueError, SyntaxError):
        return [item.strip() for item in text.strip("[]").split(",") if item.strip()]


def drives(mapping):
    """{video: (drive, hours)}: a drive is one channel's videos uploaded on one day. A video's length is the end of its
    last segment in the mapping."""
    lengths, drive_of = {}, {}
    for r in mapping.itertuples():
        videos = [str(v) for v in _parse_list(r.videos)]
        channels = [str(v) for v in _parse_list(r.channel)]
        uploads = [str(v) for v in _parse_list(r.upload_date)]
        ends = _parse_list(r.end_time)
        for i, video in enumerate(videos):
            if i >= len(ends) or not ends[i]:
                continue
            end = ends[i] if isinstance(ends[i], list) else _parse_list(ends[i])
            if not end:
                continue
            lengths[video] = max(float(x) for x in end) / 3600
            drive_of[video] = (channels[i] if i < len(channels) else video, uploads[i] if i < len(uploads) else "")
    totals = defaultdict(float)
    for video, drive in drive_of.items():
        totals[drive] += lengths[video]
    return {video: (drive, totals[drive]) for video, drive in drive_of.items()}


def drive_hours(mapping):
    """{video: hours of footage of its drive}."""
    return {video: hours for video, (_, hours) in drives(mapping).items()}


def locality_table(src, mapping):
    """One row per locality: place, populations (mapping and GHSL urban centre), density, income."""
    info = mapping.set_index("id")[["locality", "country", "iso3", "continent", "lat", "lon",
                                    "population_locality"]].copy()
    match = src.csv("localities/ghsl_match.csv.gz").set_index("id")
    info = info.join(match[["ucdb_id", "ucdb_name", "ucdb_pop", "ucdb_area_km2", "match"]])
    info["lpop_map"] = np.log10(info.population_locality.where(info.population_locality > 0))
    info["lpop_ghsl"] = np.log10(info.ucdb_pop.where(info.ucdb_pop > 0))
    info["ldens_ghsl"] = np.log10((info.ucdb_pop / info.ucdb_area_km2).where(info.ucdb_pop > 0))
    # suburb: another locality of the mapping in the same urban centre has a larger population
    centre = info.dropna(subset=["ucdb_id"])
    largest = centre.groupby("ucdb_id").population_locality.transform("max")
    shared = centre.groupby("ucdb_id").population_locality.transform("size")
    info["suburb"] = False
    info.loc[centre.index, "suburb"] = (centre.population_locality < largest) & (shared > 1)
    gdp = src.csv("localities/gdp_per_head.csv.gz").set_index("id")
    info["lppp"] = np.log10(gdp.gdp_pc_ppp2021).reindex(info.index)
    info.loc[info.iso3 == "CUB", "lppp"] = np.nan          # no comparable series
    return info


class Measures:
    """The localities, the conversion constants and the track tables of the three measures."""

    def __init__(self, src, calibration=None):
        self.src, self.calibration = src, calibration
        self.mapping = src.csv("localities/mapping.csv.gz")
        self.info = locality_table(src, self.mapping)
        self.hours = drive_hours(self.mapping)
        self.year, self.channel = {}, {}
        for r in self.mapping.itertuples():
            years, channels = split_list(r.upload_date), split_list(r.channel)
            for i, video in enumerate(split_list(r.videos)):
                if i < len(years) and years[i][-4:].isdigit() and int(years[i][-4:]) >= 2005:
                    self.year[video] = int(years[i][-4:])
                if i < len(channels):
                    self.channel.setdefault(video, channels[i])
        if calibration is not None:
            between, within = calibration["common_shift"], calibration["within_segment"]
            self.constants = {
                "between": (between["value"], between["ci95"], between["lognormal_mu"], between["lognormal_sigma"]),
                "within": (within["value"], within["ci95"], within["lognormal_mu"], within["lognormal_sigma"])}

    def draws(self, kind, seed):
        """Log-normal draws of a conversion constant; one seed gives the same standard normals for both constants."""
        _, _, mu, sigma = self.constants[kind]
        return np.exp(np.random.default_rng(seed).normal(mu, sigma, self.calibration["draws"]))

    def model(self, real):
        """The regressions, with the constant for differences between localities or videos."""
        return SlopeModel(real, *self.constants["between"], draws=self.calibration["draws"])

    def loc_table(self, tracks, minimum):
        """Locality means of a measure with the locality's columns, for localities with at least `minimum` tracks."""
        g = tracks.groupby("loc")
        table = pd.DataFrame({"mean": g.y.mean(), "n": g.size()})
        return table[table.n >= minimum].join(self.info)

    def load(self, measure, table=None):
        """Tracks of a measure: column y is the value; loc, iso3, video and segment say where it comes from.
        table: crossing speeds from this file instead of the usual one."""
        src = self.src
        if measure == "P_speed":
            tracks = src.csv(table or "crossings/reliable_crossings.csv.gz", dtype={"video": str, "track": str})
            tracks = tracks[~(tracks.drive_hours > DRIVE_LIMIT_HOURS)].rename(columns={"locality_id": "loc",
                                                                                       "speed": "y"})
        else:
            _, definition, group = measure.split("_")
            tracks = src.csv(f"step_frequency/tracks_{definition}.csv.gz", dtype={"track": str})
            tracks = tracks[(tracks.crosser.astype(bool) == (group == "crossers")) & tracks["loc"].notna()].copy()
            tracks["track"] = tracks.track.astype(str).str.replace(r"\.0$", "", regex=True)
            tracks["video"] = tracks.stem.str.rsplit("_", n=2).str[0]
            tracks["segment"] = tracks.stem
            tracks["hours"] = tracks.video.map(self.hours)
            tracks = tracks[~(tracks.hours > DRIVE_LIMIT_HOURS)]
            tracks["loc"] = tracks["loc"].astype(int)
            tracks["iso3"] = tracks["loc"].map(self.info.iso3)
            tracks["channel"] = tracks.video.map(self.channel).fillna(tracks.video)
            tracks = tracks.rename(columns={"cad_hz": "y", "med_h": "median_height"})
            # persons per minute is a fact of the segment; this table has it for every segment with a reliable speed
            # at the rate in the file name, so it does not depend on the exact frame rate
            crowd = src.csv("crossings/reliable_crossings_name_rate.csv.gz",
                            usecols=["segment", "persons_per_min"]).drop_duplicates("segment")
            tracks["persons_per_min"] = tracks.segment.map(crowd.set_index("segment").persons_per_min)
        tracks["year"] = tracks.video.map(self.year)
        return tracks
