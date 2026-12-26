"""Tests of the expansion analysis (utils/city_size/expansion.py) and of the placement of footage in the expansion's
build (tools/full_run/small_settlements/expand_build.py). Nothing here uses the added footage's measurements: the
integration tests run on simulated tables made from the earlier analyses' rows, with new locality ids, values shuffled
across all simulated pedestrians and segments that overlap earlier footage."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tools.full_run.small_settlements.expand_build import OWN_PLACE, intervals, overlap, place_of, place_segments
from utils.city_size import expansion as X

SLOW = pytest.mark.skipif(not os.environ.get("CROWD_SLOW_TESTS"), reason="set CROWD_SLOW_TESTS=1 (several minutes)")
GZ = {"method": "gzip", "mtime": 0}


# ----------------------------------------------------------------------------------------------- placement
def test_place_of_follows_renumbered_ids_and_recut_videos():
    now = pd.DataFrame({"locality_id": [501, 502, 503], "video": ["v1", "v1", "v2"],
                        "start": [0.0, 100.0, 0.0], "end": [100.0, 400.0, 50.0]})
    iv = intervals(now)
    # same footage, new id
    assert place_of(iv, "v2", 0, 50) == (503, 1.0)
    # re-cut: the earlier segment 60-160 lies in two current segments; the one holding most of it wins
    loc, share = place_of(iv, "v1", 60, 160)
    assert loc == 502 and share == pytest.approx(0.6)
    # footage in no current locality
    assert place_of(iv, "v9", 0, 10) == (None, 0.0)
    assert place_of(iv, "v2", 60, 70) == (None, 0.0)


def test_overlap_with_earlier_footage():
    iv = intervals(pd.DataFrame({"locality_id": [0, 0], "video": ["v", "v"], "start": [0.0, 300.0],
                                 "end": [100.0, 400.0]}))
    assert overlap(iv, "v", 90, 200) == 10
    assert overlap(iv, "v", 100, 300) == 0
    assert overlap(iv, "v", 0, 500) == 200


def test_older_run_placed_in_reference_mapping():
    """An older run's segments take the reference mapping's locality by video and time (ids renumbered, video
    re-cut); footage in no reference locality keeps its own locality, offset."""
    ref = intervals(pd.DataFrame({"locality_id": [900, 901], "video": ["v1", "v1"], "start": [0.0, 50.0],
                                  "end": [50.0, 300.0]}))
    s = pd.DataFrame({"video": ["v1", "v1", "gone"], "start": [0, 40, 0], "duration_s": [30.0, 100.0, 10.0],
                      "locality_id": [7, 7, 8]})
    ids, kept = place_segments(s, ref, OWN_PLACE)
    assert ids == [900, 901, OWN_PLACE + 8] and kept == {8}


def test_round_planner_counts_processed_by_overlap_and_caps():
    """Selection rule of the rounds: under 10 % overlap with processed or queued footage, 200 h cap per locality,
    new localities in tier 1; ids of the mapping play no part in what counts as processed."""
    from tools.full_run.small_settlements.expand_round import plan
    car = pd.DataFrame({"locality_id": [1, 1, 2, 3], "video": ["a", "b", "c", "d"], "start": [0, 0, 0, 0],
                        "duration_s": [3600.0, 3600.0, 3600.0, 3600.0], "iso3": "AAA", "country": "A",
                        "channel": "x", "time_of_day": 0, "upload_year": 2024, "vehicle_type": 0,
                        "stem": ["a_0_30", "b_0_30", "c_0_30", ""]})
    car["end"] = car.start + car.duration_s
    processed = pd.DataFrame({"stem": ["a_0_30", "c_100_30"], "duration_s": [3600.0, 3500.0]})
    q, stats = plan(car, processed, pd.Series(dtype=float), 2)
    # a: processed; c: 97 % processed (left out) and locality 2 has processed footage; d: no box file
    assert q.stem.tolist() == ["b_0_30"] and q.tier.tolist() == [3] and q.chunk.tolist() == ["R02_T3_01"]
    assert stats["clean_without_box_file_below_cap"]["segments"] == 1


def test_place_rows_reassigns_or_keeps_earlier_place():
    P = pd.DataFrame({"S": [1e4, 2e6, 3e3], "iso3": ["AAA", "BBB", "CCC"]},
                     index=[7, 8, 3 + X.OLD_PLACE])
    d = pd.DataFrame({"segment": ["a_0_30", "b_0_30", "c_0_30"], "locality_id": [1, 2, 3], "y": [0.0, 0.0, 0.0]})
    where = pd.Series({"a_0_30": 7, "b_0_30": 8})
    out = X.place_rows(d, where, P)
    assert out.locality_id.tolist() == [7, 8, 3 + X.OLD_PLACE]
    assert out.S.tolist() == [1e4, 2e6, 3e3] and out.old_locality_id.tolist() == [1, 2, 3]


def test_combine_drops_added_rows_of_segments_already_measured():
    e = {"m": pd.DataFrame({"segment": ["s1", "s2"], "y": [1.0, 2.0]})}
    a = {"m": pd.DataFrame({"segment": ["s2", "s3", "s3"], "y": [5.0, 6.0, 7.0]})}
    out, dropped = X.combine(e, a)
    assert dropped == {"m": 1} and out["m"].segment.tolist() == ["s1", "s2", "s3", "s3"]


# ----------------------------------------------------------------------------------------------- simulation
def simulate(small, folder, seed=7, n_segments=400, shift=100_000):
    """Expansion tables made from the earlier rows: every locality renumbered (id + shift), 1 % of the earlier
    segments in no current locality, simulated added segments (half in new localities copied from earlier ones) with
    values drawn from the earlier rows and shuffled across all of them, and 10 segments overlapping earlier footage."""
    from utils.city_size.sources import Tables
    rng = np.random.default_rng(seed)
    src = Tables(log=lambda *a: None)
    P = X.places(src).reset_index()
    out = Path(folder) / "expansion"
    out.mkdir(parents=True, exist_ok=True)
    loc = P.assign(id=P["id"] + shift)
    extra = loc.sample(50, random_state=seed).assign(id=lambda x: np.arange(len(x)) + 2 * shift)
    loc = pd.concat([loc, extra])
    loc[["id", "iso3", "continent", "population_locality", "match", "ucdb_pop", "S"]].to_csv(
        out / "localities.csv.gz", index=False, compression=GZ)
    t = src.csv("small_settlements/traffic.csv.gz", usecols=["segment", "locality_id"])
    e = t.rename(columns={"locality_id": "old_locality_id"})
    e["locality_id"] = (e.old_locality_id + shift).astype("Int64")
    e.loc[rng.random(len(e)) < 0.01, "locality_id"] = pd.NA
    e["overlap_share"] = 1.0
    e.to_csv(out / "earlier_segments.csv.gz", index=False, compression=GZ)
    ids = rng.choice(loc.id.to_numpy(), n_segments)
    seg = pd.DataFrame({"segment": [f"SIM{i:05d}_0_30" for i in range(n_segments)],
                        "tier": rng.integers(1, 4, n_segments),
                        "chunk": "SIM", "locality_id": ids, "iso3": pd.Series(ids).map(loc.set_index("id").iso3),
                        "video": [f"SIM{i:05d}" for i in range(n_segments)], "start": 0,
                        "duration_s": rng.integers(60, 1200, n_segments).astype(float),
                        "channel": [f"ch{i % 37}" for i in range(n_segments)], "time_of_day": 0, "upload_year": 2023,
                        "drive_hours": 1.0, "overlap_s": 0.0, "has_detections": True})
    seg.loc[:9, "overlap_s"] = 5.0
    seg.to_csv(out / "segments.csv.gz", index=False, compression=GZ)

    def draw(d, cols, n):
        x = d.sample(n, replace=True, random_state=seed)[cols].reset_index(drop=True)
        for c in cols:
            x[c] = rng.permutation(x[c].to_numpy())
        x["segment"] = rng.choice(seg.segment, n)
        return x

    c = small["stage2"]["data"]["crossing_speed"]
    a = small["stage2"]["data"]["crossing_speed_absolute_model"]
    x = draw(pd.DataFrame({"speed": c.value.to_numpy()}), ["speed"], 4000)
    x["speed_absolute"] = rng.permutation(a.value.sample(4000, replace=True, random_state=seed).to_numpy())
    x.assign(track=np.arange(len(x)).astype(str), fps=30.0)[["segment", "track", "fps", "speed", "speed_absolute"]] \
        .to_csv(out / "crossings.csv.gz", index=False, compression=GZ)
    f = small["stage2"]["data"]["step_frequency_footpath"]
    v2 = draw(pd.DataFrame({"cad_hz": f.value.to_numpy()}), ["cad_hz"], 8000)
    v2["crosser"] = rng.random(len(v2)) < 0.3
    v2 = v2.rename(columns={"segment": "stem"}).assign(loc=0, track=np.arange(len(v2)).astype(str), rule_d=0,
                                                       selected=0, dur_s=5.0, med_h=100.0)
    v2.to_csv(out / "tracks_v2.csv.gz", index=False, compression=GZ)
    tr = small["stage1"]["tracks"]
    vt = draw(tr[["step_frequency_hz", "median_box_height", "crosser"]].astype({"crosser": int}),
              ["step_frequency_hz", "median_box_height", "crosser"], 20000)
    vt[["segment", "crosser", "median_box_height", "step_frequency_hz"]].to_csv(
        out / "valid_tracks.csv.gz", index=False, compression=GZ)
    bs = seg[seg.tier != 2][["segment", "locality_id", "channel", "time_of_day", "upload_year"]].assign(
        pedestrians_per_min=3.0, person_tracks=60, riders=2)
    bs.to_csv(out / "box_segments.csv.gz", index=False, compression=GZ)
    w = src.csv("localities/worldpop_radius.csv.gz")
    wl = loc[["id"]].assign(src_id=lambda x: np.where(x.id >= 2 * shift, rng.choice(w.id, len(x)), x.id - shift))
    wl = wl.merge(w.rename(columns={"id": "src_id"}), on="src_id").drop(columns="src_id")
    wl.to_csv(out / "worldpop_radius.csv.gz", index=False, compression=GZ)
    tr = src.csv("small_settlements/traffic.csv.gz")
    tr = tr.sample(len(seg), replace=True, random_state=seed).reset_index(drop=True)
    tr["segment"], tr["locality_id"], tr["sample"], tr["duration_s"] = seg.segment, seg.locality_id, "added", \
        seg.duration_s
    tr.to_csv(out / "traffic.csv.gz", index=False, compression=GZ)
    return out


@pytest.fixture(scope="module")
def small():
    from utils.city_size.sources import Checks, Tables
    from utils.city_size.small_settlements import small_settlement_results
    return small_settlement_results(Tables(log=lambda *a: None), Checks())


@SLOW
def test_without_added_rows_the_earlier_estimates_are_reproduced(small, tmp_path):
    from utils.city_size.sources import Checks, Tables
    simulate(small, tmp_path)
    src = Tables(run=tmp_path, output=tmp_path, log=lambda *a: None)
    r = X.expansion_results(src, small, Checks(), log=lambda *a: None, reassign=False, zero_added=True)
    rep = r["repeated"]
    a = small["stage1"]["estimates"].sort_values(["population", "model", "outcome", "term"]).reset_index(drop=True)
    b = rep["stage1"].sort_values(["population", "model", "outcome", "term"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(small["stage2"]["estimates"], rep["stage2"])
    pd.testing.assert_frame_equal(small["figure"], rep["figure"])
    assert small["stage2"]["rule"] == rep["stage2_rule"]
    for m in ("crossing_speed", "step_frequency"):
        for w in ("pedestrians", "localities"):
            assert small["shape"][m][w]["broken"]["k"] == rep["shape"][m][w]["broken"]["k"]
            assert small["shape"][m][w]["linear"]["slope"] == rep["shape"][m][w]["linear"]["slope"]
    # E1, production speed, pooled: the size-class figure's estimates
    E = r["estimates"]["enlarged"]
    E = E[(E.measure == "crossing_speed") & (E.outcome == "E1") & (E.model == "primary")].set_index("term")
    F = small["figure"][small["figure"].series == "crossing_speed_measured"].replace(
        {"class": {"<5k": "[0k, 5k)", "5k-20k": "[5k, 20k)", "20k-50k": "[20k, 50k)"}}).set_index("class")
    for term in E.index:
        assert E.loc[term, "pct"] == pytest.approx(F.loc[term, "pct"], abs=1e-9)
    # E1 below 50,000 against 1 to 5 million: point estimates of the second stage's S1 (same contrast)
    S = small["stage2"]["estimates"]
    S = S[(S.measure == "crossing_speed") & (S.reference == "1M-5M") & (S.outcome == "S1") & (S.model == "primary")]
    for lab, term in (("<5k", "[0k, 5k)"), ("5k-20k", "[5k, 20k)"), ("20k-50k", "[20k, 50k)")):
        assert E.loc[term, "pct"] == pytest.approx(float(S[S.term == lab].pct.iloc[0]), abs=1e-9)


@SLOW
def test_simulated_expansion_runs_and_counts_add_up(small, tmp_path):
    from utils.city_size.sources import Checks, Tables
    simulate(small, tmp_path)
    src = Tables(run=tmp_path, output=tmp_path, log=lambda *a: None)
    r = X.expansion_results(src, small, Checks(), log=lambda *a: None, blind=3, repeat=False)
    assert r["covariates_added"] is not None
    info = r["info"]
    assert info["overlap_segments_left_out"] == 10
    for m, d in r["data"]["enlarged"].items():
        n_added = len(r["data"]["added"][m])
        assert len(d) == r["placement"][m]["rows"] + n_added - r["duplicates"][m]
        assert not d.segment.isin([f"SIM{i:05d}_0_30" for i in range(10)]).any()
    E = r["estimates"]
    for s in ("enlarged", "added"):
        ok = E[s][(E[s].outcome == "E1") & (E[s].model == "primary") & (E[s].note == "")]
        assert set(ok.measure) == set(X.VIDEO_MEASURES) | {X.BOX_MEASURE}
    assert r["placement"]["crossing_speed"]["kept_earlier_place"] > 0
    assert set(r["variants"]) == {"all_new", "old_places"}
    assert r["variants"]["old_places"]["counts"]["enlarged"].rows.sum() > 0
    from utils.city_size import values as v
    from utils.city_size.values_expansion import add_expansion_values
    V = v.Values()
    add_expansion_values(V, r, lambda *a: None, tmp_path)
    names = pd.Series([x["name"] for x in V.rows])
    assert names.is_unique, names[names.duplicated()].tolist()[:5]
    assert names.str.startswith("expansion").all()
    C = r["counts"]["enlarged"]
    assert (C[C["class"] == "all"].rows_filtered <= C[C["class"] == "all"].rows).all()
