"""Values of the planted-effect check: the classic relation (and a weaker one) is planted into the dashcam data by
playing each segment faster or slower in proportion to its locality's log10 urban-centre population; the crossing
speeds are recomputed and the slope of locality means on population is estimated as in the main analysis. The speeds
need the detection files and the speed model, so the result is read from the stored results of the full run."""
FILE = "robustness/planted_effect.csv"


def add_planted_effect_values(src, values):
    T = src.csv(FILE)
    source = f"read from stored results: {src.label(FILE)}"
    values.topic = "Planted effect: recovery of a relation with city size"

    def add(name, value, nd, desc, unit=""):
        values.add(name, value, nd, unit, desc, source, False, None)

    def add_ci(name, v, lo, hi, nd, desc, unit="%"):
        values.add_interval(name, v, lo, hi, nd, unit, desc, source, True)

    for g, tag, words in ((0.197, "Classic", "classic relation planted"), (0.05, "Weak", "5 % per tenfold planted")):
        for row, rtag, rwords in (("pooled", "Pooled", "pooled"), ("within_country", "Within", "within country")):
            r = T[(T.planted_share_per_tenfold.round(3) == g) & (T.row == row)].iloc[0]
            add_ci(f"plant{tag}{rtag}", r.slope_real_pct, r.slope_real_lo, r.slope_real_hi, 1,
                   f"crossing speed per tenfold population, {words}, {rwords}, real units (% of mean)")
            if row == "pooled":
                add(f"plant{tag}Loc", r.localities, 0, f"localities with at least 50 crossings, {words}", "localities")
    r = T[(T.planted_share_per_tenfold.round(3) == 0.197) & (T.row == "pooled")].iloc[0]
    add("plantClassicRatio", r.slope_real_pct / 19.7, 2, "recovered over planted, classic relation, pooled")
    add("plantCrossings", r.crossings_recomputed, 0, "selected crossings whose speed was recomputed per level",
        "tracks")
