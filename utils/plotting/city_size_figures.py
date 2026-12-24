"""Figures of walking pace and city size, drawn from the small tables that utils/city_size/figure_data.py writes.

write_figures() writes every figure as HTML (Plotly embedded), PNG and PDF. analysis.py calls it in its last stage.

Figures are 180 mm wide (680 px = 510 pt; 1 px is 0.75 pt in the PDF) with 6-7 pt sans-serif text. Colours are
colour-blind safe (Okabe-Ito) and the same in every figure: speed blue, step frequency of crossers vermillion, step
frequency on footpaths green, the classic relation black or grey.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

# Natural Earth, 1:110 million land (public domain)
LAND = Path(__file__).resolve().parents[2] / "reference_data" / "land_110m.csv"
FOOT = 0.3048                       # m
LN10 = np.log(10)
PX = 680 / 180                      # px per mm
FONT = "Arial"
TICK, LAB, LET = 8.0, 9.0, 10.7     # px: 6.0 pt, 6.75 pt, 8 pt
COL = {"speed": "#0072B2", "step_frequency_crossers": "#D55E00", "step_frequency_footpath": "#009E73"}
NAME = {"speed": "Crossing speed", "step_frequency_crossers": "Step frequency, crossers",
        "step_frequency_footpath": "Step frequency, footpaths"}
GREY = "#7f7f7f"
POP_EDGES = [1e5, 3e5, 1e6, 3e6, 1e7]           # classes of urban population
SPEED_EDGES = [-np.inf, 1.0, 1.8, np.inf]       # bins of lidar speed (m/s) of the average slope


class FigureData:
    """The input files of the figures: results.json and one CSV per table."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.results = json.loads((self.folder / "results.json").read_text(encoding="utf-8"))

    def table(self, name):
        return pd.read_csv(self.folder / f"{name}.csv")


def rgba(h, a):
    h = h.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def base_layout(fig, w_mm, h_mm, **kw):
    fig.update_layout(width=w_mm * PX, height=h_mm * PX, font=dict(family=FONT, size=TICK, color="black"),
                      plot_bgcolor="white", paper_bgcolor="white", margin=dict(l=34, r=6, t=14, b=30), **kw)
    for update in (fig.update_xaxes, fig.update_yaxes):
        update(showline=True, linecolor="black", linewidth=0.6, ticks="outside", ticklen=2.5, tickwidth=0.6,
               showgrid=False, zeroline=False, title_font=dict(size=LAB), title_standoff=3)


def letter(fig, txt, xref, yref, xshift=-26, yshift=10):
    """Panel letter at the top left of a panel."""
    fig.add_annotation(text=f"<b>{txt}</b>", xref=f"{xref} domain", yref=f"{yref} domain", x=0, y=1, showarrow=False,
                       xanchor="left", yanchor="top", font=dict(size=LET), xshift=xshift, yshift=yshift)


def ols_cov(y, x, g):
    """OLS of y on [1, x] with the CR1 covariance clustered by g."""
    X = np.column_stack([np.ones(len(y)), x])
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ (X.T @ y)
    e = y - X @ b
    gs = pd.factorize(pd.Series(g).to_numpy())[0]
    G = gs.max() + 1
    S = np.zeros((G, 2))
    np.add.at(S, gs, X * e[:, None])
    n = len(y)
    V = XtXi @ (S.T @ S) @ XtXi * G / (G - 1) * (n - 1) / (n - 2)
    return b, V


A1, A2, A3, A4 = 1.340264, -0.081106, 0.000893, 0.003796


def equal_earth(lon, lat):
    """Equal Earth projection (Savric, Patterson and Jenny 2018)."""
    lam, phi = np.radians(lon), np.radians(lat)
    th = np.arcsin(np.sqrt(3) / 2 * np.sin(phi))
    x = 2 * np.sqrt(3) * lam * np.cos(th) / (3 * (9 * A4 * th ** 8 + 7 * A3 * th ** 6 + 3 * A2 * th ** 2 + A1))
    y = A4 * th ** 9 + A3 * th ** 7 + A2 * th ** 3 + A1 * th
    return x, y


def binfit(d):
    """Slope of the model estimate on the lidar speed within each speed bin, with the share of tracks in the bin."""
    out = []
    for lo, hi in zip(SPEED_EDGES[:-1], SPEED_EDGES[1:]):
        s = d[(d.lidar >= lo) & (d.lidar < hi)]
        if len(s) <= 2:                 # a bin with <= 2 tracks contributes nothing
            continue
        xm, ym = s.lidar.mean(), s.model.mean()
        b = ((s.lidar - xm) * (s.model - ym)).sum() / ((s.lidar - xm) ** 2).sum()
        out.append({"lo": max(lo, s.lidar.min()), "hi": min(hi, s.lidar.max()), "share": len(s) / len(d), "slope": b,
                    "xm": xm, "ym": ym, "n": len(s)})
    return out


def fig_sample(data):
    """Where the localities are, how large they are and how many tracks they have."""
    S = data.table("sample_localities")
    fig = make_subplots(rows=2, cols=2, specs=[[{"colspan": 2}, None], [{}, {}]], row_heights=[0.62, 0.38],
                        vertical_spacing=0.13, horizontal_spacing=0.12)
    xs, ys = [], []
    for _, ring in pd.read_csv(LAND).groupby("ring"):
        if ring.lat.max() < -60:          # Antarctica left out
            continue
        x, y = equal_earth(ring.lon.to_numpy(), ring.lat.to_numpy())
        xs += list(x) + [None]
        ys += list(y) + [None]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", fill="toself", fillcolor="#e6e6e6",
                             line=dict(color="#bdbdbd", width=0.3),
                             hoverinfo="skip", showlegend=False), row=1, col=1)
    # graticule frame (outline of the projection)
    lat_ = np.linspace(-60, 90, 100)
    for lo in (-180, 180):
        gx, gy = equal_earth(np.full_like(lat_, lo), lat_)
        fig.add_trace(go.Scatter(x=gx, y=gy, mode="lines", line=dict(color="#bdbdbd", width=0.4), hoverinfo="skip",
                                 showlegend=False), row=1, col=1)
    spd = S[S.in50_speed]
    sfo = S[(S.in50_step_frequency_crossers | S.in50_step_frequency_footpath) & ~S.in50_speed]
    oth = S[~(S.in50_speed | S.in50_step_frequency_crossers | S.in50_step_frequency_footpath)]
    for D_, nm, mk in ((oth, f"Other localities of the data set ({len(oth)})",
                        dict(size=2.2, color="rgba(90,90,90,0.45)")),
                       (sfo, f"Step frequency only, ≥ 50 tracks ({len(sfo)})",
                        dict(size=4, symbol="circle-open", color=COL["step_frequency_crossers"],
                             line=dict(width=0.7, color=COL["step_frequency_crossers"])))):
        x, y = equal_earth(D_.lon.to_numpy(), D_.lat.to_numpy())
        fig.add_trace(go.Scatter(x=x, y=y, mode="markers", marker=mk, name=nm,
                                 customdata=np.stack([D_.locality, D_.country], -1),
                                 hovertemplate="%{customdata[0]}, %{customdata[1]}<extra></extra>"), row=1, col=1)
    x, y = equal_earth(spd.lon.to_numpy(), spd.lat.to_numpy())
    sz = 2.2 * np.sqrt(spd.tracks_speed.to_numpy() / 50)          # marker area proportional to tracks
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name=f"Crossing speed, ≥ 50 tracks ({len(spd)}); area ∝ tracks",
                             marker=dict(size=sz, sizemode="diameter", color=rgba(COL["speed"], 0.55),
                                         line=dict(width=0.4, color=COL["speed"])),
                             customdata=np.stack([spd.locality, spd.country, spd.tracks_speed], -1),
                             hovertemplate="%{customdata[0]}, %{customdata[1]}<br>"
                                           "%{customdata[2]} crossings<extra></extra>"), row=1, col=1)
    fig.update_xaxes(visible=False, range=[-2.75, 2.75], row=1, col=1)
    fig.update_yaxes(visible=False, range=[-1.0, 1.35], scaleanchor="x", scaleratio=1, row=1, col=1)
    letter(fig, "a", "x", "y", xshift=-6)
    # b: population (GHSL where matched, else mapping), per measure
    bins = np.arange(3.0, 7.9, 0.2)
    for M in NAME:
        d = S[S[f"in50_{M}"]]
        pop = d.ucdb_pop.where(d.ucdb_pop > 0).fillna(d.population_locality)
        h, e = np.histogram(np.log10(pop), bins)
        fig.add_trace(go.Scatter(x=10 ** np.repeat(e, 2)[1:-1], y=np.repeat(h, 2), mode="lines",
                                 line=dict(color=COL[M], width=1.2),
                                 showlegend=False, hovertemplate=NAME[M] + "<br>%{y} localities<extra></extra>"),
                      row=2, col=1)
    for e_ in POP_EDGES:
        fig.add_vline(x=e_, line=dict(color=GREY, width=0.5, dash="dot"), row=2, col=1)
    fig.update_xaxes(type="log", title_text="Population (GHSL where matched, else mapping)", dtick=1, tickformat=".0s",
                     row=2, col=1)
    fig.update_yaxes(title_text="Localities (≥ 50 tracks)", row=2, col=1)
    letter(fig, "b", "x2", "y2")
    # c: tracks per locality, per measure (all localities with >= 1 track)
    bins = np.arange(0, 4.6, 0.2)
    for M in NAME:
        n = S[f"tracks_{M}"]
        n = n[n > 0]
        h, e = np.histogram(np.log10(n), bins)
        fig.add_trace(go.Scatter(x=10 ** np.repeat(e, 2)[1:-1], y=np.repeat(h, 2), mode="lines",
                                 line=dict(color=COL[M], width=1.2),
                                 name=NAME[M], showlegend=False,
                                 hovertemplate=NAME[M] + "<br>%{y} localities<extra></extra>"), row=2, col=2)
    fig.add_vline(x=50, line=dict(color="black", width=0.7, dash="dash"), row=2, col=2)
    fig.add_annotation(text="50", x=np.log10(50), y=1, xref="x3", yref="y3 domain", showarrow=False, xanchor="left",
                       xshift=2,
                       yanchor="top", font=dict(size=TICK - 0.5))
    fig.update_xaxes(type="log", title_text="Tracks per locality", dtick=1, row=2, col=2)
    fig.update_yaxes(title_text="Localities", row=2, col=2)
    letter(fig, "c", "x3", "y3")
    fig.add_annotation(text="".join(f"<span style='color:{COL[M]}'>—</span> {NAME[M]}   " for M in NAME), x=0.5,
                       y=0.385,
                       xref="paper", yref="paper", showarrow=False, xanchor="center", yanchor="bottom",
                       font=dict(size=TICK))
    base_layout(fig, 180, 150, legend=dict(orientation="h", x=0.5, xanchor="center", y=1.0, yanchor="bottom",
                                           font=dict(size=TICK),
                                           itemsizing="constant", bgcolor="rgba(0,0,0,0)"))
    fig.update_layout(margin=dict(l=40, r=8, t=24, b=30))
    return fig


def fig_validation(data):
    """Lidar validation of the two measures, their agreement and the within-video controls."""
    R = data.results
    AD = R["conversion"]["average_derivative"]
    fig = make_subplots(rows=1, cols=4, horizontal_spacing=0.085, column_widths=[0.22, 0.22, 0.22, 0.34])
    WM = data.table("lidar_speed_waymo")
    AM = data.table("lidar_speed_av2")
    cal = R["conversion"]
    for D, nm, sym in ((WM, "Waymo", "circle"), (AM, "Argoverse 2", "circle-open")):
        fig.add_trace(go.Scatter(x=D.lidar, y=D.model, mode="markers", showlegend=False,
                                 marker=dict(size=3.2 if sym == "circle" else 3.6, symbol=sym,
                                             color=rgba(COL["speed"], 0.55 if sym == "circle" else 1.0),
                                             line=dict(width=0 if sym == "circle" else 0.8, color=COL["speed"])),
                                 hovertemplate=nm + "<br>lidar %{x:.2f}<br>model %{y:.2f}<extra></extra>"), row=1,
                      col=1)
    fig.add_trace(go.Scatter(x=[0.2, 2.7], y=[0.2, 2.7], mode="lines", line=dict(color=GREY, width=0.6, dash="dot"),
                             showlegend=False, hoverinfo="skip"), row=1, col=1)
    PM = pd.concat([WM[["lidar", "model"]], AM[["lidar", "model"]]])
    bb = np.polyfit(PM.lidar, PM.model, 1)
    gx = np.linspace(PM.lidar.min(), PM.lidar.max(), 20)
    fig.add_trace(go.Scatter(x=gx, y=np.polyval(bb, gx), mode="lines", line=dict(color=COL["speed"], width=1.3),
                             showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig.add_annotation(text=f"● Waymo ({cal['n_tracks_waymo']})<br>○ Argoverse 2 ({cal['n_tracks_av2']})",
                       x=0.03, y=0.99, xref="x domain", yref="y domain", showarrow=False, xanchor="left",
                       yanchor="top",
                       align="left", font=dict(size=TICK - 0.5))
    fig.add_annotation(text=f"n = {cal['n_tracks']}, r = {cal['r']:.2f}<br>average slope {AD:.2f}<br>"
                            f"[{cal['ci95'][0]:.2f}, {cal['ci95'][1]:.2f}]",
                       x=0.98, y=0.03, xref="x domain", yref="y domain", showarrow=False, xanchor="right",
                       yanchor="bottom",
                       align="right", font=dict(size=TICK - 0.5))
    fig.update_xaxes(title_text="Lidar speed (m/s)", range=[0.2, 2.7], dtick=0.5, row=1, col=1)
    fig.update_yaxes(title_text="Model estimate (m/s)", range=[0.2, 2.7], dtick=0.5, row=1, col=1)
    letter(fig, "a", "x", "y")
    WV = data.table("lidar_step_frequency_waymo")
    AV = data.table("lidar_step_frequency_av2")
    le = R["step_frequency"]
    for D, nm, sym in ((WV, "Waymo", "circle"), (AV, "Argoverse 2", "circle-open")):
        fig.add_trace(go.Scatter(x=D.lidar, y=D.step_frequency, mode="markers", showlegend=False,
                                 marker=dict(size=3.2 if sym == "circle" else 3.6, symbol=sym,
                                             color=rgba(COL["step_frequency_crossers"],
                                                        0.55 if sym == "circle" else 1.0),
                                             line=dict(width=0 if sym == "circle" else 0.8,
                                                       color=COL["step_frequency_crossers"])),
                                 hovertemplate=nm + "<br>lidar %{x:.2f} m/s<br>"
                                 "step frequency %{y:.2f} Hz<extra></extra>"),
                      row=1, col=2)
    PV = pd.concat([WV[["lidar", "step_frequency"]], AV[["lidar", "step_frequency"]]])
    a = np.polyfit(np.log(PV.lidar), np.log(PV.step_frequency), 1)
    gx = np.linspace(PV.lidar.min(), PV.lidar.max(), 40)
    fig.add_trace(go.Scatter(x=gx, y=np.exp(np.polyval(a, np.log(gx))), mode="lines",
                             line=dict(color=COL["step_frequency_crossers"], width=1.3), showlegend=False,
                             hoverinfo="skip"), row=1, col=2)
    fig.add_annotation(text=f"n = {le['n']}, ρ = {le['spearman']:.2f}<br>"
                            f"ε = {le['exponent_lidar']:.1f} "
                            f"[{le['exponent_lidar_ci95'][0]:.1f}, {le['exponent_lidar_ci95'][1]:.1f}]",
                       x=0.03, y=0.99, xref="x2 domain", yref="y2 domain", showarrow=False, xanchor="left",
                       yanchor="top",
                       align="left", font=dict(size=TICK - 0.5))
    fig.add_annotation(text=f"● Waymo ({le['n_waymo']})<br>○ Argoverse 2 ({le['n_av2']})",
                       x=0.98, y=0.03, xref="x2 domain", yref="y2 domain", showarrow=False, xanchor="right",
                       yanchor="bottom",
                       align="left", font=dict(size=TICK - 0.5))
    fig.update_xaxes(title_text="Lidar speed (m/s)", row=1, col=2)
    fig.update_yaxes(title_text="Step frequency (Hz)", range=[1.3, 2.75], row=1, col=2)
    letter(fig, "b", "x2", "y2")
    for lab, M in (("crossers", "step_frequency_crossers"), ("footpath", "step_frequency_footpath")):
        J = data.table(f"agreement_{lab}")
        fig.add_trace(go.Scatter(x=J.speed, y=J.step_frequency, mode="markers",
                                 marker=dict(size=3, color=rgba(COL[M], 0.55)),
                                 showlegend=False,
                                 hovertemplate=f"{lab}<br>speed %{{x:.3f}}<br>"
                                               f"step frequency %{{y:.3f}}<extra></extra>"),
                      row=1, col=3)
    ag = R["agreement"]
    fig.add_annotation(text=f"<span style='color:{COL['step_frequency_crossers']}'>●</span> "
                            f"crossers r = {ag['crossers']['r']:.2f} (n {ag['crossers']['n']})"
                       f"<br><span style='color:{COL['step_frequency_footpath']}'>●</span> "
                       f"footpaths r = {ag['footpath']['r']:.2f} (n {ag['footpath']['n']})",
                       x=0.03, y=0.99, xref="x3 domain", yref="y3 domain", showarrow=False, xanchor="left",
                       yanchor="top",
                       align="left", font=dict(size=TICK - 0.5))
    fig.update_xaxes(title_text="Locality mean speed (m/s)", row=1, col=3)
    fig.update_yaxes(title_text="Locality mean step frequency (Hz)", row=1, col=3)
    letter(fig, "c", "x3", "y3")
    # d: controls, % of the mean (speed already converted to real units)
    CT = [("companion_video_fe", "Companion"), ("companion_vs_alone", "vs clearly<br>alone"),
          ("crowding_video_fe", "Crowding,<br>video"), ("crowding_locality_fe", "Crowding,<br>locality")]
    yo = {"speed": 0.22, "step_frequency_crossers": 0.0, "step_frequency_footpath": -0.22}
    for M in NAME:
        for j, (key, lab) in enumerate(CT):
            c = R["measures"][M]["controls"].get(key)
            if c is None:
                continue
            v, lo, hi = c["pct"], c["pct_lo"], c["pct_hi"]
            yy = len(CT) - 1 - j + yo[M]
            fig.add_trace(go.Scatter(x=[v], y=[yy], mode="markers", marker=dict(size=4.5, color=COL[M]),
                                     showlegend=False,
                                     error_x=dict(type="data", symmetric=False, array=[hi - v], arrayminus=[v - lo],
                                                  thickness=0.9, width=0, color=COL[M]),
                                     hovertemplate=f"{NAME[M]}: {lab}<br>"
                                                   f"{v:+.1f} % [{lo:+.1f}, {hi:+.1f}]<extra></extra>"),
                          row=1, col=4)
    # field range for a companion (speed): Moussaid et al. 2010 about -3 %, Gorrini et al. 2017 -17 %
    fig.add_shape(type="rect", x0=-17, x1=-3, y0=2.6, y1=3.4, xref="x4", yref="y4", fillcolor="rgba(0,0,0,0.08)",
                  line=dict(width=0), layer="below")
    fig.add_annotation(text="field studies", x=-10, y=3.42, xref="x4", yref="y4", showarrow=False, yanchor="bottom",
                       font=dict(size=TICK - 1))
    fig.add_vline(x=0, line=dict(color=GREY, width=0.5), row=1, col=4)
    fig.update_xaxes(title_text="Effect (% of mean)", range=[-18, 2], dtick=5, row=1, col=4)
    fig.update_yaxes(tickvals=list(range(len(CT))), ticktext=[lab for _, lab in CT][::-1], range=[-0.5, 3.75],
                     ticks="",
                     row=1, col=4)
    letter(fig, "d", "x4", "y4", xshift=-52)
    for M in NAME:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=5, color=COL[M]), name=NAME[M],
                                 showlegend=True), row=1, col=4)
    base_layout(fig, 180, 64, legend=dict(orientation="h", x=0.5, xanchor="center", y=1.06, yanchor="bottom",
                                          font=dict(size=TICK), bgcolor="rgba(0,0,0,0)"))
    fig.update_layout(margin=dict(l=36, r=6, t=30, b=30), xaxis=dict(domain=[0, 0.19]),
                      xaxis2=dict(domain=[0.265, 0.455]),
                      xaxis3=dict(domain=[0.535, 0.725]), xaxis4=dict(domain=[0.84, 1.0]))
    return fig


def fig_city_size(data):
    """The two measures against urban population, next to the classic relation."""
    R = data.results
    ROWS = data.table("city_size_slopes")
    LOC = {M: data.table(f"localities_{M}") for M in NAME}
    KB = R["conversion"]["between_localities"]   # estimate per real unit, between localities
    CB = R["classic_relation"]["beta_at_mean"]
    EPS_L, EPS_W = R["step_frequency"]["exponent_literature"], R["step_frequency"]["exponent_lidar"]
    fig = make_subplots(rows=2, cols=3, specs=[[{}, {}, {}], [{}, {"colspan": 2}, None]],
                        horizontal_spacing=0.085, vertical_spacing=0.17, row_heights=[0.55, 0.45])
    YT = {"speed": "Crossing speed, model estimate (m/s)", "step_frequency_crossers": "Step frequency, crossers (Hz)",
          "step_frequency_footpath": "Step frequency, footpaths (Hz)"}
    for i, M in enumerate(NAME):
        d = LOC[M].dropna(subset=["lpop_ghsl"])
        x, y = d.lpop_ghsl.to_numpy(), d["mean"].to_numpy()
        c = i + 1
        fig.add_trace(go.Scatter(x=10 ** x, y=y, mode="markers", name=NAME[M], legendgroup=M, showlegend=True,
                                 marker=dict(size=3, color=rgba(COL[M], 0.45), line=dict(width=0)),
                                 customdata=np.stack([d.locality, d.country, d.n], -1),
                                 hovertemplate="%{customdata[0]}, %{customdata[1]}<br>population %{x:.3s}<br>"
                                               "mean %{y:.3f}<br>tracks %{customdata[2]}<extra></extra>"),
                      row=1, col=c)
        b, V = ols_cov(y, x, d.iso3)
        gx = np.linspace(x.min(), x.max(), 60)
        Xg = np.column_stack([np.ones_like(gx), gx])
        fit = Xg @ b
        se = np.sqrt(np.einsum("ij,jk,ik->i", Xg, V, Xg))
        fig.add_trace(go.Scatter(x=np.r_[10 ** gx, 10 ** gx[::-1]], y=np.r_[fit + 1.96 * se, (fit - 1.96 * se)[::-1]],
                                 fill="toself", fillcolor=rgba(COL[M], 0.25), line=dict(width=0), hoverinfo="skip",
                                 showlegend=False), row=1, col=c)
        fig.add_trace(go.Scatter(x=10 ** gx, y=fit, mode="lines", line=dict(color=COL[M], width=1.4), showlegend=False,
                                 hovertemplate="fit %{y:.3f}<extra></extra>"), row=1, col=c)
        # classic relation, anchored at the sample means
        xm, ym = x.mean(), y.mean()
        if M == "speed":
            # m/s of the estimate per tenfold (between localities)
            s_lo = s_hi = R["classic_relation"]["ft_per_s_per_tenfold"] * FOOT * KB
        else:
            s_lo, s_hi = ym * CB * LN10 / EPS_W, ym * CB * LN10 / EPS_L   # Hz per tenfold
        yl, yh = ym + s_lo * (gx - xm), ym + s_hi * (gx - xm)
        if M == "speed":
            fig.add_trace(go.Scatter(x=10 ** gx, y=yh, mode="lines", line=dict(color="black", width=0.9, dash="dash"),
                                     name="Classic relation", legendgroup="classic", showlegend=True,
                                     hovertemplate="classic %{y:.3f}<extra></extra>"), row=1, col=c)
        else:
            fig.add_trace(go.Scatter(x=np.r_[10 ** gx, 10 ** gx[::-1]], y=np.r_[yh, yl[::-1]], fill="toself",
                                     fillcolor="rgba(0,0,0,0.10)", line=dict(width=0), hoverinfo="skip",
                                     showlegend=False),
                          row=1, col=c)
            fig.add_trace(go.Scatter(x=10 ** gx, y=yh, mode="lines", line=dict(color="black", width=0.9, dash="dash"),
                                     showlegend=False, hovertemplate="classic %{y:.3f}<extra></extra>"), row=1, col=c)
        lo_y = min(y.min(), yl.min(), yh.min())
        hi_y = max(y.max(), yl.max(), yh.max())
        pad = 0.04 * (hi_y - lo_y)
        fig.update_yaxes(title_text=YT[M], range=[lo_y - pad, hi_y + pad], row=1, col=c)
        fig.update_xaxes(type="log", title_text="Urban-centre population (GHSL)", dtick=1, tickformat=".0s",
                         range=[4.7, 7.75], row=1, col=c)
        letter(fig, "abc"[i], f"x{c if c > 1 else ''}", f"y{c if c > 1 else ''}")
        note = ("Classic relation × conversion constant" if M == "speed"
                else f"Classic relation via ε {EPS_L:.1f}–{EPS_W:.1f}")
        fig.add_annotation(text=note, xref=f"x{c if c > 1 else ''} domain", yref=f"y{c if c > 1 else ''} domain",
                           x=0.02, y=0.99, showarrow=False, xanchor="left", yanchor="top",
                           font=dict(size=TICK - 0.5, color="black"))

    # d: six classes, % difference from the measure's mean (speed in real units)
    off = {"speed": -0.035, "step_frequency_crossers": 0.0, "step_frequency_footpath": 0.035}
    for M in NAME:
        cl = pd.DataFrame(R["measures"][M]["classes"])
        d = LOC[M].dropna(subset=["lpop_ghsl"])
        g = d["mean"].mean()
        k = 100 / g / (KB if M == "speed" else 1)
        xx = np.log10(cl.median_pop) + off[M]
        fig.add_trace(go.Scatter(x=10 ** xx, y=(cl["mean"] - g) * k, mode="markers", showlegend=False,
                                 marker=dict(size=4.5, color=COL[M]),
                                 error_y=dict(type="data", symmetric=False, array=(cl.hi - cl["mean"]) * k,
                                              arrayminus=(cl["mean"] - cl.lo) * k, thickness=0.9, width=0,
                                              color=COL[M]),
                                 customdata=np.stack([cl["class"], cl.n, cl.countries], -1),
                                 hovertemplate=NAME[M] + "<br>%{customdata[0]}: %{y:+.2f} %<br>"
                                 "%{customdata[1]} localities, "
                                 "%{customdata[2]} countries<extra></extra>"),
                      row=2, col=1)
        # localities per class, one row of numbers per measure in its colour
        for _, r_ in cl.iterrows():
            fig.add_annotation(text=f"{int(r_.n)}", x=np.log10(r_.median_pop), xref="x4", yref="y4",
                               y={"speed": -8.4, "step_frequency_crossers": -9.8, "step_frequency_footpath": -11.2}[M],
                               showarrow=False, bgcolor="white", borderpad=0, font=dict(size=TICK - 2, color=COL[M]))
    xm = LOC["speed"].dropna(subset=["lpop_ghsl"]).lpop_ghsl.mean()
    gx = np.linspace(max(4.7, xm - 7.4 / (100 * CB * LN10)), 7.6, 30)     # the line stops above the numbers
    fig.add_trace(go.Scatter(x=10 ** gx, y=100 * CB * LN10 * (gx - xm), mode="lines", showlegend=False,
                             line=dict(color="black", width=0.9, dash="dash"),
                             hovertemplate="classic %{y:+.1f} %<extra></extra>"),
                  row=2, col=1)
    fig.add_hline(y=0, line=dict(color=GREY, width=0.5), row=2, col=1)
    fig.update_xaxes(type="log", title_text="Urban-centre population (GHSL)", dtick=1, tickformat=".0s",
                     range=[4.7, 7.75], row=2, col=1)
    fig.update_yaxes(title_text="Difference from mean (%)", range=[-12, 12], row=2, col=1)
    fig.add_annotation(text="Classic<br>relation", x=xm + 9 / (100 * CB * LN10), y=9, xref="x4", yref="y4",
                       showarrow=False, xanchor="left", xshift=4, font=dict(size=TICK - 0.5))
    letter(fig, "d", "x4", "y4")

    # e: forest of the slopes as shares of the classic relation
    SPEC = [("pooled_ghsl", "GHSL, pooled"), ("pooled_map", "Mapping, pooled"),
            ("within_ghsl", "GHSL, within country"),
            ("within_map", "Mapping, within country"), ("gdp_ghsl", "GHSL, with GDP per head"),
            ("gdp_map", "Mapping, with GDP per head")]
    yoff = {"speed": 0.25, "step_frequency_crossers": 0.0, "step_frequency_footpath": -0.25}
    for M in NAME:
        for j, (key, lab) in enumerate(SPEC):
            r = ROWS[(ROWS.measure == M) & (ROWS.spec == key)].iloc[0]
            yy = len(SPEC) - 1 - j + yoff[M]
            if M == "speed":
                v, lo, hi = 100 * r.share, 100 * r.share_lo, 100 * r.share_hi
                fig.add_trace(go.Scatter(x=[v], y=[yy], mode="markers", showlegend=False,
                                         marker=dict(size=4.5, color=COL[M]),
                                         error_x=dict(type="data", symmetric=False, array=[hi - v],
                                                      arrayminus=[v - lo],
                                                      thickness=0.9, width=0, color=COL[M]),
                                         hovertemplate=f"{NAME[M]}, {lab}<br>"
                                                       f"{v:+.1f} % [{lo:+.1f}, {hi:+.1f}]<extra></extra>"),
                              row=2, col=2)
            else:
                for tag, sym, dy in (("lit", "circle", 0.06), ("lidar", "circle-open", -0.06)):
                    v, lo, hi = 100 * r[f"share_{tag}"], 100 * r[f"share_{tag}_lo"], 100 * r[f"share_{tag}_hi"]
                    fig.add_trace(go.Scatter(x=[v], y=[yy + dy], mode="markers", showlegend=False,
                                             marker=dict(size=4.5, color=COL[M], symbol=sym,
                                                         line=dict(width=1, color=COL[M])),
                                             error_x=dict(type="data", symmetric=False, array=[hi - v],
                                                          arrayminus=[v - lo],
                                                          thickness=0.9, width=0, color=COL[M]),
                                             hovertemplate=f"{NAME[M]}, {lab}, ε {tag}<br>"
                                                           f"{v:+.1f} % [{lo:+.1f}, {hi:+.1f}]<extra></extra>"),
                                  row=2, col=2)
    fig.add_vline(x=0, line=dict(color=GREY, width=0.5), row=2, col=2)
    fig.add_vline(x=100, line=dict(color="black", width=0.9, dash="dash"), row=2, col=2)
    fig.add_annotation(text="Classic<br>relation", x=100, y=5.45, xref="x5", yref="y5", showarrow=False,
                       xanchor="right",
                       xshift=-3, font=dict(size=TICK - 0.5))
    fig.add_annotation(text="Step frequency:<br>● ε literature<br>○ ε lidar", x=0.93, y=0.30, xref="x5 domain",
                       yref="y5 domain",
                       showarrow=False, xanchor="right", yanchor="bottom", align="left",
                       font=dict(size=TICK - 0.5, color="black"))
    fig.update_xaxes(title_text="Share of the classic relation (%)", range=[-25, 108], dtick=25, row=2, col=2)
    fig.update_yaxes(tickvals=list(range(len(SPEC))), ticktext=[lab for _, lab in SPEC][::-1], range=[-0.6, 5.6],
                     ticks="", row=2, col=2)
    letter(fig, "e", "x5", "y5", xshift=-118)
    base_layout(fig, 180, 128, legend=dict(orientation="h", x=0.5, xanchor="center", y=1.045, yanchor="bottom",
                                           font=dict(size=TICK), itemsizing="trace", bgcolor="rgba(0,0,0,0)"))
    fig.update_layout(margin=dict(l=40, r=6, t=26, b=30), xaxis4=dict(domain=[0, 0.27]), xaxis5=dict(domain=[0.50, 1]))
    return fig


def fig_variation(data):
    """Spread of the locality means, variance shares and reliability."""
    R = data.results
    LOC = {M: data.table(f"localities_{M}") for M in NAME}
    KB = R["conversion"]["between_localities"]   # estimate per real unit, between localities
    fig = make_subplots(rows=3, cols=3, specs=[[{}, {"rowspan": 3}, {"rowspan": 3}], [{}, None, None],
                                               [{}, None, None]],
                        horizontal_spacing=0.10, vertical_spacing=0.06, shared_xaxes=False)
    binw = 0.75
    for i, M in enumerate(NAME):
        d = LOC[M]
        g = d["mean"].mean()
        k = 100 / g / (KB if M == "speed" else 1)
        z = (d["mean"] - g) * k
        bins = np.arange(-15, 15 + binw, binw)
        h, e = np.histogram(z, bins)
        fig.add_trace(go.Bar(x=(e[:-1] + e[1:]) / 2, y=h, width=binw * 0.92,
                             marker=dict(color=rgba(COL[M], 0.75), line=dict(width=0)),
                             showlegend=False,
                             hovertemplate=NAME[M] + "<br>%{x:+.1f} %: %{y} localities<extra></extra>"),
                      row=i + 1, col=1)
        rel = R["measures"][M]["reliability"]
        s_noise = rel["rms_se_of_means"] * k
        s_obs = z.std()
        gx = np.linspace(-15, 15, 200)
        for s, dash, nm in ((s_noise, "dash", "noise only"), (s_obs, "solid", "observed")):
            fig.add_trace(go.Scatter(x=gx,
                                     y=len(z) * binw * np.exp(-gx ** 2 / (2 * s ** 2)) / (s * np.sqrt(2 * np.pi)),
                                     mode="lines", line=dict(color="black", width=0.8, dash=dash), showlegend=False,
                                     hovertemplate=f"{nm}: SD {s:.1f} %<extra></extra>"), row=i + 1, col=1)
        short = {"speed": "Speed", "step_frequency_crossers": "Step freq., crossers",
                 "step_frequency_footpath": "Step freq., footpaths"}[M]
        fig.add_annotation(text=f"{short}<br>SD {s_obs:.1f} %<br>noise {s_noise:.1f} %", x=0.01, y=0.98,
                           xref=f"x{[1, 4, 5][i] if i else ''} domain".replace("x1 ", "x "),
                           yref=f"y{[1, 4, 5][i] if i else ''} domain".replace("y1 ", "y "),
                           showarrow=False, xanchor="left", yanchor="top", align="left", font=dict(size=TICK - 0.5))
        fig.update_xaxes(range=[-15, 15], dtick=5, showticklabels=(i == 2), row=i + 1, col=1,
                         title_text="Locality mean, difference from mean (%)" if i == 2 else None)
        fig.update_yaxes(title_text="Localities" if i == 1 else None, row=i + 1, col=1)
    letter(fig, "a", "x", "y")
    fig.add_annotation(text="— observed   – – sampling noise alone", x=0.0, y=1.0, xref="x domain", yref="y domain",
                       yshift=12,
                       showarrow=False, xanchor="left", yanchor="bottom", font=dict(size=TICK - 0.5))
    # b: variance shares
    COMP = [("track", "Between pedestrians", "#d9d9d9"), ("video", "Between videos", "#969696"),
            ("locality", "Between localities", "#525252"), ("country", "Between countries", "#000000")]
    names = [NAME[M].replace("Step frequency, ", "Step freq.,<br>") for M in NAME]
    for key, lab, colr in COMP:
        vals = [100 * R["measures"][M]["variance_shares"][key] for M in NAME]
        fig.add_trace(go.Bar(y=names, x=vals, orientation="h", name=lab,
                             marker=dict(color=colr, line=dict(color="white", width=0.8)),
                             text=[f"{v:.0f}" if key in ("track", "video") else "" for v in vals], width=0.55,
                             textposition="inside", insidetextanchor="middle",
                             textfont=dict(size=TICK - 0.5, color="black"),
                             hovertemplate=lab + ": %{x:.1f} %<extra></extra>", showlegend=True), row=1, col=2)
    fig.update_layout(barmode="stack")
    for j, M in enumerate(NAME):
        vs_ = R["measures"][M]["variance_shares"]
        fig.add_annotation(text=f"localities {100 * vs_['locality']:.1f} %, countries {100 * vs_['country']:.1f} %",
                           x=100, y=names[j], xref="x2", yref="y2", yshift=-25, showarrow=False, xanchor="right",
                           font=dict(size=TICK - 0.5))
    fig.update_xaxes(title_text="Share of variance (%)", range=[0, 100], dtick=25, row=1, col=2)
    fig.update_yaxes(autorange="reversed", ticks="", row=1, col=2)
    letter(fig, "b", "x2", "y2", xshift=-62)
    # c: reliability of a locality mean against the number of tracks
    nn = np.logspace(1, 4, 120)
    for M in NAME:
        vc = R["measures"][M]["variance_components"]
        tau = vc["var_locality"] + vc["var_country"]
        kpv = R["measures"][M]["reliability"]["mean_tracks_per_video"]
        rel = tau / (tau + vc["var_video"] / np.maximum(nn / kpv, 1) + vc["var_track"] / nn)
        fig.add_trace(go.Scatter(x=nn, y=rel, mode="lines", line=dict(color=COL[M], width=1.3), showlegend=False,
                                 hovertemplate=NAME[M] + "<br>%{x:.0f} tracks: %{y:.2f}<extra></extra>"), row=1, col=3)
        rr = R["measures"][M]["reliability"]
        fig.add_trace(go.Scatter(x=[rr["median_tracks_per_locality"]], y=[rr["split_half_sb"]], mode="markers",
                                 marker=dict(size=5, color=COL[M], symbol="diamond",
                                             line=dict(color="white", width=0.6)),
                                 error_y=dict(type="data", symmetric=False,
                                              array=[rr["split_half_hi"] - rr["split_half_sb"]],
                                              arrayminus=[rr["split_half_sb"] - rr["split_half_lo"]], thickness=0.9,
                                              width=0, color=COL[M]),
                                 showlegend=False,
                                 hovertemplate=NAME[M] + "<br>"
                                 "split-half %{y:.2f} at the median %{x:.0f} tracks<extra></extra>"),
                      row=1, col=3)
    fig.add_vline(x=50, line=dict(color=GREY, width=0.5, dash="dot"), row=1, col=3)
    fig.update_xaxes(type="log", title_text="Tracks per locality", dtick=1, row=1, col=3)
    fig.update_yaxes(title_text="Reliability of a locality mean", range=[0, 1], dtick=0.2, row=1, col=3)
    letter(fig, "c", "x3", "y3")
    fig.add_annotation(text="".join(f"<span style='color:{COL[M]}'>●</span> {NAME[M]}<br>" for M in NAME) +
                       "— from variance components<br>◆ split-half, median locality",
                       x=0.98, y=0.03, xref="x3 domain", yref="y3 domain", showarrow=False, xanchor="right",
                       yanchor="bottom",
                       align="left", font=dict(size=TICK - 0.5))
    base_layout(fig, 180, 70, legend=dict(orientation="h", x=0.36, xanchor="left", y=1.02, yanchor="bottom",
                                          font=dict(size=TICK), bgcolor="rgba(0,0,0,0)", traceorder="normal"))
    fig.update_layout(margin=dict(l=36, r=8, t=26, b=30))
    return fig


def fig_size_classes(data):
    """Difference from the mean by class of urban population."""
    R = data.results
    CB = R["classic_relation"]["beta_at_mean"]
    EPS_L, EPS_W = R["step_frequency"]["exponent_literature"], R["step_frequency"]["exponent_lidar"]
    S = data.table("sample_localities")
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.09)
    for i, M in enumerate(NAME):
        cl = pd.DataFrame(R["measures"][M]["classes"])
        c = i + 1
        S1 = S[S[f"in50_{M}"] & S.lpop_ghsl.notna()]
        xm = S1.lpop_ghsl.mean()
        gx = np.linspace(4.7, 7.7, 40)
        if M == "speed":
            fig.add_trace(go.Scatter(x=10 ** gx, y=100 * CB * LN10 * (gx - xm), mode="lines", showlegend=False,
                                     line=dict(color="black", width=0.9, dash="dash"), hoverinfo="skip"), row=1, col=c)
        else:
            lo_, hi_ = 100 * CB * LN10 / EPS_W * (gx - xm), 100 * CB * LN10 / EPS_L * (gx - xm)
            fig.add_trace(go.Scatter(x=np.r_[10 ** gx, 10 ** gx[::-1]], y=np.r_[hi_, lo_[::-1]], fill="toself",
                                     fillcolor="rgba(0,0,0,0.10)",
                                     line=dict(width=0), hoverinfo="skip", showlegend=False), row=1, col=c)
            fig.add_trace(go.Scatter(x=10 ** gx, y=hi_, mode="lines", line=dict(color="black", width=0.9, dash="dash"),
                                     showlegend=False, hoverinfo="skip"), row=1, col=c)
        fig.add_hline(y=0, line=dict(color=GREY, width=0.5), row=1, col=c)
        fig.add_trace(go.Scatter(x=cl.median_pop, y=cl.pct, mode="markers", marker=dict(size=5, color=COL[M]),
                                 showlegend=False,
                                 error_y=dict(type="data", symmetric=False, array=cl.pct_hi - cl.pct,
                                              arrayminus=cl.pct - cl.pct_lo,
                                              thickness=0.9, width=0, color=COL[M]),
                                 customdata=np.stack([cl["class"], cl.n, cl.countries], -1),
                                 hovertemplate="%{customdata[0]}: %{y:+.2f} %<br>"
                                               "%{customdata[1]} localities, "
                                               "%{customdata[2]} countries<extra></extra>"),
                      row=1, col=c)
        for _, r in cl.iterrows():
            fig.add_annotation(text=f"{int(r.n)}", x=np.log10(r.median_pop), y=-11.2, xref=f"x{c if c > 1 else ''}",
                               yref=f"y{c if c > 1 else ''}",
                               showarrow=False, font=dict(size=TICK - 1.5, color=GREY))
        fig.update_xaxes(type="log", dtick=1, tickformat=".0s", range=[4.7, 7.75],
                         title_text="Urban-centre population (GHSL)", row=1, col=c)
        fig.update_yaxes(range=[-12, 12], title_text=("Difference from mean (%)" if c == 1 else None), row=1, col=c)
        fig.add_annotation(text=NAME[M] + (" (real units)" if M == "speed" else ""), x=0.02, y=0.99,
                           xref=f"x{c if c > 1 else ''} domain",
                           yref=f"y{c if c > 1 else ''} domain", showarrow=False, xanchor="left", yanchor="top",
                           font=dict(size=TICK - 0.5))
        letter(fig, "abc"[i], f"x{c if c > 1 else ''}", f"y{c if c > 1 else ''}")
    fig.add_annotation(text=f"– – classic relation; band: ε {EPS_L:.1f}–{EPS_W:.1f}; grey numbers: localities",
                       x=1, y=1.0, xref="paper", yref="paper", yshift=4, showarrow=False, xanchor="right",
                       yanchor="bottom",
                       font=dict(size=TICK - 0.5))
    base_layout(fig, 180, 62)
    fig.update_layout(margin=dict(l=36, r=6, t=22, b=30))
    return fig


def fig_calibration(data):
    """Average slope of the speed model on the lidar speed, by dataset and pooled."""
    R = data.results
    WM = data.table("lidar_speed_waymo")
    AM = data.table("lidar_speed_av2")
    PM = pd.concat([WM[["lidar", "model"]].assign(ds="w"), AM[["lidar", "model"]].assign(ds="a")])

    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.08)
    for c, (D_, title, key) in enumerate(((WM, "Waymo", "waymo"), (AM, "Argoverse 2", "av2"),
                                          (PM, "Pooled", "pooled")), start=1):
        xr, yr = f"x{c if c > 1 else ''}", f"y{c if c > 1 else ''}"
        if key == "pooled":
            for ds, sym in (("w", "circle"), ("a", "circle-open")):
                q = D_[D_.ds == ds]
                fig.add_trace(go.Scatter(x=q.lidar, y=q.model, mode="markers", showlegend=False, hoverinfo="skip",
                                         marker=dict(size=3 if sym == "circle" else 3.5, symbol=sym,
                                                     color=rgba(COL["speed"], 0.45 if sym == "circle" else 1),
                                                     line=dict(width=0 if sym == "circle" else 0.7,
                                                               color=COL["speed"]))), row=1, col=c)
        else:
            sym = "circle" if key == "waymo" else "circle-open"
            fig.add_trace(go.Scatter(x=D_.lidar, y=D_.model, mode="markers", showlegend=False, hoverinfo="skip",
                                     marker=dict(size=3 if sym == "circle" else 3.5, symbol=sym,
                                                 color=rgba(COL["speed"], 0.45 if sym == "circle" else 1),
                                                 line=dict(width=0 if sym == "circle" else 0.7, color=COL["speed"]))),
                          row=1, col=c)
        fig.add_trace(go.Scatter(x=[0.2, 2.7], y=[0.2, 2.7], mode="lines",
                                 line=dict(color=GREY, width=0.6, dash="dot"),
                                 showlegend=False, hoverinfo="skip"), row=1, col=c)
        bf = binfit(D_)
        for e_ in (1.0, 1.8):
            fig.add_vline(x=e_, line=dict(color=GREY, width=0.5, dash="dash"), row=1, col=c)
        for b_ in bf:
            gx = np.array([b_["lo"], b_["hi"]])
            fig.add_trace(go.Scatter(x=gx, y=b_["ym"] + b_["slope"] * (gx - b_["xm"]), mode="lines",
                                     line=dict(color="black", width=1.4),
                                     showlegend=False,
                                     hovertemplate=f"bin slope {b_['slope']:.2f}, share {b_['share']:.2f}, "
                                                   f"n {b_['n']}<extra></extra>"),
                          row=1, col=c)
            fig.add_annotation(text=f"{b_['slope']:.2f}<br>×{b_['share']:.2f}", x=float(np.clip(b_["xm"], 0.45, 2.45)),
                               y=2.62,
                               xref=xr, yref=yr, showarrow=False, yanchor="top", font=dict(size=TICK - 1))
        ad = sum(b_["slope"] * b_["share"] for b_ in bf)
        cb_ = R["conversion"]["by_dataset"][key]
        assert abs(ad - cb_) < 1e-9, (key, ad)
        fig.add_annotation(text=f"{title}, n = {len(D_)}<br>average derivative<br>Σ slope × share = {ad:.2f}", x=0.97,
                           y=0.03,
                           xref=f"{xr} domain", yref=f"{yr} domain", showarrow=False, xanchor="right",
                           yanchor="bottom", align="right",
                           font=dict(size=TICK - 0.5))
        fig.update_xaxes(range=[0.2, 2.7], dtick=0.5, title_text="Lidar speed (m/s)", row=1, col=c)
        fig.update_yaxes(range=[0.2, 2.7], dtick=0.5, title_text=("Model estimate (m/s)" if c == 1 else None), row=1,
                         col=c)
        letter(fig, "abc"[c - 1], xr, yr)
    base_layout(fig, 180, 66)
    fig.update_layout(margin=dict(l=36, r=6, t=16, b=30))
    return fig


def study_label(r):
    """First author and year of a published study, with what a derived row pools."""
    first = str(r.authors).replace("(derived) ", "").split(";")[0].split(",")[0].split(" & ")[0].strip()
    rest = re.sub(r"^[a-z]+(\d{4}_?)+", "", r.study_id).replace("_", " ")
    rest = {"nz": "New Zealand", "pooled all": "pooled, all studies",
            "pooled pace of life": "pooled, pace-of-life studies",
            "pooled traffic": "pooled, traffic engineering"}.get(rest, rest)
    year = (str(r.year) if isinstance(r.year, str) or not np.isnan(r.year)
            else " + ".join(re.findall(r"\d{4}", r.study_id)))
    return f"{first} {year}" + (f" ({rest})" if rest else "")


def fig_literature(data):
    """Published slopes of walking speed on city size next to this study's, % of mean speed per tenfold
    population."""
    R = data.results["published_studies"]
    T = data.table("published_studies").sort_values(["year_order", "study_id"], ascending=False)
    labels = [study_label(r) for r in T.itertuples()]
    own = [("This study, within country", R["own_within"]), ("This study, pooled (primary)", R["own_primary"])]
    ylab = [lab for lab, _ in own] + labels
    fig = go.Figure()
    fig.add_vline(x=0, line=dict(color=GREY, width=0.6))
    fig.add_vline(x=R["classic_pct_at_own_mean"], line=dict(color="black", width=0.9, dash="dash"))
    kind = np.where(T.study_id == "bornstein1976", "classic", T.reuses_bornstein_data)
    for reuse, sym, name in (("classic", "square", "the classic study"), ("no", "circle", "later, independent"),
                             ("yes", "circle-open", "reuses the classic data")):
        q = T[kind == reuse]
        lab = [study_label(r) for r in q.itertuples()]
        has = q.pct_per_tenfold_lo.notna()
        fig.add_trace(go.Scatter(
            x=q.pct_per_tenfold, y=lab, mode="markers", name=name, showlegend=False,
            marker=dict(size=5, symbol=sym, color="black", line=dict(width=1, color="black")),
            error_x=dict(type="data", symmetric=False, array=(q.pct_per_tenfold_hi - q.pct_per_tenfold).where(has, 0),
                         arrayminus=(q.pct_per_tenfold - q.pct_per_tenfold_lo).where(has, 0), thickness=0.9, width=0,
                         color="black"),
            customdata=np.stack([q.n_places.fillna(-1).astype(int), q.value_type], -1),
            hovertemplate="%{y}: %{x:+.1f} % per tenfold<br>%{customdata[0]} places; %{customdata[1]}"
                          "<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=[o["real_pct"] for _, o in own], y=[lab for lab, _ in own], mode="markers", name="this study",
        showlegend=False,
        marker=dict(size=6, symbol="diamond", color=COL["speed"]),
        error_x=dict(type="data", symmetric=False, array=[o["real_pct_hi"] - o["real_pct"] for _, o in own],
                     arrayminus=[o["real_pct"] - o["real_pct_lo"] for _, o in own], thickness=1.1, width=0,
                     color=COL["speed"]),
        hovertemplate="%{y}: %{x:+.2f} % per tenfold<extra></extra>"))
    fig.add_annotation(text="classic relation", x=R["classic_pct_at_own_mean"], y=1, yref="paper", yanchor="bottom",
                       showarrow=False, font=dict(size=TICK - 0.5))
    base_layout(fig, 120, 8 + 5.2 * len(ylab))
    fig.update_yaxes(categoryorder="array", categoryarray=ylab, ticks="", showline=False)
    fig.update_xaxes(title_text="Change in walking speed per tenfold population (% of mean speed)", range=[-40, 75],
                     dtick=10)
    fig.add_annotation(text="■ the classic study   ● later, independent   ○ reuses the classic data   "
                            f"<span style='color:{COL['speed']}'>◆</span> this study (real units)",
                       x=1, y=1, xref="paper", yref="paper", yshift=14, xanchor="right", yanchor="bottom",
                       showarrow=False, font=dict(size=TICK - 0.5))
    fig.update_layout(margin=dict(l=170, r=8, t=30, b=30))
    return fig


def fig_specification_curve(data):
    """Every estimate of the slope on population as a share of the classic relation, sorted, with the choices behind
    each (step frequency converted with the literature elasticity)."""
    T = data.table("specification_curve").sort_values("share").reset_index(drop=True)
    T["x"] = np.arange(1, len(T) + 1)
    CH = [("population", ["GHSL", "mapping"]),
          ("comparison", ["pooled", "within country", "between countries", "within channel",
                          "within channel and country"]),
          ("sample", ["all", ">= 30 tracks", ">= 100 tracks", "without suburbs", "below 3 million",
                      "below 1 million", "daytime, alone"]),
          ("covariate", ["none", "GDP per head", "composition", "national height", "temperature"]),
          ("estimator", ["OLS", "mixed model", "instrumented"])]
    levels = [(c, v) for c, vs in CH for v in vs]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.42, 0.58])
    for y_, ln in ((0, dict(color=GREY, width=0.6)), (100, dict(color="black", width=0.9, dash="dash"))):
        fig.add_trace(go.Scatter(x=[0, len(T) + 1], y=[y_, y_], mode="lines", line=ln, showlegend=False,
                                 hoverinfo="skip"), row=1, col=1)
    for M, q in T.groupby("measure"):
        fig.add_trace(go.Scatter(
            x=q.x, y=q.share, mode="markers", name=NAME[M], marker=dict(size=4, color=COL[M]),
            error_y=dict(type="data", symmetric=False, array=q.share_hi - q.share, arrayminus=q.share - q.share_lo,
                         thickness=0.8, width=0, color=COL[M]),
            customdata=np.stack([q.row, q.n], -1),
            hovertemplate="%{customdata[0]}: %{y:+.1f} % of the classic relation (%{customdata[1]} localities)"
                          "<extra></extra>"), row=1, col=1)
        ys = [len(levels) - levels.index((c, getattr(r, c))) for r in q.itertuples() for c, _ in CH]
        xs = [r.x for r in q.itertuples() for _ in CH]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(size=3.2, color=COL[M], symbol="square")), row=2, col=1)
    fig.add_annotation(text="classic relation", x=0.01, xref="x domain", y=100, yref="y", yanchor="bottom",
                       xanchor="left", showarrow=False, font=dict(size=TICK - 0.5))
    base_layout(fig, 180, 150)
    fig.update_yaxes(title_text="Share of the classic relation (%)", range=[-40, 112], dtick=20, row=1, col=1)
    fig.update_yaxes(tickvals=list(range(len(levels), 0, -1)),
                     ticktext=[f"{c}: {v.replace('>=', '≥')}" for c, v in levels], range=[0.3, len(levels) + 0.7],
                     showline=False, ticks="", row=2, col=1)
    fig.update_xaxes(title_text="Specification, sorted by estimate", range=[0, len(T) + 1], row=2, col=1)
    fig.update_xaxes(showticklabels=False, row=1, col=1)
    for k in range(1, len(levels)):
        if levels[k][0] != levels[k - 1][0]:
            fig.add_hline(y=len(levels) - k + 0.5, line=dict(color=GREY, width=0.4), row=2, col=1)
    letter(fig, "a", "x", "y")
    letter(fig, "b", "x2", "y2")
    fig.update_layout(margin=dict(l=150, r=8, t=26, b=30),
                      legend=dict(orientation="h", x=0, y=1.0, yanchor="bottom", xanchor="left",
                                  font=dict(size=TICK)))
    return fig


def fig_settlement_size(data):
    """Pace against settlement size, in % of settlements of 1 to 5 million. a, walking-speed scale: crossing speed
    divided by K with the places and the relation of the 1976 study; b, the direct measures in their own units: step
    frequency of all walkers and crossing speed as measured. Open markers: added localities below 50,000; filled:
    main sample."""
    T = data.table("settlement_size").sort_values("S_median")
    sf = T[T.series == "step_frequency_all_walkers"]
    spk, spm = T[T.series == "crossing_speed_divided_by_K"], T[T.series == "crossing_speed_measured"]
    places, rel = T[T.series == "places_1976"], T[T.series == "relation_1976"]
    col_sf, col_sp = "#CC79A7", COL["speed"]
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.13)

    def series(d, colour, name, c, show, shift=1.0, split=False):
        fig.add_trace(go.Scatter(x=d.S_median * shift, y=d.pct, mode="lines", line=dict(color=colour, width=0.7),
                                 showlegend=False, hoverinfo="skip"), row=1, col=c)
        parts = [(d[d["sample"] == "new"], "circle-open", ", added localities <50k"),
                 (d[d["sample"] != "new"], "circle", ", main sample")] if split else [
            (d, "circle", "")]
        for part, symbol, words in parts:
            fig.add_trace(go.Scatter(x=part.S_median * shift, y=part.pct, mode="markers", name=name + words,
                                     showlegend=show, marker=dict(size=5, symbol=symbol, color=colour,
                                                                  line=dict(width=1, color=colour)),
                                     error_y=dict(type="data", symmetric=False, array=part.pct_hi - part.pct,
                                                  arrayminus=part.pct - part.pct_lo, thickness=0.9, width=0,
                                                  color=colour),
                                     customdata=np.stack([part["class"], part.n, part.localities, part.countries],
                                                         -1),
                                     hovertemplate="%{customdata[0]}: %{y:+.2f} %<br>%{customdata[1]} readings, "
                                                   "%{customdata[2]} localities, %{customdata[3]} countries"
                                                   "<extra></extra>"), row=1, col=c)

    for c in (1, 2):
        fig.add_hline(y=0, line=dict(color=GREY, width=0.5), row=1, col=c)
        fig.add_shape(type="rect", x0=1e6, x1=5e6, y0=0, y1=1, xref="x" if c == 1 else "x2",
                      yref="y domain" if c == 1 else "y2 domain", fillcolor="rgba(0,0,0,0.08)", line_width=0,
                      layer="below")    # the reference class
        fig.update_xaxes(type="log", dtick=1, tickformat=".0s", range=[2, 7.6],
                         title_text="Settlement size (inhabitants)", row=1, col=c)
    fig.add_trace(go.Scatter(x=rel.S_median, y=rel.pct, mode="lines", name="1976 relation",
                             line=dict(color="black", width=0.9, dash="dash"), hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=places.S_median, y=places.pct, mode="markers", name="Places of the 1976 study",
                             marker=dict(size=4.5, symbol="diamond-open", color="black", line=dict(width=0.8)),
                             text=places["class"], hovertemplate="%{text}: %{y:+.1f} %<extra></extra>"), row=1, col=1)
    series(spk, col_sp, "Crossing speed / K", 1, True, split=True)
    series(sf, col_sf, "Step frequency, all walkers", 2, True, shift=0.93)
    series(spm, col_sp, "Crossing speed as measured", 2, False, shift=1.07, split=True)
    fig.update_yaxes(range=[-65, 20], dtick=20, title_text="Difference in walking speed from 1–5 million (%)",
                     row=1, col=1)
    fig.update_yaxes(range=[-6, 4], dtick=2, title_text="Difference from 1–5 million<br>(% of each measure's mean)",
                     row=1, col=2)
    for c, txt in ((1, "Walking-speed scale"), (2, "Direct measures, own units; blue: crossing speed as measured")):
        fig.add_annotation(text=txt, x=0.03, y=0.99, xref=f"x{c if c > 1 else ''} domain",
                           yref=f"y{c if c > 1 else ''} domain", showarrow=False, xanchor="left", yanchor="top",
                           font=dict(size=TICK))
    letter(fig, "a", "x", "y", xshift=-40, yshift=16)
    letter(fig, "b", "x2", "y2", xshift=-44, yshift=16)
    base_layout(fig, 180, 74)
    fig.update_layout(margin=dict(l=40, r=6, t=44, b=32),
                      legend=dict(orientation="h", x=0, y=1.02, xanchor="left", yanchor="bottom",
                                  font=dict(size=TICK), tracegroupgap=0, entrywidth=0.33, entrywidthmode="fraction"))
    return fig


FIGURES = {f.__name__: f for f in (fig_sample, fig_validation, fig_city_size, fig_variation, fig_size_classes,
                                   fig_calibration, fig_literature, fig_specification_curve, fig_settlement_size)}


def write_figures(data_dir, out_dir, names=None):
    """Write the figures and return the written paths.

    data_dir: folder with the input tables; out_dir: output folder, made if missing; names: which figures (keys of
    FIGURES), default all.
    """
    data = FigureData(data_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    mathjax = pio.kaleido.scope.mathjax
    pio.kaleido.scope.mathjax = None        # no label uses MathJax, and its "Loading" box can end up in a PDF
    try:
        for name in names or FIGURES:
            if name == "fig_settlement_size" and not (data.folder / "settlement_size.csv").exists():
                continue                # the stored tables of the small settlements are not there
            fig = FIGURES[name](data)
            html, png, pdf = (out / f"{name}.{ext}" for ext in ("html", "png", "pdf"))
            fig.write_html(html, include_plotlyjs=True, full_html=True, div_id=name)
            fig.write_image(png, scale=3)
            fig.write_image(pdf)
            paths += [html, png, pdf]
    finally:
        pio.kaleido.scope.mathjax = mathjax
    return paths
