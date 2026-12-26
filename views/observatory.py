"""01 — Ocean Observatory: where the reef surveys are, and what they recorded."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from reefui import data, guarded, optional, theme as t
from reefui.components import hero


def stats_ribbon(df):
    q = data.integration()
    s = data.scores().iloc[0]
    test = int(s[["tn", "fp", "fn", "tp"]].sum())
    t.ribbon([
        (f"{int(q['original_rows']):,}", "Archive rows", "BCO-DMO global bleaching survey file"),
        (f"{len(df):,}", "Distinct surveys", "one row per site and sample, 2002–2020"),
        (f"{int(q['matched']):,}", "Satellite-matched", f"{q['coverage_pct']:.1f}% paired with MODIS chlorophyll-a"),
        (f"{int(q['matched_sites']):,}", "Reef sites", "in the modelling cohort"),
        (f"{test:,}", "Held-out surveys", "at sites no model ever trained on"),
    ])


@st.fragment
def world_map(df):
    left, right = st.columns([2.15, 1], gap="large")
    with left:
        c1, c2, c3 = st.columns([1.25, 0.85, 1.25])
        layer = c1.segmented_control("Layer", ["Sites", "Outcomes", "Hotspots"],
                                     default="Sites", key="obs_layer")
        proj = c2.segmented_control("Projection", ["Globe", "Flat"], default="Flat", key="obs_proj")
        scope = c3.segmented_control("Satellite match", ["All", "Matched", "No pixel"],
                                     default="All", key="obs_scope")
        layer, proj, scope = layer or "Sites", proj or "Flat", scope or "All"
        view = df if scope == "All" else df[df.matched == (scope == "Matched")]
        if view.empty:
            t.empty("No surveys", "No survey matches this layer selection.")
            return
        fig = go.Figure()
        if layer == "Sites":
            s = data.sites(view, ("observatory", scope))
            s = s.sort_values("surveys")
            fig.add_trace(go.Scattergeo(
                lon=s.Longitude_Degrees, lat=s.Latitude_Degrees, mode="markers",
                marker=dict(size=np.clip(3 + np.sqrt(s.surveys) * 1.6, 4, 22), color=s.share,
                            coloraxis="coloraxis", line=dict(width=0.6, color="rgba(4,18,25,0.85)"), opacity=0.9),
                customdata=np.c_[s.site, s.country, s.surveys, s.share * 100, s["first"], s["last"], s.mean_pct],
                hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>%{customdata[2]} surveys, "
                              "%{customdata[4]}–%{customdata[5]}<br>Bleaching recorded in <b>%{customdata[3]:.0f}%</b>"
                              "<br>Mean bleached cover %{customdata[6]:.1f}%<extra></extra>"))
            fig.update_layout(coloraxis=dict(colorscale=t.SEQ_CORAL, cmin=0, cmax=1,
                                             colorbar=dict(title="Share of surveys<br>with bleaching", tickformat=".0%",
                                                           len=0.6, x=1.0)))
        elif layer == "Outcomes":
            for outcome, color in [("No bleaching", t.NOT_BLEACHED), ("Bleached", t.BLEACHED)]:
                g = view[view.outcome == outcome]
                fig.add_trace(go.Scattergeo(
                    lon=g.Longitude_Degrees, lat=g.Latitude_Degrees, mode="markers", name=f"{outcome} · {len(g):,}",
                    marker=dict(size=4.5, color=color, opacity=0.55, line=dict(width=0)),
                    customdata=np.c_[g.Site_Name, g.Country_Name, g.date_long, g.Percent_Bleaching],
                    hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>%{customdata[2]}<br>"
                                  "Bleached cover %{customdata[3]:.1f}%<extra>" + outcome + "</extra>"))
        else:
            g = view.assign(gy=np.floor(view.Latitude_Degrees / 2) * 2 + 1, gx=np.floor(view.Longitude_Degrees / 2) * 2 + 1)
            h = g.groupby(["gy", "gx"]).agg(n=("target", "size"), k=("target", "sum"),
                                            dhw=("TSA_DHW", "median")).reset_index()
            h = h[h.n >= 10]
            h["share"] = h.k / h.n
            fig.add_trace(go.Scattergeo(
                lon=h.gx, lat=h.gy, mode="markers",
                marker=dict(symbol="square", size=np.clip(5 + np.sqrt(h.n), 6, 26), color=h.share,
                            coloraxis="coloraxis", opacity=0.85, line=dict(width=0)),
                customdata=np.c_[h.n, h.share * 100, h.dhw, h.gy, h.gx],
                hovertemplate="2° cell centred %{customdata[3]:.0f}°, %{customdata[4]:.0f}°<br>%{customdata[0]} surveys"
                              "<br>Bleaching recorded in <b>%{customdata[1]:.0f}%</b><br>Median TSA DHW %{customdata[2]:.1f} °C·wk<extra></extra>"))
            fig.update_layout(coloraxis=dict(colorscale=t.SEQ_CORAL, cmin=0, cmax=1,
                                             colorbar=dict(title="Share bleached", tickformat=".0%", len=0.6)))
        fig.update_geos(projection_type="orthographic" if proj == "Globe" else "natural earth",
                        projection_rotation=dict(lon=150, lat=5) if proj == "Globe" else None,
                        fitbounds=False if proj == "Globe" else "locations")
        fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0),
                          legend=dict(y=0.02, x=0.01, yanchor="bottom", bgcolor="rgba(4,18,25,0.6)"))
        t.chart(fig)
        if layer == "Outcomes":
            t.legend([("No bleaching recorded", t.NOT_BLEACHED), ("Bleaching recorded", t.BLEACHED)])
        t.caption("Each mark is real survey data. Drag to pan, scroll to zoom, switch to Globe to rotate. "
                  "Hotspot cells need at least 10 surveys. Shares describe where surveys were made, "
                  "which is not a random sample of the world's reefs.")
    with right:
        hotspots(view)


def hotspots(df):
    st.html('<div class="eyebrow">Geographic hotspots</div>'
            '<div style="font-family:Instrument Serif,Georgia,serif;font-size:1.55rem;margin:.2rem 0 .1rem">'
            'Ecoregions with the highest share of bleached surveys</div>')
    g = df.groupby("Ecoregion_Name").agg(n=("target", "size"), k=("target", "sum")).reset_index()
    g = g[(g.n >= 60) & (g.Ecoregion_Name != "Unrecorded")]
    if g.empty:
        t.empty("Too few surveys", "No ecoregion has 60 or more surveys in this selection.")
        return
    g["share"] = g.k / g.n
    g["lo"], g["hi"] = data.wilson(g.k, g.n)
    g = g.nlargest(12, "share").sort_values("share")
    fig = go.Figure(go.Scatter(
        x=g.share, y=g.Ecoregion_Name, mode="markers",
        marker=dict(size=10, color=t.BLEACHED, line=dict(width=2, color=t.ABYSS)),
        error_x=dict(type="data", symmetric=False, array=g.hi - g.share, arrayminus=g.share - g.lo,
                     color="rgba(255,119,109,0.45)", thickness=1.5, width=0),
        customdata=np.c_[g.n, g.k, g.lo * 100, g.hi * 100],
        hovertemplate="<b>%{y}</b><br>%{customdata[1]} of %{customdata[0]} surveys bleached (%{x:.0%})"
                      "<br>95% interval %{customdata[2]:.0f}–%{customdata[3]:.0f}%<extra></extra>"))
    fig.update_layout(height=470, margin=dict(l=4, r=12, t=8, b=8),
                      xaxis=dict(range=[0, 1.02], tickformat=".0%", title="Share of surveys with bleaching"),
                      yaxis=dict(tickfont=dict(size=10.5, color=t.PEARL)))
    t.chart(fig)
    t.caption("Ecoregions with ≥ 60 surveys. Bars are 95% Wilson intervals: short bars mean many surveys.")


@st.fragment
def timeline(df):
    years = sorted(df.year.unique())
    lo, hi = st.select_slider("Years", options=years, value=(years[0], years[-1]), key="obs_years")
    c1, c2 = st.columns([1, 1])
    ocean = c1.multiselect("Ocean basin", sorted(df.Ocean_Name.unique()), placeholder="All basins", key="obs_ocean")
    metric = c2.segmented_control("Lower panel", ["Survey effort", "Heat stress", "Chlorophyll-a"],
                                  default="Survey effort", key="obs_lower") or "Survey effort"
    view = df[df.year.between(lo, hi)]
    if ocean:
        view = view[view.Ocean_Name.isin(ocean)]
    if view.empty:
        t.empty("No surveys in this window", "Widen the year range or clear the basin filter.")
        return
    y = view.groupby("year").agg(n=("target", "size"), k=("target", "sum"), dhw=("TSA_DHW", "median"),
                                 dhw_q3=("TSA_DHW", lambda s: s.quantile(.75)), chl=("chlor_a", "median"),
                                 chl_q1=("chlor_a", lambda s: s.quantile(.25)),
                                 chl_q3=("chlor_a", lambda s: s.quantile(.75))).reset_index()
    y["share"] = y.k / y.n
    y["lo"], y["hi"] = data.wilson(y.k, y.n)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.08)
    fig.add_trace(go.Scatter(x=np.r_[y.year, y.year[::-1]], y=np.r_[y.hi, y.lo[::-1]], fill="toself",
                             fillcolor="rgba(255,119,109,0.14)", line=dict(width=0), hoverinfo="skip",
                             showlegend=False), 1, 1)
    fig.add_trace(go.Scatter(x=y.year, y=y.share, mode="lines+markers", line=dict(color=t.BLEACHED, width=2),
                             marker=dict(size=8, color=t.BLEACHED, line=dict(width=2, color=t.ABYSS)),
                             customdata=np.c_[y.n, y.k, y.lo * 100, y.hi * 100], showlegend=False,
                             hovertemplate="<b>%{x}</b><br>%{customdata[1]:,} of %{customdata[0]:,} surveys bleached"
                                           " (%{y:.0%})<br>95% interval %{customdata[2]:.0f}–%{customdata[3]:.0f}%<extra></extra>"),
                  1, 1)
    if metric == "Survey effort":
        fig.add_trace(go.Bar(x=y.year, y=y.n, marker=dict(color="rgba(168,230,207,0.55)", cornerradius=3),
                             hovertemplate="<b>%{x}</b><br>%{y:,} surveys<extra></extra>", showlegend=False), 2, 1)
        ytitle = "Surveys"
    elif metric == "Heat stress":
        fig.add_trace(go.Bar(x=y.year, y=y.dhw, marker=dict(color="rgba(255,119,109,0.55)", cornerradius=3),
                             customdata=y.dhw_q3, showlegend=False,
                             hovertemplate="<b>%{x}</b><br>Median TSA DHW %{y:.2f} °C·wk<br>"
                                           "Upper quartile %{customdata:.2f}<extra></extra>"), 2, 1)
        ytitle = "Median DHW (°C·wk)"
    else:
        fig.add_trace(go.Scatter(x=np.r_[y.year, y.year[::-1]], y=np.r_[y.chl_q3, y.chl_q1[::-1]], fill="toself",
                                 fillcolor="rgba(53,224,193,0.12)", line=dict(width=0), hoverinfo="skip",
                                 showlegend=False), 2, 1)
        fig.add_trace(go.Scatter(x=y.year, y=y.chl, mode="lines+markers", line=dict(color=t.TURQUOISE, width=2),
                                 marker=dict(size=7), customdata=np.c_[y.chl_q1, y.chl_q3], showlegend=False,
                                 hovertemplate="<b>%{x}</b><br>Median %{y:.3f} mg/m³<br>IQR %{customdata[0]:.3f}–"
                                               "%{customdata[1]:.3f}<extra></extra>"), 2, 1)
        ytitle = "Chl-a (mg/m³)"
    fig.update_yaxes(range=[0, 1.02], tickformat=".0%", title="Surveys with bleaching", row=1, col=1)
    fig.update_yaxes(title=ytitle, row=2, col=1)
    fig.update_xaxes(dtick=1 if hi - lo <= 10 else 2, row=2, col=1)
    fig.update_layout(height=520, hovermode="x unified" if metric != "Survey effort" else "closest",
                      margin=dict(l=8, r=8, t=12, b=8))
    t.chart(fig)
    peak = y.loc[y.share.idxmax()]
    busiest = y.loc[y.n.idxmax()]
    t.caption(f"In this window the highest recorded share was <b>{peak.share:.0%}</b> in {int(peak.year)} "
              f"({int(peak.k):,} of {int(peak.n):,} surveys). Survey effort peaked in {int(busiest.year)} with "
              f"{int(busiest.n):,} surveys. Year-to-year shifts partly reflect <i>where</i> monitoring programmes went, "
              "so read this as a record of observations rather than a global trend estimate. "
              "Chlorophyll-a is shown only for satellite-matched surveys.")


def objective():
    ab = data.ablation()
    rf = ab[(ab.comparison == "B-A") & (ab.model == "RF")].set_index("metric")
    f1 = rf.loc["f1"]
    rows = data.scores().set_index(["experiment", "model"])
    a, b = rows.loc[("A", "RF")], rows.loc[("B", "RF")]
    cols = st.columns(3, gap="large")
    blocks = [
        ("The question", "Does the ocean's productivity in the month before a survey — measured from space as "
                         "chlorophyll-a — help a model recognise coral bleaching at reefs it has never seen, "
                         "beyond what heat stress already explains?"),
        ("The approach", "Join 19,266 reef surveys to NASA Aqua MODIS monthly chlorophyll-a from the preceding "
                         "calendar month, within 5 km. Train 5 model families on 4 feature sets, holding out "
                         "entire reef sites, and compare each pair with and without chlorophyll-a."),
        ("The answer so far", f"For the random forest, adding chlorophyll-a lifted held-out F1 by "
                              f"<b>{t.fmt_delta(f1.delta)}</b> (95% site-bootstrap interval {t.fmt_delta(f1.ci_low)} to "
                              f"{t.fmt_delta(f1.ci_high)}): {int(a.fn - b.fn)} fewer missed bleaching cases and "
                              f"{int(a.fp - b.fp)} fewer false alarms. The gain was model-dependent and vanished "
                              "once depth and turbidity were included."),
    ]
    for col, (title, text) in zip(cols, blocks):
        with col.container(key=f"glass_obj_{title[4:8]}"):
            st.html(f'<div class="eyebrow">{title}</div><p style="margin-top:.6rem">{text}</p>')


@guarded
def main():
    try:
        df = data.surveys()
        coords = len(df[["Latitude_Degrees", "Longitude_Degrees"]].drop_duplicates())
        lede = (f"{coords:,} reef locations, {df.year.min()}–{df.year.max()} field surveys and a satellite reading the "
                "colour of the sea. ")
    except data.Missing:
        df, lede = None, "Two decades of reef surveys and a satellite reading the colour of the sea. "
    hero("CS 245 · Machine learning research · Coral bleaching",
         lede + "REEF911 asks whether ocean productivity sharpens the signal of coral bleaching.")
    optional(lambda: stats_ribbon(df if df is not None else data.surveys()))
    t.section("01 · Observation layer", "A world of reef surveys",
              "Every point below is a field survey from the archive that our pipeline could date and locate. "
              "Colour encodes how often bleaching was recorded there.")
    optional(lambda: world_map(df if df is not None else data.surveys()))
    t.section("02 · Environmental timeline", "Two decades of bleaching records",
              "Filter by years and basin. The upper panel tracks the share of surveys recording bleaching with a 95% "
              "interval; the lower panel shows survey effort, heat stress or ocean productivity for the same years.")
    optional(lambda: timeline(df if df is not None else data.surveys()))
    t.section("03 · Research objective", "Why satellite chlorophyll-a?",
              "Heat stress is the established driver of mass bleaching. Nutrient-rich, productive water has been linked "
              "to lower thermal tolerance in corals. REEF911 tests whether that signal adds measurable predictive value.")
    objective()


main()
