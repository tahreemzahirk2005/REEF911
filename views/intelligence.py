"""03 — Ocean Intelligence: chlorophyll-a, heat stress and bleaching in the matched surveys."""
from calendar import month_abbr

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import gaussian_kde

from reefui import data, guarded, theme as t

SELECT_KEY = "intel_scatter"
DHW_BANDS = [(-0.01, 0, "0"), (0, 1, "0–1"), (1, 4, "1–4"), (4, 8, "4–8"), (8, np.inf, "8+")]


def filters(df):
    with st.container(key="glass_filters"):
        c1, c2, c3 = st.columns([1.4, 1.5, 1])
        oceans = c1.multiselect("Ocean basin", sorted(df.Ocean_Name.unique()), placeholder="All basins",
                                key="intel_ocean")
        years = sorted(df.year.unique())
        lo, hi = c2.select_slider("Survey years", options=years, value=(years[0], years[-1]), key="intel_years")
        hemi = c3.segmented_control("Hemisphere", ["Both", "Northern", "Southern"], default="Both",
                                    key="intel_hemi") or "Both"
    view = df[df.year.between(lo, hi)]
    if oceans:
        view = view[view.Ocean_Name.isin(oceans)]
    if hemi != "Both":
        view = view[view.hemisphere == hemi]
    return view, ("intelligence", tuple(oceans), lo, hi, hemi)


def selected_ids(view):
    """Row ids picked with box/lasso on the scatter (read before it re-renders)."""
    state = st.session_state.get(SELECT_KEY)
    try:
        points = state["selection"]["points"]
    except (KeyError, TypeError):
        return None
    ids = {int(p["customdata"][0]) for p in points if p.get("customdata") is not None}
    ids &= set(view.index)
    return ids or None


def kpis(view, focus):
    sub = view.loc[sorted(focus)] if focus else view
    scope = f"{len(sub):,} selected surveys" if focus else "surveys in view"
    t.ribbon([
        (f"{len(sub):,}", "Surveys", scope if focus else "matched to a satellite pixel"),
        (f"{sub.target.mean():.0%}", "Recorded bleaching", "share of surveys"),
        (f"{sub.chlor_a.median():.3f}<small>mg/m³</small>", "Median chlorophyll-a", "preceding calendar month"),
        (f"{(sub.TSA_DHW >= 4).mean():.0%}", "Under heat alert", "surveys with TSA DHW ≥ 4 °C·weeks"),
    ])


def chl_map(view, key):
    s = data.sites(view, key)
    s = s[s.chl.notna()].sort_values("chl")
    log = np.log10(s.chl)
    ticks = [0.05, 0.1, 0.2, 0.5, 1, 2, 5]
    fig = go.Figure(go.Scattergeo(
        lon=s.Longitude_Degrees, lat=s.Latitude_Degrees, mode="markers",
        marker=dict(size=np.clip(4 + np.sqrt(s.surveys) * 1.2, 5, 18), color=log, colorscale=t.SEQ_TEAL,
                    cmin=np.log10(0.05), cmax=np.log10(5), opacity=0.9, line=dict(width=0.5, color="rgba(4,18,25,.8)"),
                    colorbar=dict(title="Median Chl-a<br>mg/m³", tickvals=np.log10(ticks), ticktext=[str(x) for x in ticks],
                                  len=0.7, thickness=10)),
        customdata=np.c_[s.site, s.country, s.chl, s.surveys, s.share * 100],
        hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>Median Chl-a %{customdata[2]:.3f} mg/m³"
                      "<br>%{customdata[3]} surveys, %{customdata[4]:.0f}% bleached<extra></extra>"))
    fig.update_geos(projection_type="natural earth", fitbounds="locations")
    fig.update_layout(height=430, margin=dict(l=0, r=0, t=6, b=0))
    t.chart(fig)
    t.caption("Brighter = more productive water. Coastal and turbid sites tend to read high; "
              "satellite chlorophyll-a is less reliable in optically complex coastal water.")


def seasonal(view):
    fig = go.Figure()
    for hemi, color, dash, band in [("Northern", t.TURQUOISE, "solid", "rgba(53,224,193,0.10)"),
                                    ("Southern", t.SEAFOAM, "dash", "rgba(168,230,207,0.08)")]:
        g = view[view.hemisphere == hemi]
        if len(g) < 30:
            continue
        m = g.groupby("sat_mon").chlor_a.agg(median="median", q1=lambda s: s.quantile(.25),
                                              q3=lambda s: s.quantile(.75), n="size").reindex(range(1, 13))
        x = [month_abbr[i] for i in m.index]
        fig.add_trace(go.Scatter(x=x + x[::-1], y=list(m.q3) + list(m.q1[::-1]), fill="toself", line=dict(width=0),
                                 fillcolor=band,
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=m["median"], mode="lines+markers", name=f"{hemi} hemisphere",
                                 line=dict(color=color, width=2, dash=dash), marker=dict(size=7),
                                 customdata=np.c_[m.q1, m.q3, m.n],
                                 hovertemplate=f"<b>%{{x}} · {hemi}</b><br>Median %{{y:.3f}} mg/m³<br>IQR %{{customdata[0]:.3f}}–"
                                               "%{customdata[1]:.3f}<br>%{customdata[2]} surveys<extra></extra>"))
        last = m["median"].dropna()
        if len(last):
            fig.add_annotation(x=x[last.index[-1] - 1], y=last.iloc[-1], text=hemi, showarrow=False, xanchor="left",
                               xshift=10, font=dict(color=t.PEARL, size=11))
    fig.update_layout(height=430, margin=dict(l=8, r=60, t=10, b=8), showlegend=False,
                      yaxis=dict(title="Chlorophyll-a · mg/m³", rangemode="tozero"),
                      xaxis=dict(title="Satellite month (month before the survey)"))
    t.chart(fig)
    t.caption("Median and interquartile range by calendar month. Months pool years and places, so these are "
              "descriptive patterns of the surveyed reefs rather than a global seasonal cycle.")


def scatter(view, focus):
    cap = float(view.TSA_DHW.quantile(0.995)) if len(view) else 20
    fig = go.Figure()
    for outcome, color in [("No bleaching", t.NOT_BLEACHED), ("Bleached", t.BLEACHED)]:
        g = view[(view.outcome == outcome) & view.TSA_DHW.notna()]
        fig.add_trace(go.Scattergl(
            x=g.TSA_DHW, y=g.chlor_a, mode="markers", name=f"{outcome} · {len(g):,}",
            marker=dict(size=5, color=color, opacity=0.45, line=dict(width=0)),
            customdata=np.c_[g.index, g.Site_Name, g.date_label, g.Percent_Bleaching],
            hovertemplate="<b>%{customdata[1]}</b> · %{customdata[2]}<br>DHW %{x:.1f} °C·wk · Chl-a %{y:.3f} mg/m³"
                          "<br>Bleached cover %{customdata[3]:.1f}%<extra>" + outcome + "</extra>"))
    fig.update_layout(height=470, dragmode="select", margin=dict(l=8, r=8, t=30, b=8),
                      xaxis=dict(title="Degree heating weeks (TSA) · °C·weeks", range=[-0.5, cap]),
                      yaxis=t.log_axis(title="Preceding-month chlorophyll-a · mg/m³ (log)"))
    t.chart(fig, key=SELECT_KEY, on_select="rerun", selection_mode=("box", "lasso"),
            config={"modeBarButtonsToRemove": ["autoScale2d", "toggleSpikelines"]})
    msg = (f"<b>{len(focus):,}</b> surveys selected; the panels to the right and below now describe only them. "
           "Double-click the chart to clear." if focus else
           "Drag a box or lasso around any region to filter the bleaching-rate grid, densities and violins.")
    t.caption(msg)


def rate_grid(sub):
    if len(sub) < 50:
        t.empty("Too few surveys", "Select a larger region to compare bleaching rates.")
        return
    sub = sub.dropna(subset=["TSA_DHW"]).copy()
    edges = np.unique(sub.chlor_a.quantile([0, .2, .4, .6, .8, 1]).values)
    sub["chl_bin"] = pd.cut(sub.chlor_a, edges, include_lowest=True)
    sub["dhw_bin"] = pd.cut(sub.TSA_DHW, [b[0] for b in DHW_BANDS] + [np.inf], labels=[b[2] for b in DHW_BANDS])
    g = sub.groupby(["chl_bin", "dhw_bin"], observed=False).target.agg(["size", "sum"]).reset_index()
    g["share"] = np.where(g["size"] >= 20, g["sum"] / g["size"].replace(0, np.nan), np.nan)
    z = g.pivot(index="chl_bin", columns="dhw_bin", values="share")
    n = g.pivot(index="chl_bin", columns="dhw_bin", values="size")
    ylab = [f"{iv.left:.2f}–{iv.right:.2f}" for iv in z.index]
    fig = go.Figure(go.Heatmap(
        z=z.values, x=[str(c) for c in z.columns], y=ylab, zmin=0, zmax=1, colorscale=t.SEQ_CORAL, xgap=2, ygap=2,
        customdata=n.values, colorbar=dict(title="Bleached", tickformat=".0%", thickness=10),
        hovertemplate="DHW %{x} °C·wk · Chl-a %{y} mg/m³<br>%{z:.0%} bleached of %{customdata} surveys<extra></extra>"))
    t.annotate_cells(fig, [str(c) for c in z.columns], ylab, z.values,
                     [[("" if np.isnan(v) else f"{v:.0%}") for v in row] for row in z.values], 0, 1, size=11)
    fig.update_layout(height=470, margin=dict(l=8, r=8, t=30, b=8),
                      xaxis=dict(title="Degree heating weeks band · °C·weeks", type="category"),
                      yaxis=dict(title="Chl-a quintile · mg/m³", type="category"))
    t.chart(fig)
    t.caption("Share of surveys recording bleaching in each heat × productivity cell. Blank cells have fewer than 20 surveys.")


@st.cache_data(show_spinner=False)
def kde(values, lo, hi):
    v = np.log10(values)
    if len(v) > 6000:
        v = np.random.default_rng(0).choice(v, 6000, replace=False)
    xs = np.linspace(lo, hi, 200)
    return xs, gaussian_kde(v)(xs)


def density(sub):
    lo, hi = np.log10(0.02), np.log10(8)
    fig = go.Figure()
    for outcome, color, fill in [("No bleaching", t.NOT_BLEACHED, "rgba(53,224,193,0.14)"),
                                 ("Bleached", t.BLEACHED, "rgba(255,119,109,0.14)")]:
        vals = sub.loc[sub.outcome == outcome, "chlor_a"].to_numpy()
        if len(vals) < 10:
            continue
        xs, ys = kde(vals, lo, hi)
        med = np.median(vals)
        fig.add_trace(go.Scatter(x=10 ** xs, y=ys, mode="lines", fill="tozeroy", fillcolor=fill,
                                 line=dict(color=color, width=2), name=f"{outcome} · median {med:.3f}",
                                 hovertemplate=f"{outcome}<br>Chl-a %{{x:.3f}} mg/m³<br>density %{{y:.2f}}<extra></extra>"))
        fig.add_vline(x=med, line=dict(color=color, width=1, dash="dot"))
    fig.update_layout(height=380, margin=dict(l=8, r=8, t=40, b=8),
                      xaxis=t.log_axis(title="Preceding-month chlorophyll-a · mg/m³ (log)"),
                      yaxis=dict(title="Density", showticklabels=False))
    t.chart(fig)
    t.caption("Kernel density of log chlorophyll-a by outcome; dotted lines mark medians. Heavy overlap is why "
              "chlorophyll-a alone cannot classify a survey.")


def violins(sub):
    basins = sub.Ocean_Name.value_counts()
    basins = basins[basins >= 30].index.tolist()
    if not basins:
        t.empty("Too few surveys", "No basin has 30 or more surveys in this selection.")
        return
    fig = go.Figure()
    for outcome, color, side, fill in [("No bleaching", t.NOT_BLEACHED, "negative", "rgba(53,224,193,0.25)"),
                                       ("Bleached", t.BLEACHED, "positive", "rgba(255,119,109,0.25)")]:
        g = sub[(sub.outcome == outcome) & sub.Ocean_Name.isin(basins)]
        fig.add_trace(go.Violin(x=g.Ocean_Name, y=g.chlor_a, side=side, name=outcome, line=dict(color=color, width=1.4),
                                fillcolor=fill,
                                meanline=dict(visible=True), points=False, spanmode="hard", scalemode="width",
                                hoveron="violins", width=0.9))
    fig.update_layout(height=380, violingap=0.15, violinmode="overlay", margin=dict(l=8, r=8, t=40, b=8),
                      yaxis=t.log_axis(title="Chl-a · mg/m³ (log)"), xaxis=dict(categoryorder="array", categoryarray=basins))
    t.chart(fig)
    t.caption("Split violins: left half no bleaching, right half bleached, per basin with ≥ 30 surveys.")


@st.fragment
def dashboard():
    df = data.surveys()
    df = df[df.matched]
    view, key = filters(df)
    if view.empty:
        t.empty("Nothing to show", "No matched surveys satisfy these filters. Widen the year range or clear the basin filter.")
        return
    focus = selected_ids(view)
    sub = view.loc[sorted(focus)] if focus else view
    kpis(view, focus)

    t.section("Chlorophyll-a geography", "Where the water is productive",
              "Median preceding-month chlorophyll-a at each surveyed reef, beside its seasonal rhythm in each hemisphere.")
    a, b = st.columns([1.6, 1], gap="large")
    with a:
        chl_map(view, key)
    with b:
        seasonal(view)

    t.section("Heat × productivity", "Does productive water change the picture at the same heat?",
              "Left: each survey placed by heat stress and chlorophyll-a. Right: how often bleaching was recorded in each "
              "combination. Select points on the left to focus the right.")
    t.legend([("No bleaching recorded", t.NOT_BLEACHED), ("Bleaching recorded", t.BLEACHED)])
    a, b = st.columns([1.25, 1], gap="large")
    with a:
        scatter(view, focus)
    with b:
        rate_grid(sub)

    t.section("Distributions", "How the two outcomes overlap",
              "Density and violin views of chlorophyll-a for the " + ("selected surveys." if focus else "current filters."))
    a, b = st.columns(2, gap="large")
    with a:
        density(sub)
    with b:
        violins(sub)


@guarded
def main():
    t.page_intro("03", "Ocean Intelligence", "The colour of the sea, <em>read against heat.</em>",
                 "Explore the matched cohort: every survey here has a chlorophyll-a value from the calendar month before it. "
                 "Filters apply to all panels, and a selection on the scatter plot filters the panels around it.")
    dashboard()


main()
