"""05 — Behind the Science: how the data were joined, split and tested."""
import datetime as dt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from reefui import data, guarded, optional, theme as t
from reefui.components import pipeline_svg


def stages(q, split):
    train = int((split.partition == "train").sum())
    test = int((split.partition == "test").sum())
    draws = int(data.ablation().valid_draws.min())
    return [
        ("Survey archive", f"{int(q['original_rows']):,}",
         "The BCO-DMO global bleaching and environmental archive: field surveys from 9 monitoring programmes with "
         "site coordinates, dates, percent bleaching and survey-time thermal metrics. Missing codes (<code>nd</code>) "
         "become missing values; source row numbers are kept for audit."),
        ("Eligible surveys", f"{int(q['eligible']):,}",
         f"Rows need a valid bleaching percentage (0–100), a date whose preceding month the satellite covers, and valid "
         f"coordinates. {int(q['repeated sample']):,} substrate rows repeating the same site and sample are collapsed after "
         "checking that date, location, outcome and predictors agree. Bleaching is recorded when Percent_Bleaching > 0."),
        ("MODIS months", "238",
         "NASA Aqua MODIS monthly chlorophyll-a (2018 reprocessing) served by NOAA OceanWatch ERDDAP, July 2002 – April 2022, "
         "on a 1/24° grid (4,320 × 8,640 cells). Only local candidate cells are requested, never whole rasters."),
        ("Matched ≤ 5 km", f"{int(q['matched']):,}",
         f"Each survey takes the nearest valid pixel within {q['max_distance_km']:.0f} km in the calendar month before it. "
         f"{int(q['fallback_matches']):,} needed a farther pixel because the closest was cloud- or land-masked. "
         f"{int(q['no_valid_pixel']):,} surveys had no valid pixel and are excluded from every model."),
        ("Site-held-out split", f"{train:,} / {test:,}",
         "An 80/20 split by site group: every survey from a reef — and from any other ID at identical coordinates — "
         "lands on one side only. Hyper-parameters are tuned with three grouped folds inside the training side."),
        ("Paired models", "20",
         "Logistic regression, k-nearest neighbours, linear SVM, random forest and a dummy baseline, each fit on four "
         "feature sets. Imputation, log1p transforms and scaling are learned inside each training fold."),
        ("Site bootstrap", f"{draws:,}",
         "Held-out sites are resampled with replacement; every model pair is scored on the same draws, giving paired 95% "
         "intervals for the change that chlorophyll-a makes. No model is refitted on test data."),
    ]


@st.fragment
def pipeline(q, split):
    st_ = stages(q, split)
    pick = st.segmented_control("Pipeline stage", [s[0] for s in st_], default=st_[0][0], key="sci_stage",
                                label_visibility="collapsed") or st_[0][0]
    i = [s[0] for s in st_].index(pick)
    t.raw(pipeline_svg([(a, b, c) for a, b, c in st_], i))
    with st.container(key="glass_stage"):
        st.html(f'<div class="eyebrow">Stage {i + 1:02d} · {pick}</div><p style="margin:.5rem 0 0">{st_[i][2]}</p>')


def matching_schematic():
    """Illustrative geometry of the nearest-valid-pixel search (not data)."""
    cell, n = 44, 7
    ox, oy = 20, 20
    reef = (ox + 3.35 * cell, oy + 3.6 * cell)
    radius = cell * 5 / 4.64
    masked = {(3, 3), (2, 3), (3, 4), (4, 4), (2, 4)}
    rects, best, bestd = [], None, 1e9
    for r in range(n):
        for c in range(n):
            cx, cy = ox + (c + .5) * cell, oy + (r + .5) * cell
            d = np.hypot(cx - reef[0], cy - reef[1])
            inside = d <= radius
            if inside and (r, c) not in masked and d < bestd:
                best, bestd = (cx, cy, r, c), d
            fill = ("url(#hatch)" if (r, c) in masked else
                    "rgba(53,224,193,0.10)" if inside else "rgba(168,230,207,0.03)")
            rects.append(f'<rect x="{ox + c * cell + 1}" y="{oy + r * cell + 1}" width="{cell - 2}" height="{cell - 2}" rx="4" '
                         f'fill="{fill}" stroke="rgba(168,230,207,0.14)"/>')
            rects.append(f'<circle cx="{cx}" cy="{cy}" r="1.6" fill="rgba(245,243,235,0.35)"/>')
    bx, by, _, _ = best
    return f"""<svg viewBox="0 0 620 350" width="100%" role="img" aria-label="Illustration of nearest valid pixel matching">
<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
<rect width="6" height="6" fill="rgba(245,243,235,0.04)"/><line x1="0" y1="0" x2="0" y2="6" stroke="rgba(245,243,235,0.25)" stroke-width="2"/></pattern></defs>
{''.join(rects)}
<circle cx="{reef[0]}" cy="{reef[1]}" r="{radius:.1f}" fill="none" stroke="{t.TURQUOISE}" stroke-dasharray="5 5" stroke-width="1.4"/>
<line x1="{reef[0]}" y1="{reef[1]}" x2="{bx}" y2="{by}" stroke="{t.PEARL}" stroke-width="1.6"/>
<rect x="{bx - cell / 2 + 1}" y="{by - cell / 2 + 1}" width="{cell - 2}" height="{cell - 2}" rx="4" fill="none" stroke="{t.TURQUOISE}" stroke-width="2.2"/>
<circle cx="{reef[0]}" cy="{reef[1]}" r="7" fill="{t.CORAL}" stroke="{t.ABYSS}" stroke-width="2"/>
<g font-family="Manrope, sans-serif" font-size="12" fill="{t.PEARL}">
<text x="345" y="44" fill="{t.TURQUOISE}" font-family="JetBrains Mono, monospace" font-size="10" letter-spacing="2">ILLUSTRATIVE GEOMETRY</text>
<circle cx="352" cy="74" r="6" fill="{t.CORAL}"/><text x="366" y="78">Reef survey location</text>
<rect x="346" y="96" width="14" height="14" rx="3" fill="url(#hatch)" stroke="rgba(168,230,207,.3)"/><text x="366" y="108">Masked pixel (cloud, land, glint)</text>
<rect x="346" y="126" width="14" height="14" rx="3" fill="none" stroke="{t.TURQUOISE}" stroke-width="2"/><text x="366" y="138">Nearest valid pixel centre</text>
<line x1="346" y1="162" x2="360" y2="162" stroke="{t.TURQUOISE}" stroke-dasharray="4 3"/><text x="366" y="166">5 km great-circle radius</text>
<text x="346" y="200" fill="{t.MUTED}" font-size="11.5"><tspan x="346">Grid spacing 1/24° ≈ 4.6 km at the equator.</tspan>
<tspan x="346" dy="17">Distance: Haversine on a 6,371 km sphere.</tspan>
<tspan x="346" dy="17">Longitudes wrap across ±180°.</tspan>
<tspan x="346" dy="17">No pixel is borrowed from another month.</tspan></text></g></svg>"""


def matching(df):
    m = df[df.matched]
    a, b = st.columns([1.15, 1], gap="large")
    with a:
        t.raw(matching_schematic())
    with b:
        fig = go.Figure(go.Histogram(x=m.distance_km, xbins=dict(start=0, end=5, size=0.25),
                                     marker=dict(color="rgba(53,224,193,.6)", line=dict(width=1, color=t.ABYSS)),
                                     hovertemplate="%{x} km<br>%{y:,} surveys<extra></extra>"))
        med = m.distance_km.median()
        fig.add_vline(x=med, line=dict(color=t.PEARL, dash="dot"), annotation_text=f"median {med:.2f} km",
                      annotation_font_color=t.PEARL)
        fig.update_layout(height=250, margin=dict(l=8, r=8, t=30, b=8), xaxis=dict(title="Distance to matched pixel · km"),
                          yaxis=dict(title="Surveys"), title=dict(text="Actual match distances", font=dict(size=12, color=t.MUTED)))
        t.chart(fig)
        rk = m["rank"].astype(int).clip(upper=4).value_counts().sort_index()
        labels = {1: "Closest centre", 2: "2nd closest", 3: "3rd closest", 4: "4th or farther"}
        fig = go.Figure(go.Bar(x=rk.values, y=[labels[i] for i in rk.index], orientation="h",
                               marker=dict(color=[t.TURQUOISE] + ["rgba(168,230,207,.45)"] * (len(rk) - 1), cornerradius=4),
                               text=[f"{v:,}" for v in rk.values], textposition="outside", textfont=dict(color=t.PEARL),
                               cliponaxis=False, hovertemplate="%{y}: %{x:,} surveys<extra></extra>"))
        fig.update_layout(height=190, margin=dict(l=8, r=40, t=30, b=8), yaxis=dict(autorange="reversed", tickfont=dict(color=t.PEARL)),
                          xaxis=dict(showticklabels=False, showgrid=False),
                          title=dict(text="Which candidate pixel was used", font=dict(size=12, color=t.MUTED)))
        t.chart(fig)


@st.fragment
def temporal(df):
    m = df[df.matched]
    a, b = st.columns([1.2, 1], gap="large")
    with a:
        day = st.date_input("Pick a survey date", value=dt.date(2016, 3, 15), min_value=dt.date(2002, 8, 1),
                            max_value=dt.date(2020, 12, 31), key="sci_date")
        survey = pd.Timestamp(day)
        sat = (survey.to_period("M") - 1)
        start = sat - 2
        months = [start + k for k in range(6)]
        w, x0 = 92, 14
        boxes = []
        for k, mo in enumerate(months):
            is_sat, is_survey = mo == sat, mo == survey.to_period("M")
            stroke = t.TURQUOISE if is_sat else t.CORAL if is_survey else "rgba(168,230,207,.2)"
            fill = "rgba(53,224,193,.12)" if is_sat else "rgba(255,119,109,.10)" if is_survey else "rgba(8,43,54,.5)"
            boxes.append(f'<rect x="{x0 + k * w}" y="40" width="{w - 8}" height="52" rx="10" fill="{fill}" stroke="{stroke}" '
                         f'stroke-width="{1.8 if (is_sat or is_survey) else 1}"/>'
                         f'<text x="{x0 + k * w + (w - 8) / 2}" y="71" text-anchor="middle" fill="{t.PEARL}" font-size="13" '
                         f'font-family="Manrope, sans-serif">{mo.strftime("%b %Y")}</text>')
        si = months.index(sat)
        vi = months.index(survey.to_period("M"))
        frac = (survey.day - 1) / survey.days_in_month
        sx = x0 + vi * w + frac * (w - 8)
        t.raw(f"""<svg viewBox="0 0 570 160" width="100%" role="img" aria-label="Preceding-month matching timeline">
{''.join(boxes)}
<line x1="{sx}" y1="30" x2="{sx}" y2="100" stroke="{t.CORAL}" stroke-width="2"/>
<circle cx="{sx}" cy="30" r="5" fill="{t.CORAL}"/>
<text x="{sx}" y="20" text-anchor="middle" fill="{t.CORAL}" font-size="11" font-family="JetBrains Mono, monospace">SURVEY {survey.strftime('%d %b').upper()}</text>
<path d="M{sx} 112 C {sx} 140, {x0 + si * w + (w - 8) / 2} 140, {x0 + si * w + (w - 8) / 2} 100" fill="none"
 stroke="{t.TURQUOISE}" stroke-width="1.6" stroke-dasharray="4 4" marker-end="url(#ah)"/>
<defs><marker id="ah" markerWidth="8" markerHeight="8" refX="4" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8Z" fill="{t.TURQUOISE}"/></marker></defs>
<text x="{x0 + si * w + (w - 8) / 2}" y="155" text-anchor="middle" fill="{t.TURQUOISE}" font-size="11" font-family="JetBrains Mono, monospace">CHL-A MONTH</text>
</svg>""")
        t.caption(f"A survey on <b>{survey.strftime('%d %B %Y')}</b> is paired with the <b>{sat.strftime('%B %Y')}</b> MODIS composite, "
                  "even when it took place on the 1st or the 31st. Using the complete previous month means the chlorophyll-a "
                  "value was fully observed before the survey; the current month would partly overlap it.")
    with b:
        ex = m.sample(6, random_state=int(day.strftime("%Y%m%d")) % 10_000)[["Date", "sat_time", "distance_km", "chlor_a", "Country_Name"]]
        ex = ex.assign(Date=ex.Date.dt.strftime("%Y-%m-%d"), sat_time=ex.sat_time.str[:7]).rename(columns={
            "Date": "Survey date", "sat_time": "MODIS month", "distance_km": "Distance km", "chlor_a": "Chl-a mg/m³",
            "Country_Name": "Country"})
        st.html('<div class="eyebrow">Real matched records · random sample</div>')
        st.dataframe(ex.style.format({"Distance km": "{:.2f}", "Chl-a mg/m³": "{:.3f}"}), hide_index=True, width="stretch")
        lag_ok = (m.sat_period.dt.to_period("M") == m.Date.dt.to_period("M") - 1).mean()
        t.caption(f"Checked in code for every row: <b>{lag_ok:.0%}</b> of {len(m):,} matched surveys use exactly the preceding "
                  "calendar month. Change the date to draw a different sample.")


def coverage(q, df):
    labeled = int(q["eligible"] + q["repeated sample"])
    steps = [("Archive rows", int(q["original_rows"])), ("Inside satellite time range", int(q["overlap_before_label_filter"])),
             ("…with a valid bleaching label", labeled), ("Distinct site–sample surveys", int(q["eligible"])),
             ("Matched to a valid pixel ≤ 5 km", int(q["matched"]))]
    a, b = st.columns([1.2, 1], gap="large")
    with a:
        fig = go.Figure(go.Funnel(y=[s[0] for s in steps], x=[s[1] for s in steps], textinfo="value+percent initial",
                                  marker=dict(color=["rgba(168,230,207,.30)", "rgba(168,230,207,.40)", "rgba(168,230,207,.52)",
                                                     "rgba(53,224,193,.62)", t.TURQUOISE]),
                                  connector=dict(line=dict(color="rgba(168,230,207,.2)", width=1)),
                                  textfont=dict(color=t.PEARL), hovertemplate="%{y}<br>%{x:,} rows<extra></extra>"))
        fig.update_layout(height=360, margin=dict(l=8, r=8, t=10, b=8), yaxis=dict(tickfont=dict(color=t.PEARL)))
        t.chart(fig)
    with b:
        g = df.groupby(["Ocean_Name", "matched"]).target.agg(["size", "mean"]).reset_index()
        tot = df.groupby("Ocean_Name").size().sort_values()
        fig = go.Figure()
        for flag, color, name in [(True, t.TURQUOISE, "Matched"), (False, t.MUTED, "No valid pixel")]:
            x = g[g.matched == flag].set_index("Ocean_Name").reindex(tot.index)
            fig.add_trace(go.Bar(y=tot.index, x=x["size"], orientation="h", name=name, marker=dict(color=color, cornerradius=3),
                                 customdata=x["mean"] * 100,
                                 hovertemplate="%{y} · " + name + "<br>%{x:,} surveys<br>%{customdata:.0f}% bleached<extra></extra>"))
        fig.update_layout(barmode="stack", height=280, margin=dict(l=8, r=8, t=30, b=8), legend=dict(y=1.12),
                          yaxis=dict(tickfont=dict(color=t.PEARL)), xaxis=dict(title="Eligible surveys"), bargap=0.3)
        t.chart(fig)
        sh = df.groupby("matched").target.mean()
        t.note(f"<b>Selection check.</b> Bleaching was recorded in <b>{sh[True]:.1%}</b> of matched surveys but "
               f"<b>{sh[False]:.1%}</b> of unmatched ones. Models are compared fairly within the matched cohort, but results "
               "may not transfer to reefs the satellite cannot see.", warn=True)


def grouped_split(split):
    g = split.groupby("site_group").agg(partition=("partition", "first"), fold=("fold", "first"),
                                        n=("target", "size")).reset_index()
    rng = np.random.default_rng(42)
    shown = g.iloc[rng.choice(len(g), size=min(len(g), 640), replace=False)].sort_values(["partition", "fold"])
    shown = shown.reset_index(drop=True)
    cols = 40
    shown["cx"], shown["cy"] = shown.index % cols, shown.index // cols
    color = {("test", -1): t.CORAL, ("train", 0): "#1FA98F", ("train", 1): "#5B93E8", ("train", 2): "#9A7CE0"}
    label = {("test", -1): "Held-out test", ("train", 0): "Training · fold 1", ("train", 1): "Training · fold 2",
             ("train", 2): "Training · fold 3"}
    a, b = st.columns([1.5, 1], gap="large")
    with a:
        fig = go.Figure()
        for key, c in color.items():
            s = shown[(shown.partition == key[0]) & (shown.fold == key[1])]
            fig.add_trace(go.Scatter(x=s.cx, y=s.cy, mode="markers", name=label[key],
                                     marker=dict(symbol="square", size=8, color=c, line=dict(width=0)),
                                     customdata=np.c_[s.site_group, s.n],
                                     hovertemplate="Site group %{customdata[0]}<br>%{customdata[1]} surveys<br>" + label[key] + "<extra></extra>"))
        fig.update_layout(height=270, margin=dict(l=8, r=8, t=30, b=8), legend=dict(y=1.14),
                          xaxis=dict(visible=False), yaxis=dict(visible=False, autorange="reversed", scaleanchor="x"))
        t.chart(fig)
        t.caption(f"Each square is a real site group ({len(shown):,} of {len(g):,} shown, sampled at random). Its colour is "
                  "where all of its surveys went. Validation folds are drawn only from training groups.")
    with b:
        tab = split.groupby("partition").agg(surveys=("target", "size"), sites=("Site_ID", "nunique"),
                                             groups=("site_group", "nunique"), bleached=("target", "mean"))
        tab = tab.rename(index={"train": "Training", "test": "Held-out test"})
        st.dataframe(tab.style.format({"surveys": "{:,}", "sites": "{:,}", "groups": "{:,}", "bleached": "{:.1%}"}),
                     width="stretch")
        overlap = set(split[split.partition == "train"].Site_ID) & set(split[split.partition == "test"].Site_ID)
        t.note(f"<b>{len(overlap)} site IDs</b> appear on both sides — verified from the saved split ledger. A random row split "
               "would let a model memorise a reef from one visit and ‘predict’ the next; grouping by site measures performance "
               "at reefs it has never seen.")


def findings(scores, ab):
    s = scores.set_index(["experiment", "model"])
    best = scores.loc[scores.f1.idxmax()]
    auc = scores.loc[scores.roc_auc.idxmax()]
    rf = ab[(ab.comparison == "B-A") & (ab.model == "RF")].set_index("metric")
    rfd = ab[(ab.comparison == "D-C") & (ab.model == "RF")].set_index("metric")
    a, b_ = s.loc[("A", "RF")], s.loc[("B", "RF")]
    sig = ab[(ab.metric == "f1") & (ab.model != "Dummy") & ((ab.ci_low > 0) | (ab.ci_high < 0))]
    lr = ab[(ab.comparison == "B-A") & (ab.model == "LR")].set_index("metric").loc["recall"]
    items = [
        ("Chlorophyll-a helped the thermal forest",
         f"F1 {t.fmt_delta(rf.loc['f1'].delta)} (95% CI {t.fmt_delta(rf.loc['f1'].ci_low)} to {t.fmt_delta(rf.loc['f1'].ci_high)}), "
         f"recall {t.fmt_delta(rf.loc['recall'].delta)}, ROC-AUC {t.fmt_delta(rf.loc['roc_auc'].delta)}. "
         f"That is {int(a.fn - b_.fn)} fewer missed bleaching surveys and {int(a.fp - b_.fp)} fewer false alarms out of 3,442."),
        ("The gain was not universal",
         f"Only {len(sig)} of {len(ab[(ab.metric == 'f1') & (ab.model != 'Dummy')])} learned-model F1 comparisons have an interval "
         f"excluding zero. Logistic-regression recall moved {t.fmt_delta(lr.delta)} when chlorophyll-a was added."),
        ("Habitat absorbs the signal",
         f"With depth and turbidity already present, the forest's F1 changed by {t.fmt_delta(rfd.loc['f1'].delta)} "
         f"(CI {t.fmt_delta(rfd.loc['f1'].ci_low)} to {t.fmt_delta(rfd.loc['f1'].ci_high)}). Chlorophyll-a and turbidity are "
         "strongly correlated, so they carry overlapping information."),
        ("Non-linear models win",
         f"Best F1: {data.ALGORITHMS[best.model]} on {best.experiment} ({best.f1:.4f}). Best ROC-AUC: "
         f"{data.ALGORITHMS[auc.model]} on {auc.experiment} ({auc.roc_auc:.4f}). Linear models ranked cases only modestly "
         f"(ROC-AUC ≤ {scores[scores.model.isin(['LR', 'SVM'])].roc_auc.max():.2f})."),
    ]
    cols = st.columns(2, gap="large")
    for i, (title, text) in enumerate(items):
        with cols[i % 2].container(key=f"glass_find{i}"):
            st.html(f'<div class="eyebrow">Finding {i + 1:02d}</div><div style="font-family:Instrument Serif,Georgia,serif;'
                    f'font-size:1.6rem;margin:.3rem 0 .4rem">{title}</div><p style="margin:0">{text}</p>')
    t.caption("These statements are generated from outputs/metrics/scores.csv and ablation.csv each time the page loads, "
              "so they update automatically if the notebook is re-run.")


def limits():
    a, b = st.columns(2, gap="large")
    with a:
        with st.container(key="glass_limits"):
            st.html("""<div class="eyebrow">Limitations</div><ul style="margin:.6rem 0 0;padding-left:1.1rem">
<li>Satellite chlorophyll-a is a proxy for surface phytoplankton; cloud, shallow bottoms and turbid coastal water degrade retrievals.</li>
<li>11% of eligible surveys had no valid pixel, and they bleached less often: a real selection effect.</li>
<li>Thermal metrics describe the survey period, so the models classify past surveys; they are not forecasts.</li>
<li>Survey effort is uneven across programmes, regions and years; Donner records in this cohort are all positive.</li>
<li>Bootstrap intervals hold the fitted models fixed and are not adjusted for multiple comparisons.</li>
<li>Probabilities are not calibrated against an independent dataset.</li></ul>""")
    with b:
        with st.container(key="glass_future"):
            st.html("""<div class="eyebrow">Future work</div><ul style="margin:.6rem 0 0;padding-left:1.1rem">
<li>Lagged and multi-month chlorophyll-a windows, plus anomalies relative to each site's own climatology.</li>
<li>Test transfer across ocean basins and monitoring programmes with leave-one-region-out validation.</li>
<li>Calibrate probabilities (isotonic / Platt) on grouped folds and report reliability curves.</li>
<li>Add other free satellite products — Kd490 water clarity, PAR light, sea-level anomaly — under the same paired test.</li>
<li>Forecast set-up: predictors observed strictly before the survey window.</li></ul>""")


def team():
    people = [("Tahreem Zahir Khan", "503816", "Dataset integration · ML development"),
              ("Sarmad Saleem", "505576", "Preprocessing · exploratory analysis")]
    guides = [("Dr. Junaid Younas", "Instructor"), ("Iram Tariq Bhatti", "Lab Engineer")]
    cols = st.columns(4, gap="medium")
    for col, (name, sid, role) in zip(cols, people):
        initials = "".join(w[0] for w in name.split()[:2])
        with col.container(key=f"glass_team{sid}"):
            st.html(f'<div style="display:flex;gap:.8rem;align-items:center"><div style="width:46px;height:46px;border-radius:50%;'
                    f'display:grid;place-items:center;background:linear-gradient(135deg,{t.TURQUOISE},{t.NAVY});font-weight:700;'
                    f'color:{t.ABYSS}">{initials}</div><div><div style="font-weight:600">{name}</div>'
                    f'<div class="caption mono">{sid}</div></div></div><div class="caption" style="margin-top:.6rem">{role}</div>')
    for col, (name, role) in zip(cols[2:], guides):
        with col.container(key=f"glass_guide{role[:3]}"):
            st.html(f'<div class="eyebrow">{role}</div><div style="font-weight:600;margin-top:.4rem">{name}</div>'
                    '<div class="caption" style="margin-top:.6rem">CS 245 · Machine Learning</div>')


@guarded
def main():
    t.page_intro("05", "Behind the Science", "From a field note to a <em>fair test.</em>",
                 "How 41,361 archive rows became a site-held-out experiment: what was joined, what was excluded, and why "
                 "the comparison between models with and without chlorophyll-a is fair.")
    q = data.integration()

    t.section("01 · Pipeline", "The integration pipeline", "Select a stage to see what happens there. Counts are read from the saved audit reports.")
    optional(lambda: pipeline(q, data.split()))
    t.section("02 · Space", "Satellite-to-reef matching",
              "Each survey looks for the nearest MODIS pixel centre with a valid reading, up to 5 km away.")
    optional(lambda: matching(data.surveys()))
    t.section("03 · Time", "Preceding-month temporal matching",
              "The chlorophyll-a value always comes from the complete calendar month before the survey.")
    optional(lambda: temporal(data.surveys()))
    t.section("04 · Coverage", "Who made it into the study",
              "Each filter is logged. Unmatched surveys are kept in the audit and excluded from all models.")
    optional(lambda: coverage(q, data.surveys()))
    t.section("05 · Validation", "Site-grouped validation", "Why the test set is made of whole reefs, not random rows.")
    optional(lambda: grouped_split(data.split()))
    t.section("06 · Findings", "What we found", "")
    findings(data.scores(), data.ablation())
    t.section("07 · Honesty", "Limitations and future work", "")
    limits()
    t.section("08 · Team", "The people behind REEF911", "")
    team()


main()
