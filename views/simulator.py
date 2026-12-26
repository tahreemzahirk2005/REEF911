"""02 — Reef Risk Simulator: the saved pipelines, driven by environmental sliders.

No model is retrained here. Each interaction calls predict_proba on pipelines the
notebook fitted and saved; explanations are computed from those same pipelines.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from reefui import data, guarded, theme as t
from reefui.components import coral_svg, gauge_svg
from reefui.explain import logit_terms, median_swap, presets, probability

FAMILIES = {"Random forest": "RF", "Logistic regression": "LR", "K-nearest neighbours": "KNN"}
BASES = {"Thermal only": "A", "Thermal + habitat": "C"}
KELVIN = 273.15
BANDS = [(0, 4, "Below alert", "Stress possible"), (4, 8, "Alert level 1", "Significant bleaching likely"),
         (8, np.inf, "Alert level 2", "Severe bleaching likely")]


@st.cache_data(show_spinner=False)
def sim_bounds():
    """Slider ranges and the risk-landscape axes, computed once from training rows."""
    frame = data.training_rows()

    def _range(col, lo=0.005, hi=0.995, floor=None):
        a, b = frame[col].quantile([lo, hi])
        return (floor if floor is not None else float(a)), float(b)

    lo, hi = frame.chlor_a.quantile([0.005, 0.995])
    chl = np.unique(np.round(np.geomspace(max(lo, 0.02), hi, 72), 3))
    chl_lo, chl_hi = frame.chlor_a.quantile([0.01, 0.99])
    return {
        "temperature": _range("Temperature_Kelvin"),
        "ssta": _range("SSTA"),
        "tsa": _range("TSA"),
        "tsa_dhw_hi": _range("TSA_DHW")[1],
        "ssta_dhw_hi": _range("SSTA_DHW")[1],
        "depth_hi": _range("Depth_m")[1],
        "turbidity": _range("Turbidity"),
        "chl_options": [float(x) for x in chl],
        "dhw_max": _range("TSA_DHW", hi=0.99)[1],
        "chl_landscape": (float(chl_lo), float(chl_hi)),
    }


def controls(base):
    """Slider column. Returns one model-ready row and the slider values."""
    choice = st.selectbox(f"Start from a measured {SOURCE} survey", list(PRESETS), key="sim_preset",
                          help=f"Each preset is one complete survey from the {SOURCE} partition. "
                               "Moving any slider turns it into a hypothetical scenario.")
    if st.button("Restore measured values", icon=":material/restart_alt:", type="tertiary"):
        st.session_state["sim_reset"] = st.session_state.get("sim_reset", 0) + 1
    tag = f"{choice}-{st.session_state.get('sim_reset', 0)}"
    seed = PRESETS[choice]
    if SOURCE == "held-out" and not pd.isna(seed.target):
        recorded = "bleaching recorded" if seed.target == 1 else "no bleaching recorded"
        st.html(f'<div class="caption">This survey was held out from training. Field outcome: '
                f'<b style="color:{t.CORAL if seed.target == 1 else t.TURQUOISE}">{recorded}</b>.</div>')
    b = sim_bounds()
    v = {}

    def slider(col, text, lo, hi, step, fmt, value, help_text):
        value = float(np.clip(value, lo, hi))
        return st.slider(text, float(lo), float(hi), value, step=step, format=fmt, key=f"s-{col}-{tag}", help=help_text)

    st.html('<div class="eyebrow" style="margin-top:.8rem">Thermal stress</div>')
    lo, hi = b["temperature"]
    sst_c = slider("sst", "Sea surface temperature · °C", round(lo - KELVIN, 1), round(hi - KELVIN, 1), 0.05, "%.2f °C",
                   seed.Temperature_Kelvin - KELVIN, "Survey-time SST from the archive (stored in kelvin).")
    v["Temperature_Kelvin"] = sst_c + KELVIN
    lo, hi = b["ssta"]
    v["SSTA"] = slider("ssta", "SST anomaly · °C", round(lo, 1), round(hi, 1), 0.01, "%+.2f °C", seed.SSTA,
                       "Departure from the long-term mean for that week.")
    lo, hi = b["tsa"]
    v["TSA"] = slider("tsa", "Thermal stress anomaly · °C", round(lo, 1), round(hi, 1), 0.01, "%+.2f °C", seed.TSA,
                      "Departure from the warmest-month climatology. Positive values signal stress.")
    v["TSA_DHW"] = slider("tdhw", "Degree heating weeks (TSA) · °C·weeks", 0.0, round(b["tsa_dhw_hi"], 1), 0.1, "%.1f",
                          seed.TSA_DHW, "Accumulated thermal stress over the preceding 12 weeks.")
    v["SSTA_DHW"] = slider("sdhw", "Accumulated SST anomaly · °C·weeks", 0.0, round(b["ssta_dhw_hi"], 1), 0.1, "%.1f",
                           seed.SSTA_DHW, "SSTA accumulated in the same way as degree heating weeks.")

    st.html('<div class="eyebrow" style="margin-top:.8rem">Ocean productivity</div>')
    options = b["chl_options"]
    start = min(options, key=lambda x: abs(np.log(x) - np.log(seed.chlor_a)))
    v["chlor_a"] = st.select_slider("Preceding-month chlorophyll-a · mg/m³ (log scale)", options=options, value=start,
                                    format_func=lambda x: f"{x:.3f}", key=f"s-chl-{tag}",
                                    help="NASA Aqua MODIS monthly chlorophyll-a for the calendar month before the survey.")
    if base == "C":
        st.html('<div class="eyebrow" style="margin-top:.8rem">Habitat</div>')
        v["Depth_m"] = slider("depth", "Survey depth · m", 0.0, round(b["depth_hi"], 0), 0.5, "%.1f m", seed.Depth_m,
                              "Depth of the surveyed transect.")
        lo, hi = b["turbidity"]
        v["Turbidity"] = slider("turb", "Turbidity · source index", round(lo, 3), round(hi, 3), 0.001, "%.3f",
                                seed.Turbidity, "Long-term turbidity descriptor from the survey archive.")
    else:
        v["Depth_m"], v["Turbidity"] = float(seed.Depth_m), float(seed.Turbidity)
    st.html('<div class="caption">Ranges cover the central 99% of training surveys. Plausible values can still '
            'form an unusual combination the models rarely saw.</div>')
    return pd.DataFrame([v])[list(data.FEATURES)]


@st.cache_data(show_spinner=False)
def band_counts():
    """Observed outcome totals in each DHW alert band, computed once from the cohort."""
    df = data.surveys()
    out = []
    for lo, hi, _, _ in BANDS:
        seen = df[df.TSA_DHW.between(lo, hi, inclusive="left")]
        out.append((int(seen.target.sum()), len(seen)))
    return tuple(out)


def stress_band(dhw, counts):
    """Position the DHW value on NOAA Coral Reef Watch's alert scale, with observed outcomes."""
    idx = next(i for i, b in enumerate(BANDS) if b[0] <= dhw < b[1])
    lo, hi, name, meaning = BANDS[idx]
    k, n = counts[idx]
    observed = (f'In this archive, <b style="color:{t.PEARL}">{k / n:.0%}</b> of {n:,} surveys in this band recorded bleaching.'
                if n else "No archive surveys fall in this band.")
    pos = min(dhw / 16, 1) * 100
    return f"""<div class="eyebrow">Thermal stress indicator</div>
<div style="display:flex;justify-content:space-between;align-items:baseline;margin:.35rem 0 .25rem">
<span style="font-family:'Instrument Serif',Georgia,serif;font-size:1.55rem">{name}</span>
<span class="mono" style="color:{t.MUTED};font-size:.8rem">{dhw:.1f} °C·weeks</span></div>
<div style="position:relative;height:10px;border-radius:999px;background:linear-gradient(90deg,{t.TURQUOISE}55 0 25%,#F2C14E66 25% 50%,{t.CORAL}88 50% 100%)">
<div style="position:absolute;left:calc({pos:.1f}% - 7px);top:-4px;width:14px;height:18px;border-radius:6px;background:{t.PEARL};box-shadow:0 0 10px {t.PEARL}"></div></div>
<div style="display:flex;justify-content:space-between" class="caption mono"><span>0</span><span>4</span><span>8</span><span>16+</span></div>
<div class="caption" style="margin-top:.4rem">NOAA Coral Reef Watch reads ≥ 4 °C·weeks as “{BANDS[1][3].lower()}” and ≥ 8 as
“{BANDS[2][3].lower()}”. {observed} The archive's DHW is used here as a reference scale, not as an official alert.</div>"""


def reliability(p, exp, alg, scores):
    """Compare the model's number with what actually happened on held-out sites."""
    s = scores.set_index(["experiment", "model"]).loc[(exp, alg)]
    try:
        g = data.model_predictions(exp, alg)
    except data.Missing:
        g = None
    st.html('<div class="eyebrow">Model estimate vs. validated reality</div>')
    if g is not None:
        width = 0.05
        win = g[g.score.between(p - width, p + width)]
        while len(win) < 40 and width < 0.2:
            width += 0.025
            win = g[g.score.between(p - width, p + width)]
        n, k = len(win), int(win.target.sum())
        if n >= 20:
            lo, hi = data.wilson(k, n)
            st.html(f"""<p style="margin:.5rem 0">Among <b>{n:,}</b> held-out surveys this model scored between
{max(p - width, 0):.0%} and {min(p + width, 1):.0%}, <b style="color:{t.CORAL}">{k / n:.0%}</b> actually recorded bleaching
<span class="caption">(95% interval {lo:.0%}–{hi:.0%})</span>.</p>""")
        else:
            st.html(f'<p class="caption">Only {n} held-out surveys received a score this close, too few to check it.</p>')
    else:
        st.html('<p class="caption">Held-out predictions (outputs/metrics/predictions.csv) are not on this machine, '
                'so the score cannot be checked against outcomes here.</p>')
    t.html(f"""<div class="ribbon" style="margin:.6rem 0 .2rem;grid-template-columns:repeat(3,1fr)">
<div><div class="v" style="font-size:1.8rem">{s.recall:.0%}</div><div class="k">Recall</div><div class="n">bleaching cases caught</div></div>
<div><div class="v" style="font-size:1.8rem">{s.precision:.0%}</div><div class="k">Precision</div><div class="n">flags that were real</div></div>
<div><div class="v" style="font-size:1.8rem">{s.roc_auc:.2f}</div><div class="k">ROC-AUC</div><div class="n">ranking quality</div></div></div>""")
    t.note("<b>The gauge is a model output, not a forecast.</b> Probabilities have not been independently calibrated, "
           "and the models classify historical surveys whose heat stress was measured at survey time. "
           "Use the held-out check above to judge how far to trust a given number.", warn=True)


def explain_chart(pipe, row, alg, reference, effects=None):
    if alg == "LR":
        intercept, terms = logit_terms(pipe, row)
        values, unit = terms, "log-odds"
        title = f"Exact log-odds contributions · intercept {intercept:+.2f}"
        hover = "%{y}: %{x:+.3f} log-odds<extra></extra>"
    else:
        if effects is None:
            _, effects = median_swap(pipe, row, reference)
        values, unit = effects * 100, "percentage points"
        title = "Change vs. a typical training survey (one input at a time)"
        hover = "%{y}: %{x:+.1f} percentage points<extra></extra>"
    v = values.iloc[::-1]
    names = [data.FEATURES[c][0] + (" ◆" if c == "chlor_a" else "") for c in v.index]
    fig = go.Figure(go.Bar(
        x=v.values, y=names, orientation="h", hovertemplate=hover,
        marker=dict(color=[t.CORAL if x > 0 else t.TURQUOISE for x in v.values], cornerradius=4,
                    line=dict(width=0)),
        text=[f"{x:+.2f}" if alg == "LR" else f"{x:+.1f}" for x in v.values], textposition="outside",
        textfont=dict(color=t.PEARL, size=11), cliponaxis=False))
    span = max(abs(v.values).max(), 1e-6) * 1.35
    fig.update_layout(height=60 + 34 * len(v), margin=dict(l=8, r=30, t=34, b=8), title=dict(text=title, font=dict(size=12, color=t.MUTED)),
                      xaxis=dict(range=[-span, span], title=unit, zeroline=True, zerolinecolor="rgba(245,243,235,0.35)"),
                      yaxis=dict(tickfont=dict(color=t.PEARL, size=12)), bargap=0.35)
    t.chart(fig)
    t.legend([("Raises bleaching probability", t.CORAL), ("Lowers it", t.TURQUOISE)])
    if alg == "LR":
        t.caption("Each bar is (standardised input) × (fitted coefficient); intercept + bars = the model's log-odds "
                  "exactly. Zero means the training-fold average. ◆ marks chlorophyll-a.")
    else:
        t.caption("Each bar re-scores the scenario with one input replaced by its training median, all else fixed. "
                  "Effects interact, so bars need not sum to the total. ◆ marks chlorophyll-a.")


@st.cache_data(show_spinner=False, max_entries=256)
def scenario_scores(exp, alg, row_items, dhw_max, chl_lo, chl_hi):
    """Score the scenario, its one-at-a-time explanation and the risk grid in few calls."""
    pipe = data.model(exp, alg)
    row = dict(row_items)
    cols = list(pipe.feature_names_in_)
    X = pd.DataFrame([row])[cols]
    dhw = np.linspace(0, dhw_max, 36)
    chl = np.geomspace(chl_lo, chl_hi, 36)
    D, C = np.meshgrid(dhw, chl)
    grid = pd.DataFrame({k: np.full(D.size, v) for k, v in row.items()})
    grid["TSA_DHW"], grid["chlor_a"] = D.ravel(), C.ravel()
    grid = grid[cols]
    if alg == "LR":
        probs = pipe.predict_proba(pd.concat([X, grid], ignore_index=True))[:, 1]
        return dhw, chl, probs[1:].reshape(D.shape), float(probs[0]), None
    reference = data.training_median()
    swap = pd.concat([X] * (len(cols) + 1), ignore_index=True)
    for i, c in enumerate(cols, start=1):
        swap.loc[i, c] = reference[c]
    probs = pipe.predict_proba(pd.concat([swap, grid], ignore_index=True))[:, 1]
    effects = pd.Series(probs[0] - probs[1:len(cols) + 1], index=cols)
    effects = effects.reindex(effects.abs().sort_values(ascending=False).index)
    return dhw, chl, probs[len(cols) + 1:].reshape(D.shape), float(probs[0]), effects


def risk_landscape(row, dhw, chl, z):
    fig = go.Figure(go.Heatmap(
        x=dhw, y=chl, z=z, zmin=0, zmax=1, colorscale=t.SEQ_CORAL, zsmooth=False,
        colorbar=dict(title="Model<br>probability", tickformat=".0%", len=0.8, thickness=10),
        hovertemplate="DHW %{x:.1f} °C·wk<br>Chl-a %{y:.3f} mg/m³<br>Probability %{z:.0%}<extra></extra>"))
    fig.add_trace(go.Contour(x=dhw, y=chl, z=z, contours=dict(start=0.5, end=0.5, coloring="none",
                             showlabels=True, labelfont=dict(color=t.PEARL, size=10)),
                             line=dict(color=t.PEARL, width=1.2, dash="dot"), showscale=False, hoverinfo="skip",
                             name="50% line"))
    r = row.iloc[0]
    fig.add_trace(go.Scatter(x=[min(r.TSA_DHW, dhw[-1])], y=[r.chlor_a], mode="markers", name="Your scenario",
                             marker=dict(size=16, color="rgba(0,0,0,0)", line=dict(width=2.5, color=t.PEARL)),
                             hovertemplate="Your scenario<extra></extra>"))
    fig.update_layout(height=430, margin=dict(l=8, r=8, t=12, b=8), showlegend=False,
                      xaxis=dict(title="Degree heating weeks (TSA) · °C·weeks"),
                      yaxis=t.log_axis(title="Preceding-month chlorophyll-a · mg/m³"))
    t.chart(fig)


@st.cache_resource(show_spinner=False)
def preset_options():
    starts, source = data.scenario_rows()
    return presets(starts), source


@st.fragment
def interactive():
    global PRESETS, SOURCE
    frame = data.training_rows()          # slider ranges and medians: training partition only
    if frame.empty:
        t.empty("No training rows", "models/examples.csv is empty. Re-run the notebook.")
        return
    PRESETS, SOURCE = preset_options()
    scores = data.scores()
    counts = band_counts()
    bounds = sim_bounds()

    with st.container(key="glass_simbar"):
        c1, c2 = st.columns([1.3, 1])
        family = c1.segmented_control("Model family", list(FAMILIES), default="Random forest", key="sim_family") \
            or "Random forest"
        basis = c2.segmented_control("Baseline predictors", list(BASES), default="Thermal only", key="sim_base") \
            or "Thermal only"
    alg, base = FAMILIES[family], BASES[basis]
    fused = data.PAIRS[base]
    without, with_ = data.model(base, alg), data.model(fused, alg)

    left, right = st.columns([1, 1.55], gap="large")
    with left:
        with st.container(key="glass_controls"):
            row = controls(base)
    dhw_max = round(bounds["dhw_max"], 1)
    chl_lo, chl_hi = bounds["chl_landscape"]
    dhw, chl, z, p1, effects = scenario_scores(
        fused, alg, tuple(row.iloc[0].items()), dhw_max, chl_lo, chl_hi)
    p0 = probability(without, row)
    prev = st.session_state.get("sim_prev", {})
    with right:
        with st.container(key="glass_reef"):
            t.raw(coral_svg(p1, prev.get("p1"),
                              f"Colour drains as the <b>{fused}</b> model's estimated probability rises. Illustrative, "
                              "not a simulation of coral physiology."))
            g1, g2 = st.columns(2)
            t.raw(gauge_svg(p0, prev.get("p0"), f"Without chlorophyll-a · model {base}", "estimated"), g1)
            t.raw(gauge_svg(p1, prev.get("p1"), f"With chlorophyll-a · model {fused}", "estimated"), g2)
            diff = (p1 - p0) * 100
            word = "raises" if diff > 0.05 else "lowers" if diff < -0.05 else "does not change"
            t.html(f'<div style="text-align:center;margin-top:.6rem"><span class="chip">Adding chlorophyll-a {word} the '
                   f'estimate{"" if word.startswith("does") else " by"} <b style="margin-left:.25rem">'
                   f'{"" if word.startswith("does") else t.fmt_delta(diff, 1) + " pts"}</b></span></div>')
        with st.container(key="glass_stress"):
            st.html(stress_band(float(row.TSA_DHW.iloc[0]), counts))
    st.session_state["sim_prev"] = {"p0": p0, "p1": p1}

    t.section("Why this number", "What pushes the estimate up or down",
              f"Computed live from the fitted {family.lower()} with chlorophyll-a ({fused}).")
    a, b = st.columns([1.35, 1], gap="large")
    with a:
        with st.container(key="glass_explain"):
            explain_chart(with_, row, alg, None, effects)
    with b:
        with st.container(key="glass_valid"):
            reliability(p1, fused, alg, scores)

    t.section("Risk landscape", "Heat stress × ocean productivity",
              f"Every cell is the {fused} {family.lower()} scoring your scenario with only degree heating weeks and "
              "chlorophyll-a changed. The dotted line is where the estimate crosses 50%; the ring is your scenario.")
    risk_landscape(row, dhw, chl, z)


@guarded
def main():
    t.page_intro("02", "Reef Risk Simulator", "Turn up the heat. <em>Watch the reef respond.</em>",
                 "Set a reef's thermal history and the productivity of the water around it. Two saved models score the same "
                 "scenario, one that never saw chlorophyll-a and one that did. Nothing is retrained when you move a slider.")
    interactive()


PRESETS, SOURCE = {}, "training"
main()
