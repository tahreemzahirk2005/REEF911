"""04 — Model Laboratory: held-out evaluation of all 20 saved pipelines."""
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from reefui import data, guarded, theme as t

ORDER = ["Dummy", "LR", "KNN", "SVM", "RF"]
EXPS = ["A", "B", "C", "D"]
EXP_SHORT = {"A": "A · Thermal", "B": "B · Thermal + Chl-a", "C": "C · + Habitat", "D": "D · + Habitat + Chl-a"}


def controls():
    with st.container(key="glass_labbar"):
        c1, c2 = st.columns([1.35, 1.25])
        exp = c1.segmented_control("Feature set", EXPS, format_func=EXP_SHORT.get, default="B", key="lab_exp") or "B"
        alg = c2.segmented_control("Model", ORDER, format_func=lambda m: {"Dummy": "Dummy", "LR": "Logistic",
                                   "KNN": "KNN", "SVM": "SVM", "RF": "Forest"}[m], default="RF", key="lab_alg") or "RF"
    return exp, alg


def headline(s, exp, alg):
    r = s.loc[(exp, alg)]
    t.html(f'<div class="eyebrow" style="margin-top:.6rem">{data.ALGORITHMS[alg]} · {data.EXPERIMENTS[exp]} · '
           f'3,442 held-out surveys</div>')
    t.ribbon([
        (f"{r.f1:.3f}", "F1", "balance of recall and precision"),
        (f"{r.recall:.1%}", "Recall", f"{int(r.tp):,} of {int(r.tp + r.fn):,} bleaching cases caught"),
        (f"{r.precision:.1%}", "Precision", f"{int(r.tp):,} of {int(r.tp + r.fp):,} alarms were real"),
        (f"{r.specificity:.1%}", "Specificity", f"{int(r.tn):,} of {int(r.tn + r.fp):,} healthy surveys cleared"),
        (f"{r.roc_auc:.3f}", "ROC-AUC", "0.5 = coin flip, 1 = perfect ranking"),
    ])


def leaderboard(scores, exp, alg):
    metric = st.selectbox("Leaderboard metric", ["f1", "roc_auc", "average_precision", "recall", "precision",
                                                 "balanced_accuracy", "specificity"],
                          format_func=data.METRICS_LABELS.get, key="lab_metric")
    z = scores.pivot(index="model", columns="experiment", values=metric).loc[ORDER[::-1], EXPS]
    best = np.unravel_index(np.nanargmax(z.values), z.shape)
    text = [[f"{v:.3f}" for v in row] for row in z.values]
    xs, ys = [EXP_SHORT[e] for e in EXPS], [data.ALGORITHMS[m] for m in z.index]
    fig = go.Figure(go.Heatmap(z=z.values, x=xs, y=ys, colorscale=t.SEQ_TEAL, xgap=3, ygap=3, showscale=False,
                               hovertemplate="%{y} · %{x}<br>" + data.METRICS_LABELS[metric] + " %{z:.4f}<extra></extra>"))
    t.annotate_cells(fig, xs, ys, z.values, text, np.nanmin(z.values), np.nanmax(z.values))
    yi, xi = list(z.index).index(alg), EXPS.index(exp)
    fig.add_shape(type="rect", x0=xi - .5, x1=xi + .5, y0=yi - .5, y1=yi + .5, line=dict(color=t.PEARL, width=2))
    fig.update_layout(height=330, margin=dict(l=8, r=8, t=8, b=8), xaxis=dict(side="top", tickfont=dict(color=t.PEARL)),
                      yaxis=dict(tickfont=dict(color=t.PEARL)))
    t.chart(fig)
    t.caption(f"White outline: your selection. Best cell: {data.ALGORITHMS[z.index[best[0]]]} on "
              f"{EXP_SHORT[EXPS[best[1]]]} ({z.values[best]:.4f}). The dummy always predicts “bleached”, so its "
              "F1 (0.734) is a floor any useful model must beat on ranking, not just on F1.")


def confusion(r):
    m = np.array([[r.tn, r.fp], [r.fn, r.tp]], dtype=int)
    rates = m / m.sum(axis=1, keepdims=True)
    labels = [["True negative", "False alarm"], ["Missed bleaching", "True positive"]]
    text = [[f"<b>{m[i, j]:,}</b><br>{labels[i][j]}<br>{rates[i, j]:.0%} of row" for j in range(2)] for i in range(2)]
    xs, ys = ["Predicted: no bleaching", "Predicted: bleached"], ["Recorded: no bleaching", "Recorded: bleached"]
    fig = go.Figure(go.Heatmap(z=rates, x=xs, y=ys, colorscale=t.SEQ_TEAL, zmin=0, zmax=1,
                               xgap=4, ygap=4, showscale=False,
                               hovertemplate="%{y} → %{x}<br>%{z:.1%} of recorded class<extra></extra>"))
    t.annotate_cells(fig, xs, ys, rates, text, 0, 1, size=13)
    fig.update_layout(height=330, margin=dict(l=8, r=8, t=8, b=8), yaxis=dict(autorange="reversed", tickfont=dict(color=t.PEARL)),
                      xaxis=dict(side="top", tickfont=dict(color=t.PEARL)))
    t.chart(fig)
    t.caption("Colour = share of each recorded class. Missed bleaching (bottom-left) is the costly error for reef managers.")


def curves(roc, pr, scores, exp, alg):
    mode = st.segmented_control("Compare", ["All models", "With vs. without chlorophyll-a"],
                                default="All models", key="lab_curve_mode") or "All models"
    pair = exp if exp in data.PAIRS else next(k for k, v in data.PAIRS.items() if v == exp)
    if mode == "All models":
        series = [(exp, m, m == alg) for m in ORDER]
    else:
        series = [(pair, alg, False), (data.PAIRS[pair], alg, True)]
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.09,
                        subplot_titles=("ROC curve · ranking quality", "Precision–recall · alarm quality"))
    for e, m, focus in series:
        if mode == "All models":
            color, dash, name = t.MODEL_COLORS[m], t.MODEL_DASH[m], data.ALGORITHMS[m]
        else:
            color = t.WITH_CHL if e in data.PAIRS.values() else t.WITHOUT_CHL
            dash, name = ("solid" if focus else "dash"), f"{e} · {data.EXPERIMENTS[e]}"
        width, opacity = (3, 1) if focus or mode != "All models" else (1.5, 0.55)
        s = scores.loc[(e, m)]
        r = roc[(roc.experiment == e) & (roc.model == m)]
        p = pr[(pr.experiment == e) & (pr.model == m)]
        fig.add_trace(go.Scatter(x=r.fpr, y=r.tpr, mode="lines", name=f"{name}", legendgroup=name, opacity=opacity,
                                 line=dict(color=color, width=width, dash=dash, shape="hv"),
                                 hovertemplate=f"<b>{name}</b> · AUC {s.roc_auc:.3f}<br>False-positive rate %{{x:.2f}}"
                                               "<br>True-positive rate %{y:.2f}<extra></extra>"), 1, 1)
        fig.add_trace(go.Scatter(x=p.recall, y=p.precision, mode="lines", name=name, legendgroup=name, showlegend=False,
                                 opacity=opacity, line=dict(color=color, width=width, dash=dash),
                                 hovertemplate=f"<b>{name}</b> · AP {s.average_precision:.3f}<br>Recall %{{x:.2f}}"
                                               "<br>Precision %{y:.2f}<extra></extra>"), 1, 2)
        if focus or mode != "All models":
            fig.add_trace(go.Scatter(x=[s.fp / (s.fp + s.tn)], y=[s.recall], mode="markers",
                                     marker=dict(size=10, color=color, line=dict(width=2, color=t.ABYSS)), showlegend=False,
                                     hovertemplate=f"{name}: default decision<br>FPR %{{x:.2f}} · recall %{{y:.2f}}<extra></extra>"), 1, 1)
            fig.add_trace(go.Scatter(x=[s.recall], y=[s.precision], mode="markers", showlegend=False,
                                     marker=dict(size=10, color=color, line=dict(width=2, color=t.ABYSS)),
                                     hovertemplate=f"{name}: default decision<br>recall %{{x:.2f}} · precision %{{y:.2f}}<extra></extra>"), 1, 2)
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="rgba(245,243,235,.25)", dash="dot", width=1),
                             hoverinfo="skip", showlegend=False), 1, 1)
    prevalence = scores.iloc[0].tp + scores.iloc[0].fn
    prevalence /= scores.iloc[0][["tp", "fn", "fp", "tn"]].sum()
    fig.add_hline(y=prevalence, line=dict(color="rgba(245,243,235,.25)", dash="dot", width=1), row=1, col=2)
    fig.update_xaxes(range=[0, 1], title_text="False-positive rate", row=1, col=1)
    fig.update_yaxes(range=[0, 1.01], title_text="True-positive rate (recall)", row=1, col=1)
    fig.update_xaxes(range=[0, 1], title_text="Recall", row=1, col=2)
    fig.update_yaxes(range=[0.5, 1.01], title_text="Precision", row=1, col=2)
    fig.update_annotations(font=dict(size=12, color=t.MUTED))
    fig.update_layout(height=430, margin=dict(l=8, r=8, t=60, b=8), hovermode="closest",
                      legend=dict(orientation="h", y=1.16, x=0))
    t.chart(fig)
    t.caption(f"Dots mark each model's default decision threshold. Dotted lines: chance (ROC) and the bleaching "
              f"prevalence of {prevalence:.0%} (precision–recall). Line styles differ per model, so colour is never the only cue.")


def ablation(ab, scores, exp, alg):
    metric = st.segmented_control("Metric", ["f1", "recall", "roc_auc", "precision"], format_func=data.METRICS_LABELS.get,
                                  default="f1", key="lab_ab_metric") or "f1"
    fig = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45], horizontal_spacing=0.12,
                        subplot_titles=(f"{data.METRICS_LABELS[metric]} without → with chlorophyll-a",
                                        "Change with 95% paired site-bootstrap interval"))
    rows = []
    for before, after in data.PAIRS.items():
        for m in ORDER:
            a_, b_ = scores.loc[(before, m), metric], scores.loc[(after, m), metric]
            d = ab[(ab.comparison == f"{after}-{before}") & (ab.model == m) & (ab.metric == metric)].iloc[0]
            rows.append(dict(label=f"{data.ALGORITHMS[m]} · {before}→{after}", m=m, before=a_, after=b_,
                             delta=d.delta, lo=d.ci_low, hi=d.ci_high, pair=f"{before}→{after}"))
    r = pd.DataFrame(rows)[::-1]
    for _, x in r.iterrows():
        fig.add_trace(go.Scatter(x=[x.before, x.after], y=[x.label, x.label], mode="lines",
                                 line=dict(color="rgba(168,230,207,.35)", width=3), hoverinfo="skip", showlegend=False), 1, 1)
    fig.add_trace(go.Scatter(x=r.before, y=r.label, mode="markers", name="Without chlorophyll-a",
                             marker=dict(size=11, color=t.ABYSS, line=dict(width=2, color=t.WITHOUT_CHL)),
                             hovertemplate="%{y}<br>without: %{x:.4f}<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=r.after, y=r.label, mode="markers", name="With chlorophyll-a",
                             marker=dict(size=11, color=t.WITH_CHL, line=dict(width=2, color=t.ABYSS)),
                             hovertemplate="%{y}<br>with: %{x:.4f}<extra></extra>"), 1, 1)
    sig = (r.lo > 0) | (r.hi < 0)
    colors = np.where(r.lo > 0, t.TURQUOISE, np.where(r.hi < 0, t.CORAL, t.MUTED))
    fig.add_trace(go.Scatter(
        x=r.delta, y=r.label, mode="markers", showlegend=False,
        marker=dict(size=10, symbol=np.where(sig, "diamond", "circle"), color=colors, line=dict(width=1.5, color=t.ABYSS)),
        error_x=dict(type="data", symmetric=False, array=r.hi - r.delta, arrayminus=r.delta - r.lo,
                     color="rgba(245,243,235,.45)", thickness=1.4, width=0),
        customdata=np.c_[r.lo, r.hi],
        hovertemplate="%{y}<br>Δ %{x:+.4f}<br>95% interval %{customdata[0]:+.4f} to %{customdata[1]:+.4f}<extra></extra>"), 1, 2)
    fig.add_vline(x=0, line=dict(color="rgba(245,243,235,.4)", width=1), row=1, col=2)
    fig.update_yaxes(tickfont=dict(size=11, color=t.PEARL), row=1, col=1)
    fig.update_yaxes(showticklabels=False, row=1, col=2)
    fig.update_annotations(font=dict(size=12, color=t.MUTED))
    fig.update_layout(height=520, margin=dict(l=8, r=8, t=70, b=8), legend=dict(y=1.13, x=0))
    t.chart(fig)
    t.caption("Each row compares two models with identical algorithm, tuning grid and held-out sites — the only change is "
              "chlorophyll-a. Diamonds: the interval excludes zero (turquoise = improvement, coral = worse). Grey circles: "
              "compatible with no change. Intervals resample whole test sites 1,000 times; not adjusted for multiple comparisons.")


def deltas(ab, scores, exp, alg):
    pair = exp if exp in data.PAIRS else next(k for k, v in data.PAIRS.items() if v == exp)
    comp = f"{data.PAIRS[pair]}-{pair}"
    before, after = scores.loc[(pair, alg)], scores.loc[(data.PAIRS[pair], alg)]
    missed, alarms = int(before.fn - after.fn), int(before.fp - after.fp)

    def counts():
        def say(n, what):
            return f"{abs(n):,} {'fewer' if n > 0 else 'more'} {what}" if n else f"the same number of {what}"
        return f"On the 3,442 held-out surveys that meant {say(missed, 'missed bleaching cases')} and {say(alarms, 'false alarms')}."
    d = ab[(ab.comparison == comp) & (ab.model == alg)].set_index("metric")
    cols = st.columns(3, gap="large")
    for col, m in zip(cols, ["f1", "recall", "roc_auc"]):
        x = d.loc[m]
        cls = "up" if x.ci_low > 0 else "down" if x.ci_high < 0 else "flat"
        verdict = ("interval excludes zero" if cls != "flat" else "interval includes zero")
        col.html(f'<div class="delta"><span class="k">Δ {data.METRICS_LABELS[m]} · {comp.replace("-", " vs ")}</span>'
                 f'<span class="v {cls}">{t.fmt_delta(x.delta)}</span>'
                 f'<span class="ci">95% CI {t.fmt_delta(x.ci_low)} to {t.fmt_delta(x.ci_high)} · {verdict}</span></div>')
    f1 = d.loc["f1"]
    if alg == "Dummy":
        text = "The dummy ignores its inputs, so adding chlorophyll-a cannot change it. It is the reference floor."
    elif f1.ci_low > 0:
        text = (f"For the {data.ALGORITHMS[alg].lower()}, adding chlorophyll-a improved held-out F1 by "
                f"{f1.delta * 100:.1f} points on a 100-point scale, and the whole 95% interval sits above zero. " + counts())
    elif f1.ci_high < 0:
        text = (f"For the {data.ALGORITHMS[alg].lower()}, F1 fell after adding chlorophyll-a, and the interval sits below zero: "
                "the extra input hurt this model on unseen reefs. " + counts())
    else:
        text = (f"For the {data.ALGORITHMS[alg].lower()}, the F1 change ({t.fmt_delta(f1.delta)}) is within what resampling "
                "test sites alone can produce. We cannot claim chlorophyll-a helped or hurt this model. " + counts())
    t.note(f"<b>In plain language.</b> {text}")


def importance(imp, exp, alg):
    g = imp[(imp.experiment == exp) & (imp.model == alg)]
    if g.empty:
        t.empty("Not computed for this model",
                "The saved run explains the logistic regression and random forest only. Choose Logistic or Forest.")
        return
    g = g.sort_values("permutation")
    names = [data.FEATURES[f][0] + (" ◆" if f == "chlor_a" else "") for f in g.feature]
    second = ("impurity", "Impurity importance (training splits)") if alg == "RF" else \
             ("odds_ratio", "Odds ratio per +1 SD (transformed)")
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.06,
                        subplot_titles=("Permutation: F1 lost when shuffled (held-out)", second[1]))
    fig.add_trace(go.Bar(x=g.permutation, y=names, orientation="h",
                         marker=dict(color=[t.TURQUOISE if f == "chlor_a" else "rgba(168,230,207,.45)" for f in g.feature],
                                     cornerradius=4),
                         error_x=dict(type="data", array=g.permutation_sd, color="rgba(245,243,235,.5)", thickness=1.2, width=3),
                         hovertemplate="%{y}<br>F1 loss %{x:.4f}<extra></extra>", showlegend=False), 1, 1)
    vals = g[second[0]]
    if alg == "RF":
        fig.add_trace(go.Bar(x=vals, y=names, orientation="h", showlegend=False,
                             marker=dict(color=[t.TURQUOISE if f == "chlor_a" else "rgba(168,230,207,.45)" for f in g.feature],
                                         cornerradius=4), hovertemplate="%{y}<br>impurity %{x:.3f}<extra></extra>"), 1, 2)
    else:
        fig.add_trace(go.Scatter(x=vals, y=names, mode="markers", showlegend=False,
                                 marker=dict(size=11, color=[t.CORAL if v > 1 else t.TURQUOISE for v in vals],
                                             line=dict(width=2, color=t.ABYSS)),
                                 hovertemplate="%{y}<br>odds ratio %{x:.3f}<extra></extra>"), 1, 2)
        fig.add_vline(x=1, line=dict(color="rgba(245,243,235,.4)", width=1), row=1, col=2)
    fig.update_yaxes(tickfont=dict(color=t.PEARL, size=12))
    fig.update_annotations(font=dict(size=12, color=t.MUTED))
    fig.update_layout(height=60 + 42 * len(g), margin=dict(l=8, r=8, t=40, b=8))
    t.chart(fig)
    chl = g.set_index("feature").loc["chlor_a"] if "chlor_a" in set(g.feature) else None
    if chl is not None:
        rank = int((g.permutation > chl.permutation).sum()) + 1
        t.caption(f"◆ Chlorophyll-a ranks <b>#{rank} of {len(g)}</b> by permutation importance "
                  f"(F1 loss {chl.permutation:.4f} ± {chl.permutation_sd:.4f}). Correlated inputs can stand in for each "
                  "other, so a feature the model uses heavily need not produce an ablation gain.")
    else:
        t.caption("This feature set has no chlorophyll-a. Compare with its paired set to see where the model's attention moves.")


def error_analysis(err, exp, alg):
    try:
        pred = data.predictions()
        p = pred[(pred.experiment == exp) & (pred.model == alg)]
    except data.Missing:
        p = None
    a, b = st.columns([1.15, 1], gap="large")
    with a:
        if p is not None and alg != "SVM":
            fig = go.Figure()
            for outcome, color, name in [("TN", "rgba(53,224,193,.55)", "True negative"),
                                         ("FP", "rgba(242,193,78,.75)", "False alarm"),
                                         ("FN", "rgba(255,119,109,.9)", "Missed bleaching"),
                                         ("TP", "rgba(255,119,109,.45)", "True positive")]:
                g = p[p.outcome == outcome]
                fig.add_trace(go.Histogram(x=g.score, name=f"{name} · {len(g):,}", marker=dict(color=color),
                                           xbins=dict(start=0, end=1, size=0.04),
                                           hovertemplate=f"{name}<br>score %{{x}}<br>%{{y}} surveys<extra></extra>"))
            fig.add_vline(x=0.5, line=dict(color=t.PEARL, dash="dot", width=1),
                          annotation_text="decision threshold 0.5", annotation_font_color=t.MUTED)
            fig.update_layout(barmode="stack", height=380, margin=dict(l=8, r=8, t=50, b=8),
                              xaxis=dict(title="Model score (estimated probability of bleaching)", range=[0, 1]),
                              yaxis=dict(title="Held-out surveys"), legend=dict(y=1.12))
            t.chart(fig)
            t.caption("Where each held-out survey landed. Errors cluster near the threshold when the model is unsure, "
                      "and far from it when the environmental record looks misleading.")
        elif alg == "SVM":
            t.empty("No probability scores", "The linear SVM outputs signed distances, not probabilities, so its scores "
                    "are not comparable on this axis. Its confusion matrix and curves above still apply.")
        else:
            t.empty("Held-out predictions not on disk", "outputs/metrics/predictions.csv is created by a local notebook run.")
    with b:
        g = err[(err.experiment == exp) & (err.model == alg)].set_index("outcome")
        cols = [c for c in ["count", "TSA_DHW", "SSTA_DHW", "Temperature_Kelvin", "chlor_a", "Depth_m", "Turbidity"]
                if c in g]
        g = g.reindex([o for o in ["TP", "FN", "FP", "TN"] if o in g.index])[cols]
        g.index = g.index.map({"TP": "True positive", "FN": "Missed bleaching", "FP": "False alarm", "TN": "True negative"})
        g = g.rename(columns={"count": "Surveys", "TSA_DHW": "TSA DHW", "SSTA_DHW": "SSTA DHW",
                              "Temperature_Kelvin": "SST (K)", "chlor_a": "Chl-a", "Depth_m": "Depth", "Turbidity": "Turbidity"})
        st.dataframe(g.style.format({"Surveys": "{:,.0f}", "TSA DHW": "{:.2f}", "SSTA DHW": "{:.2f}", "SST (K)": "{:.2f}",
                                     "Chl-a": "{:.3f}", "Depth": "{:.1f}", "Turbidity": "{:.4f}"}), width="stretch")
        if {"True positive", "Missed bleaching"} <= set(g.index):
            tp, fn = g.loc["True positive"], g.loc["Missed bleaching"]
            t.caption(f"Medians by outcome. Missed bleaching cases had median SSTA DHW <b>{fn['SSTA DHW']:.2f}</b> vs "
                      f"<b>{tp['SSTA DHW']:.2f}</b> °C·weeks for detected ones: bleaching under modest measured heat is "
                      "the hardest case for every model.")


def tuning_table(exp, alg):
    tun = data.tuning()
    g = tun[(tun.experiment == exp) & (tun.model == alg)].sort_values("rank")
    if g.empty:
        return
    g = g.assign(params=g.params.map(lambda s: ", ".join(f"{k.replace('clf__', '')}={v}" for k, v in json.loads(s).items())
                                     or "fixed"))
    with st.expander(f"Grouped cross-validation for {data.ALGORITHMS[alg]} on {exp} ({len(g)} candidate settings)"):
        st.dataframe(g[["rank", "params", "cv_f1", "cv_sd", "selected"]].rename(
            columns={"rank": "Rank", "params": "Setting", "cv_f1": "Mean CV F1", "cv_sd": "SD", "selected": "Chosen"}),
            hide_index=True, width="stretch")
        t.caption("Settings were chosen by mean F1 over three folds that never split a reef site. Test sites were untouched.")


@guarded
def main():
    t.page_intro("04", "Model Laboratory", "Twenty models. <em>One fair test.</em>",
                 "Five algorithms × four feature sets, all tuned on the same grouped folds and scored on the same 3,442 surveys "
                 "from reef sites none of them saw in training. Every number below is read from the saved evaluation files.")
    scores = data.scores()
    s = scores.set_index(["experiment", "model"])
    exp, alg = controls()
    headline(s, exp, alg)

    t.section("01 · Performance", "Leaderboard and errors", "Compare every model and feature set, then see exactly how "
              "the selected model's decisions split across the four outcomes.")
    a, b = st.columns([1.25, 1], gap="large")
    with a:
        leaderboard(scores, exp, alg)
    with b:
        st.html('<div style="height:4.1rem"></div>')
        confusion(s.loc[(exp, alg)])

    t.section("02 · Curves", "Ranking and alarm quality across all thresholds",
              "ROC and precision–recall curves use the models' continuous scores, so they do not depend on the 0.5 cut-off.")
    curves(data.roc(), data.pr(), s, exp, alg)

    t.section("03 · The chlorophyll-a test", "What changes when chlorophyll-a is added?",
              "The research question in one chart: identical models, identical sites, with and without the satellite signal.")
    deltas(data.ablation(), s, exp, alg)
    ablation(data.ablation(), s, exp, alg)

    t.section("04 · Explanation", "What the model relies on",
              "Permutation importance shuffles one input on the held-out sites and measures the F1 that is lost.")
    importance(data.importance(), exp, alg)

    t.section("05 · Error analysis", "Where it goes wrong",
              "Score distributions by outcome, and the typical conditions behind hits, misses and false alarms.")
    error_analysis(data.errors(), exp, alg)
    tuning_table(exp, alg)


main()
