"""Publication figures for REEF911. All panels use the supplied observations or run outputs."""
from calendar import month_abbr
from functools import wraps
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter
import numpy as np
import pandas as pd


FIGURES = Path("outputs/figures")
# REEF911 brand palette (shared with the Streamlit app), stepped for white paper.
# TEAL = no recorded bleaching and RUST = bleached; this pair was validated for
# colour-vision deficiency and contrast on white.
NAVY, TEAL, AQUA = "#082B36", "#16968A", "#A8E6CF"
CORAL, SAND, WHITE = "#FF776D", "#F5F3EB", "#F5F3EB"
INK, RULE, RUST = "#3E5F69", "#DDE7E4", "#D4473C"
HEAT = LinearSegmentedColormap.from_list("heat", [TEAL, SAND, CORAL])
OCEAN = LinearSegmentedColormap.from_list("ocean", ["#F1F8F5", "#4FC7B0", NAVY])
MODELS = ["Dummy", "LR", "KNN", "SVM", "RF"]
MODEL_NAMES = ["Dummy", "Logistic", "KNN", "SVM", "Forest"]
MODEL_COLORS = ["#7A8C93", "#3F78D0", "#A8781A", "#7F62C8", "#13866F"]  # validated, matches the app
EXPERIMENTS = {
    "A": "Thermal", "B": "Thermal + Chl-a",
    "C": "Environmental", "D": "Environmental + Chl-a"
}
FEATURES = {
    "Temperature_Kelvin": "SST", "SSTA": "SSTA", "TSA": "TSA",
    "SSTA_DHW": "SSTA DHW", "TSA_DHW": "TSA DHW", "Depth_m": "Depth",
    "Turbidity": "Turbidity", "chlor_a": "Chl-a",
}
STYLE = {
    "figure.dpi": 100, "figure.facecolor": "white", "font.family": "DejaVu Sans",
    "font.size": 10, "text.color": NAVY, "axes.labelcolor": INK, "axes.labelsize": 10,
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlepad": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": RULE,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 0, "ytick.major.size": 0,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.frameon": False,
    "grid.color": RULE, "grid.linewidth": 0.7, "axes.axisbelow": True
}


def _styled(fn):
    @wraps(fn)
    def render(*args, **kwargs):
        with mpl.rc_context(STYLE):
            return fn(*args, **kwargs)
    return render


def _canvas(chapter, title, height, **kwargs):
    """Use physical margins so the title block is consistent across different heights."""
    fig = plt.figure(figsize=(12, height))
    fig.text(.04, 1 - .23/height, f"REEF911    /    {chapter.upper()}", color=TEAL,
             fontsize=9, weight="bold", va="top")
    fig.text(.04, 1 - .46/height, title, fontsize=18, weight="bold", va="top")
    margin = dict(left=.08, right=.965, bottom=.95/height, top=1 - 1.20/height)
    fig.subplots_adjust(**{**margin, **kwargs})
    return fig


def _save(fig, name, caption):
    fig.text(.04, .19/fig.get_figheight(), caption, va="bottom", color=INK, fontsize=9)
    FIGURES.mkdir(exist_ok=True, parents=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=.18)
    if mpl.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def _percent(ax, axis="y"):
    if axis == "y":
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    else:
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis=axis)


def _key(labels, colors):
    return [Line2D([], [], ls="", marker="o", color=color, markersize=8, label=label)
            for label, color in zip(labels, colors)]


def _map(fig, spec, frame, quantity, label, cmap):
    # Only display bins are coarsened. No aggregation enters matching or model training.
    coords = frame[["Longitude_Degrees", "Latitude_Degrees"]].astype(float)
    cells = np.floor(coords) + .5
    cells["value"] = frame[quantity].to_numpy(dtype=float, na_value=np.nan)
    stats = cells.groupby(list(coords)).value.agg(["mean", "count"]).dropna().reset_index()
    ax = fig.add_subplot(spec)
    ax.set_facecolor("#EDF6F6")
    ax.set(xlim=(-180, 180), ylim=(-45, 45))
    ax.set_xticks(range(-180, 181, 45),
                  ["180°", "135°W", "90°W", "45°W", "0°", "45°E", "90°E", "135°E", "180°"])
    ax.set_yticks([-30, -15, 0, 15, 30], ["30°S", "15°S", "0°", "15°N", "30°N"])
    ax.grid(color="white", lw=1.15)
    ax.axhline(0, color="#B4D8DA", lw=.9, zorder=1)
    for lon, ocean in [(-127, "PACIFIC"), (-32, "ATLANTIC"), (78, "INDIAN"), (153, "PACIFIC")]:
        ax.text(lon, -39, ocean, ha="center", va="center", fontsize=8, color=INK, alpha=.85)
    dots = ax.scatter(stats.Longitude_Degrees, stats.Latitude_Degrees, c=stats["mean"],
                      cmap=cmap, vmin=0, vmax=1, s=26, edgecolors=NAVY, linewidths=.25)
    cb = fig.colorbar(dots, ax=ax, pad=.025, fraction=.03, aspect=27)
    cb.ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    cb.set_label(label, labelpad=10)
    cb.outline.set_visible(False)


@_styled
def survey(raw):
    """Survey footprint, observed annual rates, class balance and missingness."""
    valid = raw.loc[raw.target.isin([0, 1])].copy()
    valid["target"] = valid.target.astype(int)
    annual = valid.groupby(valid.Date.dt.year).target.agg(["mean", "size"])
    annual = annual.reindex(range(int(annual.index.min()), int(annual.index.max())+1))
    fig = _canvas("01   /   Survey coverage", "Where and when were reefs surveyed?", 7.7,
                  top=.865, bottom=.115, hspace=.57, wspace=.28)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.56, 1])
    _map(fig, grid[0, :], valid, "target", "Bleached share", HEAT)
    counts, rate = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    counts.set_title("Labelled observations per year", loc="left")
    counts.bar(annual.index, annual["size"], color=TEAL, width=.78)
    counts.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    counts.grid(axis="y")
    rate.set_title("Bleached share of observations", loc="left")
    _percent(rate)
    rate.plot(annual.index, annual["mean"], color=RUST, lw=1.2)
    rate.scatter(annual.index, annual["mean"], s=np.where(annual["size"] >= 50, 36, 11),
                 c=CORAL, ec=RUST, linewidth=.7, clip_on=False, zorder=3)
    for ax in [counts, rate]:
        ax.set_xlim(annual.index.min()-1, annual.index.max()+1)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6, steps=[1, 2, 5, 10]))
    _save(fig, "01_survey",
          "Map dots aggregate labelled surveys in 1° cells. Small annual markers indicate fewer than 50 records. Survey coverage varies by year.")

    fields = ["Percent_Bleaching", "Depth_m", "Temperature_Kelvin", "SSTA", "TSA",
              "SSTA_DHW", "TSA_DHW", "Turbidity"]
    missing = raw[fields].isna().mean().sort_values()
    fig = _canvas("02   /   Completeness", "Which records can inform the comparison?", 5.1,
                  top=.735, bottom=.18, left=.12, right=.94, wspace=.56)
    a, b = fig.subplots(1, 2)
    a.set_title(f"Class balance  ·  {len(valid):,} labelled", loc="left")
    shares = valid.target.value_counts().reindex([0, 1], fill_value=0)
    a.barh([1, 0], shares/len(valid), height=.47, color=[TEAL, CORAL])
    a.set_yticks([1, 0], ["Non-bleached", "Bleached"])
    for y, count in zip([1, 0], shares):
        a.text(count/len(valid)+.025, y, f"{count:,}  ({count/len(valid):.1%})", va="center")
    _percent(a, "x")
    a.set_ylim(-.6, 1.6)
    b.set_title(f"Missing values  ·  {len(raw):,} surveys", loc="left")
    b.barh(range(len(missing)), missing, height=.64,
           color=[CORAL if f == "Percent_Bleaching" else TEAL for f in missing.index])
    b.set_yticks(range(len(missing)), [FEATURES.get(f, "Bleaching %") for f in missing.index])
    span = max(float(missing.max()), .01)
    for j, share in enumerate(missing):
        b.text(share + span*.024, j, f"{share:.2%}", va="center", fontsize=9)
    b.set_xlim(0, span*1.26)
    b.xaxis.set_major_formatter(PercentFormatter(1))
    b.grid(axis="x")
    _save(fig, "02_completeness",
          "Bleached means strictly positive Percent_Bleaching. Missing labels are excluded. The right panel shows the target and seven candidate predictors.")


@_styled
def thermal(raw):
    """Empirical distributions and sample-weighted rates in interpretable ranges."""
    valid = raw.loc[raw.target.isin([0, 1])].copy()
    valid["target"] = valid.target.astype(int)
    fig = _canvas("03   /   Environmental gradients", "Thermal exposure and observed bleaching", 7.9,
                  wspace=.29, hspace=.64, bottom=.142, top=.786)
    axes = fig.subplots(2, 3)
    fig.legend(handles=_key(["Non-bleached", "Bleached"], [TEAL, RUST]), loc="upper left",
               ncol=2, bbox_to_anchor=(.035, .898), borderaxespad=0, handletextpad=.3)
    for ax, field, label in zip(axes[0], ["Temperature_Kelvin", "SSTA", "TSA_DHW"],
                                ["SST (K)", "SST anomaly (°C)", "TSA DHW (°C-weeks)"]):
        for y, color in enumerate([TEAL, RUST]):
            x = np.sort(valid.loc[valid.target == y, field].dropna().to_numpy(float))
            if len(x):
                ax.step(x, np.arange(1, len(x)+1)/len(x), where="post", c=color, lw=2)
        ax.set_title(label, loc="left")
        _percent(ax)
    axes[0, 0].set_ylabel("Cumulative share")
    axes[0, 2].set_xscale("asinh", linear_width=1)
    axes[0, 2].set_xticks([0, 1, 4, 8, 20, 50], [0, 1, 4, 8, 20, 50])
    bins = [
        ("TSA_DHW", "TSA DHW (°C-weeks)", [1, 4, 8], ["<1", "1–<4", "4–<8", "≥8"]),
        ("Depth_m", "Depth (m)", [3, 6, 10], ["<3", "3–<6", "6–<10", "≥10"]),
        ("Turbidity", "Turbidity (source units)", [.03, .06, .12],
         ["<.03", ".03–<.06", ".06–<.12", "≥.12"])
    ]
    for ax, (field, title, edges, labels) in zip(axes[1], bins):
        group = pd.cut(valid[field], [-np.inf, *edges, np.inf], labels=labels, right=False)
        by_group = valid.groupby(group, observed=False).target.agg(["mean", "size"])
        ax.set_title(title, loc="left")
        ax.bar(range(len(labels)), by_group["mean"], color=TEAL, width=.63)
        ax.set_xticks(range(len(labels)), [f"{k}\n{n:,}" for k, n in zip(labels, by_group["size"])])
        for j, p in enumerate(by_group["mean"]):
            if np.isfinite(p):
                ax.text(j, p+.035, f"{p:.0%}", ha="center", color=NAVY, fontsize=9)
        _percent(ax)
    axes[1, 0].set_ylabel("Bleached share")
    _save(fig, "03_thermal",
          "Top curves show the fraction at or below each value. The heat axis uses an asinh scale. Lower labels give the interval and record count.")


@_styled
def coverage(eligible):
    """Spatial and temporal coverage for all eligible reef observations."""
    frame = eligible.copy()
    frame["hit"] = frame.chlor_a.notna()
    by_year = frame.groupby(frame.Date.dt.year).hit.agg(["sum", "size"])
    distance = frame.loc[frame.hit, "distance_km"].dropna()
    fig = _canvas("04   /   Satellite integration", "Where do previous-month observations exist?", 7.8,
                  top=.863, bottom=.148, hspace=.61, wspace=.3)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.52, 1])
    _map(fig, grid[0, :], frame, "hit", "Matched share", OCEAN)
    year, dist = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    year.set_title("Coverage by reef survey year", loc="left")
    year.bar(by_year.index, by_year["size"], color=CORAL, label="Unmatched")
    year.bar(by_year.index, by_year["sum"], color=TEAL, label="Matched")
    year.set_ylabel("Observations")
    year.set_ylim(0, by_year["size"].max()*1.25)
    year.legend(ncol=2, loc="upper right", fontsize=9)
    year.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    year.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    year.grid(axis="y")
    dist.set_title("Reef to matched pixel centre", loc="left")
    dist.hist(distance, bins=24, color=TEAL, edgecolor="white", linewidth=.6)
    if len(distance):
        med = distance.median()
        dist.axvline(med, color=RUST, ls="--", lw=2, label=f"Median {med:.2f} km")
        dist.legend(loc="upper right", fontsize=9)
    dist.set_xlabel("Great-circle distance (km)")
    dist.set_ylabel("Observations")
    dist.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    dist.grid(axis="y")
    _save(fig, "04_coverage",
          f"{frame.hit.sum():,} of {len(frame):,} eligible records matched ({frame.hit.mean():.1%}). "
          "Map cells span 1° for display only. Unmatched includes all eligible records without a usable value.")


def _matrix(ax, values, rows, cols, cmap, low, high, fmt, mask=None, fontsize=10):
    """Annotated heatmap with contrast-aware type and explicit missing values."""
    values = np.array(values, dtype=float)
    if mask is not None:
        values[mask] = np.nan
    ax.imshow(values, cmap=cmap, vmin=low, vmax=high, aspect="auto")
    ax.set_xticks(np.arange(len(cols)), cols)
    ax.set_yticks(np.arange(len(rows)), rows)
    ax.set_xticks(np.arange(len(cols)+1)-.5, minor=True)
    ax.set_yticks(np.arange(len(rows)+1)-.5, minor=True)
    ax.tick_params(which="minor", length=0)
    ax.grid(which="minor", color="white", linewidth=1.5)
    for (i, j), x in np.ndenumerate(values):
        if not np.isfinite(x):
            continue
        r, g, b, _ = cmap((x-low)/(high-low))
        ink = "white" if r*.3 + g*.58 + b*.12 < .54 else NAVY
        ax.text(j, i, format(x, fmt), ha="center", va="center", color=ink, fontsize=fontsize)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _log_ticks(ax, values):
    # Values plotted on a log10 scale, tick labels in the original physical units.
    lo, hi = np.floor(values.min()), np.ceil(values.max())
    ticks = np.arange(lo, max(lo+1, hi)+1)
    ax.set_yticks(ticks, [f"{10.**tick:g}" for tick in ticks])
    ax.set_ylim(lo-.08, ticks[-1]+.08)
    ax.grid(axis="y")


@_styled
def productivity(eligible):
    """Summarize the positive matched satellite measurements without filling missing pixels."""
    matched = eligible.loc[eligible.chlor_a.gt(0)].copy()
    if matched.empty:
        raise ValueError("No positive satellite observations for the distribution plots.")
    matched["log_chl"] = np.log10(matched.chlor_a.astype(float))
    matched["month"] = pd.to_datetime(matched.sat_month.astype(str)).dt.month
    fig = _canvas("05   /   Ocean colour", "Chlorophyll-a by bleaching status and month", 5.25,
                  wspace=.24, bottom=.22, top=.73, left=.09)
    violin, months = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.65]})
    violin.set_title("Previous-month concentration", loc="left")
    violin.set_ylabel("Chlorophyll-a (mg/m³)")
    groups = [matched.loc[matched.target == y, "log_chl"] for y in (0, 1)]
    for i, (group, color) in enumerate(zip(groups, [TEAL, CORAL])):
        if len(group) == 0:
            continue
        if group.nunique() > 1:
            body = violin.violinplot(group.to_numpy(), positions=[i], showextrema=False,
                                     widths=.74)["bodies"][0]
            body.set(facecolor=color, alpha=.85, edgecolor=NAVY, linewidth=.65)
        q1, med, q3 = group.quantile([.25, .5, .75])
        violin.vlines(i, q1, q3, color=NAVY, lw=4)
        violin.scatter(i, med, c="white", edgecolors=NAVY, s=32, zorder=3)
    violin.set_xlim(-.55, 1.55)
    violin.set_xticks([0, 1], [f"Non-bleached\nn = {len(groups[0]):,}", f"Bleached\nn = {len(groups[1]):,}"])
    by_month = matched.groupby("month").log_chl
    q = by_month.quantile([.25, .5, .75]).unstack().reindex(range(1, 13))
    months.set_title("Calendar month of the satellite measurement", loc="left")
    months.fill_between(q.index, q[.25], q[.75], color=AQUA, alpha=.36)
    months.vlines(q.index, q[.25], q[.75], color=TEAL, lw=1.5)
    months.plot(q.index, q[.5], color=NAVY, marker="o", ms=5, lw=1.7)
    counts = by_month.size().reindex(q.index, fill_value=0)
    months.set_xticks(q.index, [f"{month_abbr[m]}\n{counts[m]:,}" for m in q.index], fontsize=8)
    months.set_xlim(.4, 12.6)
    for ax in [violin, months]:
        _log_ticks(ax, matched.log_chl)
    _save(fig, "05_chlorophyll",
          "The vertical scale is logarithmic. Dots show medians, bars span the middle 50%, and counts refer to matched records across sites and years.")

    fig = _canvas("06   /   Associations", "Does productivity track the thermal predictors?", 6.3,
                  wspace=.34, left=.09, right=.974, top=.755, bottom=.22)
    scatter, corr = fig.subplots(1, 2, gridspec_kw={"width_ratios": [.87, 1.22]})
    scatter.set_title("Temperature stress and Chl-a", loc="left")
    points = matched.sample(frac=1, random_state=42)
    scatter.scatter(points.TSA_DHW, points.log_chl, s=11, edgecolors="none",
                    c=np.where(points.target == 1, RUST, TEAL), alpha=.27)
    scatter.set_xscale("asinh", linear_width=1)
    scatter.set_xticks([0, 1, 4, 8, 20, 50], [0, 1, 4, 8, 20, 50])
    scatter.set_xlabel("TSA DHW (°C-weeks)")
    scatter.set_ylabel("Chlorophyll-a (mg/m³)")
    _log_ticks(scatter, matched.log_chl)
    fig.legend(handles=_key(["Non-bleached", "Bleached"], [TEAL, RUST]),
               loc="upper left", bbox_to_anchor=(.032, .895), ncol=2, handletextpad=.3)
    corr.set_title("Spearman rank correlation", loc="left")
    labels = list(FEATURES.values())
    data = matched[list(FEATURES)].corr(method="spearman")
    _matrix(corr, data, labels, labels, HEAT, -1, 1, ".2f",
            mask=np.triu(np.ones(data.shape, dtype=bool), k=1), fontsize=8.5)
    plt.setp(corr.get_xticklabels(), rotation=32, ha="right", fontsize=8, rotation_mode="anchor")
    _save(fig, "06_associations",
          "Each point is a matched survey. Heat uses an asinh scale and Chl-a uses a log scale. Rank correlations use available pairs.")


@_styled
def performance(results):
    """Compare F1, sensitivity and ranking ability on exactly the same test rows."""
    scores = results["scores"]
    fig = _canvas("07   /   Held-out sites", "Three measures of detection performance", 8.6,
                  left=.105, top=.797, bottom=.115, hspace=.43, wspace=.28)
    metrics = ["f1", "recall", "roc_auc"]
    labels = ["F1", "Recall", "ROC-AUC"]
    colors = [NAVY, TEAL, CORAL]
    key = [Line2D([], [], lw=6, color=c, label=k) for k, c in zip(labels, colors)]
    fig.legend(handles=key, ncol=3, loc="upper left", bbox_to_anchor=(.036, .901),
               frameon=False, handlelength=1.2)
    for (exp, title), ax in zip(EXPERIMENTS.items(), fig.subplots(2, 2).flat):
        table = scores.loc[scores.experiment == exp].set_index("model").reindex(MODELS)
        ax.set_title(f"{exp}   /   {title}", loc="left")
        for j, (metric, color) in enumerate(zip(metrics, colors)):
            positions = np.arange(len(table)) + (j-1)*.24
            ax.barh(positions, table[metric], color=color, height=.21)
            for y, value in zip(positions, table[metric]):
                ax.text(value+.015, y, f"{value:.3f}", va="center", fontsize=8)
        ax.set_yticks(range(len(table)), MODEL_NAMES)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.set_ylim(4.55, -.55)
        ax.set_xlim(0, 1.14)
        ax.grid(axis="x")
    _save(fig, "07_performance",
          "Higher values are better. F1 and recall use the fitted decision rules. ROC-AUC measures ranking across thresholds.")


@_styled
def confusion(results):
    """Show the observed counts and encode each row's conditional rate by colour."""
    scores = results["scores"].set_index(["experiment", "model"])
    fig = _canvas("08   /   Decision audit", "Which observations were misclassified?", 8.6,
                  left=.192, top=.817, bottom=.109, wspace=.28, hspace=.34)
    rows = fig.subplots(len(EXPERIMENTS), len(MODELS))
    for r, (exp, title) in enumerate(EXPERIMENTS.items()):
        for c, model in enumerate(MODELS):
            ax = rows[r, c]
            values = scores.loc[(exp, model), ["tn", "fp", "fn", "tp"]].to_numpy(int).reshape(2, 2)
            rates = values / values.sum(axis=1, keepdims=True)
            ax.imshow(rates, vmin=0, vmax=1, cmap=OCEAN, aspect="auto")
            for (i, j), value in np.ndenumerate(values):
                ax.text(j, i, f"{value:,}", ha="center", va="center", weight="bold",
                        color="white" if rates[i, j] > .70 else NAVY)
            ax.axhline(.5, color="white", lw=2)
            ax.axvline(.5, color="white", lw=2)
            ax.set_xticks([0, 1], ["No", "Yes"])
            ax.set_yticks([0, 1], ["No", "Yes"])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r == 0:
                ax.set_title(MODEL_NAMES[c])
            if c == 0:
                ax.text(-.31, .5, f"{exp}   /   {title.split(' +')[0]}" +
                        ("\n+ Chl-a" if "+" in title else ""), transform=ax.transAxes,
                        weight="bold", va="center", ha="right", fontsize=10)
    _save(fig, "08_confusion",
          "Rows show observed bleaching, columns show predictions. Darker colours mean larger row shares. Bottom-left cells count missed bleaching events.")


@_styled
def curves(results):
    """Compare ranking performance across experiments and decision thresholds."""
    for table, title, x, y, xlabel, ylabel, tag in [
        ("roc", "ROC curves across the four feature sets", "fpr", "tpr",
         "False-positive rate", "True-positive rate", "09"),
        ("pr", "Precision and recall across decision thresholds", "recall", "precision",
         "Recall", "Precision", "10"),
    ]:
        fig = _canvas(f"{tag}   /   Ranking on unseen sites", title, 8.5, left=.087,
                      right=.963, top=.802, bottom=.124, wspace=.25, hspace=.56)
        styles = ["--", "-", "-.", ":", "-"]
        key = [Line2D([], [], lw=2, color=color, linestyle=style, label=label)
               for color, style, label in zip(MODEL_COLORS, styles, MODEL_NAMES)]
        fig.legend(handles=key, ncol=len(key), loc="upper left", bbox_to_anchor=(.031, .908))
        for (exp, subtitle), ax in zip(EXPERIMENTS.items(), fig.subplots(2, 2).flat):
            ax.set_title(f"{exp}   /   {subtitle}", loc="left")
            frame = results[table].loc[results[table].experiment == exp]
            for model, color, style in zip(MODELS, MODEL_COLORS, styles):
                lines = frame[frame.model == model]
                if table == "pr":
                    ax.step(lines[x], lines[y], where="post", color=color, ls=style, lw=1.6)
                else:
                    ax.plot(lines[x], lines[y], color=color, ls=style, lw=1.75)
            ax.set(xlim=(-.01, 1.01), ylim=(-.01, 1.01), xlabel=xlabel, ylabel=ylabel)
            ax.grid()
        note = ("The constant-score reference traces the diagonal. Curves nearer the upper left separate bleached and non-bleached observations more effectively."
                if table == "roc" else
                "The dashed reference gives the test-set prevalence at positive recall. Curves nearer the upper right capture more cases with fewer false alarms.")
        _save(fig, f"{tag}_{table}", note)


@_styled
def ablation(results):
    """Paired F1 comparisons with site-resampled intervals and all metric changes."""
    scores, diffs = results["scores"], results["ablation"]
    pairs = [("B-A", "Thermal"), ("D-C", "Environmental")]
    fig = _canvas("11   /   Paired comparison", "What changes when chlorophyll-a is added?", 7.6,
                  wspace=.25, hspace=.66, top=.758, bottom=.148, left=.105)
    keys = [Line2D([], [], ls="", marker="o", color=NAVY, mfc="white",
                   markeredgewidth=1.5, ms=9, label="Without Chl-a"),
            Line2D([], [], ls="", marker="o", color=RUST, ms=5, label="With Chl-a")]
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(.032, .891), ncol=2)
    axes = fig.subplots(2, 2)
    learned = MODELS[1:]
    y = np.arange(len(learned))
    f1 = scores.loc[scores.model.isin(learned)].f1
    span = max(.04, (f1.max()-f1.min())*.14)
    bounds = (max(-.02, f1.min()-span), min(1.02, f1.max()+span))
    paired = diffs.loc[(diffs.metric == "f1") & diffs.model.isin(learned)]
    lim = max(.01, paired[["ci_low", "ci_high", "delta"]].abs().max().max()*1.10)
    for (pair, title), (left, right) in zip(pairs, axes):
        new, old = pair.split("-")
        values = scores.pivot(index="model", columns="experiment", values="f1").loc[learned]
        left.set_title(f"{old} → {new}   /   {title}", loc="left")
        left.hlines(y, values[old], values[new], lw=2, color=AQUA)
        left.scatter(values[old], y, edgecolors=NAVY, c="white", lw=1.6, s=94, zorder=3)
        left.scatter(values[new], y, c=RUST, s=25, zorder=4)
        left.set(xlabel="Held-out F1", xlim=bounds)
        right.set_title(f"{new} − {old}   /   Absolute change", loc="left")
        effect = paired[paired.comparison == pair].set_index("model").loc[learned]
        right.axvline(0, linestyle="--", color=INK, lw=1.2)
        right.hlines(y, effect.ci_low, effect.ci_high, lw=3, color=AQUA)
        right.scatter(effect.delta, y, c=NAVY, s=40, zorder=3)
        right.set(xlim=(-lim, lim), xlabel="Change in F1 with 95% site bootstrap interval")
        for ax in (left, right):
            ax.set_yticks(y, MODEL_NAMES[1:])
            ax.set_ylim(len(learned)-.5, -.5)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
            ax.grid()
    _save(fig, "11_ablation",
          "Each pair shares its test observations. A positive difference favours adding Chl-a. Intervals crossing zero admit both improvement and deterioration.")

    fig = _canvas("12   /   Trade-offs", "Paired changes in held-out metrics", 5.2,
                  left=.105, top=.732, bottom=.218, wspace=.27)
    fields = ["f1", "recall", "roc_auc", "precision", "fnr"]
    labels = ["F1", "Recall", "ROC-AUC", "Precision", "FNR"]
    bound = max(.1, diffs.delta.abs().max()*100)
    for (pair, title), ax in zip(pairs, fig.subplots(1, 2)):
        delta = diffs[diffs.comparison == pair].pivot(index="model", columns="metric", values="delta")
        points = delta.loc[MODELS, fields].to_numpy()*100
        ax.set_title(f"{pair.replace('-', ' − ')}   /   {title}", loc="left")
        _matrix(ax, points, MODEL_NAMES, labels, HEAT, -bound, bound, "+.2f")
    _save(fig, "12_tradeoffs",
          "Cells show 100 × (with − without), in points. Coral means an increase and teal a decrease. Lower false-negative rate (FNR) is preferable.")


@_styled
def explain(results):
    """Place three complementary attribution measures on separate axes."""
    table = results["importance"].query("experiment == 'D'")
    forest = table[table.model == "RF"].set_index("feature").sort_values("impurity", ascending=False)
    logistic = table[table.model == "LR"].set_index("feature").loc[forest.index]
    fig = _canvas("13   /   Interpretation", "How do the fitted models use each feature?", 5.9,
                  left=.137, top=.736, bottom=.2, wspace=.25)
    a, b, c = fig.subplots(1, 3)
    y = np.arange(len(forest))
    for ax, title, data, xlabel in [
        (a, "Forest  /  Split importance", forest.impurity, "Share of impurity reduction"),
        (b, "Forest  /  Permutation", forest.permutation, "Mean F1 loss after shuffling"),
        (c, "Logistic  /  Coefficient", logistic.coefficient, "Log-odds per standard deviation")
    ]:
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel(xlabel, labelpad=9, fontsize=9)
        ax.axvline(0, lw=1, c=INK)
        ax.set_yticks(y, [FEATURES[k] for k in forest.index])
        ax.set_ylim(len(y)-.5, -.5)
        if ax is not a:
            ax.tick_params(labelleft=False)
        ax.barh(y, data, color=[CORAL if k == "chlor_a" else TEAL for k in forest.index], height=.49)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="x")
        if ax is b:
            ax.errorbar(data, y, xerr=forest.permutation_sd, fmt="none",
                        ecolor=NAVY, capsize=3, elinewidth=1.4)
    _save(fig, "13_importance",
          "Experiment D includes all eight inputs. Coral highlights Chl-a. Whiskers show one standard deviation over shuffles. Coefficients use transformed inputs.")


@_styled
def errors(results):
    """Relate false-negative and false-positive rates to true class counts."""
    scores, predictions = results["scores"], results["predictions"]
    fig = _canvas("14   /   Error analysis", "When is bleaching missed?", 7.3,
                  wspace=.25, hspace=.55, top=.757, left=.104, bottom=.165)
    axes = fig.subplots(2, 2)
    fig.legend(handles=_key(["Missed bleaching", "False alarm"], [RUST, TEAL]),
               loc="upper left", bbox_to_anchor=(.032, .893), ncol=2, handletextpad=.3)
    y = np.arange(len(MODELS)-1)
    for experiment, ax in zip(["B", "D"], axes[0]):
        sample = scores[scores.experiment == experiment].set_index("model").loc[MODELS[1:]]
        ax.set_title(f"{experiment}   /   {EXPERIMENTS[experiment]}", loc="left")
        ax.barh(y-.16, sample.fnr, height=.28, color=RUST)
        ax.barh(y+.16, 1-sample.specificity, height=.28, color=TEAL)
        ax.set_yticks(y, MODEL_NAMES[1:])
        ax.invert_yaxis()
        _percent(ax, "x")
    positives = predictions.query("experiment == 'B' and model == 'RF' and target == 1")
    for ax, field, label in zip(axes[1], ["TSA_DHW", "chlor_a"], ["TSA DHW (°C-weeks)", "Chl-a (mg/m³)"]):
        values = positives[field].dropna()
        if values.nunique() > 1:
            bins = pd.qcut(values, 4, duplicates="drop", precision=3)
            misses = positives.loc[values.index, "outcome"].eq("FN").groupby(bins, observed=True)
            groups = misses.agg(["sum", "size", "mean"])
            ranges = values.groupby(bins, observed=True).agg(["min", "max"])
        elif len(values):
            fn = positives.loc[values.index, "outcome"].eq("FN")
            groups = pd.DataFrame({"sum": [fn.sum()], "size": [len(fn)], "mean": [fn.mean()]})
            ranges = pd.DataFrame({"min": [values.min()], "max": [values.max()]})
        else:
            ax.text(.5, .5, "No observed values", ha="center", va="center", transform=ax.transAxes)
            continue
        ax.set_title(f"B   /   Forest misses by {label}", loc="left", fontsize=11)
        ax.bar(range(len(groups)), groups["mean"], color=CORAL, width=.61)
        names = [f"{low:.3g}–{high:.3g}\n{fn:,} / {n:,}"
                 for (low, high), (fn, n) in zip(ranges.to_numpy(), groups[["sum", "size"]].to_numpy())]
        ax.set_xticks(range(len(groups)), names, fontsize=8.5)
        ax.set_ylabel("Miss rate")
        _percent(ax)
    _save(fig, "14_errors",
          "Miss rates use bleached cases and false alarms use non-bleached cases. Lower labels show ranges and misses / bleached cases per quantile bin.")
