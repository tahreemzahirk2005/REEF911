"""Visual system for the REEF911 app: palette, CSS, Plotly template and HTML blocks.

Every colour has one job. Turquoise means "no recorded bleaching", coral means
"bleached". The four learned models use a separate, validated categorical set so a
model line can never be confused with an outcome.
"""
from html import escape

import plotly.graph_objects as go
import plotly.io as pio

# Brand palette ----------------------------------------------------------------
ABYSS = "#041219"
NAVY = "#082B36"
SURFACE = "#0A2530"          # chart/panel surface used for palette validation
TURQUOISE = "#35E0C1"
CORAL = "#FF776D"
SEAFOAM = "#A8E6CF"
PEARL = "#F5F3EB"
MUTED = "#9DB4BA"            # secondary text, >= 4.5:1 on ABYSS
FAINT = "rgba(245,243,235,0.08)"
RULE = "rgba(168,230,207,0.16)"

# Outcomes (identity) — fixed everywhere in the app.
NOT_BLEACHED, BLEACHED = TURQUOISE, CORAL
OUTCOME_COLORS = {0: NOT_BLEACHED, 1: BLEACHED,
                  "No bleaching": NOT_BLEACHED, "Bleached": BLEACHED}

# Models (identity). Validated for dark mode: lightness band, chroma, CVD and
# normal-vision separation on adjacent pairs. Dummy is a neutral context grey.
MODEL_COLORS = {"Dummy": "#6E8790", "LR": "#5B93E8", "KNN": "#C08F25",
                "SVM": "#9A7CE0", "RF": "#1FA98F"}
MODEL_DASH = {"Dummy": "dot", "LR": "dash", "KNN": "dashdot", "SVM": "longdash", "RF": "solid"}

# Feature sets: without chlorophyll-a is a quiet hollow pearl, with it is turquoise.
WITHOUT_CHL, WITH_CHL = "#C9D3D3", TURQUOISE

# Sequential ramps, one hue each, dark → bright so magnitude reads as light.
SEQ_TEAL = [[0, "#0B3540"], [0.35, "#11616A"], [0.7, "#2BB59E"], [1, "#C8F5E6"]]
SEQ_CORAL = [[0, "#1A2A33"], [0.4, "#6B3B3F"], [0.75, "#D2645C"], [1, "#FFC9C2"]]

FONT_BODY = "Manrope, 'Segoe UI', system-ui, -apple-system, sans-serif"
FONT_DISPLAY = "'Instrument Serif', 'Iowan Old Style', Georgia, serif"
FONT_MONO = "'JetBrains Mono', 'Cascadia Mono', Consolas, monospace"


# Plotly ------------------------------------------------------------------------
def _template():
    axis = dict(gridcolor="rgba(245,243,235,0.07)", zerolinecolor="rgba(245,243,235,0.18)",
                linecolor="rgba(245,243,235,0.18)", tickcolor="rgba(0,0,0,0)",
                tickfont=dict(color=MUTED, size=11), title=dict(font=dict(color=MUTED, size=12)),
                automargin=True)
    layout = go.Layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_BODY, color=PEARL, size=12),
        title=dict(font=dict(family=FONT_BODY, size=14, color=PEARL), x=0, xanchor="left"),
        xaxis=axis, yaxis=axis,
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED, size=11),
                    orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        hoverlabel=dict(bgcolor="#0B2E3A", bordercolor=TURQUOISE,
                        font=dict(family=FONT_BODY, color=PEARL, size=12)),
        margin=dict(l=8, r=8, t=36, b=8),
        colorway=[MODEL_COLORS[m] for m in ("LR", "KNN", "SVM", "RF")],
        geo=dict(bgcolor="rgba(0,0,0,0)", showland=True, landcolor="#0F2E38",
                 showocean=True, oceancolor="#061A22", showcountries=True,
                 countrycolor="rgba(168,230,207,0.10)", coastlinecolor="rgba(168,230,207,0.28)",
                 showlakes=False, showframe=False, lataxis=dict(showgrid=True, gridcolor="rgba(168,230,207,0.05)"),
                 lonaxis=dict(showgrid=True, gridcolor="rgba(168,230,207,0.05)")),
        coloraxis=dict(colorbar=dict(outlinewidth=0, tickfont=dict(color=MUTED, size=10),
                                     title=dict(font=dict(color=MUTED, size=11)), thickness=10)),
    )
    return go.layout.Template(layout=layout)


pio.templates["reef"] = _template()
pio.templates.default = "reef"
PLOT_CONFIG = {"displaylogo": False, "responsive": True,
               "modeBarButtonsToRemove": ["lasso2d", "autoScale2d", "toggleSpikelines"],
               "toImageButtonOptions": {"format": "png", "scale": 2}}


# CSS ---------------------------------------------------------------------------
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=JetBrains+Mono:wght@400;500&family=Manrope:wght@300;400;500;600;700&display=swap');
:root {{
  --abyss:{ABYSS}; --navy:{NAVY}; --turq:{TURQUOISE}; --coral:{CORAL};
  --foam:{SEAFOAM}; --pearl:{PEARL}; --muted:{MUTED}; --rule:{RULE};
  --panel: rgba(8,43,54,0.42); --panel-hi: rgba(10,52,64,0.62);
}}
html, body, .stApp, .stApp p, .stApp label, .stApp input, .stApp textarea, .stApp li, .stApp button p {{ font-family:{FONT_BODY}; }}
[data-testid="stIconMaterial"] {{ font-family:"Material Symbols Rounded" !important; }}
.stApp {{
  background:
    radial-gradient(1200px 600px at 85% -10%, rgba(53,224,193,0.10), transparent 60%),
    radial-gradient(900px 500px at -10% 20%, rgba(8,43,54,0.9), transparent 70%),
    linear-gradient(180deg, #041219 0%, #05161E 40%, #041219 100%);
  color: var(--pearl);
}}
/* Caustic light drifting over the abyss. Disabled for reduced motion. */
.stApp::before {{
  content:""; position:fixed; inset:-20%; pointer-events:none; z-index:0; opacity:.55;
  background:
    radial-gradient(40% 25% at 20% 30%, rgba(53,224,193,0.06), transparent 70%),
    radial-gradient(35% 20% at 70% 60%, rgba(168,230,207,0.05), transparent 70%),
    radial-gradient(30% 18% at 40% 85%, rgba(53,224,193,0.04), transparent 70%);
  animation: drift 38s ease-in-out infinite alternate;
  will-change: transform;
}}
@keyframes drift {{ 0% {{transform:translate3d(0,0,0) scale(1)}} 100% {{transform:translate3d(4%,-3%,0) scale(1.08)}} }}
@media (prefers-reduced-motion: reduce) {{ *, .stApp::before {{ animation:none !important; transition:none !important; }} }}

header[data-testid="stHeader"] {{ background:transparent; height:0; }}
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stStatusWidget"] {{ visibility:hidden; height:0; }}
.block-container {{ padding-top:1.4rem; padding-bottom:5rem; max-width:1320px; position:relative; z-index:1; }}

h1, h2, h3, h4 {{ color:var(--pearl); letter-spacing:-0.01em; }}
h2 {{ font-family:{FONT_DISPLAY}; font-weight:400; font-size:2.1rem; }}
p, li {{ color:rgba(245,243,235,0.86); line-height:1.65; }}
a {{ color:var(--turq); }}
code {{ color:var(--foam); background:rgba(168,230,207,0.08); }}

/* Glass panels: every bordered container. */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) ,
div[data-testid="stVerticalBlockBorderWrapper"] {{
  border-radius:18px;
}}
div[data-testid="stVerticalBlockBorderWrapper"][style*="border"], .st-key-panel,
[class*="st-key-glass"] {{
  background:var(--panel); backdrop-filter:blur(10px); -webkit-backdrop-filter:blur(10px);
  border:1px solid var(--rule) !important; border-radius:18px; padding:1.1rem 1.25rem;
  transition:border-color .35s ease, background .35s ease, transform .35s ease;
}}
[class*="st-key-glass"]:hover {{ border-color:rgba(53,224,193,0.38) !important; background:var(--panel-hi); }}

/* Navigation bar */
.st-key-topnav {{
  position:sticky; top:0.4rem; z-index:50; background:rgba(4,18,25,0.72);
  backdrop-filter:blur(14px); -webkit-backdrop-filter:blur(14px);
  border:1px solid var(--rule); border-radius:999px; padding:.35rem .6rem .35rem 1.1rem; margin-bottom:1.2rem;
}}
.st-key-topnav [data-testid="stHorizontalBlock"] {{ align-items:center; gap:.2rem; flex-wrap:wrap; }}
.st-key-topnav [data-testid="stColumn"] {{ min-width:fit-content !important; flex:1 1 auto !important; width:auto !important; }}
.brand {{ font-family:{FONT_MONO}; font-weight:500; letter-spacing:.28em; font-size:.86rem; color:var(--pearl); white-space:nowrap; }}
.brand b {{ color:var(--coral); font-weight:500; }}
.brand i {{ display:inline-block; width:7px; height:7px; border-radius:50%; background:var(--turq);
  box-shadow:0 0 12px var(--turq); margin-right:.6rem; vertical-align:middle; animation:pulse 2.8s ease-in-out infinite; }}
@keyframes pulse {{ 50% {{ opacity:.35; box-shadow:0 0 2px var(--turq); }} }}
[data-testid="stPageLink"] a, .nav-current {{
  border-radius:999px; padding:.32rem .85rem !important; white-space:nowrap; display:inline-flex; gap:.45rem;
  transition:background .25s ease, color .25s ease;
}}
[data-testid="stPageLink"] a span, [data-testid="stPageLink"] a p {{ color:var(--muted) !important; font-size:.84rem; font-weight:500; }}
[data-testid="stPageLink"] a:hover {{ background:rgba(53,224,193,0.08); }}
[data-testid="stPageLink"] a:hover p {{ color:var(--pearl) !important; }}
.nav-current {{ background:rgba(53,224,193,0.13); color:var(--pearl); font-size:.84rem; font-weight:600;
  border:1px solid rgba(53,224,193,0.35); }}
.nav-num {{ font-family:{FONT_MONO}; color:var(--turq); font-size:.72rem; }}

/* Typography blocks */
.eyebrow {{ font-family:{FONT_MONO}; font-size:.74rem; letter-spacing:.24em; text-transform:uppercase; color:var(--turq); }}
.eyebrow .dim {{ color:var(--muted); }}
.display {{ font-family:{FONT_DISPLAY}; font-weight:400; color:var(--pearl); line-height:1.02; letter-spacing:-0.02em; margin:.35rem 0 .6rem; }}
.display em {{ color:var(--turq); font-style:italic; }}
.lede {{ font-size:1.08rem; color:rgba(245,243,235,0.8); max-width:760px; line-height:1.7; }}
.section {{ margin:3.2rem 0 1rem; padding-top:1.4rem; border-top:1px solid var(--rule); }}
.section h3 {{ font-family:{FONT_DISPLAY}; font-weight:400; font-size:1.9rem; margin:.3rem 0 .3rem; }}
.section p {{ max-width:820px; color:var(--muted); margin:0; }}
.caption {{ color:var(--muted); font-size:.82rem; line-height:1.55; }}
.mono {{ font-family:{FONT_MONO}; }}

/* Hero */
.hero {{ position:relative; overflow:hidden; border-radius:28px; padding:3.4rem 3rem 2.6rem; margin-bottom:1.6rem;
  border:1px solid var(--rule);
  background: radial-gradient(800px 380px at 78% 0%, rgba(53,224,193,0.20), transparent 60%),
              radial-gradient(600px 300px at 10% 110%, rgba(255,119,109,0.12), transparent 60%),
              linear-gradient(160deg, #0A3542 0%, #06202A 55%, #041219 100%); }}
.hero .display {{ font-size:clamp(3.2rem, 8vw, 6.6rem); }}
.hero .display b {{ font-weight:400; color:var(--coral); }}
.hero .sub {{ font-family:{FONT_DISPLAY}; font-style:italic; font-size:clamp(1.3rem,2.4vw,1.9rem); color:var(--foam); margin-bottom:1rem; }}
.hero svg.waves {{ position:absolute; left:0; right:0; bottom:0; width:200%; height:120px; opacity:.5; animation:swell 26s linear infinite; will-change:transform; }}
@keyframes swell {{ to {{ transform:translateX(-50%); }} }}
.hero .rays {{ position:absolute; inset:0; pointer-events:none;
  background: repeating-linear-gradient(105deg, rgba(168,230,207,0.035) 0 2px, transparent 2px 70px);
  mask-image: linear-gradient(180deg, black, transparent 75%); animation:shimmer 14s ease-in-out infinite alternate;
  will-change:transform, opacity; }}
@keyframes shimmer {{ to {{ transform:translateX(40px); opacity:.6; }} }}
.particles span {{ position:absolute; bottom:-10px; width:3px; height:3px; border-radius:50%; background:var(--foam); opacity:0;
  animation:rise linear infinite; will-change:transform, opacity; }}
@keyframes rise {{ 0% {{ transform:translateY(0); opacity:0 }} 15% {{ opacity:.55 }} 100% {{ transform:translateY(-420px); opacity:0 }} }}

/* Stat ribbon: editorial numbers separated by hairlines, not cards. */
.ribbon {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(150px,1fr)); border-top:1px solid var(--rule); border-bottom:1px solid var(--rule); margin:1.2rem 0; }}
.ribbon > div {{ padding:1.1rem 1.1rem 1rem; border-left:1px solid var(--rule); }}
.ribbon > div:first-child {{ border-left:none; padding-left:0; }}
.ribbon .v {{ font-family:{FONT_DISPLAY}; font-size:2.5rem; line-height:1; color:var(--pearl); }}
.ribbon .v small {{ font-size:1rem; color:var(--muted); margin-left:.2rem; }}
.ribbon .k {{ font-family:{FONT_MONO}; font-size:.7rem; letter-spacing:.16em; text-transform:uppercase; color:var(--muted); margin-top:.45rem; }}
.ribbon .n {{ font-size:.78rem; color:rgba(157,180,186,0.85); margin-top:.25rem; }}

/* Notes */
.note {{ border-left:2px solid var(--turq); padding:.7rem 1rem; background:rgba(53,224,193,0.05); border-radius:0 12px 12px 0; font-size:.9rem; color:rgba(245,243,235,0.85); margin:.6rem 0; }}
.note.warn {{ border-color:var(--coral); background:rgba(255,119,109,0.06); }}
.note b {{ color:var(--pearl); }}
.chip {{ display:inline-flex; align-items:center; gap:.4rem; font-size:.78rem; padding:.18rem .6rem; border-radius:999px; border:1px solid var(--rule); color:var(--pearl); margin:.1rem .25rem .1rem 0; white-space:nowrap; }}
.dot {{ width:9px; height:9px; border-radius:50%; display:inline-block; }}
.key {{ display:flex; flex-wrap:wrap; gap:.3rem; margin:.2rem 0 .4rem; }}

/* Empty state */
.empty {{ text-align:center; padding:2.4rem 1rem; border:1px dashed var(--rule); border-radius:18px; color:var(--muted); }}
.empty .display {{ font-size:1.6rem; }}

/* Delta figures */
.delta {{ display:flex; flex-direction:column; gap:.2rem; padding:.2rem 0; }}
.delta .v {{ font-family:{FONT_DISPLAY}; font-size:2.6rem; line-height:1; }}
.delta .v.up {{ color:var(--turq); }} .delta .v.down {{ color:var(--coral); }} .delta .v.flat {{ color:var(--pearl); }}
.delta .k {{ font-family:{FONT_MONO}; font-size:.7rem; letter-spacing:.16em; text-transform:uppercase; color:var(--muted); }}
.delta .ci {{ font-size:.8rem; color:var(--muted); }}

/* Widgets */
[data-testid="stSlider"] label p, [data-testid="stWidgetLabel"] p {{ color:var(--muted) !important; font-size:.82rem !important; letter-spacing:.02em; }}
[data-testid="stSlider"] [role="slider"] {{ box-shadow:0 0 0 4px rgba(53,224,193,0.18); }}
[data-testid="stPlotlyChart"] {{ border-radius:14px; }}
div[data-baseweb="select"] > div, [data-testid="stDateInput"] input {{ background:rgba(8,43,54,0.6) !important; border-color:var(--rule) !important; }}
button[kind="secondary"], button[kind="pills"], button[kind="pillsActive"], [data-testid="stBaseButton-segmented_control"], [data-testid="stBaseButton-segmented_controlActive"] {{ border-radius:999px !important; }}
[data-testid="stExpander"] details {{ border:1px solid var(--rule); border-radius:14px; background:rgba(8,43,54,0.3); }}
[data-testid="stDataFrame"] {{ border:1px solid var(--rule); border-radius:12px; }}
[data-testid="stTabs"] button p {{ font-size:.88rem; }}

/* Footer */
.footer {{ margin-top:4rem; padding-top:1.4rem; border-top:1px solid var(--rule); display:flex; justify-content:space-between; flex-wrap:wrap; gap:1rem; color:var(--muted); font-size:.8rem; }}

@media (max-width: 760px) {{
  .hero {{ padding:2.2rem 1.4rem 2rem; }}
  .ribbon > div {{ border-left:none; padding-left:0; border-top:1px solid var(--rule); }}
  .st-key-topnav {{ border-radius:18px; position:relative; }}
}}
</style>
"""


def inject():
    import streamlit as st
    st.html(CSS)


# HTML helpers --------------------------------------------------------------------
def html(markup):
    import streamlit as st
    st.html(markup)


def raw(markup, target=None):
    """Render self-contained SVG/HTML with its own <style> (st.html would strip it)."""
    import streamlit as st
    (target or st).markdown(" ".join(markup.split("\n")), unsafe_allow_html=True)


def mix(a, b, w):
    """Blend two hex colours; w=0 gives a, w=1 gives b."""
    pa = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
    pb = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * w):02X}" for x, y in zip(pa, pb))


def section(number, title, text=""):
    body = f"<p>{text}</p>" if text else ""
    html(f'<div class="section"><div class="eyebrow">{escape(number)}</div><h3>{title}</h3>{body}</div>')


def page_intro(number, name, title, lede):
    html(f'<div style="margin:1.4rem 0 1.2rem"><div class="eyebrow">{number} <span class="dim">— {escape(name)}</span></div>'
         f'<div class="display" style="font-size:clamp(2.4rem,5vw,4rem)">{title}</div>'
         f'<div class="lede">{lede}</div></div>')


def ribbon(items):
    """items: list of (value, label, note). Values are preformatted strings."""
    cells = "".join(f'<div><div class="v">{v}</div><div class="k">{escape(k)}</div>'
                    + (f'<div class="n">{n}</div>' if n else "") + "</div>" for v, k, n in items)
    html(f'<div class="ribbon">{cells}</div>')


def note(text, warn=False):
    html(f'<div class="note{" warn" if warn else ""}">{text}</div>')


def legend(items):
    chips = "".join(f'<span class="chip"><span class="dot" style="background:{c}"></span>{escape(l)}</span>'
                    for l, c in items)
    html(f'<div class="key">{chips}</div>')


def empty(title, text):
    html(f'<div class="empty"><div class="display">{escape(title)}</div><p class="caption">{text}</p></div>')


def caption(text):
    html(f'<div class="caption">{text}</div>')


def footer():
    html('<div class="footer"><span class="mono">REEF911 · CS 245 Machine Learning</span>'
         '<span>Academic research prototype. Classifies historical surveys; not an operational alert system.</span></div>')


def fmt_delta(x, digits=4):
    return f"{x:+.{digits}f}".replace("-", "−")


LOG_TICKS = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20]


def log_axis(**extra):
    """A log axis with readable 1-2-5 ticks instead of every minor label."""
    return dict(type="log", tickvals=LOG_TICKS, ticktext=[f"{v:g}" for v in LOG_TICKS], **extra)


def cell_text_colors(z, zmin, zmax, flip=0.62):
    """Dark labels on bright cells, pearl labels on dark cells (sequential ramps run dark→bright)."""
    import numpy as np
    z = np.asarray(z, dtype=float)
    frac = (z - zmin) / (zmax - zmin)
    return np.where(frac > flip, ABYSS, PEARL)


def annotate_cells(fig, x, y, z, text, zmin, zmax, size=12):
    colors = cell_text_colors(z, zmin, zmax)
    cells = []
    for i, yy in enumerate(y):
        for j, xx in enumerate(x):
            if text[i][j]:
                cells.append(dict(x=xx, y=yy, text=text[i][j], showarrow=False,
                                  font=dict(size=size, color=colors[i][j])))
    if cells:
        fig.update_layout(annotations=cells)


def chart(fig, **kwargs):
    """Render a Plotly figure with the shared configuration."""
    import streamlit as st
    config = {**PLOT_CONFIG, **kwargs.pop("config", {})}
    return st.plotly_chart(fig, width="stretch", config=config, theme=None, **kwargs)
