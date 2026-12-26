"""Hand-built SVG/HTML components: navigation, hero, coral illustration, gauge, pipeline."""
import random
import uuid
from functools import lru_cache
from html import escape

import streamlit as st

from . import theme as t

PAGES = [
    ("views/observatory.py", "01", "Ocean Observatory"),
    ("views/simulator.py", "02", "Reef Risk Simulator"),
    ("views/intelligence.py", "03", "Ocean Intelligence"),
    ("views/laboratory.py", "04", "Model Laboratory"),
    ("views/science.py", "05", "Behind the Science"),
]


def navbar(current):
    """A floating pill navigation bar. `current` is the page script path."""
    with st.container(key="topnav"):
        cols = st.columns([1.25] + [1] * len(PAGES), vertical_alignment="center")
        cols[0].html('<div class="brand"><i></i>REEF<b>911</b></div>')
        for col, (path, num, name) in zip(cols[1:], PAGES):
            if path == current:
                col.html(f'<span class="nav-current"><span class="nav-num">{num}</span>{escape(name)}</span>')
            else:
                col.page_link(path, label=f"{num}  {name}")


# Hero ---------------------------------------------------------------------------------
def hero(eyebrow, lede):
    rnd = random.Random(7)
    dots = "".join(
        f'<span style="left:{rnd.uniform(2, 98):.1f}%;animation-duration:{rnd.uniform(9, 20):.1f}s;'
        f'animation-delay:-{rnd.uniform(0, 20):.1f}s;width:{rnd.choice([2, 3, 3, 4])}px;height:{rnd.choice([2, 3, 3, 4])}px"></span>'
        for _ in range(26))
    wave = ("M0 60 C 120 30 240 90 360 60 S 600 30 720 60 S 960 90 1080 60 S 1320 30 1440 60 "
            "S 1680 90 1800 60 S 2040 30 2160 60 S 2400 90 2520 60 S 2760 30 2880 60 V 120 H 0 Z")
    t.html(f"""<div class="hero"><div class="rays"></div><div class="particles">{dots}</div>
<div style="position:relative;z-index:2"><div class="eyebrow">{eyebrow}</div>
<div class="display">REEF<b>911</b></div>
<div class="sub">An Intelligence System for Coral Reef Survival</div>
<div class="lede">{lede}</div></div>
<svg class="waves" viewBox="0 0 2880 120" preserveAspectRatio="none" aria-hidden="true">
<path d="{wave}" fill="rgba(53,224,193,0.07)"/>
<path d="{wave}" transform="translate(-180 14)" fill="rgba(168,230,207,0.05)"/></svg></div>""")


# Coral ----------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _colonies():
    """Deterministic branching colonies. Returns (paths, polyps) per colony."""
    rnd = random.Random(911)

    def grow(x, y, angle, length, width, depth, paths, tips):
        import math
        if depth == 0 or length < 6:
            tips.append((x, y))
            return
        bend = rnd.uniform(-0.25, 0.25)
        x2 = x + math.cos(angle) * length
        y2 = y - math.sin(angle) * length
        cx = (x + x2) / 2 + math.cos(angle + 1.57) * length * bend
        cy = (y + y2) / 2 - math.sin(angle + 1.57) * length * bend
        paths.append((f"M{x:.1f} {y:.1f} Q{cx:.1f} {cy:.1f} {x2:.1f} {y2:.1f}", width))
        n = 2 if rnd.random() < 0.75 else 3
        for i in range(n):
            spread = rnd.uniform(0.28, 0.55) * (1 if i % 2 else -1) * (1 + 0.3 * (i // 2))
            grow(x2, y2, angle + spread, length * rnd.uniform(0.66, 0.8), max(width * 0.72, 2.2),
                 depth - 1, paths, tips)

    import math
    specs = [  # x, base y, length, width, depth, healthy colour
        (92, 272, 46, 11, 5, "#FF776D"),
        (178, 278, 54, 12, 5, "#E86AA8"),
        (262, 274, 42, 10, 5, "#F2A65A"),
        (40, 280, 30, 8, 4, "#C77DFF"),
        (320, 282, 30, 8, 4, "#35E0C1"),
    ]
    colonies = []
    for x, y, length, width, depth, color in specs:
        paths, tips = [], []
        grow(x, y, math.pi / 2 + rnd.uniform(-0.12, 0.12), length, width, depth, paths, tips)
        colonies.append((paths, tips, color))
    return colonies


def coral_svg(probability, previous=None, caption_text=""):
    """Reef colonies that lose pigment as the model's bleaching probability rises.

    Two identical layers are drawn: pigmented and bleached. The bleached layer's
    opacity equals a smooth function of the probability and animates from the
    previous value, so changing a slider visibly drains or restores colour.
    """
    p = max(0.0, min(1.0, probability))
    prev = p if previous is None else max(0.0, min(1.0, previous))

    def fade(v):  # stays pigmented at low risk, whitens quickly past ~50%
        return v * v * (3 - 2 * v)

    a0, a1 = fade(prev), fade(p)
    uid = "c" + uuid.uuid4().hex[:8]
    healthy, bleached, polyps = [], [], []
    for paths, tips, color in _colonies():
        for d, w in paths:
            healthy.append(f'<path d="{d}" stroke="{color}" stroke-width="{w:.1f}"/>')
            bleached.append(f'<path d="{d}" stroke="#F5F3EB" stroke-width="{w:.1f}"/>')
        for x, y in tips:
            polyps.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="{color}"/>')
            polyps.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1.4" fill="#FFE9C9"/>')
    bubbles = "".join(
        f'<circle cx="{x}" cy="300" r="{r}" fill="none" stroke="rgba(168,230,207,.55)" stroke-width=".8" '
        f'style="animation:{uid}b {d}s linear -{b}s infinite"/>'
        for x, r, d, b in [(70, 2.2, 7, 1), (150, 1.6, 9, 4), (210, 2.6, 8, 2), (300, 1.8, 10, 6), (240, 1.4, 6, 3)])
    state = ("Pigmented" if p < 0.35 else "Paling" if p < 0.6 else "Bleaching" if p < 0.8 else "Severely bleached")
    return f"""<div style="position:relative">
<style>
@keyframes {uid}w {{ from {{ opacity:{a0:.3f} }} to {{ opacity:{a1:.3f} }} }}
@keyframes {uid}h {{ from {{ opacity:{1 - 0.85 * a0:.3f} }} to {{ opacity:{1 - 0.85 * a1:.3f} }} }}
@keyframes {uid}s {{ 0%,100% {{ transform:skewX(0deg) }} 50% {{ transform:skewX(1.4deg) }} }}
#{uid} .bleach {{ opacity:{a1:.3f}; animation:{uid}w 1.4s cubic-bezier(.4,0,.2,1); will-change:opacity; }}
#{uid} .polyps {{ opacity:{1 - 0.85 * a1:.3f}; animation:{uid}h 1.4s cubic-bezier(.4,0,.2,1); will-change:opacity; }}
@keyframes {uid}b {{ 0% {{ transform:translateY(0); opacity:0 }} 15% {{ opacity:.9 }} 100% {{ transform:translateY(-300px); opacity:0 }} }}
#{uid} .sway {{ transform-origin:50% 100%; animation:{uid}s 7s ease-in-out infinite; will-change:transform; }}
</style>
<svg id="{uid}" viewBox="0 0 360 300" width="100%" role="img"
 aria-label="Coral illustration, {state.lower()}, model probability {p:.0%}">
<defs>
<radialGradient id="{uid}g" cx="50%" cy="0%" r="90%"><stop offset="0" stop-color="#0E4A55"/><stop offset=".6" stop-color="#072630"/><stop offset="1" stop-color="#041219"/></radialGradient>
<linearGradient id="{uid}r" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="rgba(168,230,207,.22)"/><stop offset="1" stop-color="rgba(168,230,207,0)"/></linearGradient>
<filter id="{uid}f"><feGaussianBlur stdDeviation="2.2" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
</defs>
<rect width="360" height="300" rx="20" fill="url(#{uid}g)"/>
<path d="M70 0 L110 0 L170 300 L120 300Z M200 0 L225 0 L265 300 L232 300Z" fill="url(#{uid}r)" opacity=".5"/>
{bubbles}
<g class="sway" fill="none" stroke-linecap="round">
<g filter="url(#{uid}f)" opacity=".95">{''.join(healthy)}</g>
<g class="bleach">{''.join(bleached)}</g>
<g class="polyps">{''.join(polyps)}</g>
</g>
<path d="M0 270 C 60 258 110 284 180 274 S 300 262 360 276 V300 H0Z" fill="#163C45"/>
<path d="M0 284 C 80 276 140 296 220 288 S 320 280 360 290 V300 H0Z" fill="#1D4A52"/>
</svg>
<div style="position:absolute;left:14px;top:12px" class="eyebrow">{escape(state)}</div>
{f'<div class="caption" style="margin-top:.4rem">{caption_text}</div>' if caption_text else ''}
</div>"""


# Gauge -------------------------------------------------------------------------------------
def gauge_svg(probability, previous=None, title="", subtitle="", accent=None):
    """A 240° ring that sweeps from the previous value to the new one."""
    p = max(0.0, min(1.0, probability))
    prev = p if previous is None else max(0.0, min(1.0, previous))
    r, circ = 78, 2 * 3.14159265 * 78
    arc = circ * 240 / 360
    off0, off1 = arc * (1 - prev), arc * (1 - p)
    uid = "g" + uuid.uuid4().hex[:8]
    accent = accent or t.mix(t.TURQUOISE, t.CORAL, p)
    ticks = "".join(
        f'<line x1="100" y1="12" x2="100" y2="{18 if k % 5 else 22}" stroke="rgba(245,243,235,{0.35 if k % 5 == 0 else 0.15})" '
        f'stroke-width="1" transform="rotate({-120 + k * 12} 100 100)"/>' for k in range(21))
    return f"""<div style="position:relative;max-width:280px;margin:0 auto">
<style>
@property --{uid} {{ syntax:'<integer>'; inherits:false; initial-value:0; }}
@keyframes {uid}a {{ from {{ stroke-dashoffset:{off0:.2f} }} to {{ stroke-dashoffset:{off1:.2f} }} }}
@keyframes {uid}n {{ from {{ --{uid}:{round(prev * 100)} }} to {{ --{uid}:{round(p * 100)} }} }}
#{uid} .val {{ stroke-dashoffset:{off1:.2f}; animation:{uid}a 1.3s cubic-bezier(.4,0,.2,1); will-change:stroke-dashoffset; }}
#{uid}n {{ --{uid}:{round(p * 100)}; counter-reset:n var(--{uid}); animation:{uid}n 1.3s cubic-bezier(.4,0,.2,1); }}
#{uid}n::before {{ content:counter(n); }}
</style>
<svg id="{uid}" viewBox="0 0 200 170" width="100%" role="img" aria-label="{escape(title)}: {p:.1%}">
{ticks}
<circle cx="100" cy="100" r="{r}" fill="none" stroke="rgba(245,243,235,0.08)" stroke-width="12" stroke-linecap="round"
 stroke-dasharray="{arc:.2f} {circ:.2f}" transform="rotate(150 100 100)"/>
<circle class="val" cx="100" cy="100" r="{r}" fill="none" stroke="{accent}" stroke-width="12" stroke-linecap="round"
 stroke-dasharray="{arc:.2f} {circ:.2f}" transform="rotate(150 100 100)" style="filter:drop-shadow(0 0 6px {accent}66)"/>
<text x="38" y="160" fill="{t.MUTED}" font-size="9" font-family="JetBrains Mono, monospace">0%</text>
<text x="146" y="160" fill="{t.MUTED}" font-size="9" font-family="JetBrains Mono, monospace">100%</text>
</svg>
<div style="position:absolute;left:0;right:0;top:34%;text-align:center">
<div style="font-family:'Instrument Serif',Georgia,serif;font-size:3.1rem;line-height:1;color:{t.PEARL}"><span id="{uid}n"></span><span style="font-size:1.4rem;color:{t.MUTED}">%</span></div>
<div class="eyebrow" style="margin-top:.35rem;font-size:.66rem">{escape(subtitle)}</div></div>
<div style="text-align:center;margin-top:-.3rem;font-size:.86rem;color:{t.PEARL};font-weight:600">{escape(title)}</div>
</div>"""


# Pipeline ------------------------------------------------------------------------------------
def pipeline_svg(stages, active):
    """Animated flow of data through the study. stages: list of (title, value, detail)."""
    n = len(stages)
    w, gap = 150, 22
    width = n * w + (n - 1) * gap
    parts = []
    for i, (title, value, _) in enumerate(stages):
        x = i * (w + gap)
        on = i == active
        stroke = t.TURQUOISE if on else "rgba(168,230,207,0.22)"
        fill = "rgba(53,224,193,0.10)" if on else "rgba(8,43,54,0.55)"
        parts.append(
            f'<g><rect x="{x}" y="20" width="{w}" height="96" rx="16" fill="{fill}" stroke="{stroke}" stroke-width="{1.6 if on else 1}"/>'
            f'<text x="{x + 14}" y="44" fill="{t.TURQUOISE}" font-size="10" font-family="JetBrains Mono, monospace" letter-spacing="2">{i + 1:02d}</text>'
            f'<text x="{x + 14}" y="76" fill="{t.PEARL}" font-size="21" font-family="Instrument Serif, Georgia, serif">{escape(value)}</text>'
            f'<text x="{x + 14}" y="100" fill="{t.MUTED}" font-size="10.5" font-family="Manrope, sans-serif">{escape(title)}</text></g>')
        if i < n - 1:
            x1, x2 = x + w + 2, x + w + gap - 2
            parts.append(f'<line x1="{x1}" y1="68" x2="{x2}" y2="68" stroke="rgba(168,230,207,0.35)" stroke-width="1.2"/>')
    # particles travel a lane under the stages
    uid = "p" + uuid.uuid4().hex[:6]
    flow = (f'<style>@keyframes {uid} {{ from {{ transform:translateX(0) }} to {{ transform:translateX({width}px) }} }}</style>'
            f'<line x1="0" y1="128" x2="{width}" y2="128" stroke="rgba(168,230,207,0.15)" stroke-dasharray="2 5"/>'
            + "".join(f'<circle cx="0" cy="128" r="2.6" fill="{t.TURQUOISE if k % 3 else t.CORAL}" '
                      f'style="animation:{uid} 10s linear -{k * 1.7:.1f}s infinite;will-change:transform"/>' for k in range(6)))
    return (f'<svg viewBox="-4 0 {width + 8} 140" width="100%" role="img" aria-label="Data pipeline">'
            f'{"".join(parts)}{flow}</svg>')
