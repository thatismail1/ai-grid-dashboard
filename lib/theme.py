"""One visual identity for the whole app: palette, Plotly template, shared page helpers."""
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ACCENT = "#2563EB"
COST, CARBON, STRESS = "#F97316", "#16A34A", "#7C3AED"
AVERAGE = "#94A3B8"
WORKLOAD = {"interactive": "#2563EB", "reasoning": "#F59E0B", "batch": "#10B981", "training": "#EF4444"}
FUEL = {"hydro": "#0EA5E9", "gas": "#F97316", "coal": "#57534E", "wind": "#22C55E", "solar": "#FACC15",
        "geothermal": "#DC2626", "bio": "#84CC16", "oil": "#A16207"}
REGION = {"west": "#E11D48", "east": "#0891B2"}
BEFORE, AFTER = "#94A3B8", "#16A34A"
WEST_SITES = {"Istanbul (Gebze)", "Ankara", "Izmir", "Bursa"}

# line loading colours (RGB) for the map
LOAD_BANDS = [(70, (148, 163, 184)), (90, (234, 179, 8)), (100, (249, 115, 22)), (10_000, (220, 38, 38))]

pio.templates["dc"] = go.layout.Template(layout=go.Layout(
    font=dict(family="Inter, Segoe UI, sans-serif", size=13),
    colorway=[ACCENT, COST, CARBON, STRESS, "#0891B2", "#E11D48", "#64748B"],
    title=dict(font=dict(size=16), x=0, xanchor="left"),
    margin=dict(l=10, r=10, t=50, b=10),
    hoverlabel=dict(font_size=12),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    xaxis=dict(showgrid=False, zeroline=False), yaxis=dict(gridcolor="rgba(148,163,184,0.25)", zeroline=False),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
))
pio.templates.default = "plotly+dc"


def load_rgb(pct: float):
    for top, rgb in LOAD_BANDS:
        if pct < top:
            return list(rgb)
    return list(LOAD_BANDS[-1][1])


def hosting_rgb(mw: float, lo: float = 150, hi: float = 2500):
    """Red (low) -> amber -> green (high) for hosting capacity."""
    x = max(0.0, min(1.0, (mw - lo) / (hi - lo)))
    if x < 0.5:
        a, b, f = (220, 38, 38), (234, 179, 8), x / 0.5
    else:
        a, b, f = (234, 179, 8), (22, 163, 74), (x - 0.5) / 0.5
    return [int(a[i] + (b[i] - a[i]) * f) for i in range(3)]


def page_header(title: str, takeaway: str, how_to_read: str | None = None):
    st.title(title)
    st.markdown(f"<div class='takeaway'>{takeaway}</div>", unsafe_allow_html=True)
    if how_to_read:
        with st.expander("ℹ️ " + st.session_state.get("_how_label", "How to read this")):
            st.markdown(how_to_read)


def chart(fig, height: int = 380):
    fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1400px;}
.takeaway {font-size: 1.05rem; padding: .6rem .9rem; border-left: 4px solid #2563EB;
           background: rgba(37,99,235,.07); border-radius: 6px; margin-bottom: 1rem;}
div[data-testid="stMetric"] {background: rgba(148,163,184,.08); border: 1px solid rgba(148,163,184,.25);
           border-radius: 10px; padding: .6rem .8rem;}
div[data-testid="stMetricValue"] {font-size: 1.6rem;}
.legend {display:flex; flex-wrap:wrap; gap:.9rem; font-size:.85rem; margin:.3rem 0 .8rem;}
.legend span {display:inline-flex; align-items:center; gap:.35rem;}
.legend i {width:14px; height:14px; border-radius:3px; display:inline-block;}
.flow {display:flex; flex-wrap:wrap; gap:.4rem; align-items:center; margin:.5rem 0 1rem;}
.flow div {padding:.5rem .8rem; border-radius:8px; background:rgba(37,99,235,.10);
           border:1px solid rgba(37,99,235,.35); font-size:.9rem;}
.flow b {color:#64748B;}
.tour {padding:.8rem 1rem; border-radius:8px; background:rgba(124,58,237,.08);
       border:1px solid rgba(124,58,237,.35); margin-bottom:.6rem;}
</style>
"""


def legend(items):
    """items: list of (rgb list or hex, label)."""
    parts = []
    for color, label in items:
        c = color if isinstance(color, str) else f"rgb({color[0]},{color[1]},{color[2]})"
        parts.append(f"<span><i style='background:{c}'></i>{label}</span>")
    st.markdown(f"<div class='legend'>{''.join(parts)}</div>", unsafe_allow_html=True)
