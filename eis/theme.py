"""Shared visual identity for the Zhang lab Streamlit tools.

VENDORED FILE -- an identical copy lives in the sibling project. This file is
``zhang/yiming/theme.py`` and ``zhang/yiyi/eis/theme.py``; the two are meant to
be byte-for-byte the same. **Change both together, or the tools drift apart.**

The duplication is deliberate. The two tools are kept as separate projects with
separate dependencies and separate deployments, so a shared package would couple
them for the sake of one small file. Copying it is the cheaper trade, as long as
the copies stay in step.

Why light, and why pinned
-------------------------
Figures from both tools end up in the same papers and slide decks, on a white
page. Pinning the palette means what you see on screen is what the exported PNG
looks like -- no surprises between the browser and the figure in the manuscript.
Neither tool follows the viewer's OS theme.

The Streamlit chrome half of this same palette lives in ``.streamlit/config.toml``,
which cannot read Python. The values that appear in both places are marked below.

Nothing here imports Streamlit, so the module is usable from a REPL, a notebook
or a plain script -- the same rule that keeps ``arbin.py`` and everything under
``eis/`` free of UI imports.
"""

from __future__ import annotations

# --------------------------------------------------------------------------
# Palette
# --------------------------------------------------------------------------

SURFACE = "#fcfcfb"  # == backgroundColor in .streamlit/config.toml
SURFACE_ALT = "#f2f1ec"  # == secondaryBackgroundColor
INK_PRIMARY = "#0b0b0b"  # == textColor -- titles
INK_SECONDARY = "#52514e"  # axis titles, legend text
INK_MUTED = "#898781"  # tick labels
GRIDLINE = "#e1e0d9"  # grid
BASELINE = "#c3c2b7"  # axis lines and zero lines

# Categorical series colours, for encoding *identity*.
#
# Slots 1 and 2 are the pair the EIS tool has always used for measured-vs-fitted,
# and are the only two with a measured colour-blind separation against SURFACE
# (worst pair dE 24.7 under protanopia, 33.6 under normal vision). Slot 1 is also
# primaryColor in config.toml.
#
# Slots 3-6 are drawn from the published Okabe-Ito colour-blind-safe qualitative
# palette (the yellow is darkened, because Okabe-Ito's #F0E442 is far too light to
# read against a near-white surface). They have NOT been through the same dE
# check. That is acceptable where they land today -- distinguishing "these are
# different variables" in the battery tool's statistics chart, where line dash
# already carries the same distinction redundantly. Re-check them before letting
# a slot past 2 carry meaning on its own.
#
# Never use more than eight. Past that, colour stops separating: facet instead
# (the EIS tool's small multiples) or switch to a continuous ramp (the battery
# tool's cycle index).
SERIES = [
    "#2a78d6",  # blue
    "#eb6834",  # orange
    "#009e73",  # bluish green
    "#cc79a7",  # reddish purple
    "#8c6d1f",  # dark yellow
    "#56b4e9",  # sky blue
]

# Readable aliases for the EIS tool's two-series figures.
MEASURED = SERIES[0]
FITTED = SERIES[1]

# For *ordered* quantities, where a categorical palette would throw away the
# ordering. The battery tool colours cycle index on this ramp and draws a colour
# bar instead of a legend. Perceptually uniform and colour-blind safe.
SEQUENTIAL = "Viridis"

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


# --------------------------------------------------------------------------
# Mark and type sizes
# --------------------------------------------------------------------------

MARKER_SIZE = 7
MARKER_SIZE_SMALL = 6  # small multiples, where panels are a third of the width
MARKER_OUTLINE = 1.5  # surface-coloured, so overlapping points stay countable

LINE_WIDTH = 2.0
# Dense time series need a thinner stroke. The battery tool can overlay ~50
# traces of tens of thousands of points each; at 2 px that fills in solid.
LINE_WIDTH_DENSE = 1.3

TITLE_SIZE = 15
AXIS_TITLE_SIZE = 12
BODY_SIZE = 12

# Legend placements. Two, because the choice depends on how many entries there
# are, not on which tool is drawing. Top-right sits inside the plot area and
# clears a top-left title -- good for two or three series. Above-left is for
# figures with many entries, which would otherwise cover the data.
LEGEND_TOP_RIGHT = dict(
    orientation="h",
    yanchor="bottom",
    y=1.0,
    xanchor="right",
    x=1.0,
    bgcolor="rgba(0,0,0,0)",
    font=dict(color=INK_SECONDARY),
)
# For figures with many entries. Anywhere along the top the legend wraps onto
# several rows and runs into the title; below the x axis it has room. Give the
# figure a bottom margin of ~150 px when using this.
LEGEND_BELOW = dict(
    orientation="h",
    yanchor="top",
    y=-0.18,
    xanchor="left",
    x=0.0,
    bgcolor="rgba(0,0,0,0)",
    font=dict(color=INK_SECONDARY),
)

MARGIN = dict(l=70, r=24, t=54, b=56)

# Vertical gridlines off, horizontal on. This is what both tools already render,
# because Streamlit's Plotly template suppresses the x grid -- set explicitly here
# so it stops depending on that template.
X_SHOWGRID = False
Y_SHOWGRID = True


def series_color(index: int) -> str:
    """Categorical colour for slot ``index``, wrapping if it runs off the end."""
    return SERIES[index % len(SERIES)]


# --------------------------------------------------------------------------
# Plotly
# --------------------------------------------------------------------------


def style_figure(
    fig,
    *,
    title: str | None = None,
    height: int = 420,
    margin: dict | None = None,
    legend: dict | None = None,
):
    """Apply the shared chart chrome to a Plotly figure, in place.

    Everything a figure needs to look like it belongs to this pair of tools:
    surface, ink, gridlines, font, legend and -- importantly -- ``colorway``.

    Call it with Streamlit's default ``st.plotly_chart(fig)``. **Do not pass
    ``theme=None``.** That reads like "no Streamlit involvement" and is not what it
    does. ``import streamlit`` sets ``plotly.io.templates.default = "streamlit"``,
    whose colours are placeholder sentinels (``#000001`` upward) that the browser
    substitutes at render time. With the default theme they become the app theme's
    chart colours; with ``theme=None`` they become **Plotly's own D3 palette**
    (``#636efa`` ...), which is neither this palette nor configurable. ``theme=None``
    also skips the template's x-grid and title-alignment handling, and falls back to
    ``secondaryBackgroundColor`` -- a grey -- for any unset ``plot_bgcolor``.

    What makes rendering deterministic is not ``theme=None``, it is setting the
    properties that carry meaning right here on the figure: Plotly resolves
    ``layout`` over ``layout.template.layout``, so anything set below always wins,
    whichever template is in play.
    """
    layout = dict(
        # Beats the template's sentinel colorway, so a trace that does not name its
        # own colour still lands on this palette rather than Streamlit's or Plotly's.
        colorway=SERIES,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT, size=BODY_SIZE, color=INK_SECONDARY),
        height=height,
        margin=margin if margin is not None else MARGIN,
        hovermode="closest",
        hoverlabel=dict(
            bgcolor=SURFACE,
            bordercolor=BASELINE,
            font=dict(family=FONT, size=BODY_SIZE, color=INK_SECONDARY),
        ),
        legend=legend if legend is not None else LEGEND_TOP_RIGHT,
    )
    if title is not None:
        layout["title"] = dict(
            text=title,
            font=dict(size=TITLE_SIZE, color=INK_PRIMARY, family=FONT),
            x=0.0,
            xanchor="left",
        )
    fig.update_layout(**layout)

    axes = dict(
        gridcolor=GRIDLINE,
        zerolinecolor=BASELINE,
        linecolor=BASELINE,
        tickcolor=BASELINE,
        tickfont=dict(color=INK_MUTED),
        title_font=dict(color=INK_SECONDARY, size=AXIS_TITLE_SIZE),
        automargin=True,
    )
    fig.update_xaxes(showgrid=X_SHOWGRID, zeroline=False, **axes)
    fig.update_yaxes(showgrid=Y_SHOWGRID, **axes)
    return fig


def secondary_axis(title: str, **extra) -> dict:
    """Layout dict for a right-hand y axis, themed to match the left.

    Only the battery tool uses this. Its grid is suppressed on purpose: two
    overlaid grids read as one broken grid. Everything else -- ink, axis line,
    tick colour -- matches the primary axis so the two do not look like they came
    from different charts.
    """
    axis = dict(
        title=title,
        overlaying="y",
        side="right",
        showgrid=False,
        zerolinecolor=BASELINE,
        linecolor=BASELINE,
        tickfont=dict(color=INK_MUTED),
        title_font=dict(color=INK_SECONDARY, size=AXIS_TITLE_SIZE),
    )
    axis.update(extra)
    return axis


# --------------------------------------------------------------------------
# Matplotlib (300 dpi PNG export)
# --------------------------------------------------------------------------


def style_mpl_axes(ax) -> None:
    """The Plotly chrome above, for a Matplotlib axes.

    Kept deliberately in lockstep with ``style_figure`` -- the exported PNG is
    supposed to be the figure on screen, not a similar-looking cousin.
    """
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRIDLINE, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(BASELINE)
    ax.tick_params(colors=INK_MUTED, labelsize=9)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)
    ax.title.set_color(INK_PRIMARY)
