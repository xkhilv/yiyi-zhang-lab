from __future__ import annotations


# Section T1
SURFACE = "#fcfcfb"
SURFACE_ALT = "#f2f1ec"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"


# Section T2
SERIES = [
    "#2a78d6",
    "#eb6834",
    "#009e73",
    "#cc79a7",
    "#8c6d1f",
    "#56b4e9",
]


# Section T3
MEASURED = SERIES[0]
FITTED = SERIES[1]


# Section T4
SEQUENTIAL = "Viridis"

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


# Section T5
MARKER_SIZE = 7
MARKER_SIZE_SMALL = 6
MARKER_OUTLINE = 1.5

LINE_WIDTH = 2.0


LINE_WIDTH_DENSE = 1.3

TITLE_SIZE = 15
AXIS_TITLE_SIZE = 12
BODY_SIZE = 12


# Section T6
LEGEND_TOP_RIGHT = dict(
    orientation="h",
    yanchor="bottom",
    y=1.0,
    xanchor="right",
    x=1.0,
    bgcolor="rgba(0,0,0,0)",
    font=dict(color=INK_SECONDARY),
)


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


X_SHOWGRID = False
Y_SHOWGRID = True


# Section T7
def series_color(index: int) -> str:
    return SERIES[index % len(SERIES)]


# Section T8
def style_figure(
    fig,
    *,
    title: str | None = None,
    height: int = 420,
    margin: dict | None = None,
    legend: dict | None = None,
):

    layout = dict(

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


# Section T9
def secondary_axis(title: str, **extra) -> dict:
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


# Section T10
def style_mpl_axes(ax) -> None:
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
