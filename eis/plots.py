"""Figures: interactive Plotly for the page, Matplotlib for PNG export.

Plot conventions
----------------
* Nyquist plots ``-Im(Z)`` against ``Re(Z)`` with an **equal aspect ratio** --
  without that, a depressed semicircle cannot be judged by eye.
* Bode magnitude and Bode phase are **separate figures**. They are different
  measures on different scales, so putting them on one pair of axes would be a
  dual-axis chart.
* Every figure carries at most two series -- measured and fitted -- so identity
  never rests on a large cycled palette. Comparing many sweeps is done with
  small multiples (one facet per sweep), not by overlaying ten colours.
"""

from __future__ import annotations

import math
from typing import Sequence

import matplotlib

matplotlib.use("Agg")  # no GUI in a web server
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from . import theme  # noqa: E402
from .fitting import FitResult  # noqa: E402
from .parsing import Sweep  # noqa: E402

# The palette, mark sizes and chart chrome all live in ``theme.py``, which is
# vendored identically into the sibling project so figures from the
# two tools look like they came from the same lab. Only the tokens this module
# actually draws with are aliased here; reach into ``theme`` for the rest.
MEASURED = theme.MEASURED
FITTED = theme.FITTED
SURFACE = theme.SURFACE
INK_SECONDARY = theme.INK_SECONDARY
BASELINE = theme.BASELINE


# --------------------------------------------------------------------------
# Plotly helpers
# --------------------------------------------------------------------------

def _style(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    """Shared chart chrome. The tokens themselves live in ``theme.py``.

    A title sits at the top left, so the legend goes top right. Figures with
    more entries than these two-series plots want ``theme.LEGEND_BELOW`` instead.
    """
    return theme.style_figure(fig, title=title, height=height)


def _measured_trace(f, x, y, name="Measured", hover="") -> go.Scatter:
    return go.Scatter(
        x=x,
        y=y,
        mode="markers",
        name=name,
        marker=dict(
            size=theme.MARKER_SIZE,
            color=MEASURED,
            line=dict(width=theme.MARKER_OUTLINE, color=SURFACE),
        ),
        customdata=f,
        hovertemplate=hover,
    )


def _fitted_trace(f, x, y, name="Fitted", hover="") -> go.Scatter:
    return go.Scatter(
        x=x,
        y=y,
        mode="lines",
        name=name,
        line=dict(width=theme.LINE_WIDTH, color=FITTED),
        customdata=f,
        hovertemplate=hover,
    )


def nyquist(sweep: Sweep, result: FitResult | None = None) -> go.Figure:
    """-Im(Z) vs Re(Z), equal aspect."""
    fig = go.Figure()
    hover = "f = %{customdata:.4g} Hz<br>Z' = %{x:.4g} Ω<br>-Z'' = %{y:.4g} Ω<extra>Measured</extra>"
    fig.add_trace(_measured_trace(sweep.f, sweep.Z.real, -sweep.Z.imag, hover=hover))

    if result is not None and result.success:
        fit_hover = "f = %{customdata:.4g} Hz<br>Z' = %{x:.4g} Ω<br>-Z'' = %{y:.4g} Ω<extra>Fitted</extra>"
        fig.add_trace(
            _fitted_trace(result.f, result.Z_fit.real, -result.Z_fit.imag, hover=fit_hover)
        )

    _style(fig, f"Nyquist — {sweep.sweep_id}")
    fig.update_xaxes(title_text="Z′ (Ω)")
    fig.update_yaxes(title_text="−Z″ (Ω)", scaleanchor="x", scaleratio=1)
    return fig


def bode(sweep: Sweep, result: FitResult | None = None) -> go.Figure:
    """Two stacked panels sharing the frequency axis: |Z| and phase."""
    # Axis titles rather than subplot titles: a subplot title on the upper panel
    # sits exactly where the legend goes and the two overlap.
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09)

    mag_hover = "f = %{x:.4g} Hz<br>|Z| = %{y:.4g} Ω<extra>Measured</extra>"
    fig.add_trace(
        _measured_trace(sweep.f, sweep.f, np.abs(sweep.Z), hover=mag_hover), row=1, col=1
    )
    phase_hover = "f = %{x:.4g} Hz<br>phase = %{y:.3f}°<extra>Measured</extra>"
    fig.add_trace(
        _measured_trace(
            sweep.f, sweep.f, np.degrees(np.angle(sweep.Z)), name="Measured", hover=phase_hover
        ).update(showlegend=False),
        row=2,
        col=1,
    )

    if result is not None and result.success:
        fig.add_trace(
            _fitted_trace(
                result.f,
                result.f,
                np.abs(result.Z_fit),
                hover="f = %{x:.4g} Hz<br>|Z| = %{y:.4g} Ω<extra>Fitted</extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            _fitted_trace(
                result.f,
                result.f,
                np.degrees(np.angle(result.Z_fit)),
                hover="f = %{x:.4g} Hz<br>phase = %{y:.3f}°<extra>Fitted</extra>",
            ).update(showlegend=False),
            row=2,
            col=1,
        )

    _style(fig, f"Bode — {sweep.sweep_id}", height=560)
    fig.update_xaxes(type="log", row=1, col=1)
    fig.update_xaxes(type="log", title_text="Frequency (Hz)", row=2, col=1)
    fig.update_yaxes(type="log", title_text="|Z| (Ω)", row=1, col=1)
    fig.update_yaxes(title_text="Phase (°)", row=2, col=1)
    return fig


def residuals(result: FitResult) -> go.Figure:
    """Relative residuals of the real and imaginary parts against frequency."""
    fig = go.Figure()
    if not result.success:
        return _style(fig, "Residuals — fit did not converge")

    modulus = np.abs(result.Z_measured)
    modulus = np.where(modulus > 0, modulus, np.nan)
    real_residual = 100.0 * (result.Z_measured.real - result.Z_fit.real) / modulus
    imag_residual = 100.0 * (result.Z_measured.imag - result.Z_fit.imag) / modulus

    fig.add_trace(
        go.Scatter(
            x=result.f,
            y=real_residual,
            mode="markers+lines",
            name="Δ Z′",
            marker=dict(
                size=theme.MARKER_SIZE,
                color=MEASURED,
                line=dict(width=theme.MARKER_OUTLINE, color=SURFACE),
            ),
            line=dict(width=theme.LINE_WIDTH, color=MEASURED),
            hovertemplate="f = %{x:.4g} Hz<br>Δ Z′ = %{y:.3f} %<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=result.f,
            y=imag_residual,
            mode="markers+lines",
            name="Δ Z″",
            marker=dict(
                size=theme.MARKER_SIZE,
                color=FITTED,
                line=dict(width=theme.MARKER_OUTLINE, color=SURFACE),
            ),
            line=dict(width=theme.LINE_WIDTH, color=FITTED),
            hovertemplate="f = %{x:.4g} Hz<br>Δ Z″ = %{y:.3f} %<extra></extra>",
        )
    )
    fig.add_hline(y=0, line=dict(color=BASELINE, width=1))

    _style(fig, f"Residuals — {result.sweep_id}", height=360)
    fig.update_xaxes(type="log", title_text="Frequency (Hz)")
    fig.update_yaxes(title_text="Residual (% of |Z|)")
    return fig


def nyquist_small_multiples(
    sweeps: Sequence[Sweep],
    results: dict[str, FitResult] | None = None,
    columns: int = 3,
) -> go.Figure:
    """One Nyquist panel per sweep.

    Small multiples rather than a ten-colour overlay: with this many spectra a
    single set of axes cannot separate them by colour alone, and the sweeps here
    span two orders of magnitude in |Z| so a shared scale would flatten most of
    them into the corner.
    """
    results = results or {}
    n = len(sweeps)
    if n == 0:
        return _style(go.Figure(), "No sweeps selected")

    columns = max(1, min(columns, n))
    rows = math.ceil(n / columns)
    fig = make_subplots(
        rows=rows,
        cols=columns,
        subplot_titles=[s.sweep_id for s in sweeps],
        horizontal_spacing=0.08,
        vertical_spacing=max(0.06, 0.22 / rows),
    )

    for index, sweep in enumerate(sweeps):
        row, col = divmod(index, columns)
        row += 1
        col += 1
        fig.add_trace(
            go.Scatter(
                x=sweep.Z.real,
                y=-sweep.Z.imag,
                mode="markers",
                name="Measured",
                legendgroup="measured",
                showlegend=index == 0,
                marker=dict(
                    size=theme.MARKER_SIZE_SMALL,
                    color=MEASURED,
                    line=dict(width=1, color=SURFACE),
                ),
                customdata=sweep.f,
                hovertemplate=(
                    "f = %{customdata:.4g} Hz<br>Z′ = %{x:.4g} Ω"
                    "<br>−Z″ = %{y:.4g} Ω<extra>Measured</extra>"
                ),
            ),
            row=row,
            col=col,
        )
        result = results.get(sweep.sweep_id)
        if result is not None and result.success:
            fig.add_trace(
                go.Scatter(
                    x=result.Z_fit.real,
                    y=-result.Z_fit.imag,
                    mode="lines",
                    name="Fitted",
                    legendgroup="fitted",
                    showlegend=index == 0,
                    line=dict(width=theme.LINE_WIDTH, color=FITTED),
                    customdata=result.f,
                    hovertemplate=(
                        "f = %{customdata:.4g} Hz<br>Z′ = %{x:.4g} Ω"
                        "<br>−Z″ = %{y:.4g} Ω<extra>Fitted</extra>"
                    ),
                ),
                row=row,
                col=col,
            )
        axis_index = index + 1
        suffix = "" if axis_index == 1 else str(axis_index)
        fig.update_yaxes(scaleanchor=f"x{suffix}", scaleratio=1, row=row, col=col)

    _style(fig, "Nyquist — all selected sweeps", height=max(320, 300 * rows))
    fig.update_xaxes(title_text="Z′ (Ω)", title_font=dict(size=11))
    fig.update_yaxes(title_text="−Z″ (Ω)", title_font=dict(size=11))
    for annotation in fig.layout.annotations:
        annotation.font.update(size=11, color=INK_SECONDARY)
    # The panel titles occupy the top edge, so the legend goes underneath the
    # grid rather than in the usual top-right corner.
    fig.update_layout(
        legend=dict(orientation="h", yanchor="top", y=-0.06, xanchor="center", x=0.5),
        margin=dict(l=70, r=24, t=64, b=76),
    )
    return fig


# --------------------------------------------------------------------------
# Matplotlib export figures (300 dpi PNG)
# --------------------------------------------------------------------------

def _mpl_axes(ax) -> None:
    """Matplotlib counterpart of ``_style``, so the PNG matches the screen."""
    theme.style_mpl_axes(ax)


def mpl_nyquist(sweep: Sweep, result: FitResult | None = None):
    fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=300, facecolor=SURFACE)
    ax.plot(
        sweep.Z.real, -sweep.Z.imag, "o", ms=4.5, mfc=MEASURED, mec=SURFACE,
        mew=0.6, label="Measured", zorder=3,
    )
    if result is not None and result.success:
        ax.plot(result.Z_fit.real, -result.Z_fit.imag, "-", lw=1.8, color=FITTED,
                label="Fitted", zorder=4)
    ax.set_xlabel("Z′ (Ω)")
    ax.set_ylabel("−Z″ (Ω)")
    ax.set_title(f"Nyquist — {sweep.sweep_id}", fontsize=10)
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_SECONDARY)
    _mpl_axes(ax)
    fig.tight_layout()
    return fig


def mpl_bode(sweep: Sweep, result: FitResult | None = None):
    fig, (ax_mag, ax_phase) = plt.subplots(
        2, 1, figsize=(5.6, 5.6), dpi=300, sharex=True, facecolor=SURFACE
    )
    ax_mag.loglog(sweep.f, np.abs(sweep.Z), "o", ms=4.5, mfc=MEASURED, mec=SURFACE,
                  mew=0.6, label="Measured", zorder=3)
    ax_phase.semilogx(sweep.f, np.degrees(np.angle(sweep.Z)), "o", ms=4.5, mfc=MEASURED,
                      mec=SURFACE, mew=0.6, zorder=3)
    if result is not None and result.success:
        ax_mag.loglog(result.f, np.abs(result.Z_fit), "-", lw=1.8, color=FITTED,
                      label="Fitted", zorder=4)
        ax_phase.semilogx(result.f, np.degrees(np.angle(result.Z_fit)), "-", lw=1.8,
                          color=FITTED, zorder=4)
    ax_mag.set_ylabel("|Z| (Ω)")
    ax_mag.set_title(f"Bode — {sweep.sweep_id}", fontsize=10)
    ax_mag.legend(frameon=False, fontsize=9, labelcolor=INK_SECONDARY)
    ax_phase.set_ylabel("Phase (°)")
    ax_phase.set_xlabel("Frequency (Hz)")
    for ax in (ax_mag, ax_phase):
        _mpl_axes(ax)
    fig.tight_layout()
    return fig


def mpl_residuals(result: FitResult):
    fig, ax = plt.subplots(figsize=(5.6, 3.2), dpi=300, facecolor=SURFACE)
    if result.success:
        modulus = np.abs(result.Z_measured)
        modulus = np.where(modulus > 0, modulus, np.nan)
        ax.semilogx(
            result.f, 100.0 * (result.Z_measured.real - result.Z_fit.real) / modulus,
            "o-", ms=4, lw=1.4, color=MEASURED, mec=SURFACE, mew=0.6, label="Δ Z′",
        )
        ax.semilogx(
            result.f, 100.0 * (result.Z_measured.imag - result.Z_fit.imag) / modulus,
            "o-", ms=4, lw=1.4, color=FITTED, mec=SURFACE, mew=0.6, label="Δ Z″",
        )
        ax.axhline(0, color=BASELINE, lw=1)
        ax.legend(frameon=False, fontsize=9, labelcolor=INK_SECONDARY)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Residual (% of |Z|)")
    ax.set_title(f"Residuals — {result.sweep_id}", fontsize=10)
    _mpl_axes(ax)
    fig.tight_layout()
    return fig
