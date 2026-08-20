from __future__ import annotations

import io
import re
import zipfile
from datetime import datetime, timezone
from typing import Sequence

import numpy as np
import pandas as pd

from . import plots
from .capacitance import all_capacitance_rows
from .fitting import FitResult
from .parsing import Sweep

# Section 7a
_README = """\
EIS fitting results
===================
Generated {timestamp}
Circuit fitted: {circuit}

Sign convention
---------------
Impedance is Z = Z' + jZ''. BioLogic files store -Im(Z) (positive for a
capacitive response); it was negated on import, so the Z'' columns here are the
true imaginary part (negative for a capacitive response). Nyquist figures plot
-Z'' on the vertical axis, as is conventional.

Rows with a zero, negative or non-finite frequency were discarded before
fitting, as were rows with a non-finite impedance.

Fitting
-------
Fits were performed with impedance.py: scipy.optimize.curve_fit against
hstack([Z.real, Z.imag]), so the real and imaginary parts are fitted
simultaneously with one shared parameter vector.
Weighting: {weighting}
Bounds: {bounds}

Files
-----
parameters.csv   fitted parameters, 1-sigma standard errors and units
metrics.csv      goodness-of-fit statistics per sweep
pointwise.csv    measured vs fitted impedance at every frequency
figures/         Nyquist, Bode and residual plots (PNG, 300 dpi)

Column notes for pointwise.csv
------------------------------
Z_re_meas, Z_im_meas   measured real / imaginary impedance (Ohm)
Z_re_fit,  Z_im_fit    fitted real / imaginary impedance (Ohm)
res_re, res_im         measured - fitted (Ohm)
res_re_pct, res_im_pct residual as a percentage of |Z_measured|
"""


# Section 7b
def _safe_name(text: str) -> str:
    cleaned = re.sub(r"[^\w.\-]+", "_", str(text)).strip("_")
    return cleaned[:120] or "sweep"


# Section 7c
def parameters_frame(results: Sequence[FitResult]) -> pd.DataFrame:
    rows = [row for result in results for row in result.parameter_rows()]
    return pd.DataFrame(rows)


# Section 7d
def capacitance_frame(results: Sequence[FitResult]) -> pd.DataFrame:
    rows = all_capacitance_rows(results)
    if not rows:
        return pd.DataFrame(
            columns=[
                "Sweep", "Element", "Paired R", "Q (Ohm^-1 s^alpha)",
                "alpha", "R (Ohm)", "C (F)", "Note",
            ]
        )
    return pd.DataFrame(rows)


# Section 7e
def metrics_frame(results: Sequence[FitResult]) -> pd.DataFrame:
    return pd.DataFrame([result.metric_row() for result in results])


# Section 7f
def pointwise_frame(
    sweeps: Sequence[Sweep], results: dict[str, FitResult]
) -> pd.DataFrame:
    frames = []
    for sweep in sweeps:
        result = results.get(sweep.sweep_id)
        if result is not None and result.success:
            f = result.f
            measured = result.Z_measured
            fitted = result.Z_fit
        else:
            f = sweep.f
            measured = sweep.Z
            fitted = np.full(measured.shape, np.nan + 1j * np.nan)

        modulus = np.abs(measured)
        modulus = np.where(modulus > 0, modulus, np.nan)
        frames.append(
            pd.DataFrame(
                {
                    "Sweep": sweep.sweep_id,
                    "File": sweep.source_file,
                    "freq_Hz": f,
                    "Z_re_meas": measured.real,
                    "Z_im_meas": measured.imag,
                    "Z_re_fit": fitted.real,
                    "Z_im_fit": fitted.imag,
                    "res_re": measured.real - fitted.real,
                    "res_im": measured.imag - fitted.imag,
                    "res_re_pct": 100.0 * (measured.real - fitted.real) / modulus,
                    "res_im_pct": 100.0 * (measured.imag - fitted.imag) / modulus,
                }
            )
        )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# Section 7g
def sweeps_frame(sweeps: Sequence[Sweep]) -> pd.DataFrame:
    return pd.DataFrame([sweep.summary_row() for sweep in sweeps])


# Section 7h
def _figure_bytes(figure) -> bytes:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=300, facecolor=figure.get_facecolor())
    return buffer.getvalue()


# Section 7i
def build_zip(
    sweeps: Sequence[Sweep],
    results: dict[str, FitResult],
    circuit: str,
    weighting: str = "modulus (|Z|)",
    bounds: str = "impedance.py defaults (0 to inf; CPE/La exponent <= 1)",
    include_figures: bool = True,
) -> bytes:

    import matplotlib.pyplot as plt

    result_list = [results[s.sweep_id] for s in sweeps if s.sweep_id in results]
    buffer = io.BytesIO()

    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "README.txt",
            _README.format(
                timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                circuit=circuit,
                weighting=weighting,
                bounds=bounds,
            ),
        )
        archive.writestr("sweeps.csv", sweeps_frame(sweeps).to_csv(index=False))
        capacitance = capacitance_frame(result_list)
        if not capacitance.empty:
            archive.writestr("capacitance.csv", capacitance.to_csv(index=False))
        if result_list:
            archive.writestr(
                "parameters.csv", parameters_frame(result_list).to_csv(index=False)
            )
            archive.writestr(
                "metrics.csv", metrics_frame(result_list).to_csv(index=False)
            )
        archive.writestr(
            "pointwise.csv", pointwise_frame(sweeps, results).to_csv(index=False)
        )

        if include_figures:
            for sweep in sweeps:
                result = results.get(sweep.sweep_id)
                stem = _safe_name(sweep.sweep_id)
                figures = {
                    f"figures/{stem}_nyquist.png": plots.mpl_nyquist(sweep, result),
                    f"figures/{stem}_bode.png": plots.mpl_bode(sweep, result),
                }
                if result is not None and result.success:
                    figures[f"figures/{stem}_residuals.png"] = plots.mpl_residuals(result)
                for path, figure in figures.items():
                    archive.writestr(path, _figure_bytes(figure))
                    plt.close(figure)

    return buffer.getvalue()
