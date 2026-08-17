"""Equivalent-circuit fitting, delegated to ``impedance.py``.

The circuit equations, the default parameter bounds and the weighting scheme
all come straight from ``impedance.py`` rather than being reimplemented here,
which is what keeps this tool consistent with the reference package:

* :class:`impedance.models.circuits.CustomCircuit` builds ``Z(f)`` from the
  circuit string.
* ``CustomCircuit.fit`` calls ``scipy.optimize.curve_fit`` on
  ``hstack([Z.real, Z.imag])`` -- so the real and imaginary parts are fitted
  **simultaneously**, against one shared parameter vector.
* ``weight_by_modulus=True`` passes ``sigma = hstack([|Z|, |Z|])``, the standard
  modulus weighting used when experimental variances are unknown.
* Default bounds come from ``impedance``'s ``set_default_bounds``: 0 to infinity
  for everything, except CPE and La exponents which are capped at 1.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from impedance.models.circuits import CustomCircuit
from impedance.models.circuits.elements import circuit_elements, get_element_from_name
from impedance.models.circuits.fitting import (
    extract_circuit_elements,
    rmse,
    set_default_bounds,
)

from .parsing import Sweep

#: Circuit offered as the default in the UI.  Anything ``impedance.py`` accepts
#: can be typed in instead.
DEFAULT_CIRCUIT = "R0-p(R1,CPE1)"

#: Standard EIS circuits offered in the picker, ordered simplest to most
#: complex within each family, with a short note on when each applies.
#:
#: This is a curated catalog, not an exhaustive one: ``impedance.py`` fixes the
#: set of *elements* (R, C, L, W, Wo, Ws, CPE, La, G, Gs, K, Zarc, TLMQ, T) but
#: composes circuits from arbitrary strings, so the set of valid circuits is
#: infinite. Anything not listed here is still reachable through the UI's
#: "Custom…" option -- including the specialised elements (Gerischer ``G``/``Gs``,
#: transmission line ``TLMQ``, porous electrode ``T``) deliberately left out to
#: keep the list scannable.
CIRCUIT_PRESETS: dict[str, str] = {
    # One time constant
    "R0-p(R1,CPE1)": "One depressed semicircle — the usual starting point.",
    "R0-p(R1,C1)": "One ideal (undepressed) semicircle.",
    "R0-Zarc1": "One depressed semicircle, parameterised as R, τ, α.",
    # Diffusion / Randles
    "R0-p(R1-W1,CPE1)": "Randles with CPE, semi-infinite Warburg.",
    "R0-p(R1-W1,C1)": "Classic Randles, semi-infinite Warburg.",
    "R0-p(R1-Wo1,CPE1)": "Randles with CPE, open (finite-space) Warburg.",
    "R0-p(R1-Wo1,C1)": "Randles, open Warburg (impedance.py's built-in Randles).",
    "R0-p(R1-Ws1,CPE1)": "Randles with CPE, short (finite-length) Warburg.",
    "R0-p(R1,CPE1)-W1": "One semicircle with a series Warburg tail.",
    # Two time constants
    "R0-p(R1,CPE1)-p(R2,CPE2)": "Two depressed semicircles.",
    "R0-p(R1,C1)-p(R2,C2)": "Two ideal semicircles.",
    "R0-p(R1,CPE1)-p(R2-W1,CPE2)": "Two time constants, diffusion in the second.",
    "R0-p(R1-p(R2,CPE2),CPE1)": "Two nested time constants.",
    # With series inductance
    "L0-R0-p(R1,CPE1)": "Series inductor + one depressed semicircle.",
    "L0-R0-p(R1,CPE1)-p(R2,CPE2)": "Series inductor + two time constants.",
    "L0-R0-p(R1-W1,CPE1)": "Series inductor + Randles with CPE.",
    # Simple / blocking
    "R0-CPE1": "Blocking electrode (series R + CPE).",
    "R0-C1": "Series RC.",
}


class CircuitError(ValueError):
    """Raised when a circuit string cannot be interpreted."""


@dataclass
class FitResult:
    """Outcome of fitting one circuit to one sweep."""

    sweep_id: str
    circuit: str
    param_names: list[str]
    param_units: list[str]
    success: bool
    values: np.ndarray = field(default_factory=lambda: np.array([]))
    errors: np.ndarray = field(default_factory=lambda: np.array([]))
    initial_guess: list[float] = field(default_factory=list)
    f: np.ndarray = field(default_factory=lambda: np.array([]))
    Z_measured: np.ndarray = field(default_factory=lambda: np.array([], dtype=complex))
    Z_fit: np.ndarray = field(default_factory=lambda: np.array([], dtype=complex))
    metrics: dict[str, float] = field(default_factory=dict)
    message: str = ""

    @property
    def n_points(self) -> int:
        return int(self.f.size)

    def parameter_rows(self) -> list[dict[str, Any]]:
        """Rows for the parameter table / ``parameters.csv``."""
        rows = []
        for i, name in enumerate(self.param_names):
            value = float(self.values[i]) if self.values.size > i else float("nan")
            error = float(self.errors[i]) if self.errors.size > i else float("nan")
            rows.append(
                {
                    "Sweep": self.sweep_id,
                    "Circuit": self.circuit,
                    "Parameter": name,
                    "Value": value,
                    "Std. error (1σ)": error,
                    "Rel. error (%)": (
                        100.0 * error / abs(value)
                        if np.isfinite(error) and value not in (0.0,) and np.isfinite(value)
                        else float("nan")
                    ),
                    "Unit": self.param_units[i] if i < len(self.param_units) else "",
                    "Initial guess": (
                        self.initial_guess[i] if i < len(self.initial_guess) else float("nan")
                    ),
                }
            )
        return rows

    def metric_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "Sweep": self.sweep_id,
            "Circuit": self.circuit,
            "Success": self.success,
            "Points": self.n_points,
        }
        row.update({k: float(v) for k, v in self.metrics.items()})
        if self.message:
            row["Message"] = self.message
        return row


# --------------------------------------------------------------------------
# Circuit introspection
# --------------------------------------------------------------------------

def circuit_parameters(circuit: str) -> tuple[list[str], list[str]]:
    """Return the parameter names and units for a circuit string.

    Uses ``impedance.py``'s own naming, so ``R0-p(R1,CPE1)`` yields
    ``['R0', 'R1', 'CPE1_0', 'CPE1_1']`` with units
    ``['Ohm', 'Ohm', 'Ohm^-1 sec^a', '']``.
    """
    circuit = (circuit or "").strip()
    if not circuit:
        raise CircuitError("Enter a circuit string, e.g. R0-p(R1,CPE1).")
    try:
        elements = extract_circuit_elements(circuit)
        if not elements:
            raise CircuitError(f"No circuit elements found in '{circuit}'.")
        names: list[str] = []
        units: list[str] = []
        for element in elements:
            base = get_element_from_name(element)
            if base not in circuit_elements:
                raise CircuitError(
                    f"Unknown element '{base}' in '{circuit}'. Available elements: "
                    + ", ".join(sorted(k for k in circuit_elements if k not in ("s", "p")))
                )
            definition = circuit_elements[base]
            n_params = definition.num_params
            if n_params > 1:
                names.extend(f"{element}_{i}" for i in range(n_params))
                units.extend(definition.units)
            else:
                names.append(element)
                units.extend(definition.units)
        # Round-trip through CustomCircuit so malformed nesting is caught too.
        probe = CustomCircuit(circuit=circuit, initial_guess=[1.0] * len(names))
        probe_names, probe_units = probe.get_param_names()
        return list(probe_names), list(probe_units)
    except CircuitError:
        raise
    except Exception as exc:
        raise CircuitError(f"Invalid circuit string '{circuit}': {exc}") from exc


def default_bounds(circuit: str) -> tuple[list[float], list[float]]:
    """``impedance.py``'s default bounds (0..inf, CPE/La exponent <= 1)."""
    lower, upper = set_default_bounds(circuit)
    return list(map(float, lower)), list(map(float, upper))


# --------------------------------------------------------------------------
# Initial guesses
# --------------------------------------------------------------------------

def estimate_initial_guess(sweep: Sweep, circuit: str) -> list[float]:
    """Heuristic starting values derived from the shape of the spectrum.

    These are deliberately simple and always editable in the UI; their job is
    to put ``curve_fit`` in the right basin, not to be accurate.
    """
    names, _units = circuit_parameters(circuit)

    f = np.asarray(sweep.f, dtype=float)
    Z = np.asarray(sweep.Z, dtype=complex)
    order = np.argsort(f)  # ascending frequency
    f_sorted, Z_sorted = f[order], Z[order]

    r_high = float(np.real(Z_sorted[-1]))  # series resistance at highest f
    r_low = float(np.real(Z_sorted[0]))  # total resistance at lowest f
    r_series = max(abs(r_high), 1e-9)
    r_polar = max(abs(r_low - r_high), r_series * 1e-3, 1e-9)

    # Characteristic frequency: peak of -Im(Z), i.e. the top of the semicircle.
    minus_imag = -np.imag(Z_sorted)
    peak_index = int(np.argmax(minus_imag))
    f_peak = float(f_sorted[peak_index]) if minus_imag[peak_index] > 0 else float(np.median(f_sorted))
    f_peak = max(f_peak, 1e-12)
    omega_peak = 2.0 * np.pi * f_peak

    capacitance = 1.0 / (r_polar * omega_peak)  # from omega_peak = 1/(RC)
    # Warburg coefficient from the low-frequency 45-degree tail.
    warburg_sigma = max(abs(float(np.imag(Z_sorted[0]))) * np.sqrt(omega_peak), 1e-6)
    # Inductance from any high-frequency inductive (positive Im) tail.
    inductance = max(abs(float(np.imag(Z_sorted[-1]))) / (2.0 * np.pi * f_sorted[-1]), 1e-9)

    # A circuit with several parallel branches needs them to start *different*
    # from each other. Giving every branch the same R and C makes the branches
    # identical, which is a flat, degenerate starting point that curve_fit
    # struggles to break out of. So share the polarisation resistance between
    # the non-series resistors, and fan the capacitances out over decades so
    # the time constants tau = RC start well separated.
    elements = [name.split("_")[0] for name in names]  # 'CPE1_0' -> 'CPE1'
    bases = [get_element_from_name(element) for element in elements]
    n_polar_resistors = max(bases.count("R") - 1, 1)
    # Count capacitive *elements*, not parameter slots: a CPE contributes two
    # names (Q and alpha) but is one branch.
    n_capacitive = max(
        len({e for e, b in zip(elements, bases) if b in ("C", "CPE")}), 1
    )

    r_branch = r_polar / n_polar_resistors

    def _spread(index: int) -> float:
        """Fan the k-th capacitance out by one decade per branch, centred."""
        return 10.0 ** (index - (n_capacitive - 1) / 2.0)

    resistor_index = 0
    capacitive_index = 0
    guess: list[float] = []
    for name, base in zip(names, bases):
        sub = int(name.split("_")[1]) if "_" in name else 0

        if base == "R":
            value = r_series if resistor_index == 0 else r_branch
            resistor_index += 1
        elif base == "C":
            value = capacitance * _spread(capacitive_index)
            capacitive_index += 1
        elif base == "CPE":
            if sub == 0:
                value = capacitance * _spread(capacitive_index)
            else:
                value = 0.85
                capacitive_index += 1
        elif base == "L":
            value = inductance
        elif base == "La":
            value = inductance if sub == 0 else 0.9
        elif base == "W":
            value = warburg_sigma
        elif base in ("Wo", "Ws", "G", "K"):
            value = r_polar if sub == 0 else 1.0 / omega_peak
        elif base == "Gs":
            value = (r_polar, 1.0 / omega_peak, 0.5)[min(sub, 2)]
        elif base == "Zarc":
            value = (r_polar, 1.0 / omega_peak, 0.85)[min(sub, 2)]
        else:
            value = 1.0
        guess.append(float(value))
    return guess


# --------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------

def _metrics(Z_measured: np.ndarray, Z_fit: np.ndarray, n_params: int) -> dict[str, float]:
    measured = np.hstack([Z_measured.real, Z_measured.imag])
    fitted = np.hstack([Z_fit.real, Z_fit.imag])
    residual = measured - fitted

    modulus = np.abs(Z_measured)
    modulus = np.where(modulus > 0, modulus, np.nan)
    weighted = np.hstack([residual[: Z_measured.size] / modulus,
                          residual[Z_measured.size:] / modulus])

    n_obs = residual.size
    dof = max(n_obs - n_params, 1)
    chi_squared = float(np.nansum(weighted ** 2))

    return {
        "RMSE": float(rmse(fitted, measured)),
        "Chi-squared": chi_squared,
        "Reduced chi-squared": chi_squared / dof,
        "Max |residual| (Ohm)": float(np.max(np.abs(residual))),
        "Mean |Z| rel. residual (%)": float(100.0 * np.nanmean(np.abs(weighted))),
    }


def fit_sweep(
    sweep: Sweep,
    circuit: str,
    initial_guess: Sequence[float],
    bounds: tuple[Sequence[float], Sequence[float]] | None = None,
    weight_by_modulus: bool = True,
    f_range: tuple[float, float] | None = None,
    global_opt: bool = False,
) -> FitResult:
    """Fit one circuit to one sweep. Never raises -- failures are reported."""
    names, units = circuit_parameters(circuit)
    guess = [float(v) for v in initial_guess]

    base = FitResult(
        sweep_id=sweep.sweep_id,
        circuit=circuit,
        param_names=names,
        param_units=units,
        success=False,
        initial_guess=guess,
    )

    if len(guess) != len(names):
        base.message = (
            f"Expected {len(names)} initial guesses for {circuit} "
            f"({', '.join(names)}), got {len(guess)}."
        )
        return base

    f = np.asarray(sweep.f, dtype=float)
    Z = np.asarray(sweep.Z, dtype=complex)
    if f_range is not None:
        low, high = min(f_range), max(f_range)
        mask = (f >= low) & (f <= high)
        f, Z = f[mask], Z[mask]

    base.f, base.Z_measured = f, Z
    if f.size < len(names):
        base.message = (
            f"Only {f.size} points in the selected frequency range for "
            f"{len(names)} free parameters."
        )
        return base

    circuit_model = CustomCircuit(circuit=circuit, initial_guess=guess)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            circuit_model.fit(
                f,
                Z,
                bounds=bounds,
                weight_by_modulus=weight_by_modulus,
                global_opt=global_opt,
            )
            Z_fit = circuit_model.predict(f)
    except Exception as exc:
        base.message = f"Fit did not converge: {exc}"
        return base

    values = np.asarray(circuit_model.parameters_, dtype=float)
    errors = np.asarray(
        circuit_model.conf_ if circuit_model.conf_ is not None else np.full(values.shape, np.nan),
        dtype=float,
    )

    base.success = True
    base.values = values
    base.errors = errors
    base.Z_fit = np.asarray(Z_fit, dtype=complex)
    base.metrics = _metrics(Z, base.Z_fit, len(names))
    if not np.all(np.isfinite(errors)):
        base.message = (
            "Fit converged but the covariance matrix is not finite -- treat the "
            "reported standard errors with caution (often means a parameter is "
            "unconstrained by the data)."
        )
    return base


def fit_all(
    sweeps: Sequence[Sweep],
    circuit: str,
    initial_guesses: dict[str, Sequence[float]],
    bounds: tuple[Sequence[float], Sequence[float]] | None = None,
    weight_by_modulus: bool = True,
    f_range: tuple[float, float] | None = None,
    global_opt: bool = False,
    progress=None,
) -> list[FitResult]:
    """Fit the same circuit to every sweep (requirement: one circuit for all)."""
    results: list[FitResult] = []
    for index, sweep in enumerate(sweeps):
        guess = initial_guesses.get(sweep.sweep_id) or estimate_initial_guess(sweep, circuit)
        results.append(
            fit_sweep(
                sweep,
                circuit,
                guess,
                bounds=bounds,
                weight_by_modulus=weight_by_modulus,
                f_range=f_range,
                global_opt=global_opt,
            )
        )
        if progress is not None:
            progress((index + 1) / len(sweeps), sweep.sweep_id)
    return results
