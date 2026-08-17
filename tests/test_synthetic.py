"""Validation against synthetic data whose true circuit parameters are known.

This is the primary correctness check: if the pipeline can recover parameters
it generated itself, the equations, the weighting and the sign handling all
line up.  Only after that do the tests touch real files.
"""

from __future__ import annotations

import numpy as np
import pytest
from impedance.models.circuits import CustomCircuit

from eis.export import parameters_frame, pointwise_frame
from eis.fitting import (
    CIRCUIT_PRESETS,
    CircuitError,
    circuit_parameters,
    default_bounds,
    estimate_initial_guess,
    fit_sweep,
)
from eis.parsing import Sweep, load_any

CIRCUIT = "R0-p(R1,CPE1)"
TRUE_VALUES = [10.0, 100.0, 1e-5, 0.85]
FREQUENCIES = np.logspace(np.log10(2e5), -2, 45)


def synthetic_Z(circuit: str = CIRCUIT, values=None, f=FREQUENCIES) -> np.ndarray:
    model = CustomCircuit(circuit=circuit, initial_guess=values or TRUE_VALUES)
    return model.predict(f, use_initial=True)


def make_sweep(Z: np.ndarray, f=FREQUENCIES, sweep_id="synthetic") -> Sweep:
    return Sweep(sweep_id=sweep_id, source_file="synthetic", f=np.asarray(f), Z=Z)


def test_circuit_parameters_names_and_units():
    names, units = circuit_parameters(CIRCUIT)
    assert names == ["R0", "R1", "CPE1_0", "CPE1_1"]
    assert units == ["Ohm", "Ohm", "Ohm^-1 sec^a", ""]


def test_default_bounds_match_impedance_py():
    lower, upper = default_bounds(CIRCUIT)
    assert lower == [0.0, 0.0, 0.0, 0.0]
    # CPE exponent is the only capped parameter.
    assert upper[:3] == [np.inf, np.inf, np.inf]
    assert upper[3] == 1.0


def test_invalid_circuit_raises():
    with pytest.raises(CircuitError):
        circuit_parameters("R0-p(R1,NOPE1)")
    with pytest.raises(CircuitError):
        circuit_parameters("")


def test_recovers_known_parameters_without_noise():
    sweep = make_sweep(synthetic_Z())
    result = fit_sweep(sweep, CIRCUIT, [5.0, 50.0, 5e-6, 0.7])

    assert result.success, result.message
    recovered = np.asarray(result.values)
    relative_error = np.abs(recovered - TRUE_VALUES) / np.abs(TRUE_VALUES)
    assert np.all(relative_error < 1e-3), dict(zip(result.param_names, recovered))
    assert result.metrics["RMSE"] < 1e-6


def test_recovers_known_parameters_with_one_percent_noise():
    rng = np.random.default_rng(20260811)
    Z = synthetic_Z()
    noise = 0.01 * np.abs(Z) * (rng.normal(size=Z.size) + 1j * rng.normal(size=Z.size))
    sweep = make_sweep(Z + noise)

    result = fit_sweep(sweep, CIRCUIT, estimate_initial_guess(sweep, CIRCUIT))

    assert result.success, result.message
    recovered = np.asarray(result.values)
    relative_error = np.abs(recovered - TRUE_VALUES) / np.abs(TRUE_VALUES)
    assert np.all(relative_error < 0.05), dict(zip(result.param_names, recovered))
    assert np.all(np.isfinite(result.errors))


def test_auto_initial_guess_is_close_enough_to_converge():
    sweep = make_sweep(synthetic_Z())
    guess = estimate_initial_guess(sweep, CIRCUIT)

    assert len(guess) == 4
    # R0 is read off the high-frequency intercept, R1 off the low-frequency span.
    assert guess[0] == pytest.approx(TRUE_VALUES[0], rel=0.05)
    assert guess[1] == pytest.approx(TRUE_VALUES[1], rel=0.2)

    result = fit_sweep(sweep, CIRCUIT, guess)
    assert result.success
    assert np.allclose(result.values, TRUE_VALUES, rtol=1e-3)


def test_real_and_imaginary_are_fitted_simultaneously():
    """A fit to Z' alone would miss the CPE exponent; both parts must constrain it."""
    sweep = make_sweep(synthetic_Z())
    result = fit_sweep(sweep, CIRCUIT, [5.0, 50.0, 5e-6, 0.7])

    assert np.allclose(result.Z_fit.real, sweep.Z.real, rtol=1e-4)
    assert np.allclose(result.Z_fit.imag, sweep.Z.imag, rtol=1e-4)


def test_capacitive_response_has_negative_imaginary_part():
    Z = synthetic_Z()
    # A purely capacitive/resistive circuit must never produce Z'' > 0.
    assert np.all(Z.imag <= 0)


def test_sign_convention_survives_csv_round_trip(tmp_path):
    """A CSV storing -Im(Z) must come back with the original Z''."""
    Z = synthetic_Z()
    csv_path = tmp_path / "spectrum.csv"
    csv_path.write_text(
        "freq/Hz,Re(Z)/Ohm,-Im(Z)/Ohm\n"
        + "\n".join(
            f"{f:.17g},{z.real:.17g},{-z.imag:.17g}" for f, z in zip(FREQUENCIES, Z)
        )
    )

    (sweep,) = load_any("spectrum.csv", csv_path.read_bytes())

    assert np.allclose(sweep.f, FREQUENCIES)
    assert np.allclose(sweep.Z.real, Z.real)
    assert np.allclose(sweep.Z.imag, Z.imag)
    assert np.all(sweep.Z.imag <= 0)


def test_csv_with_plain_imaginary_column_is_not_negated():
    """A file storing Im(Z) directly must not be flipped."""
    Z = synthetic_Z()
    body = "freq/Hz,Z',Z''\n" + "\n".join(
        f"{f:.17g},{z.real:.17g},{z.imag:.17g}" for f, z in zip(FREQUENCIES, Z)
    )

    (sweep,) = load_any("spectrum.csv", body.encode())

    assert np.allclose(sweep.Z.imag, Z.imag)


def test_zero_and_invalid_frequency_rows_are_dropped():
    body = "\n".join(
        [
            "freq/Hz,Re(Z)/Ohm,-Im(Z)/Ohm",
            "0,0,0",  # padding row
            "0,0,0",
            "-5,1,1",  # negative frequency
            "1000,10.5,2.5",
            "100,12.0,5.0",
            "10,20.0,9.0",
            "1,30.0,4.0",
            "0.1,35.0,1.0",
        ]
    )

    (sweep,) = load_any("padded.csv", body.encode())

    assert sweep.n_points == 5
    assert np.all(sweep.f > 0)
    assert sweep.metadata["rows_dropped"] == 3


def test_fit_failure_is_reported_not_raised():
    sweep = make_sweep(synthetic_Z())
    result = fit_sweep(sweep, CIRCUIT, [1.0, 1.0])  # wrong number of guesses

    assert result.success is False
    assert "Expected 4 initial guesses" in result.message


def test_frequency_crop_limits_the_fitted_points():
    sweep = make_sweep(synthetic_Z())
    result = fit_sweep(sweep, CIRCUIT, TRUE_VALUES, f_range=(1.0, 1e5))

    assert result.success
    assert result.n_points < sweep.n_points
    assert result.f.min() >= 1.0
    assert result.f.max() <= 1e5


def test_export_frames_are_consistent_with_the_fit():
    sweep = make_sweep(synthetic_Z())
    result = fit_sweep(sweep, CIRCUIT, [5.0, 50.0, 5e-6, 0.7])

    params = parameters_frame([result])
    assert list(params["Parameter"]) == ["R0", "R1", "CPE1_0", "CPE1_1"]
    assert list(params["Unit"]) == ["Ohm", "Ohm", "Ohm^-1 sec^a", ""]
    assert np.allclose(params["Value"], TRUE_VALUES, rtol=1e-3)

    points = pointwise_frame([sweep], {sweep.sweep_id: result})
    assert len(points) == sweep.n_points
    # Exported imaginary parts keep the true sign, and residuals are tiny.
    assert np.all(points["Z_im_meas"] <= 0)
    assert np.abs(points["res_re"]).max() < 1e-4
    assert np.abs(points["res_im"]).max() < 1e-4


@pytest.mark.parametrize(
    "circuit,values",
    [
        ("R0-p(R1,CPE1)", [10.0, 100.0, 1e-5, 0.85]),
        ("R0-p(R1-W1,CPE1)", [10.0, 100.0, 30.0, 1e-5, 0.9]),
        ("L0-R0-p(R1,CPE1)", [1e-6, 10.0, 100.0, 1e-5, 0.85]),
        ("R0-p(R1,CPE1)-p(R2,CPE2)", [5.0, 50.0, 1e-6, 0.9, 200.0, 1e-4, 0.8]),
    ],
)
def test_every_offered_preset_round_trips(circuit, values):
    """Each preset must generate and then recover its own parameters."""
    Z = synthetic_Z(circuit, values)
    sweep = make_sweep(Z)

    names, units = circuit_parameters(circuit)
    assert len(names) == len(values) == len(units)

    result = fit_sweep(sweep, circuit, values)
    assert result.success, result.message
    assert np.allclose(result.values, values, rtol=1e-3), dict(
        zip(names, result.values)
    )


# --------------------------------------------------------------------------
# The offered catalog. Driven by CIRCUIT_PRESETS itself so the dropdown can
# never drift away from what actually parses and fits.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("circuit", list(CIRCUIT_PRESETS))
def test_catalog_entries_parse(circuit):
    names, units = circuit_parameters(circuit)

    assert names, circuit
    assert len(names) == len(units)
    assert len(set(names)) == len(names), f"duplicate parameter names in {circuit}"

    lower, upper = default_bounds(circuit)
    assert len(lower) == len(upper) == len(names)
    assert all(low < high for low, high in zip(lower, upper))


@pytest.mark.parametrize("circuit", list(CIRCUIT_PRESETS))
def test_catalog_entries_fit_their_own_response(circuit):
    """Each catalog circuit must recover the spectrum it generated.

    The assertion is on the fitted *impedance*, not on the parameters: Wo and
    Ws carry an R/tau pair that can trade off against the rest of the circuit,
    so exact parameter recovery is not a fair invariant across the whole list.
    """
    # A plausible parameter vector for this circuit, taken from the same
    # heuristic the app uses.
    reference = make_sweep(synthetic_Z())
    true_values = estimate_initial_guess(reference, circuit)

    Z = synthetic_Z(circuit, true_values)
    assert np.all(np.isfinite(Z)), f"{circuit} produced non-finite impedance"

    sweep = make_sweep(Z)

    # From the exact parameters, every circuit must reproduce itself.
    exact = fit_sweep(sweep, circuit, true_values)
    assert exact.success, f"{circuit}: {exact.message}"
    assert (np.abs(exact.Z_fit - Z) / np.abs(Z)).max() < 1e-6, circuit

    # And from a start 20% off, standing in for a user's rough guess. The
    # perturbation is clipped into the default bounds because CPE and La
    # exponents are capped at 1, so a blind multiply would start out of range.
    #
    # 20% is deliberate rather than arbitrary: the nested circuit
    # R0-p(R1-p(R2,CPE2),CPE1) converges exactly from +-20% and from +100%, but
    # settles in a local minimum at exactly +40%. That sensitivity is real for
    # nested and multi-time-constant circuits -- it is what the app's
    # basinhopping option exists for -- not something the fitting code can fix.
    lower, upper = default_bounds(circuit)
    start = [
        float(
            np.clip(
                value * 1.2,
                low + 1e-12,
                high * (1 - 1e-9) if np.isfinite(high) else np.inf,
            )
        )
        for value, low, high in zip(true_values, lower, upper)
    ]
    result = fit_sweep(sweep, circuit, start)

    assert result.success, f"{circuit}: {result.message}"
    relative = np.abs(result.Z_fit - Z) / np.abs(Z)
    assert relative.max() < 0.01, (
        f"{circuit}: worst point off by {100 * relative.max():.2f}% of |Z|"
    )


def test_catalog_is_ordered_with_the_default_first():
    """The default must be the first entry so it lands at the top of the list."""
    assert next(iter(CIRCUIT_PRESETS)) == CIRCUIT
    assert all(CIRCUIT_PRESETS.values()), "every catalog entry needs a description"
