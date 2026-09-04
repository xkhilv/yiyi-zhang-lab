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
from eis.parsing import Sweep, drift_tail_indices, load_any, stable_point_indices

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

    assert guess[0] == pytest.approx(TRUE_VALUES[0], rel=0.05)
    assert guess[1] == pytest.approx(TRUE_VALUES[1], rel=0.2)

    result = fit_sweep(sweep, CIRCUIT, guess)
    assert result.success
    assert np.allclose(result.values, TRUE_VALUES, rtol=1e-3)


def test_real_and_imaginary_are_fitted_simultaneously():
    sweep = make_sweep(synthetic_Z())
    result = fit_sweep(sweep, CIRCUIT, [5.0, 50.0, 5e-6, 0.7])

    assert np.allclose(result.Z_fit.real, sweep.Z.real, rtol=1e-4)
    assert np.allclose(result.Z_fit.imag, sweep.Z.imag, rtol=1e-4)


def test_capacitive_response_has_negative_imaginary_part():
    Z = synthetic_Z()

    assert np.all(Z.imag <= 0)


def test_sign_convention_survives_csv_round_trip(tmp_path):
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
            "0,0,0",
            "0,0,0",
            "-5,1,1",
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
    result = fit_sweep(sweep, CIRCUIT, [1.0, 1.0])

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
    Z = synthetic_Z(circuit, values)
    sweep = make_sweep(Z)

    names, units = circuit_parameters(circuit)
    assert len(names) == len(values) == len(units)

    result = fit_sweep(sweep, circuit, values)
    assert result.success, result.message
    assert np.allclose(result.values, values, rtol=1e-3), dict(
        zip(names, result.values)
    )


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
    reference = make_sweep(synthetic_Z())
    true_values = estimate_initial_guess(reference, circuit)

    Z = synthetic_Z(circuit, true_values)
    assert np.all(np.isfinite(Z)), f"{circuit} produced non-finite impedance"

    sweep = make_sweep(Z)

    exact = fit_sweep(sweep, circuit, true_values)
    assert exact.success, f"{circuit}: {exact.message}"
    assert (np.abs(exact.Z_fit - Z) / np.abs(Z)).max() < 1e-6, circuit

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
    assert next(iter(CIRCUIT_PRESETS)) == CIRCUIT
    assert all(CIRCUIT_PRESETS.values()), "every catalog entry needs a description"


def _arc_with_drift_tail(n_drift: int = 8):
    """A clean R0-p(R1,CPE1) arc whose last decade collapses back to the origin.

    This is what both PEIS_05 and PEIS_06 do: the cell changes during the sweep,
    so the lowest-frequency points walk back down towards Re Z = R0 instead of
    settling at R0 + R1.
    """
    Z = synthetic_Z().copy()
    tail = np.linspace(1.0, 0.02, n_drift)
    Z[-n_drift:] = TRUE_VALUES[0] + tail * (Z[-n_drift:] - TRUE_VALUES[0])
    return make_sweep(Z)


def test_clean_arc_has_no_drift_tail():
    assert drift_tail_indices(make_sweep(synthetic_Z())) == []
    assert stable_point_indices(make_sweep(synthetic_Z())) is None


def test_rising_low_frequency_tail_is_not_mistaken_for_drift():
    """A Warburg tail also has no Re Z maximum inside the sweep -- keep it."""
    circuit = "R0-p(R1,CPE1)-W1"
    sweep = make_sweep(synthetic_Z(circuit, [10.0, 100.0, 1e-5, 0.85, 50.0]))

    assert drift_tail_indices(sweep) == []


def test_drift_tail_is_detected_and_only_the_tail_is_dropped():
    sweep = _arc_with_drift_tail(n_drift=8)
    drifted = drift_tail_indices(sweep)

    assert drifted, "the collapsing tail should be flagged"
    assert max(drifted) == sweep.n_points - 1, "the tail is at the low-frequency end"
    assert len(drifted) <= 12, "only the tail, not a chunk of the arc"
    assert set(stable_point_indices(sweep)) == set(range(sweep.n_points)) - set(drifted)


def test_initial_guess_reads_polarisation_resistance_past_a_drift_tail():
    """The bug: R_p came from the lowest-frequency point, which the drift ruins."""
    guess = estimate_initial_guess(_arc_with_drift_tail(), CIRCUIT)

    assert guess[1] == pytest.approx(TRUE_VALUES[1], rel=0.2)


def test_drift_tail_wrecks_the_fit_and_dropping_it_recovers_the_parameters():
    sweep = _arc_with_drift_tail()
    guess = estimate_initial_guess(sweep, CIRCUIT)

    spoiled = fit_sweep(sweep, CIRCUIT, guess)
    healthy = fit_sweep(sweep, CIRCUIT, guess, include=stable_point_indices(sweep))

    assert healthy.success, healthy.message
    assert np.allclose(healthy.values, TRUE_VALUES, rtol=0.05), dict(
        zip(healthy.param_names, healthy.values)
    )
    assert healthy.metrics["Arc coverage (%)"] > 90
    assert not healthy.message

    assert spoiled.metrics["Arc coverage (%)"] < healthy.metrics["Arc coverage (%)"]


def test_a_fit_that_covers_only_part_of_the_arc_says_so():
    """A converged-but-partial fit must not be reported as a clean success."""
    sweep = _arc_with_drift_tail()
    result = fit_sweep(sweep, CIRCUIT, estimate_initial_guess(sweep, CIRCUIT))

    assert result.success
    assert "Arc coverage (%)" in result.metrics
    if result.metrics["Arc coverage (%)"] < 75:
        assert result.message, "a partial fit has to carry a warning"


def test_a_parameter_parked_on_a_bound_is_reported():
    """A CPE exponent driven to zero collapses Z_fit to a point: no line is drawn."""
    sweep = make_sweep(synthetic_Z())
    lower, upper = default_bounds(CIRCUIT)
    pinned = (lower, [upper[0], upper[1], upper[2], 1e-12])

    result = fit_sweep(sweep, CIRCUIT, [10.0, 100.0, 1e-5, 1e-13], bounds=pinned)

    assert result.success
    assert "bound" in result.message.lower(), result.message
