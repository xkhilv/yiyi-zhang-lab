from __future__ import annotations

import numpy as np
import pytest

from eis.capacitance import (
    capacitance_rows,
    cpe_resistor_pairs,
    parse_circuit,
    pseudo_capacitance,
)
from eis.fitting import CIRCUIT_PRESETS, fit_sweep
from eis.parsing import Sweep

FREQUENCIES = np.logspace(np.log10(2e5), -2, 45)


def make_sweep(Z, sweep_id="synthetic"):
    return Sweep(sweep_id=sweep_id, source_file="synthetic.csv", f=FREQUENCIES, Z=Z)


def synthetic(circuit, values):
    from impedance.models.circuits import CustomCircuit

    return CustomCircuit(circuit=circuit, initial_guess=values).predict(FREQUENCIES)


@pytest.mark.parametrize(
    "circuit, expected",
    [
        ("R0-p(R1,CPE1)", {"CPE1": "R1"}),
        ("R0-p(R1,CPE1)-p(R2,CPE2)", {"CPE1": "R1", "CPE2": "R2"}),
        ("R0-p(R1-W1,CPE1)", {"CPE1": "R1"}),
        ("L0-R0-p(R1,CPE1)-p(R2,CPE2)", {"CPE1": "R1", "CPE2": "R2"}),
        ("R0-p(R1,CPE1)-p(R2-W1,CPE2)", {"CPE1": "R1", "CPE2": "R2"}),
    ],
)
def test_pairing(circuit, expected):
    assert cpe_resistor_pairs(circuit) == expected


def test_nested_circuit_pairs_by_topology_not_by_index():
    assert cpe_resistor_pairs("R0-p(R1-p(R2,CPE2),CPE1)") == {"CPE1": "R1", "CPE2": "R2"}


def test_blocking_electrode_has_no_pseudo_capacitance():
    assert cpe_resistor_pairs("R0-CPE1") == {"CPE1": None}


@pytest.mark.parametrize("circuit", [c for c in CIRCUIT_PRESETS if "CPE" in c])
def test_every_catalog_circuit_with_a_cpe_parses(circuit):
    pairs = cpe_resistor_pairs(circuit)
    assert pairs, circuit
    for cpe, resistor in pairs.items():
        assert cpe.startswith("CPE")
        assert resistor is None or resistor.startswith("R")


def test_parser_rejects_malformed_circuits():
    with pytest.raises(ValueError):
        parse_circuit("R0-p(R1,CPE1")


def test_alpha_of_one_makes_C_equal_Q():
    assert pseudo_capacitance(1e-5, 1.0, 100.0) == pytest.approx(1e-5)
    assert pseudo_capacitance(1e-5, 1.0, 1e6) == pytest.approx(1e-5)


def test_known_value():
    q, alpha, r = 1e-5, 0.85, 100.0
    assert pseudo_capacitance(q, alpha, r) == pytest.approx(
        q ** (1 / alpha) * r ** ((1 / alpha) - 1)
    )


def test_undefined_inputs_return_none():
    assert pseudo_capacitance(0.0, 0.85, 100.0) is None
    assert pseudo_capacitance(1e-5, 0.0, 100.0) is None
    assert pseudo_capacitance(1e-5, 0.85, 0.0) is None
    assert pseudo_capacitance(1e-5, 0.85, None) is None


def test_rows_recover_capacitance_from_a_fitted_circuit():
    circuit, truth = "R0-p(R1,CPE1)", [10.0, 100.0, 1e-5, 0.85]
    result = fit_sweep(make_sweep(synthetic(circuit, truth)), circuit, truth)
    assert result.success
    rows = capacitance_rows(result)
    assert len(rows) == 1
    row = rows[0]
    assert row["Element"] == "CPE1"
    assert row["Paired R"] == "R1"
    assert row["C (F)"] == pytest.approx(pseudo_capacitance(*truth[2:], truth[1]), rel=1e-3)


def test_two_cpes_give_two_rows_paired_with_their_own_resistors():
    circuit = "R0-p(R1,CPE1)-p(R2,CPE2)"
    truth = [10.0, 100.0, 1e-5, 0.85, 250.0, 1e-4, 0.9]
    result = fit_sweep(make_sweep(synthetic(circuit, truth)), circuit, truth)
    assert result.success
    rows = {r["Element"]: r for r in capacitance_rows(result)}
    assert set(rows) == {"CPE1", "CPE2"}
    assert rows["CPE1"]["Paired R"] == "R1"
    assert rows["CPE2"]["Paired R"] == "R2"
    assert rows["CPE1"]["R (Ohm)"] == pytest.approx(100.0, rel=1e-3)
    assert rows["CPE2"]["R (Ohm)"] == pytest.approx(250.0, rel=1e-3)
    assert rows["CPE1"]["C (F)"] != rows["CPE2"]["C (F)"]


def test_blocking_electrode_row_reports_no_value_with_a_reason():
    circuit, truth = "R0-CPE1", [10.0, 1e-5, 0.85]
    result = fit_sweep(make_sweep(synthetic(circuit, truth)), circuit, truth)
    assert result.success
    row = capacitance_rows(result)[0]
    assert row["C (F)"] is None
    assert "undefined" in row["Note"]


def test_zarc_agrees_with_the_equivalent_parallel_circuit():
    r, q, alpha = 100.0, 1e-5, 0.85
    tau = (r * q) ** (1 / alpha)

    parallel = fit_sweep(
        make_sweep(synthetic("R0-p(R1,CPE1)", [10.0, r, q, alpha])),
        "R0-p(R1,CPE1)",
        [10.0, r, q, alpha],
    )
    zarc = fit_sweep(
        make_sweep(synthetic("R0-Zarc1", [10.0, r, tau, alpha])),
        "R0-Zarc1",
        [10.0, r, tau, alpha],
    )
    assert parallel.success and zarc.success

    from_parallel = capacitance_rows(parallel)[0]["C (F)"]
    from_zarc = capacitance_rows(zarc)[0]["C (F)"]
    assert from_zarc == pytest.approx(from_parallel, rel=1e-3)


def test_failed_fit_yields_no_rows():
    circuit = "R0-p(R1,CPE1)"
    result = fit_sweep(make_sweep(synthetic(circuit, [10.0, 100.0, 1e-5, 0.85])), circuit, [1.0])
    assert not result.success
    assert capacitance_rows(result) == []
