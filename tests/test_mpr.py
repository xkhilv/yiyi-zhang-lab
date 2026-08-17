"""Tests against the real BioLogic files in ``raw_data/``.

These pin down the behaviour that motivated a custom ``.mpr`` reader: the files
use two-byte column IDs that ``galvani`` 0.5.0 mis-parses, they carry zero-
frequency padding rows, and each one holds two separate cycles.

``raw_data/`` is not part of the deployed app and has been archived out of the
project, so this whole module skips unless you put the fixtures back::

    cp -R ~/Downloads/zhang-archive/yiyi-raw_data raw_data

Do that before touching anything in ``eis/mpr.py`` or ``eis/parsing.py`` -- these
are the only tests that exercise the real binary layout, and the synthetic suite
cannot catch a regression in it.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eis.mpr import MPRParseError, read_mpr
from eis.parsing import EISDataError, load_any, load_many

RAW_DATA = Path(__file__).resolve().parent.parent / "raw_data"
MPR_FILES = sorted(RAW_DATA.glob("*.mpr"))

# Nominal DC bias implied by each filename, in volts.
EXPECTED_BIAS = {
    "OCV.mpr": 0.000,
    "m10.mpr": -0.010,
    "m40.mpr": -0.040,
    "30.mpr": 0.030,
    "40.mpr": 0.040,
}

pytestmark = pytest.mark.skipif(
    not MPR_FILES,
    reason=(
        "raw_data/*.mpr not present (archived out of the project). Restore with: "
        "cp -R ~/Downloads/zhang-archive/yiyi-raw_data raw_data"
    ),
)


@pytest.fixture(scope="module")
def sweeps():
    payload = [(p.name, p.read_bytes()) for p in MPR_FILES]
    parsed, errors = load_many(payload)
    assert errors == []
    return parsed


# --------------------------------------------------------------------------
# Reader
# --------------------------------------------------------------------------

@pytest.mark.parametrize("path", MPR_FILES, ids=lambda p: p.name)
def test_every_file_decodes(path):
    parsed = read_mpr(path)

    assert parsed.metadata["n_points"] == len(parsed.df)
    assert "freq/Hz" in parsed.df.columns
    assert "Re(Z)/Ohm" in parsed.df.columns
    assert "-Im(Z)/Ohm" in parsed.df.columns


@pytest.mark.parametrize("path", MPR_FILES, ids=lambda p: p.name)
def test_decoded_layout_is_exact(path):
    """Every record must be accounted for -- no guessing at trailing bytes."""
    parsed = read_mpr(path)
    assert parsed.metadata["layout"] == "exact"
    assert parsed.metadata["n_columns"] == 26
    assert parsed.metadata["record_bytes"] == 112


def test_two_byte_column_ids_are_decoded():
    """ID 471 (<Ece>/V) is the one galvani 0.5.0 truncates to 215."""
    parsed = read_mpr(MPR_FILES[0])

    assert 471 in parsed.metadata["column_ids"]
    assert "<Ece>/V" in parsed.df.columns
    # The three-electrode channels that come with it.
    for column in ("Re(Zce)/Ohm", "-Im(Zce)/Ohm", "Re(Zwe-ce)/Ohm", "-Im(Zwe-ce)/Ohm"):
        assert column in parsed.df.columns


@pytest.mark.parametrize("path", MPR_FILES, ids=lambda p: p.name)
def test_decoded_impedance_is_internally_consistent(path):
    """|Z| and phase recomputed from Re/-Im must match the stored columns."""
    df = read_mpr(path).df
    valid = df["freq/Hz"] > 0
    real = df.loc[valid, "Re(Z)/Ohm"].to_numpy(float)
    minus_imag = df.loc[valid, "-Im(Z)/Ohm"].to_numpy(float)
    modulus = df.loc[valid, "|Z|/Ohm"].to_numpy(float)
    phase = df.loc[valid, "Phase(Z)/deg"].to_numpy(float)

    assert np.allclose(np.hypot(real, minus_imag), modulus, rtol=1e-6)
    # Confirms the stored column really is -Im(Z): the phase uses +(-minus_imag).
    assert np.allclose(np.degrees(np.arctan2(-minus_imag, real)), phase, atol=1e-4)


def test_non_mpr_bytes_are_rejected():
    with pytest.raises(MPRParseError):
        read_mpr(b"this is not a BioLogic file")


# --------------------------------------------------------------------------
# Parsing, cleaning and sweep splitting
# --------------------------------------------------------------------------

def test_all_files_yield_two_sweeps_of_45_points(sweeps):
    assert len(sweeps) == 2 * len(MPR_FILES)
    assert {s.n_points for s in sweeps} == {45}
    assert {s.cycle for s in sweeps} == {1.0, 2.0}

    per_file = pd.Series([s.source_file for s in sweeps]).value_counts()
    assert set(per_file.unique()) == {2}


def test_zero_frequency_padding_is_removed(sweeps):
    for sweep in sweeps:
        assert np.all(sweep.f > 0)
        assert np.all(np.isfinite(sweep.f))
        assert np.all(np.isfinite(sweep.Z))
    # 208 rows per file, 90 valid -> 118 discarded.
    assert {s.metadata["rows_dropped"] for s in sweeps} == {118}


def test_frequency_sweeps_are_descending_over_the_full_range(sweeps):
    for sweep in sweeps:
        assert np.all(np.diff(sweep.f) < 0), sweep.sweep_id
        assert sweep.f.max() == pytest.approx(2e5, rel=1e-3)
        assert sweep.f.min() == pytest.approx(0.01, rel=1e-2)


def test_dc_bias_matches_the_filename(sweeps):
    for sweep in sweeps:
        expected = EXPECTED_BIAS[sweep.source_file]
        assert sweep.metadata["dc_bias_V"] == pytest.approx(expected, abs=1.5e-3)


def test_sign_convention_is_applied_on_import(sweeps):
    """Files store -Im(Z); the Sweep must carry the true (negative) Z''."""
    for sweep in sweeps:
        stored_minus_imag = sweep.aux["-Im(Z)/Ohm"].to_numpy(float)
        assert np.allclose(sweep.Z.imag, -stored_minus_imag)
        # The dominant response is capacitive, so the largest excursion off the
        # real axis is below it. (Some points at high frequency are genuinely
        # inductive -- Z'' > 0 -- and must be preserved, not clipped.)
        assert sweep.Z.imag[np.argmax(np.abs(sweep.Z.imag))] < 0, sweep.sweep_id


def test_inductive_points_are_preserved(sweeps):
    """m40 cycle 1 dips to -Im(Z) = -4.85 Ohm; that is data, not an error."""
    inductive = [s for s in sweeps if np.any(s.Z.imag > 0)]
    assert inductive, "expected at least one sweep with an inductive region"
    m40_cycle1 = next(
        s for s in sweeps if s.source_file == "m40.mpr" and s.cycle == 1.0
    )
    assert m40_cycle1.Z.imag.max() == pytest.approx(4.854, abs=0.01)


def test_cycles_are_kept_separate(sweeps):
    """The two cycles are hours apart and differ by orders of magnitude."""
    by_file: dict[str, list] = {}
    for sweep in sweeps:
        by_file.setdefault(sweep.source_file, []).append(sweep)

    for source, pair in by_file.items():
        first, second = sorted(pair, key=lambda s: s.cycle)
        assert first.metadata["t_end_s"] < second.metadata["t_start_s"], source
        # Merging them would average away a real 10x+ change in impedance.
        assert first.Z.real.max() > 10 * second.Z.real.max(), source


def test_sweep_ids_are_unique_and_descriptive(sweeps):
    ids = [s.sweep_id for s in sweeps]
    assert len(set(ids)) == len(ids)
    assert "30.mpr · cycle 1" in ids
    assert "OCV.mpr · cycle 2" in ids


def test_uploaded_bytes_parse_the_same_as_the_path():
    path = MPR_FILES[0]
    from_bytes = read_mpr(path.read_bytes()).df
    from_stream = read_mpr(io.BytesIO(path.read_bytes())).df
    pd.testing.assert_frame_equal(from_bytes, from_stream)


def test_non_eis_file_is_rejected_with_a_clear_message():
    body = b"time/s,Ewe/V,I/mA\n0,3.1,0.5\n1,3.2,0.4\n2,3.3,0.3\n3,3.4,0.2\n"
    with pytest.raises(EISDataError, match="only accepts EIS"):
        load_any("cycling.csv", body)


def test_parse_errors_are_collected_per_file(sweeps):
    payload = [
        (MPR_FILES[0].name, MPR_FILES[0].read_bytes()),
        ("broken.mpr", b"not a real file"),
    ]
    parsed, errors = load_many(payload)

    assert len(parsed) == 2  # the good file still came through
    assert len(errors) == 1
    assert "broken.mpr" in errors[0]
