"""Turn uploaded files into clean, per-sweep impedance spectra.

Responsibilities, in order:

1. Dispatch on file type (``.mpr`` binary, ``.mpt`` EC-Lab text, generic CSV).
2. Recognise which columns hold frequency and the two impedance components,
   and reject files that are not EIS at all.
3. Drop invalid rows -- most importantly the zero-frequency padding rows that
   BioLogic writes between sweeps (59 per cycle in the files under
   ``raw_data/``).
4. Split what is left into individual sweeps (samples / cycles / frequency
   sweeps) so each one can be fitted separately.

Sign convention
---------------
EC-Lab stores ``-Im(Z)``, which is positive for a capacitive response.  The
physical impedance is ``Z = Z' + jZ''`` with ``Z'' = -(-Im(Z))``.  That negation
happens in exactly one place -- :func:`_build_impedance` -- and everything
downstream carries the true complex ``Z``.  Plots re-negate for display, which
is the usual Nyquist convention.
"""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .mpr import MPRParseError, read_mpr

# A sweep needs at least this many points to be worth fitting on its own.
MIN_SWEEP_POINTS = 4

# A frequency step is treated as the start of a new sweep only if the direction
# reverses *and* the jump spans at least this much in log10(f) (~2x).
_RESTART_LOG_JUMP = 0.3


class EISDataError(ValueError):
    """Raised when a file cannot be interpreted as EIS data."""


@dataclass
class Sweep:
    """One frequency sweep: the unit that gets fitted and plotted."""

    sweep_id: str
    source_file: str
    f: np.ndarray  # Hz, strictly positive, float64
    Z: np.ndarray  # Ohm, complex128, Z = Z' + jZ''
    cycle: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    aux: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def n_points(self) -> int:
        return int(self.f.size)

    def summary_row(self) -> dict[str, Any]:
        """One row for the 'detected sweeps' table in the UI."""
        bias = self.metadata.get("dc_bias_V")
        return {
            "Sweep": self.sweep_id,
            "File": self.source_file,
            "Cycle": self.cycle,
            "Points": self.n_points,
            "f min (Hz)": float(self.f.min()),
            "f max (Hz)": float(self.f.max()),
            "DC bias (V)": None if bias is None else float(bias),
            "Invalid rows (file)": self.metadata.get("rows_dropped"),
        }


# --------------------------------------------------------------------------
# Column recognition
# --------------------------------------------------------------------------

def _norm(name: str) -> str:
    """Lowercase and strip everything that varies between vendors."""
    return re.sub(r"[\s_]+", "", str(name).strip().lower())


_FREQ_KEYS = ("freq/hz", "frequency/hz", "freq", "frequency", "f/hz", "fhz", "hz")
_REAL_KEYS = (
    "re(z)/ohm", "re(z)", "rez", "z'/ohm", "z'", "zreal", "realz", "zre", "real",
)
# Order matters: the negated spellings must be tested before the plain ones.
_IMAG_NEG_KEYS = (
    "-im(z)/ohm", "-im(z)", "-imz", "-z''/ohm", "-z''", "-zimag", "-imagz", "-zim",
)
_IMAG_POS_KEYS = (
    "im(z)/ohm", "im(z)", "imz", "z''/ohm", "z''", "zimag", "imagz", "zim", "imag",
)


def _find_column(columns: Iterable[str], keys: Iterable[str]) -> str | None:
    normalised = {_norm(c): c for c in columns}
    for key in keys:
        if key in normalised:
            return normalised[key]
    # Fall back to a containment match, longest key first so that e.g.
    # "-im(z)" wins over "im(z)".
    for key in sorted(keys, key=len, reverse=True):
        for norm_name, original in normalised.items():
            if key in norm_name:
                return original
    return None


@dataclass
class _ColumnMap:
    freq: str
    real: str
    imag: str
    imag_is_negated: bool


def _resolve_columns(df: pd.DataFrame, source_file: str) -> _ColumnMap:
    """Locate the frequency / real / imaginary columns, or explain why not."""
    freq = _find_column(df.columns, _FREQ_KEYS)
    real = _find_column(df.columns, _REAL_KEYS)
    imag_neg = _find_column(df.columns, _IMAG_NEG_KEYS)
    imag_pos = None if imag_neg is not None else _find_column(df.columns, _IMAG_POS_KEYS)

    missing = [
        label
        for label, found in (
            ("frequency", freq),
            ("real impedance", real),
            ("imaginary impedance", imag_neg or imag_pos),
        )
        if found is None
    ]
    if missing:
        raise EISDataError(
            f"'{source_file}' does not look like an EIS measurement: no "
            f"{', '.join(missing)} column found. This tool only accepts EIS "
            f"(PEIS/GEIS/impedance) files. Columns present: "
            f"{', '.join(map(str, df.columns[:12]))}"
            + (" ..." if len(df.columns) > 12 else "")
        )

    return _ColumnMap(
        freq=freq,
        real=real,
        imag=imag_neg or imag_pos,
        imag_is_negated=imag_neg is not None,
    )


# --------------------------------------------------------------------------
# File readers
# --------------------------------------------------------------------------

def _read_mpt(raw: bytes, source_file: str) -> pd.DataFrame:
    """EC-Lab ``.mpt`` text export -- the 'converted data file' case."""
    try:
        from galvani.BioLogic import MPTfile

        records, _header = MPTfile(io.BytesIO(raw))
        return pd.DataFrame(np.asarray(records))
    except Exception:
        return _read_delimited(raw, source_file)


def _read_delimited(raw: bytes, source_file: str) -> pd.DataFrame:
    """Generic CSV/TSV reader that also copes with EC-Lab-style preambles."""
    text = raw.decode("utf-8", errors="replace")
    if "�" in text:  # likely latin-1 from EC-Lab
        text = raw.decode("latin-1", errors="replace")

    skiprows = 0
    header_match = re.search(r"Nb header lines\s*:\s*(\d+)", text)
    if header_match:
        skiprows = max(0, int(header_match.group(1)) - 1)

    last_error: Exception | None = None
    for decimal in (".", ","):
        try:
            df = pd.read_csv(
                io.StringIO(text),
                sep=None,
                engine="python",
                skiprows=skiprows,
                decimal=decimal,
                comment=None,
            )
        except Exception as exc:  # pragma: no cover - depends on user file
            last_error = exc
            continue
        # Accept the parse only if it produced usable numeric columns.
        numeric = df.apply(pd.to_numeric, errors="coerce")
        if numeric.notna().to_numpy().sum() > 0 and df.shape[1] >= 3:
            return numeric.dropna(axis=1, how="all")
    raise EISDataError(
        f"Could not read '{source_file}' as delimited text"
        + (f": {last_error}" if last_error else ".")
    )


def _read_any(name: str, raw: bytes) -> tuple[pd.DataFrame, dict[str, Any]]:
    suffix = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if suffix == "mpr":
        parsed = read_mpr(raw)
        return parsed.df, dict(parsed.metadata)
    if suffix == "mpt":
        return _read_mpt(raw, name), {"reader": "galvani.MPTfile"}
    if suffix in {"csv", "txt", "tsv", "dat", "z", "text"}:
        return _read_delimited(raw, name), {"reader": "delimited text"}
    # Unknown extension: sniff for the .mpr magic, else try text.
    if raw[:22] == b"BIO-LOGIC MODULAR FILE":
        parsed = read_mpr(raw)
        return parsed.df, dict(parsed.metadata)
    return _read_delimited(raw, name), {"reader": "delimited text"}


# --------------------------------------------------------------------------
# Cleaning and sweep splitting
# --------------------------------------------------------------------------

def _clean(df: pd.DataFrame, cols: _ColumnMap) -> tuple[pd.DataFrame, int]:
    """Drop zero/invalid-frequency rows and non-finite impedance rows."""
    f = pd.to_numeric(df[cols.freq], errors="coerce").to_numpy(dtype=float)
    zr = pd.to_numeric(df[cols.real], errors="coerce").to_numpy(dtype=float)
    zi = pd.to_numeric(df[cols.imag], errors="coerce").to_numpy(dtype=float)

    keep = (
        np.isfinite(f)
        & (f > 0)
        & np.isfinite(zr)
        & np.isfinite(zi)
        & ~((zr == 0) & (zi == 0))
    )
    return df.loc[keep].reset_index(drop=True), int((~keep).sum())


def _build_impedance(df: pd.DataFrame, cols: _ColumnMap) -> tuple[np.ndarray, np.ndarray]:
    """The single place where the imaginary sign convention is applied."""
    f = pd.to_numeric(df[cols.freq], errors="coerce").to_numpy(dtype=float)
    zr = pd.to_numeric(df[cols.real], errors="coerce").to_numpy(dtype=float)
    stored_imag = pd.to_numeric(df[cols.imag], errors="coerce").to_numpy(dtype=float)
    z_imag = -stored_imag if cols.imag_is_negated else stored_imag
    return f, zr + 1j * z_imag


def _split_on_frequency_restart(f: np.ndarray) -> list[slice]:
    """Split a monotonic-per-sweep frequency vector wherever it restarts."""
    if f.size < 2:
        return [slice(0, f.size)]

    log_f = np.log10(f)
    steps = np.diff(log_f)
    nonzero = steps[steps != 0]
    if nonzero.size == 0:
        return [slice(0, f.size)]

    dominant = math.copysign(1.0, float(np.median(nonzero)))
    reversed_step = (np.sign(steps) == -dominant) & (np.abs(steps) > _RESTART_LOG_JUMP)
    boundaries = [0, *(np.flatnonzero(reversed_step) + 1).tolist(), f.size]

    segments: list[slice] = []
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        if stop - start < MIN_SWEEP_POINTS and segments:
            # Too short to stand alone: absorb it into the previous segment.
            segments[-1] = slice(segments[-1].start, stop)
        else:
            segments.append(slice(start, stop))
    return segments


def _group_key_columns(df: pd.DataFrame) -> list[str]:
    """Columns that separate samples / cycles / technique steps, if present."""
    keys = []
    for candidate in ("cycle number", "cycle", "Ns", "Ns changes", "z cycle"):
        match = _find_column(df.columns, (_norm(candidate),))
        if match is not None and match not in keys and df[match].nunique() > 1:
            keys.append(match)
    return keys


def _sweep_metadata(df: pd.DataFrame, rows_dropped: int) -> dict[str, Any]:
    meta: dict[str, Any] = {"rows_dropped": rows_dropped}
    bias_col = _find_column(df.columns, ("<ewe>/v", "ewe/v", "<ewe>", "ewe"))
    if bias_col is not None:
        values = pd.to_numeric(df[bias_col], errors="coerce")
        if values.notna().any():
            meta["dc_bias_V"] = float(values.mean())
    time_col = _find_column(df.columns, ("time/s", "time"))
    if time_col is not None:
        values = pd.to_numeric(df[time_col], errors="coerce")
        if values.notna().any():
            meta["t_start_s"] = float(values.min())
            meta["t_end_s"] = float(values.max())
    return meta


def load_any(name: str, raw: bytes) -> list[Sweep]:
    """Parse one uploaded file into a list of clean sweeps.

    Raises :class:`EISDataError` if the file is unreadable or is not EIS data.
    """
    try:
        df, file_meta = _read_any(name, raw)
    except MPRParseError as exc:
        raise EISDataError(f"'{name}': {exc}") from exc

    if df.empty:
        raise EISDataError(f"'{name}' contains no data rows.")

    cols = _resolve_columns(df, name)
    clean_df, rows_dropped = _clean(df, cols)
    if clean_df.empty:
        raise EISDataError(
            f"'{name}' has no usable rows: every row had a zero/invalid "
            f"frequency or a non-finite impedance ({rows_dropped} dropped)."
        )

    group_columns = _group_key_columns(clean_df)
    if group_columns:
        groups = list(clean_df.groupby(group_columns, sort=True))
    else:
        groups = [((), clean_df)]

    sweeps: list[Sweep] = []
    for key, group in groups:
        group = group.reset_index(drop=True)
        f_all, _ = _build_impedance(group, cols)
        for segment in _split_on_frequency_restart(f_all):
            part = group.iloc[segment].reset_index(drop=True)
            if len(part) < MIN_SWEEP_POINTS:
                continue
            f, Z = _build_impedance(part, cols)

            key_values = key if isinstance(key, tuple) else (key,)
            label_bits = [
                f"{_display_key(col)} {value:g}"
                if isinstance(value, (int, float, np.number))
                else f"{_display_key(col)} {value}"
                for col, value in zip(group_columns, key_values)
            ]
            if len(sweeps) and not label_bits:
                label_bits = [f"sweep {len(sweeps) + 1}"]
            suffix = " · ".join(label_bits)
            sweep_id = f"{name} · {suffix}" if suffix else name

            cycle = None
            for col, value in zip(group_columns, key_values):
                if "cycle" in _norm(col):
                    cycle = float(value)
                    break

            metadata = {**file_meta, **_sweep_metadata(part, rows_dropped)}
            metadata["group_keys"] = dict(zip(group_columns, map(_scalar, key_values)))
            sweeps.append(
                Sweep(
                    sweep_id=sweep_id,
                    source_file=name,
                    f=f,
                    Z=Z,
                    cycle=cycle,
                    metadata=metadata,
                    aux=part,
                )
            )

    if not sweeps:
        raise EISDataError(f"'{name}' produced no sweep with at least {MIN_SWEEP_POINTS} points.")

    # Disambiguate any ids that collided (e.g. two unlabelled segments).
    seen: dict[str, int] = {}
    for sweep in sweeps:
        count = seen.get(sweep.sweep_id, 0)
        seen[sweep.sweep_id] = count + 1
        if count:
            sweep.sweep_id = f"{sweep.sweep_id} ({count + 1})"
    return sweeps


def _scalar(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def _display_key(column: str) -> str:
    """'cycle number' -> 'cycle', so sweep ids read as '30.mpr · cycle 1'."""
    return re.sub(r"\s*number\s*$", "", str(column).strip(), flags=re.I) or str(column)


def load_many(files: Iterable[tuple[str, bytes]]) -> tuple[list[Sweep], list[str]]:
    """Parse several files, collecting per-file errors instead of raising."""
    sweeps: list[Sweep] = []
    errors: list[str] = []
    for name, raw in files:
        try:
            sweeps.extend(load_any(name, raw))
        except EISDataError as exc:
            errors.append(str(exc))
        except Exception as exc:  # pragma: no cover - unexpected reader failure
            errors.append(f"'{name}': unexpected error while parsing -- {exc}")
    return sweeps, errors
