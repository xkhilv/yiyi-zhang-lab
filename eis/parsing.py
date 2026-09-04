from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .mpr import MPRParseError, read_mpr


# Section 2a
MIN_SWEEP_POINTS = 4


_RESTART_LOG_JUMP = 0.3


# Section 2b
class EISDataError(ValueError):
    pass


# Section 2c
@dataclass
class Sweep:
    sweep_id: str
    source_file: str
    f: np.ndarray
    Z: np.ndarray
    cycle: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    aux: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def n_points(self) -> int:
        return int(self.f.size)

    def summary_row(self) -> dict[str, Any]:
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


# Section 2d
def _norm(name: str) -> str:
    return re.sub(r"[\s_]+", "", str(name).strip().lower())


# Section 2e
_FREQ_KEYS = ("freq/hz", "frequency/hz", "freq", "frequency", "f/hz", "fhz", "hz")
_REAL_KEYS = (
    "re(z)/ohm", "re(z)", "rez", "z'/ohm", "z'", "zreal", "realz", "zre", "real",
)

_IMAG_NEG_KEYS = (
    "-im(z)/ohm", "-im(z)", "-imz", "-z''/ohm", "-z''", "-zimag", "-imagz", "-zim",
)
_IMAG_POS_KEYS = (
    "im(z)/ohm", "im(z)", "imz", "z''/ohm", "z''", "zimag", "imagz", "zim", "imag",
)


# Section 2f
def _find_column(columns: Iterable[str], keys: Iterable[str]) -> str | None:
    normalised = {_norm(c): c for c in columns}
    for key in keys:
        if key in normalised:
            return normalised[key]

    for key in sorted(keys, key=len, reverse=True):
        for norm_name, original in normalised.items():
            if key in norm_name:
                return original
    return None


# Section 2g
@dataclass
class _ColumnMap:
    freq: str
    real: str
    imag: str
    imag_is_negated: bool


# Section 2h
def _resolve_columns(df: pd.DataFrame, source_file: str) -> _ColumnMap:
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


# Section 2i
def _read_mpt(raw: bytes, source_file: str) -> pd.DataFrame:
    try:
        from galvani.BioLogic import MPTfile

        records, _header = MPTfile(io.BytesIO(raw))
        return pd.DataFrame(np.asarray(records))
    except Exception:
        return _read_delimited(raw, source_file)


# Section 2j
def _read_delimited(raw: bytes, source_file: str) -> pd.DataFrame:
    text = raw.decode("utf-8", errors="replace")
    if "�" in text:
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

        numeric = df.apply(pd.to_numeric, errors="coerce")
        if numeric.notna().to_numpy().sum() > 0 and df.shape[1] >= 3:
            return numeric.dropna(axis=1, how="all")
    raise EISDataError(
        f"Could not read '{source_file}' as delimited text"
        + (f": {last_error}" if last_error else ".")
    )


# Section 2k
def _read_any(name: str, raw: bytes) -> tuple[pd.DataFrame, dict[str, Any]]:
    suffix = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if suffix == "mpr":
        parsed = read_mpr(raw)
        return parsed.df, dict(parsed.metadata)
    if suffix == "mpt":
        return _read_mpt(raw, name), {"reader": "galvani.MPTfile"}
    if suffix in {"csv", "txt", "tsv", "dat", "z", "text"}:
        return _read_delimited(raw, name), {"reader": "delimited text"}

    if raw[:22] == b"BIO-LOGIC MODULAR FILE":
        parsed = read_mpr(raw)
        return parsed.df, dict(parsed.metadata)
    return _read_delimited(raw, name), {"reader": "delimited text"}


# Section 2l
def _clean(df: pd.DataFrame, cols: _ColumnMap) -> tuple[pd.DataFrame, int]:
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


# Section 2m
def _build_impedance(df: pd.DataFrame, cols: _ColumnMap) -> tuple[np.ndarray, np.ndarray]:
    f = pd.to_numeric(df[cols.freq], errors="coerce").to_numpy(dtype=float)
    zr = pd.to_numeric(df[cols.real], errors="coerce").to_numpy(dtype=float)
    stored_imag = pd.to_numeric(df[cols.imag], errors="coerce").to_numpy(dtype=float)
    z_imag = -stored_imag if cols.imag_is_negated else stored_imag
    return f, zr + 1j * z_imag


# Section 2n
def _split_on_frequency_restart(f: np.ndarray) -> list[slice]:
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

            segments[-1] = slice(segments[-1].start, stop)
        else:
            segments.append(slice(start, stop))
    return segments


# Section 2o
def _group_key_columns(df: pd.DataFrame) -> list[str]:
    keys = []
    for candidate in ("cycle number", "cycle", "Ns", "Ns changes", "z cycle"):
        match = _find_column(df.columns, (_norm(candidate),))
        if match is not None and match not in keys and df[match].nunique() > 1:
            keys.append(match)
    return keys


# Section 2p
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


# Section 2q
def load_any(name: str, raw: bytes) -> list[Sweep]:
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
        return re.sub(r"\s*number\s*$", "", str(column).strip(), flags=re.I) or str(column)


# Section 2r
def load_many(files: Iterable[tuple[str, bytes]]) -> tuple[list[Sweep], list[str]]:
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


# Section 2s
DRIFT_TAIL_FRACTION = 0.10


def drift_tail_indices(sweep: Sweep, fraction: float = DRIFT_TAIL_FRACTION) -> list[int]:
    """Indices of low-frequency points that the cell drifted through.

    A stationary cell traces an arc whose real part rises monotonically as the
    frequency falls, so Re Z is largest at the lowest frequency measured. When
    the sample changes during the sweep -- an electrode drying out, a contact
    relaxing, gas evolving -- the last decade instead turns around and collapses
    back towards the origin, often with -Z'' crossing zero. Those points are not
    a valid impedance of anything and no equivalent circuit can reproduce them.
    Worse, they are the smallest |Z| in the spectrum, so under impedance.py's
    1/|Z| weighting they carry the most weight and pull the fit off the arc.

    Every point below the frequency of maximum Re Z is reported, but only when
    the collapse is unambiguous: Re Z at the lowest frequency must have fallen
    by more than ``fraction`` of the arc's width. A spectrum whose tail merely
    flattens, or one with a genuine rising diffusion tail, reports nothing.
    """
    f = np.asarray(sweep.f, dtype=float)
    Z = np.asarray(sweep.Z, dtype=complex)
    if f.size < MIN_SWEEP_POINTS:
        return []

    order = np.argsort(f)
    real = Z.real[order]

    apex = int(np.argmax(real))
    if apex == 0:
        return []

    r_series = float(real[-1])
    span = float(real[apex]) - r_series
    if span <= 0.0:
        return []
    if float(real[0]) >= float(real[apex]) - fraction * span:
        return []

    return sorted(int(order[i]) for i in range(apex))


# Section 2t
def stable_point_indices(sweep: Sweep, fraction: float = DRIFT_TAIL_FRACTION) -> list[int] | None:
    """Indices to fit, or ``None`` when the whole sweep is usable."""
    drifted = set(drift_tail_indices(sweep, fraction))
    if not drifted:
        return None
    return [i for i in range(sweep.n_points) if i not in drifted]
