"""Reader for BioLogic ``.mpr`` binary files.

Why this module exists
----------------------
``galvani`` is the standard Python reader for ``.mpr`` files, but version 0.5.0
cannot read files written by recent EC-Lab versions when the record contains a
column whose ID does not fit in one byte.  Its "EC-Lab >= 11.50" branch reads
the column-ID block as bytes and then keeps every second one::

    column_types = np.frombuffer(data[5:], dtype="u1", count=n_columns * 2)
    column_types = column_types[1::2]

For a two-byte ID such as 471 (``<Ece>/V``, stored little-endian as ``D7 01``)
this keeps ``0xD7`` = 215 and drops the high byte, so the parse dies with
``NotImplementedError: Column ID 215 ... is unknown``.  Every file in
``raw_data/`` hits this, because they are three-electrode measurements that
record ``<Ece>/V`` and the ``Zce`` / ``Zwe-ce`` channels.

Rather than hardcode the layout that happens to work for those files, the
fallback reader here *probes* the known layouts and accepts the one that
decodes self-consistently (all column IDs known, and the remaining bytes are an
exact whole number of records).  That keeps it working across EC-Lab versions.

The column-ID tables and the module walker are reused from ``galvani`` instead
of being copied, so this stays correct if upstream extends them.

Note on licensing: ``galvani`` is GPL-3.0-or-later, so importing it makes this
tool GPL for redistribution purposes.  (``impedance.py`` is MIT.)
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from galvani.BioLogic import (
    MPR_MAGIC,
    MPRfile,
    VMPdata_colID_dtype_map,
    VMPdata_colID_flag_map,
    VMPdata_dtype_from_colIDs,
    read_VMP_modules,
)

# (column-ID dtype, offset of the ID block, offset of the first data record).
# Ordered most-likely-first; the modern EC-Lab >= 11.50 layout comes first
# because it is the one galvani gets wrong and the one our files use.
_LAYOUT_CANDIDATES: tuple[tuple[str, int, int], ...] = (
    ("<u2", 6, 1007),  # EC-Lab >= 11.50 (data module reports version 0)
    ("<u2", 5, 405),  # data module version 2
    ("<u2", 5, 406),  # data module version 3
    ("u1", 5, 100),  # legacy single-byte column IDs
)


class MPRParseError(ValueError):
    """Raised when a ``.mpr`` file cannot be decoded by any known layout."""


@dataclass
class MPRData:
    """Decoded contents of one ``.mpr`` file."""

    df: pd.DataFrame
    metadata: dict[str, Any] = field(default_factory=dict)


def _as_bytes(source: str | os.PathLike | bytes | bytearray | io.IOBase) -> bytes:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if hasattr(source, "read"):
        pos = source.tell() if source.seekable() else None
        raw = source.read()
        if pos is not None:
            source.seek(pos)
        return raw
    with open(source, "rb") as handle:
        return handle.read()


def _expand_flags(df: pd.DataFrame, flags_dict: dict) -> pd.DataFrame:
    """Unpack the single packed ``flags`` byte into its named boolean columns."""
    if "flags" not in df.columns:
        return df
    flags = df["flags"].to_numpy(dtype=np.uint8)
    for name, (mask, dtype) in flags_dict.items():
        df[name] = np.array(flags & mask, dtype=dtype)
    return df.drop(columns=["flags"])


def _decode_data_module(data: bytes) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Decode a ``VMP data`` module payload by probing the known layouts."""
    n_points = int(np.frombuffer(data, dtype="<u4", count=1, offset=0)[0])
    # n_columns is a single byte in every layout; the byte after it is either
    # the high byte of the count (always 0) or the low byte of the first ID.
    n_columns = int(np.frombuffer(data, dtype="u1", count=1, offset=4)[0])
    if n_points <= 0 or n_columns <= 0:
        raise MPRParseError(
            f"Implausible data module header: {n_points} points, {n_columns} columns"
        )

    exact: tuple | None = None
    loose: tuple | None = None
    unknown_ids: set[int] = set()

    for id_dtype, id_offset, data_offset in _LAYOUT_CANDIDATES:
        width = np.dtype(id_dtype).itemsize
        if id_offset + n_columns * width > len(data) or data_offset >= len(data):
            continue
        col_ids = np.frombuffer(data, dtype=id_dtype, count=n_columns, offset=id_offset)

        missing = {
            int(c)
            for c in col_ids
            if int(c) not in VMPdata_colID_dtype_map
            and int(c) not in VMPdata_colID_flag_map
        }
        if missing:
            unknown_ids |= missing
            continue

        record_dtype, flags_dict = VMPdata_dtype_from_colIDs(col_ids)
        available = len(data) - data_offset
        needed = n_points * record_dtype.itemsize
        if available == needed:
            exact = (data_offset, record_dtype, flags_dict, col_ids)
            break
        if available > needed and loose is None:
            loose = (data_offset, record_dtype, flags_dict, col_ids)

    chosen = exact or loose
    if chosen is None:
        detail = (
            f" Unrecognised column IDs: {sorted(unknown_ids)}."
            if unknown_ids
            else " No candidate layout produced a whole number of records."
        )
        raise MPRParseError(f"Could not decode the .mpr data module.{detail}")

    data_offset, record_dtype, flags_dict, col_ids = chosen
    records = np.frombuffer(
        data, dtype=record_dtype, count=n_points, offset=data_offset
    )
    df = _expand_flags(pd.DataFrame(records.copy()), flags_dict)
    meta = {
        "n_points": n_points,
        "n_columns": n_columns,
        "column_ids": [int(c) for c in col_ids],
        "record_bytes": record_dtype.itemsize,
        "layout": "exact" if exact else "trailing-bytes",
        "reader": "eis.mpr fallback",
    }
    return df, meta


def _module_metadata(modules: list[dict]) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    for module in modules:
        short = module["shortname"].decode("ascii", "replace").strip()
        if short == "VMP LOG":
            date = module.get("date")
            if date:
                meta["log_date"] = date.decode("ascii", "replace").strip()
        elif short == "VMP Set":
            date = module.get("date")
            if date:
                meta["settings_date"] = date.decode("ascii", "replace").strip()
    return meta


def read_mpr(source: str | os.PathLike | bytes | bytearray | io.IOBase) -> MPRData:
    """Read a BioLogic ``.mpr`` file into a DataFrame plus metadata.

    Tries ``galvani`` first so that any upstream fix is picked up automatically,
    then falls back to the layout-probing reader above.
    """
    raw = _as_bytes(source)
    if not raw.startswith(MPR_MAGIC[:22]):
        raise MPRParseError(
            "Not a BioLogic .mpr file (missing 'BIO-LOGIC MODULAR FILE' magic)."
        )

    try:
        parsed = MPRfile(io.BytesIO(raw))
        df = pd.DataFrame(parsed.data.copy())
        meta: dict[str, Any] = {
            "n_points": len(df),
            "reader": "galvani.MPRfile",
        }
        for attr in ("startdate", "enddate"):
            value = getattr(parsed, attr, None)
            if value is not None:
                meta[attr] = str(value)
        return MPRData(df=df, metadata=meta)
    except (NotImplementedError, ValueError, AssertionError, KeyError, IndexError):
        pass  # fall through to the layout-probing reader

    modules = list(read_VMP_modules(io.BytesIO(raw[len(MPR_MAGIC):])))
    data_modules = [m for m in modules if m["shortname"].strip() == b"VMP data"]
    if not data_modules:
        raise MPRParseError("The .mpr file contains no 'VMP data' module.")

    df, meta = _decode_data_module(data_modules[0]["data"])
    meta.update(_module_metadata(modules))
    return MPRData(df=df, metadata=meta)
