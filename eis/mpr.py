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


_LAYOUT_CANDIDATES: tuple[tuple[str, int, int], ...] = (
    ("<u2", 6, 1007),
    ("<u2", 5, 405),
    ("<u2", 5, 406),
    ("u1", 5, 100),
)


# Section 3a
class MPRParseError(ValueError):
    pass


# Section 3b
@dataclass
class MPRData:
    df: pd.DataFrame
    metadata: dict[str, Any] = field(default_factory=dict)


# Section 3c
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


# Section 3d
def _expand_flags(df: pd.DataFrame, flags_dict: dict) -> pd.DataFrame:
    if "flags" not in df.columns:
        return df
    flags = df["flags"].to_numpy(dtype=np.uint8)
    for name, (mask, dtype) in flags_dict.items():
        df[name] = np.array(flags & mask, dtype=dtype)
    return df.drop(columns=["flags"])


# Section 3e
def _decode_data_module(data: bytes) -> tuple[pd.DataFrame, dict[str, Any]]:
    n_points = int(np.frombuffer(data, dtype="<u4", count=1, offset=0)[0])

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


# Section 3f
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


# Section 3g
def read_mpr(source: str | os.PathLike | bytes | bytearray | io.IOBase) -> MPRData:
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
        pass

    modules = list(read_VMP_modules(io.BytesIO(raw[len(MPR_MAGIC):])))
    data_modules = [m for m in modules if m["shortname"].strip() == b"VMP data"]
    if not data_modules:
        raise MPRParseError("The .mpr file contains no 'VMP data' module.")

    df, meta = _decode_data_module(data_modules[0]["data"])
    meta.update(_module_metadata(modules))
    return MPRData(df=df, metadata=meta)
