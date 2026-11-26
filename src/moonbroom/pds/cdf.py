"""Write PDS-compatible CDF/A files and recover each variable's byte layout.

PDS/CDF-A rules (CDF-A Specification v1.0, Appendix PDS; PPI Guide to
Archiving CDF Files in PDS4 v7) enforced here:

- CDF 3.x, single file, zVariables only, row major
- no file or variable compression, no sparse records, no virtual variables
- every variable written in one operation so its data are one contiguous VVR

``write_cdf`` writes with cdflib in network (big-endian) encoding.
``cdf_layout`` then walks the internal records (GDR -> zVDR -> VXR -> VVR)
and refuses any file that is not contiguous, so PDS4 Array offsets taken from
it are exact.
"""

import struct
from pathlib import Path

import numpy as np
import pandas as pd

CDF_INT1, CDF_INT2, CDF_INT4, CDF_INT8 = 1, 2, 4, 8
CDF_UINT1, CDF_UINT2, CDF_UINT4 = 11, 12, 14
CDF_REAL4, CDF_REAL8 = 21, 22
CDF_TIME_TT2000 = 33
CDF_CHAR = 51

TYPE_NAMES = {CDF_INT1: "CDF_INT1", CDF_INT2: "CDF_INT2", CDF_INT4: "CDF_INT4", CDF_INT8: "CDF_INT8",
              CDF_UINT1: "CDF_UINT1", CDF_UINT2: "CDF_UINT2", CDF_UINT4: "CDF_UINT4",
              CDF_REAL4: "CDF_REAL4", CDF_REAL8: "CDF_REAL8", CDF_TIME_TT2000: "CDF_TIME_TT2000",
              CDF_CHAR: "CDF_CHAR"}
NUMPY_TYPES = {CDF_INT1: ">i1", CDF_INT2: ">i2", CDF_INT4: ">i4", CDF_INT8: ">i8",
               CDF_UINT1: ">u1", CDF_UINT2: ">u2", CDF_UINT4: ">u4",
               CDF_REAL4: ">f4", CDF_REAL8: ">f8", CDF_TIME_TT2000: ">i8"}
PDS_TYPES = {CDF_INT1: "SignedByte", CDF_INT2: "SignedMSB2", CDF_INT4: "SignedMSB4",
             CDF_INT8: "SignedMSB8", CDF_UINT1: "UnsignedByte", CDF_UINT2: "UnsignedMSB2",
             CDF_UINT4: "UnsignedMSB4", CDF_REAL4: "IEEE754MSBSingle", CDF_REAL8: "IEEE754MSBDouble",
             CDF_TIME_TT2000: "SignedMSB8", CDF_CHAR: "UnsignedByte"}
# ISTP recommended fill values
FILL = {CDF_INT1: -128, CDF_INT2: -32768, CDF_INT4: -2147483648, CDF_INT8: -9223372036854775808,
        CDF_UINT1: 255, CDF_UINT2: 65535, CDF_UINT4: 4294967295,
        CDF_REAL4: np.float32(-1e31), CDF_REAL8: -1e31, CDF_TIME_TT2000: -9223372036854775808}

# --- time ------------------------------------------------------------------
# TT2000 = SI nanoseconds since 2000-01-01T12:00:00 TT = 2000-01-01T11:58:55.816 UTC.
_J2000_UNIX_NS = 946727935816000000
# TAI-UTC (s) valid over the LP mission. Outside it we refuse rather than guess.
_LEAP_TABLE = [(pd.Timestamp("1997-07-01", tz="UTC"), 31), (pd.Timestamp("1999-01-01", tz="UTC"), 32),
               (pd.Timestamp("2006-01-01", tz="UTC"), None)]


def utc_iso_to_tt2000(iso):
    """Vectorised UTC ISO strings (may contain ':60' leap seconds) -> TT2000 int64 ns.

    Missing/blank strings give the TT2000 fill value. Leap-second strings are
    evaluated at second 59 plus one SI second, using TAI-UTC at second 59.
    Checked against cdflib.cdfepoch.compute_tt2000 in the tests.
    """
    strings = pd.Series(iso, dtype=object).reset_index(drop=True)
    valid = strings.notna() & strings.astype(str).str.len().gt(0)
    text = strings.where(valid, None).astype(object)
    leap = text.str.slice(17, 19).eq("60").fillna(False).to_numpy(bool)
    text = text.where(~leap, text.str.slice(0, 17) + "59" + text.str.slice(19))
    dates = pd.to_datetime(text, utc=True, format="ISO8601").dt.as_unit("ns")
    unix = dates.astype("int64").to_numpy()
    dat = np.full(len(dates), np.nan)
    for (start, value), (stop, _) in zip(_LEAP_TABLE[:-1], _LEAP_TABLE[1:]):
        dat[(dates >= start).to_numpy() & (dates < stop).to_numpy()] = value
    ok = valid.to_numpy()
    if np.isnan(dat[ok]).any():
        raise ValueError("UTC outside the supported 1997-07-01..2006-01-01 leap-second table")
    out = np.full(len(dates), FILL[CDF_TIME_TT2000], dtype=np.int64)
    out[ok] = (unix[ok] - _J2000_UNIX_NS + (dat[ok].astype(np.int64) - 32) * 1_000_000_000
               + leap[ok].astype(np.int64) * 1_000_000_000)
    return out


_LEAP_1999_TT2000 = (int(pd.Timestamp("1999-01-01", tz="UTC").as_unit("ns").value) - _J2000_UNIX_NS)


def tt2000_to_iso(values):
    """TT2000 ns -> ISO UTC strings (ms precision) for labels; handles the 1998 leap second."""
    values = np.atleast_1d(np.asarray(values, dtype=np.int64))
    leap_end = _LEAP_1999_TT2000
    out = []
    for value in values:
        if value >= leap_end:          # TAI-UTC = 32 s
            stamp = pd.Timestamp(int(value) + _J2000_UNIX_NS, unit="ns", tz="UTC")
        elif value >= leap_end - 1_000_000_000:
            out.append(f"1998-12-31T23:59:60.{(value - leap_end + 1_000_000_000) // 1_000_000:03d}Z")
            continue
        else:                          # TAI-UTC = 31 s
            stamp = pd.Timestamp(int(value) + _J2000_UNIX_NS + 1_000_000_000, unit="ns", tz="UTC")
        if stamp < _LEAP_TABLE[0][0] or stamp >= _LEAP_TABLE[-1][0]:
            raise ValueError("TT2000 outside the supported leap-second table")
        out.append(stamp.strftime("%Y-%m-%dT%H:%M:%S.") + f"{stamp.microsecond // 1000:03d}Z")
    return out


# --- variable specification ------------------------------------------------

def variable(name, data, cdf_type, attrs, *, rec_vary=True, labels=None):
    """Describe one zVariable. ``data`` shape is (records, *dims) for record-varying vars.

    ``labels`` optionally gives PDS4 axis names for the non-record dimensions.
    Character variables take a list/array of str and are stored as fixed-length CDF_CHAR.
    """
    return dict(name=name, data=data, type=cdf_type, attrs=dict(attrs), rec_vary=rec_vary, axis_names=labels)


def _prepare(var):
    if var["type"] == CDF_CHAR:
        strings = [str(s) for s in np.atleast_1d(np.asarray(var["data"], dtype=object))]
        width = max(1, max((len(s) for s in strings), default=1))
        if any(not s.isascii() for s in strings):
            raise ValueError(f"{var['name']}: CDF_CHAR must be ASCII")
        strings = [s.ljust(width) for s in strings]
        if var["rec_vary"]:
            return strings, width, [], len(strings)
        return strings, width, [len(strings)], 1
    array = np.ascontiguousarray(np.asarray(var["data"]).astype(NUMPY_TYPES[var["type"]]))
    if var["rec_vary"]:
        if array.ndim == 0:
            raise ValueError(f"{var['name']}: record-varying data need a record axis")
        dims = list(array.shape[1:])
        records = array.shape[0]
    else:
        dims = list(array.shape)
        records = 1
    return array, 1, dims, records


def _typed(value, cdf_type):
    """Attribute value carrying the variable's own CDF type (ISTP rule for FILLVAL/VALIDMIN/...)."""
    if cdf_type == CDF_CHAR:
        return str(value)
    return [np.asarray(value).astype(NUMPY_TYPES[cdf_type]).tolist(), TYPE_NAMES[cdf_type]]


TYPED_ATTRS = ("FILLVAL", "VALIDMIN", "VALIDMAX", "SCALEMIN", "SCALEMAX")


def write_cdf(path, global_attrs, variables):
    """Write a CDF/A file and return its verified layout (see ``cdf_layout``)."""
    from cdflib.cdfwrite import CDF

    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    names = [v["name"] for v in variables]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate CDF variable names")
    spec = {"Majority": "row_major", "Encoding": "network_encoding", "Checksum": False, "Compressed": 0}
    tmp = path.with_name(path.stem + ".partial.cdf")
    tmp.unlink(missing_ok=True)
    writer = CDF(tmp, cdf_spec=spec)
    try:
        writer.write_globalattrs({key: {i: value for i, value in enumerate(np.atleast_1d(values).tolist())}
                                  if isinstance(values, (list, tuple)) else {0: values}
                                  for key, values in global_attrs.items()})
        for var in variables:
            data, width, dims, records = _prepare(var)
            if var["rec_vary"] and records == 0:
                raise ValueError(f"{var['name']}: zero records; do not write empty products")
            var_spec = {"Variable": var["name"], "Data_Type": var["type"], "Num_Elements": width,
                        "Rec_Vary": bool(var["rec_vary"]), "Dim_Sizes": dims, "Var_Type": "zVariable",
                        "Sparse": "no_sparse", "Compress": 0, "Block_Factor": 0}
            attrs = {}
            for key, value in var["attrs"].items():
                if value is None:
                    continue
                attrs[key] = _typed(value, var["type"]) if key in TYPED_ATTRS else value
            writer.write_var(var_spec, var_attrs=attrs, var_data=data)
    finally:
        writer.close()
    layout = cdf_layout(tmp)
    missing = set(names) - set(layout["variables"])
    if missing:
        tmp.unlink()
        raise ValueError(f"Variables absent from written CDF: {sorted(missing)}")
    tmp.rename(path)
    return layout


# --- internal record parser (CDF Internal Format Description v3.x) --------

def _read(f, offset, fmt):
    f.seek(offset)
    size = struct.calcsize(fmt)
    return struct.unpack(fmt, f.read(size))


def cdf_layout(path):
    """Return header length and each zVariable's contiguous data block.

    Raises if the file is not a single-file v3 CDF, uses rVariables, compression,
    sparse records, or stores any variable in more than one VVR.
    """
    path = Path(path)
    with path.open("rb") as f:
        magic1, magic2 = _read(f, 0, ">II")
        if magic1 != 0xCDF30001 or magic2 != 0x0000FFFF:
            raise ValueError(f"{path.name}: not an uncompressed single-file CDF v3 (magic {magic1:08x} {magic2:08x})")
        cdr_size, cdr_type, gdr_offset, version, release, encoding, flags = _read(f, 8, ">qiqiiii")
        if cdr_type != 1:
            raise ValueError("CDR not found at offset 8")
        if not flags & 1:
            raise ValueError("CDF is not row major")
        if not flags & 2:
            raise ValueError("CDF is not single-file")
        if encoding != 1:
            raise ValueError(f"CDF encoding {encoding} is not network (1)")
        gdr_size, gdr_type, rvdr_head, zvdr_head, adr_head, eof, nr_vars, num_attr, r_max, r_dims, nz_vars, uir_head = \
            _read(f, gdr_offset, ">qiqqqqiiiiiq")
        if gdr_type != 2:
            raise ValueError("GDR not found")
        if nr_vars:
            raise ValueError("rVariables present; CDF/A for PDS requires zVariables only")
        if uir_head:
            raise ValueError("Unused internal records present")
        file_size = path.stat().st_size
        variables = {}
        offset = zvdr_head
        while offset:
            (size, rtype, vdr_next, data_type, max_rec, vxr_head, vxr_tail, vflags, s_records,
             _b, _c, _f, num_elems, num, cpr_spr) = _read(f, offset, ">qiqiiqqiiiiiiiq")
            if rtype != 8:
                raise ValueError(f"Expected zVDR at {offset}, found record type {rtype}")
            (name_bytes,) = _read(f, offset + 84, ">256s")
            name = name_bytes.split(b"\x00", 1)[0].decode("ascii")
            (ndims,) = _read(f, offset + 340, ">i")
            dims = list(_read(f, offset + 344, f">{ndims}i")) if ndims else []
            if vflags & 4:
                raise ValueError(f"{name}: compressed variable")
            if s_records:
                raise ValueError(f"{name}: sparse records")
            blocks = []
            vxr = vxr_head
            while vxr:
                _s, vtype, vxr_next, n_entries, n_used = _read(f, vxr, ">qiqii")
                if vtype != 6:
                    raise ValueError(f"{name}: bad VXR")
                firsts = _read(f, vxr + 28, f">{n_entries}i")
                lasts = _read(f, vxr + 28 + 4 * n_entries, f">{n_entries}i")
                offs = _read(f, vxr + 28 + 8 * n_entries, f">{n_entries}q")
                for i in range(n_used):
                    blk_size, blk_type = _read(f, offs[i], ">qi")
                    if blk_type != 7:
                        raise ValueError(f"{name}: data block type {blk_type} is not an uncompressed VVR")
                    blocks.append((firsts[i], lasts[i], offs[i], blk_size))
                vxr = vxr_next
            if len(blocks) > 1:
                raise ValueError(f"{name}: data fragmented over {len(blocks)} VVRs")
            records = max_rec + 1
            element = 1 if data_type == CDF_CHAR else np.dtype(NUMPY_TYPES[data_type]).itemsize
            nbytes = records * int(np.prod(dims, dtype=np.int64)) * element * num_elems
            entry = dict(name=name, type=data_type, num_elements=num_elems, dims=dims, records=records,
                         rec_vary=bool(vflags & 1), offset=None, nbytes=nbytes)
            if blocks:
                first, last, vvr, blk_size = blocks[0]
                if first != 0 or last != max_rec:
                    raise ValueError(f"{name}: VVR covers records {first}-{last}, expected 0-{max_rec}")
                if blk_size - 12 < nbytes:
                    raise ValueError(f"{name}: VVR shorter than its data")
                entry["offset"] = vvr + 12
                if entry["offset"] + nbytes > file_size:
                    raise ValueError(f"{name}: data extend past end of file")
            elif records > 0:
                raise ValueError(f"{name}: records declared but no data stored")
            variables[name] = entry
            offset = vdr_next
        if len(variables) != nz_vars:
            raise ValueError("zVDR chain length disagrees with GDR")
    return dict(header_length=gdr_offset + gdr_size, file_size=file_size, version=f"{version}.{release}",
                variables=variables)


def read_array(path, entry):
    """Read a variable straight from its byte offset, as a PDS4 reader would."""
    with Path(path).open("rb") as f:
        f.seek(entry["offset"])
        raw = f.read(entry["nbytes"])
    if entry["type"] == CDF_CHAR:
        width = entry["num_elements"]
        return [raw[i:i + width].decode("ascii").rstrip("\x00 ") for i in range(0, len(raw), width)]
    shape = ([entry["records"]] if entry["rec_vary"] else []) + entry["dims"]
    return np.frombuffer(raw, dtype=NUMPY_TYPES[entry["type"]]).reshape(shape)
