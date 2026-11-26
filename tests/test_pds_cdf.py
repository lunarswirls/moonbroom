import numpy as np
import pytest

cdflib = pytest.importorskip("cdflib")

from moonbroom.pds import cdf as C
from moonbroom.pds.products import tt2000_day


def test_tt2000_matches_cdflib_across_1998_leap_second():
    iso = ["1998-12-31T23:59:59.500000Z", "1998-12-31T23:59:60.500000Z", "1999-01-01T00:00:00.500000Z",
           "1998-06-01T00:00:00Z", None]
    values = C.utc_iso_to_tt2000(iso)
    expected = [cdflib.cdfepoch.compute_tt2000(p) for p in
                ([1998, 12, 31, 23, 59, 59, 500, 0, 0], [1998, 12, 31, 23, 59, 60, 500, 0, 0],
                 [1999, 1, 1, 0, 0, 0, 500, 0, 0], [1998, 6, 1, 0, 0, 0, 0, 0, 0])]
    assert list(values[:4]) == [int(e) for e in expected]
    assert values[4] == C.FILL[C.CDF_TIME_TT2000]
    assert C.tt2000_to_iso(values[:3]) == ["1998-12-31T23:59:59.500Z", "1998-12-31T23:59:60.500Z",
                                           "1999-01-01T00:00:00.500Z"]
    assert list(tt2000_day(values[:3])) == ["19981231", "19981231", "19990101"]


def test_written_cdf_is_contiguous_and_readable_by_offset(tmp_path):
    n = 50
    variables = [
        C.variable("Epoch", C.utc_iso_to_tt2000(["1998-12-12T00:00:00Z"] * n) + np.arange(n) * 10**8,
                   C.CDF_TIME_TT2000, {"FILLVAL": C.FILL[C.CDF_TIME_TT2000]}),
        C.variable("B", np.random.default_rng(1).normal(size=(n, 3)).astype(np.float32), C.CDF_REAL4,
                   {"FILLVAL": C.FILL[C.CDF_REAL4], "DEPEND_0": "Epoch"}),
        C.variable("cube", np.arange(n * 15 * 88, dtype=np.uint8).reshape(n, 15, 88) % 200, C.CDF_UINT1, {}),
        C.variable("label", ["Bx", "By", "Bz long"], C.CDF_CHAR, {}, rec_vary=False),
    ]
    path = tmp_path / "t.cdf"
    layout = C.write_cdf(path, {"Project": "LP"}, variables)
    reader = cdflib.CDF(path)
    info = reader.cdf_info()
    assert info.Encoding == 1 and info.Majority == "Row_major" and not info.Compressed
    for var in variables[:3]:
        entry = layout["variables"][var["name"]]
        assert reader.varinq(var["name"]).Compress == 0
        np.testing.assert_array_equal(C.read_array(path, entry), reader.varget(var["name"]))
    assert C.read_array(path, layout["variables"]["label"]) == ["Bx", "By", "Bz long"]
    offsets = sorted((e["offset"], e["nbytes"]) for e in layout["variables"].values())
    assert offsets[0][0] >= layout["header_length"]
    assert all(a + n_ <= b for (a, n_), (b, _) in zip(offsets, offsets[1:]))


def test_compressed_cdf_is_rejected(tmp_path):
    from cdflib.cdfwrite import CDF
    path = tmp_path / "c.cdf"
    writer = CDF(path, cdf_spec={"Compressed": 0, "Encoding": "network_encoding"})
    writer.write_var({"Variable": "x", "Data_Type": C.CDF_REAL8, "Num_Elements": 1, "Rec_Vary": True,
                      "Dim_Sizes": [], "Compress": 6}, var_data=np.zeros(5000))
    writer.close()
    with pytest.raises(ValueError):
        C.cdf_layout(path)
