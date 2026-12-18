"""Software Interface Specification (UTF-8 text) generated from the same variable definitions as the CDFs."""

import textwrap

import numpy as np

from . import cdf as C
from . import labels as L
from .products import CALIBRATION_STATUS, QUALITY_BITS, MAG9_BITS, BURST_BITS, ER_BITS

TYPE = {C.CDF_INT1: "INT1", C.CDF_INT2: "INT2", C.CDF_INT4: "INT4", C.CDF_INT8: "INT8", C.CDF_UINT1: "UINT1",
        C.CDF_UINT2: "UINT2", C.CDF_UINT4: "UINT4", C.CDF_REAL4: "REAL4", C.CDF_REAL8: "REAL8",
        C.CDF_TIME_TT2000: "TT2000", C.CDF_CHAR: "CHAR"}


def _wrap(text, indent=0, width=100):
    return textwrap.fill(" ".join(str(text).split()), width=width, initial_indent=" " * indent,
                         subsequent_indent=" " * indent)


def _section(title):
    return f"\n{title}\n{'=' * len(title)}\n"


def _variables(variables):
    lines = []
    for v in variables:
        data = v["data"]
        if v["type"] == C.CDF_CHAR:
            n = len(np.atleast_1d(data))
            shape = f"[{n}] strings" if not v["rec_vary"] else "[record] string"
        else:
            dims = list(np.asarray(data).shape[1:] if v["rec_vary"] else np.asarray(data).shape)
            shape = "[record" + "".join(f", {d}" for d in dims) + "]" if v["rec_vary"] else f"{dims or [1]} (NRV)"
        units = v["attrs"].get("UNITS", " ").strip()
        head = f"  {v['name']}  {TYPE[v['type']]} {shape}" + (f"  [{units}]" if units else "")
        lines.append(head)
        lines.append(_wrap(v["attrs"].get("CATDESC", ""), 6))
        if v["attrs"].get("VAR_NOTES") and "bit " not in v["attrs"]["VAR_NOTES"] \
                and not v["attrs"]["VAR_NOTES"].startswith("0 calibrated"):
            lines.append(_wrap("Note: " + v["attrs"]["VAR_NOTES"], 6))
    return "\n".join(lines)


def sis_text(settings, catalogue, examples, calibration, accounting, failures, clock_only, members):
    out = [settings["bundle_title"], "=" * len(settings["bundle_title"]),
           f"Software Interface Specification, bundle {settings['bundle_lid']}::{settings['bundle_vid']}",
           f"Prepared by {settings['author_list']} ({settings['release_date']}). Software {settings['software_version']}."]
    out.append(_section("1. Overview"))
    out.append(_wrap(settings["bundle_description"]))
    out.append("")
    out.append(_wrap(settings["caveat"]))
    out.append(_section("2. Provenance"))
    out.append(_wrap(
        "Inputs are the PDS3 Lunar Prospector Level-0 volumes LP_0001-LP_0019 held by the PDS PPI Node: merged "
        f"MAG/ER telemetry ({L.RAW_SOURCE}) and the sun-pulse, attitude and command ancillary data sets "
        f"({', '.join(L.ANCILLARY_SOURCES)}). The moonbroom pipeline decodes the telemetry in shards of 1800 "
        "records with 128 context records, reconstructs collection UTC with SPICE (lp_ask trajectory kernels, "
        "naif0012.tls, de440s.bsp; receiver EARTH; 2 s data-system delay), reconstructs spin phase from sun "
        "pulses, fits local MAG spin offsets and applies the accepted empirical coefficient banks. Every shard "
        "owns its frames, so no record appears in two shards."))
    out.append("")
    out.append(_wrap(f"Pipeline run fingerprint {settings['run_fingerprint']}. Coefficient banks (SHA-256):"))
    for item in settings["bank_manifest"]:
        out.append(f"  {item['path']}  {item['sha256']}")
    out.append("")
    out.append(_wrap(
        "The banks were trained against, and validated on held-out dates of, the PDS4 calibrated products "
        "lp-mag-calibrated (DOI 10.17189/464x-ns37; collection data-lunarcrds 10.17189/aa6m-k379) and "
        "lp-er-calibrated (DOI 10.17189/am8w-aa39; collection data-3deleflux 10.17189/ze5j-k897). They are "
        "empirical calibration-transfer models, not the missing flight calibration tables."))
    out.append("")
    out.append(_wrap(
        "Reference-archive timing defect, 1999-01-30 (caught in validation, manually corrected). Mission-wide "
        "validation of the 9 Hz MAG products against the five-second lunar-coordinate product (lp-mag-calibrated, "
        "data-lunarcrds) found that MA990130.TAB is mistimed after the 24-bit telemetry frame-counter rollover at "
        "1999-01-30T12:08 UTC: rows from 12:06:57.5 to the end of the file are time-tagged 128.4 s early (fitted "
        "128.375 s). The offset was found by a lag scan against the 9 Hz field, which restores five-second "
        "agreement to a median of 0.008 nT, and was confirmed independently by the archive's own sun/eclipse flag "
        "(ISUN): its lunar-shadow transitions lead SPICE geometry by 122-134 s after the rollover and agree within "
        "19 s before it. Archive rows that the shift moves past midnight agree with MA990131.TAB, which is "
        "correctly timed. The products in this bundle are not affected: their UTC is derived from per-frame "
        "Earth-receive times, which are continuous across the rollover, and their sun-pulse loss at shadow entry "
        "and exit keeps the same relation to the geometry before and after it. No coefficient bank was trained or "
        "validated on 1999-01-30. For the validation the archive file was corrected manually: Time and Decimal "
        "Day of the shifted rows +128.4 s; spacecraft positions re-evaluated at the corrected time (interpolated "
        "from the archive's own position table, or SPICE plus the local archive-minus-SPICE offset across gaps "
        "longer than 10 s); field components, B_RMS and ISUN unchanged; the window straddling the jump "
        "(12:06:57.5) and 26 rows duplicating MA990131.TAB removed. The corrected file is included in the "
        "calibration collection as calibration/reference/lp_pcal_mag-5s-ref-corrected_19990130_v01.tab, in the "
        "original table layout, with a label referencing the original product; users of the five-second archive "
        "for this date should use it in place of MA990130.TAB."))
    out.append(_section("3. Bundle structure"))
    for name, lidvids in members.items():
        out.append(f"  {name:16s} {len(lidvids):6d} products")
    out.append("")
    out.append(_wrap("Science and daily calibration files are named <logical_source>_YYYYMMDD_v<version>.cdf "
                     "and grouped in YYYY subdirectories; each has a PDS4 label of the same name (.xml). Static "
                     "calibration banks are in calibration/, daily applied offset fits in calibration/offsets/."))
    out.append(_section("4. File format"))
    out.append(_wrap(
        "CDF 3.9, single file, network (big-endian) encoding, row major, zVariables only, no compression, no "
        "sparse records, each variable stored as one contiguous block. This meets the PDS appendix of the CDF-A "
        "specification v1.0. The PDS4 label describes the CDF internal records at the start of the file as a "
        "Header object and every variable as an Array at its byte offset, so the data can be read without a "
        "CDF library. Character variables are UnsignedByte arrays [strings, characters], space padded. "
        "ISTP/IACG attributes (CATDESC, UNITS, FILLVAL, VALIDMIN/MAX, DEPEND_i, LABL_PTR_i, VAR_TYPE, "
        "VAR_NOTES) are in the CDF; FILLVAL is the label's missing_constant. Fill values: -1.0E31 for reals, "
        "the most negative value for signed and the largest value for unsigned integers."))
    out.append("")
    out.append(_wrap(
        "Epoch and all time variables are CDF_TIME_TT2000: signed nanoseconds since 2000-01-01T12:00:00 TT, "
        "including leap seconds. The 1998-12-31T23:59:60 leap second falls inside the mission and is "
        "represented exactly. Time_Coordinates in the labels are UTC."))
    out.append(_section("5. Products"))
    for key, spec in catalogue.items():
        title = spec["title"].format(date="YYYY-MM-DD")
        out.append(f"\n5.{list(catalogue).index(key) + 1} {title}\n")
        out.append(_wrap(f"Logical source {spec['source']}; collection {spec['collection']}; processing level "
                         f"{spec['level']}; time resolution {spec['resolution']}.", 2))
        out.append(_wrap(spec["summary"], 2))
        if key in examples:
            out.append("\n  Variables:")
            out.append(_variables(examples[key]))
    out.append(_section("6. Calibration banks"))
    for name, item in calibration.items():
        out.append(f"\n  lp_pcal_{name}  ({item['title']})")
        out.append(_variables(item["variables"]))
    out.append(_section("7. Quality flags (quality_flags, uint32)"))
    out.append(_wrap("A set bit means the condition applies. MAG products use bits "
                     f"{', '.join(str(b) for b, n, *_ in QUALITY_BITS if n in MAG9_BITS)}; burst adds bit 24; ER "
                     "products use bits "
                     f"{', '.join(str(b) for b, n, *_ in QUALITY_BITS if n in ER_BITS)} (OR over the cells of "
                     "the record). Bits not listed for a product are always 0."))
    for bit, name, column, invert, text in QUALITY_BITS:
        out.append(f"  bit {bit:2d}  {name:30s} {text}")
    out.append(_section("8. MAG calibration_status codes"))
    out.append(_wrap("Reason a sample is or is not calibrated, the first failing check in the order: telemetry "
                     "quality, raw values, UTC, spin phase, local offset, range model."))
    for code, name in enumerate(CALIBRATION_STATUS):
        out.append(f"  {code:2d}  {name}")
    out.append(_section("9. Coverage, exclusions and known gaps"))
    for key, value in sorted(accounting.items()):
        out.append(f"  {key:45s} {value}")
    out.append("")
    out.append(_wrap(
        "Records without UTC cannot be placed in daily files and are excluded (counted above). These are mainly "
        "the clock-only shards outside trajectory-kernel coverage (kernels end 1999-07-30) and ER burst "
        "accumulations, whose collection time is unknown. Burst MAG files are organised by playback frame UTC, "
        "so every burst sample with a playback time is included."))
    out.append("")
    out.append(_wrap(
        "UTC irregularities (quality bit 28). Frame UTC is derived from the archive Earth-receive time tag of "
        "each 2-s telemetry frame, and sample UTC is interpolated between frames by spacecraft clock. Isolated "
        "ERT tags in the merged files are occasionally wrong (e.g. M9833501.B records 3202-3203 step +4 s then "
        "+7 ms for consecutive frames), which shifts one frame and stretches or squeezes the samples around it "
        "(18 MAG samples can fall within a few ms). Per shard, frames whose UTC-minus-clock offset departs from "
        "the running median of 15 neighbouring frames by more than 20 ms are marked, and every record timed "
        "from an interval touching a marked frame carries bit 28. For burst MAG the bit refers to the playback "
        "frame only. Times are not corrected; spacecraft clock (clock_s and related variables) is unaffected. "
        "Counts: frames_utc_irregular and *_utc_irregular in the table above."))
    out.append(f"\n  Clock-only shards (no UTC; {len(clock_only)}):")
    for shard in clock_only:
        out.append(f"    {shard}")
    out.append(f"\n  Shards that failed processing deterministically ({len(failures)}); their records are absent:")
    for shard, error in failures:
        out.append(f"    {shard}: {error}")
    out.append(_section("10. Citation and rules of use"))
    out.append(_wrap(settings["rules_of_use"]))
    out.append(_wrap(settings["acknowledgement"]))
    return "\n".join(out) + "\n"
