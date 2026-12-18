"""Assemble the PDS4 bundle: product catalogue, per-day writing, calibration, document, collections."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import cdf as C
from . import labels as L
from . import products as P
from . import variables as V
from . import calibration_products as K

# --------------------------------------------------------------------------
# catalogue
# --------------------------------------------------------------------------

COLLECTIONS = {
    "data_mag_9hz_pcal": ("Data", "bundle_has_data_collection", "LP MAG pseudocalibrated native 9 Hz magnetic field"),
    "data_mag_9hz_raw": ("Data", "bundle_has_data_collection", "LP MAG native 9 Hz counts (uncalibrated)"),
    "data_mag_burst_raw": ("Data", "bundle_has_data_collection", "LP MAG native 18 Hz burst counts (uncalibrated)"),
    "data_er_3d": ("Data", "bundle_has_data_collection", "LP ER pseudocalibrated 3D electron flux"),
    "data_er_pad": ("Data", "bundle_has_data_collection", "LP ER approximate pseudocalibrated pitch-angle distributions"),
    "calibration": ("Calibration", "bundle_has_calibration_collection",
                    "LP MAG/ER pseudocalibration coefficient banks, applied MAG spin-offset fits and "
                    "time-corrected validation reference"),
    "document": ("Document", "bundle_has_document_collection", "LP MAG/ER pseudocalibration documentation"),
    "context": ("Context", "bundle_has_context_collection", "Context products referenced by this bundle"),
}


def collection_dir(name):
    """Bundle-relative directory of a collection: data collections go under data/ (data_mag_9hz_pcal ->
    data/mag_9hz_pcal); the collection ID in the LIDs keeps the full name."""
    return f"data/{name[len('data_'):]}" if name.startswith("data_") else name

MAG, ER = "MAG>Magnetometer", "ER>Electron Reflectometer"
PCAL, PP = "PCAL>Pseudocalibrated", "PP>Partially_Processed"    # ISTP Data_type of each product (default PCAL)
PRODUCTS = {
    "mag9": dict(collection="data_mag_9hz_pcal", source="lp_pcal_mag-9hz", descriptor=MAG, instruments=["mag"],
                 build=V.mag9_variables, purpose="Science", level="Calibrated", itype="Magnetic Fields (space)",
                 resolution="0.111 s (native 9 Hz real-time samples, not resampled)",
                 title="Lunar Prospector MAG Pseudocalibrated 9 Hz Magnetic Field {date}",
                 summary="Every native real-time MAG sample with collection UTC: original counts, applied local spin "
                         "offsets and, where an accepted empirical model applies, the field in SC and despun SCD frames."),
    "mag9raw": dict(collection="data_mag_9hz_raw", source="lp_raw_mag-9hz", descriptor=MAG, instruments=["mag"],
                    build=V.mag9raw_variables, purpose="Science", level="Partially Processed", data_type=PP,
                    itype="Magnetic Fields (space)", resolution="0.111 s (native 9 Hz real-time samples, not resampled)",
                    title="Lunar Prospector MAG 9 Hz Counts {date}",
                    summary="Every native real-time MAG sample with collection UTC as uncalibrated signed ADC counts, "
                            "with range, spin phase and quality flags. The same samples as lp_pcal_mag-9hz, which adds "
                            "the pseudocalibrated field where an accepted empirical model applies."),
    "burst": dict(collection="data_mag_burst_raw", source="lp_raw_mag-burst", descriptor=MAG, instruments=["mag"],
                  build=V.burst_variables, purpose="Science", level="Partially Processed", data_type=PP,
                  itype="Magnetic Fields (space)", resolution="0.056 s (native 18 Hz burst samples)",
                  title="Lunar Prospector MAG 18 Hz Burst Counts {date}",
                  summary="Native 18 Hz burst MAG counts, uncalibrated because no burst model passed independent "
                          "validation. Files are organised by playback (frame) UTC; collection UTC is given "
                          "where a bounded clock correlation covers it."),
    "er3d": dict(collection="data_er_3d", source="lp_pcal_er-3d", descriptor=ER, instruments=["er"],
                 build=V.er3d_variables, purpose="Science", level="Calibrated", itype="Particles (space)",
                 resolution="one 3D snapshot per accumulation (about 80 s)",
                 title="Lunar Prospector ER Pseudocalibrated 3D Electron Flux {date}",
                 summary="15-energy by 88-angle ER 3D distributions per accumulation with decompressed count "
                         "bounds and flux from the accepted empirical 3D response."),
    "erpad": dict(collection="data_er_pad", source="lp_pcal_er-pad", descriptor=ER, instruments=["er", "mag"],
                  build=V.erpad_variables, purpose="Science", level="Calibrated", itype="Particles (space)",
                  resolution="one record per energy step and sample (0.5 to 8 spins)",
                  title="Lunar Prospector ER Approximate Pseudocalibrated Pitch-Angle Distributions {date}",
                  summary="Real-time ER pitch-angle distributions (16 bins) with approximate geometry and a "
                          "held-out omnidirectional normalization; per-bin pitch response is not validated."),
    "offsets": dict(collection="calibration", source="lp_pcal_mag-offsets", descriptor=MAG, instruments=["mag"],
                    build=V.offsets_variables, purpose="Calibration", level="Derived", itype="Magnetic Fields (space)",
                    resolution="60 s fit windows",
                    title="Lunar Prospector MAG Applied Local Spin-Offset Fits {date}",
                    summary="The local x/y sensor-offset fits each processing shard applied to its MAG samples."),
}

CALIBRATION = {
    "mag-models": ("Lunar Prospector MAG Pseudocalibration Model Bank", ["mag"], MAG),
    "er-3d-response": ("Lunar Prospector ER 3D Effective Response Bank", ["er"], ER),
    "er-pad-models": ("Lunar Prospector ER PAD Normalization Bank", ["er"], ER),
    "er-energies": ("Lunar Prospector ER Sweep Energy Table", ["er"], ER),
    "validation-summary": ("Lunar Prospector MAG/ER Pseudocalibration Cohort Validation Summary", ["mag", "er"],
                           "MAGER>Magnetometer/Electron Reflectometer"),
}


def day_iso(day):
    return f"{day[:4]}-{day[4:6]}-{day[6:]}"


def lid(settings, collection, product=None):
    base = f"{settings['bundle_lid']}:{collection}"
    return f"{base}:{product}" if product else base


def label_meta(settings):
    return dict(author_list=settings["author_list"], publication_year=settings["publication_year"],
                release_date=settings["release_date"], modification_description=settings["modification_description"],
                keywords=settings.get("keywords", []))


def global_attrs(settings, *, source, descriptor, itype, title, file_id, resolution, text, day=None, data_type=PCAL):
    data_version = settings["data_version"]
    attrs = {
        "Project": "LP>Lunar Prospector",
        "Discipline": "Planetary Physics>Particles and Fields",
        "Source_name": "LP>Lunar Prospector",
        "Mission_group": "Lunar Prospector",
        "Data_type": data_type,
        "Descriptor": descriptor,
        "Instrument_type": itype,
        "Data_version": data_version,
        "Logical_source": source,
        "Logical_file_id": file_id,
        "Logical_source_description": title,
        "TITLE": title,
        "TEXT": text,
        "PI_name": settings["pi_name"],
        "PI_affiliation": settings["pi_affiliation"],
        "Generated_by": settings["generated_by"],
        "Generation_date": settings["release_date"].replace("-", ""),
        "Software_version": settings["software_version"],
        "Time_resolution": resolution,
        "Rules_of_use": settings["rules_of_use"],
        "Acknowledgement": settings["acknowledgement"],
        "Parents": [L.RAW_SOURCE] + L.ANCILLARY_SOURCES,
        "MODS": settings["modification_description"],
        "PDS_bundle_LID": settings["bundle_lid"],
        "Pipeline_run_fingerprint": settings["run_fingerprint"],
        "Calibration_bank_sha256": [f"{f['path']} {f['sha256']}" for f in settings["bank_manifest"]],
        "Caveat": settings["caveat"],
    }
    if day:
        attrs["Coverage_day"] = day_iso(day)
    return attrs


def file_stem(key, day, settings):
    return f"{PRODUCTS[key]['source']}_{day}_v{settings['data_version']}"


def write_day_product(bundle, key, day, arrays, settings):
    """Write one daily CDF + label. Returns inventory/summary info."""
    spec = PRODUCTS[key]
    stem = file_stem(key, day, settings)
    sub = "offsets/" if key == "offsets" else ""
    directory = Path(bundle) / collection_dir(spec["collection"]) / f"{sub}{day[:4]}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{stem}.cdf"
    for stale in (path, path.with_suffix(".xml")):
        stale.unlink(missing_ok=True)
    variables = spec["build"](arrays)
    title = spec["title"].format(date=day_iso(day))
    gattrs = global_attrs(settings, source=spec["source"], descriptor=spec["descriptor"], itype=spec["itype"],
                          title=title, file_id=stem, resolution=spec["resolution"],
                          text=[spec["summary"], settings["caveat"]], day=day, data_type=spec.get("data_type", PCAL))
    layout = C.write_cdf(path, gattrs, variables)
    fill = C.FILL[C.CDF_TIME_TT2000]
    starts = [a for a in (arrays.get("epoch_start"), arrays["epoch"]) if a is not None]
    stops = [a for a in (arrays.get("epoch_stop"), arrays["epoch"]) if a is not None]
    start = min(int(a[a != fill].min()) for a in starts if (a != fill).any())
    stop = max(int(a[a != fill].max()) for a in stops if (a != fill).any())
    product_lid = lid(settings, spec["collection"], stem.rsplit("_v", 1)[0].lower())
    references = [(lid(settings, "document", "lp_pcal_sis"), "data_to_document", "Software interface specification")]
    if key in ("mag9", "offsets"):
        references.append((lid(settings, "calibration", "lp_pcal_mag-models"), "data_to_calibration_product",
                           "Applied MAG model bank (model_index = record number)"))
    if key == "mag9":
        references.append((lid(settings, "calibration", f"lp_pcal_mag-offsets_{day}"), "data_to_calibration_product",
                           "Applied local spin-offset fits for this day"))
        references.append(("urn:nasa:pds:lp-mag-calibrated:data-lunarcrds", "data_to_calibrated_product",
                           "5-s PDS vectors used to train and validate the MAG models"))
    if key in ("er3d", "erpad"):
        references.append((lid(settings, "calibration", "lp_pcal_er-3d-response"), "data_to_calibration_product",
                           "Applied ER 3D response bank (response_index = record number)"))
        references.append((lid(settings, "calibration", "lp_pcal_er-energies"), "data_to_calibration_product",
                           "ER sweep energy table"))
        references.append(("urn:nasa:pds:lp-er-calibrated:data-3deleflux", "data_to_calibrated_product",
                           "PDS 3D electron flux used to train and validate the ER response"))
    if key == "erpad":
        references.append((lid(settings, "calibration", "lp_pcal_er-pad-models"), "data_to_calibration_product",
                           "Applied PAD normalization bank (normalization_index = record number)"))
    xml = L.observational_label(
        lid=product_lid, vid=settings["product_vid"], title=title, path=path, layout=layout, variables=variables,
        start=C.tt2000_to_iso(start)[0], stop=C.tt2000_to_iso(stop)[0],
        summary=(spec["purpose"], spec["level"], spec["summary"]), instruments=spec["instruments"],
        meta=label_meta(settings), references=references)
    path.with_suffix(".xml").write_text(xml)
    return dict(product=key, day=day, lidvid=f"{product_lid}::{settings['product_vid']}",
                collection=spec["collection"], file=str(path.relative_to(bundle)), records=int(len(arrays["epoch"])),
                bytes=layout["file_size"], start=start, stop=stop)


def write_calibration_banks(bundle, settings, banks, calibration_dir, model_ids):
    builders = {
        "mag-models": lambda: K.mag_models_variables(banks, model_ids),
        "er-3d-response": lambda: K.er_response_variables(banks),
        "er-pad-models": lambda: K.pad_models_variables(banks),
        "er-energies": lambda: K.energy_table_variables(Path(calibration_dir) / "er_energy_bins.tab"),
        "validation-summary": lambda: K.validation_summary_variables(calibration_dir),
    }
    out = []
    directory = Path(bundle) / "calibration"
    directory.mkdir(parents=True, exist_ok=True)
    for name, build in builders.items():
        title, instruments, descriptor = CALIBRATION[name]
        stem = f"lp_pcal_{name}_v{settings['data_version']}"
        path = directory / f"{stem}.cdf"
        for stale in (path, path.with_suffix(".xml")):
            stale.unlink(missing_ok=True)
        variables = build()
        text = [f"{title}. Record order is the index used by the science products.", settings["caveat"]]
        layout = C.write_cdf(path, global_attrs(settings, source=f"lp_pcal_{name}", descriptor=descriptor,
                                                itype="Magnetic Fields (space)" if "mag" in instruments else
                                                "Particles (space)", title=title, file_id=stem,
                                                resolution="calibration bank", text=text), variables)
        epochs = np.concatenate([np.asarray(v["data"], np.int64).ravel() for v in variables
                                 if v["type"] == C.CDF_TIME_TT2000])
        epochs = epochs[epochs != C.FILL[C.CDF_TIME_TT2000]]
        product_lid = lid(settings, "calibration", f"lp_pcal_{name}")
        xml = L.observational_label(
            lid=product_lid, vid=settings["product_vid"], title=title, path=path, layout=layout, variables=variables,
            start=C.tt2000_to_iso(epochs.min())[0], stop=C.tt2000_to_iso(epochs.max())[0],
            summary=("Calibration", "Derived", title), instruments=instruments, meta=label_meta(settings),
            references=[(lid(settings, "document", "lp_pcal_sis"), "data_to_document",
                         "Software interface specification")], sources=False)
        path.with_suffix(".xml").write_text(xml)
        out.append(dict(product=name, lidvid=f"{product_lid}::{settings['product_vid']}", collection="calibration",
                        file=str(path.relative_to(bundle)), records=None, start=int(epochs.min()),
                        stop=int(epochs.max()), variables=variables))
    return out


REFERENCE_CORRECTIONS = {
    # stem: (report written by scripts/pds_release/correct_reference.py, source label, title)
    "lp_pcal_mag-5s-ref-corrected_19990130": (
        "MA990130_corrected.json", "MA990130.xml",
        "Lunar Prospector MAG Five-Second SSE/SEL Data for 1999-01-30, Time-Corrected Reference"),
}


def write_reference_corrections(bundle, settings, reference_dir):
    """Copy manually corrected PDS reference tables into calibration/reference/ with PDS4 labels.

    The table layout is the source product's own Table_Character (record count updated); the label points to
    the source product and to the SIS, which documents the correction.
    """
    import re
    import shutil
    reference_dir = Path(reference_dir)
    directory = Path(bundle) / "calibration" / "reference"
    directory.mkdir(parents=True, exist_ok=True)
    out = []
    for stem, (report_name, source_label, title) in REFERENCE_CORRECTIONS.items():
        report = json.loads((reference_dir / report_name).read_text())
        table_in = reference_dir / report_name.replace(".json", ".TAB")
        if hashlib.sha256(table_in.read_bytes()).hexdigest() != report["sha256"]:
            raise ValueError(f"{table_in} does not match its correction report")
        path = directory / f"{stem}_v{settings['data_version']}.tab"
        shutil.copyfile(table_in, path)
        source = (reference_dir / "source" / source_label).read_text()
        table = re.search(r"<Table_Character>.*?</Table_Character>", source, re.S).group(0)
        table, n = re.subn(r"<records>\d+</records>", f"<records>{report['rows_out']}</records>", table)
        if n != 1 or re.search(r"</?\w+:", table):   # only default-namespace (pds) elements can be copied
            raise ValueError("unexpected Table_Character in the source label")
        product_lid = lid(settings, "calibration", stem)
        meta = dict(label_meta(settings), modification_description=(
            f"Time-corrected copy of {report['source_lidvid']}: rows after the 1999-01-30T12:08 UTC telemetry "
            f"frame-counter rollover shifted by +{report['shift_s']} s, positions re-evaluated at the corrected "
            "time, the straddling row and rows duplicating the next day removed. Caught in validation of this "
            "bundle and corrected manually; see the SIS, section 2."))
        description = ("PDS five-second lunar-coordinate MAG reference for 1999-01-30 with the archive time-tag "
                       "defect corrected; used to validate the 9 Hz pseudocalibrated products.")
        refs = L._ref(lid(settings, "document", "lp_pcal_sis"), "data_to_document", indent="    ",
                      comment="Software interface specification; section 2 documents this correction")
        refs += ["    <Source_Product_Internal>",
                 f"      <lidvid_reference>{L.x(report['source_lidvid'])}</lidvid_reference>",
                 "      <reference_type>data_to_calibrated_source_product</reference_type>",
                 f"      <comment>{L.x('Original PDS PPI product (' + report['source_url'] + ')')}</comment>",
                 "    </Source_Product_Internal>"]
        xml = [L._head("Product_Observational"),
               L.identification(product_lid, settings["product_vid"], title, "Product_Observational", meta),
               L.context_block("Observation_Area", ["mag"], "data", start=report["start"], stop=report["stop"],
                               summary=("Calibration", "Calibrated", description)),
               "  <Reference_List>\n" + "\n".join(refs) + "\n  </Reference_List>\n",
               "\n".join(["  <File_Area_Observational>", "    <File>",
                          f"      <file_name>{L.x(path.name)}</file_name>",
                          f"      <creation_date_time>{L.now_iso()}</creation_date_time>",
                          f'      <file_size unit="byte">{path.stat().st_size}</file_size>',
                          f"      <md5_checksum>{L.md5(path)}</md5_checksum>", "    </File>",
                          "    " + table, "  </File_Area_Observational>", "</Product_Observational>"]) + "\n"]
        path.with_suffix(".xml").write_text("".join(xml))
        out.append(dict(product=stem, lidvid=f"{product_lid}::{settings['product_vid']}", collection="calibration",
                        file=str(path.relative_to(bundle))))
    return out


def write_collections(bundle, settings, members, start, stop):
    """``members`` maps collection -> list of lidvids (primary)."""
    results = []
    for name, (ctype, rtype, description) in COLLECTIONS.items():
        directory = Path(bundle) / collection_dir(name)
        directory.mkdir(parents=True, exist_ok=True)
        if name == "context":
            listed = [("S", f"{lid_}::{vid}") for lid_, vid in L.CONTEXT_LIDVIDS.items()]
        else:
            listed = [("P", m) for m in sorted(members.get(name, []))]
        if not listed:
            continue
        collection_lid = lid(settings, name)
        xml = L.collection_label(
            lid=collection_lid, vid=settings["collection_vid"], title=f"{description} Collection",
            collection_type=ctype, inventory_path=directory / f"collection_{name}.csv", members=listed,
            meta=label_meta(settings), description=description,
            instruments=("mag", "er"), start=C.tt2000_to_iso(start)[0], stop=C.tt2000_to_iso(stop)[0])
        (directory / f"collection_{name}.xml").write_text(xml)
        results.append((f"{collection_lid}::{settings['collection_vid']}", rtype))
    return results


def write_bundle(bundle, settings, collections, start, stop, readme_text):
    readme = Path(bundle) / "readme.txt"
    readme.write_bytes(readme_text.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8"))
    xml = L.bundle_label(lid=settings["bundle_lid"], vid=settings["bundle_vid"], title=settings["bundle_title"],
                         readme_path=readme, collections=collections, meta=label_meta(settings),
                         description=settings["bundle_description"], start=C.tt2000_to_iso(start)[0],
                         stop=C.tt2000_to_iso(stop)[0])
    (Path(bundle) / f"bundle_{settings['bundle_lid'].rsplit(':', 1)[-1]}.xml").write_text(xml)


def package_hash():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True, default=str))
    tmp.rename(path)
