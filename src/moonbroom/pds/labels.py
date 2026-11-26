"""PDS4 (IM 1.26.0.0, schema 1Q00) labels for CDF/A products, collections and the bundle.

Every CDF variable becomes an Array_1D/2D/3D at the byte offset recovered by
cdf.cdf_layout, so PDS4 tools can read the data without a CDF library. The
CDF internal records before the first data block are described by a Header
object (parsing_standard_id 'CDF 3.x ISTP/IACG').
"""

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from . import cdf as C

IM_VERSION = "1.26.0.0"
SCHEMA = "1Q00"
NAMESPACE = "http://pds.nasa.gov/pds4/pds/v1"
SCHEMA_URL = f"https://pds.nasa.gov/pds4/pds/v1/PDS4_PDS_{SCHEMA}"

CONTEXT = {
    "investigation": ("Lunar Prospector", "Mission", "urn:nasa:pds:context:investigation:mission.lunar_prospector"),
    "host": ("Lunar Prospector", "Host", "urn:nasa:pds:context:instrument_host:spacecraft.lp"),
    "mag": ("Magnetometer", "Instrument", "urn:nasa:pds:context:instrument:lp.mag"),
    "er": ("Electron Reflectometer", "Instrument", "urn:nasa:pds:context:instrument:lp.er"),
    "target": ("Moon", "Satellite", "urn:nasa:pds:context:target:satellite.earth.moon"),
}
CONTEXT_LIDVIDS = {  # versions found in the PDS registry 2026-11-26
    CONTEXT["investigation"][2]: "2.1", CONTEXT["host"][2]: "1.3", CONTEXT["mag"][2]: "1.2",
    CONTEXT["er"][2]: "1.2", CONTEXT["target"][2]: "1.2",
}
RAW_SOURCE = "LP-L-ENG/GRS/NS/APS/MAG/ER-1-MDR-V1.0"
ANCILLARY_SOURCES = ["LP-L-ENG-6-SUNPULSE-V1.0", "LP-L-ENG-6-ATTITUDE-V1.0", "LP-L-ENG-6-COMMAND-V1.0"]


def x(text):
    return escape(str(text), {'"': "&quot;"})


def md5(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _number(value, cdf_type):
    if cdf_type in (C.CDF_REAL4, C.CDF_REAL8):
        value = float(np.float32(value)) if cdf_type == C.CDF_REAL4 else float(value)
        return repr(value).replace("e+", "E").replace("e-", "E-").replace("inf", "INF")
    return str(int(value))


def _head(product_class, schematron=True):
    model = (f'<?xml-model href="{SCHEMA_URL}.sch" schematypens="http://purl.oclc.org/dsdl/schematron"?>\n'
             if schematron else "")
    return (f'<?xml version="1.0" encoding="UTF-8"?>\n{model}'
            f'<{product_class} xmlns="{NAMESPACE}" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"\n'
            f'    xsi:schemaLocation="{NAMESPACE} {SCHEMA_URL}.xsd">\n')


def identification(lid, vid, title, product_class, meta, *, citation=None, modification=True):
    lines = ["  <Identification_Area>", f"    <logical_identifier>{x(lid)}</logical_identifier>",
             f"    <version_id>{x(vid)}</version_id>", f"    <title>{x(title)}</title>",
             f"    <information_model_version>{IM_VERSION}</information_model_version>",
             f"    <product_class>{product_class}</product_class>"]
    if citation:
        lines += ["    <Citation_Information>", f"      <author_list>{x(meta['author_list'])}</author_list>",
                  f"      <publication_year>{meta['publication_year']}</publication_year>"]
        lines += [f"      <keyword>{x(k)}</keyword>" for k in meta.get("keywords", [])]
        lines += [f"      <description>{x(citation)}</description>", "    </Citation_Information>"]
    if modification:
        lines += ["    <Modification_History>", "      <Modification_Detail>",
                  f"        <modification_date>{meta['release_date']}</modification_date>",
                  f"        <version_id>{x(vid)}</version_id>",
                  f"        <description>{x(meta['modification_description'])}</description>",
                  "      </Modification_Detail>", "    </Modification_History>"]
    return "\n".join(lines + ["  </Identification_Area>"]) + "\n"


def _ref(lid, rtype, indent="      ", comment=None):
    out = [f"{indent}<Internal_Reference>", f"{indent}  <lid_reference>{x(lid)}</lid_reference>",
           f"{indent}  <reference_type>{rtype}</reference_type>"]
    if comment:
        out.append(f"{indent}  <comment>{x(comment)}</comment>")
    return out + [f"{indent}</Internal_Reference>"]


def context_block(element, instruments, prefix, *, start=None, stop=None, summary=None):
    """Observation_Area (prefix 'data') or Context_Area (prefix 'collection'/'bundle'/'document')."""
    lines = [f"  <{element}>"]
    if start is not None:
        lines += ["    <Time_Coordinates>", f"      <start_date_time>{start}</start_date_time>",
                  f"      <stop_date_time>{stop}</stop_date_time>", "    </Time_Coordinates>"]
    if summary is not None:
        purpose, level, description = summary
        lines += ["    <Primary_Result_Summary>", f"      <purpose>{purpose}</purpose>",
                  f"      <processing_level>{level}</processing_level>",
                  f"      <description>{x(description)}</description>", "    </Primary_Result_Summary>"]
    name, kind, lid = CONTEXT["investigation"]
    lines += ["    <Investigation_Area>", f"      <name>{name}</name>", f"      <type>{kind}</type>",
              *_ref(lid, f"{prefix}_to_investigation"), "    </Investigation_Area>"]
    lines += ["    <Observing_System>"]
    for key in ["host"] + list(instruments):
        name, kind, lid = CONTEXT[key]
        lines += ["      <Observing_System_Component>", f"        <name>{name}</name>", f"        <type>{kind}</type>",
                  *_ref(lid, "is_instrument_host" if key == "host" else "is_instrument", indent="        "),
                  "      </Observing_System_Component>"]
    lines += ["    </Observing_System>"]
    name, kind, lid = CONTEXT["target"]
    lines += ["    <Target_Identification>", f"      <name>{name}</name>", f"      <type>{kind}</type>",
              *_ref(lid, f"{prefix}_to_target"), "    </Target_Identification>", f"  </{element}>"]
    return "\n".join(lines) + "\n"


def _array(entry, var):
    attrs = var["attrs"]
    char = entry["type"] == C.CDF_CHAR
    axes = []
    if entry["rec_vary"]:
        axes.append(("record", entry["records"]))
    names = var.get("axis_names") or []
    for i, size in enumerate(entry["dims"]):
        axes.append((names[i] if i < len(names) else f"dim{i + 1}", size))
    if char:
        axes.append(("character", entry["num_elements"]))
    if not axes:
        axes.append(("value", 1))
    n = len(axes)
    cls = {1: "Array_1D", 2: "Array_2D", 3: "Array_3D"}.get(n, "Array")
    description = attrs.get("CATDESC", "")
    if attrs.get("VAR_NOTES"):
        description += ". " + attrs["VAR_NOTES"]
    if entry["type"] == C.CDF_TIME_TT2000:
        description += ". CDF_TIME_TT2000: signed nanoseconds since J2000 (2000-01-01T12:00:00 TT), leap seconds included"
    if char:
        description += ". CDF_CHAR fixed-length ASCII strings, space padded"
    lines = [f"    <{cls}>", f"      <name>{x(var['name'])}</name>",
             f"      <local_identifier>{x(var['name'])}</local_identifier>",
             f'      <offset unit="byte">{entry["offset"]}</offset>', f"      <axes>{n}</axes>",
             "      <axis_index_order>Last Index Fastest</axis_index_order>",
             f"      <description>{x(description)}</description>",
             "      <Element_Array>", f"        <data_type>{C.PDS_TYPES[entry['type']]}</data_type>"]
    unit = attrs.get("UNITS", " ").strip()
    if unit and not char:
        lines.append(f"        <unit>{x(unit)}</unit>")
    lines.append("      </Element_Array>")
    for i, (name, size) in enumerate(axes, start=1):
        lines += ["      <Axis_Array>", f"        <axis_name>{x(name)}</axis_name>",
                  f"        <elements>{size}</elements>", f"        <sequence_number>{i}</sequence_number>",
                  "      </Axis_Array>"]
    if not char and "FILLVAL" in attrs:
        lines += ["      <Special_Constants>",
                  f"        <missing_constant>{_number(attrs['FILLVAL'], entry['type'])}</missing_constant>"]
        if "VALIDMAX" in attrs:
            lines.append(f"        <valid_maximum>{_number(attrs['VALIDMAX'], entry['type'])}</valid_maximum>")
        if "VALIDMIN" in attrs:
            lines.append(f"        <valid_minimum>{_number(attrs['VALIDMIN'], entry['type'])}</valid_minimum>")
        lines.append("      </Special_Constants>")
    lines.append(f"    </{cls}>")
    return lines


def observational_label(*, lid, vid, title, path, layout, variables, start, stop, summary, instruments, meta,
                        references=(), sources=True):
    """Product_Observational for one CDF. ``references`` = [(lid, reference_type, comment)]."""
    path = Path(path)
    out = [_head("Product_Observational"), identification(lid, vid, title, "Product_Observational", meta),
           context_block("Observation_Area", instruments, "data", start=start, stop=stop, summary=summary)]
    refs = []
    for ref_lid, rtype, comment in references:
        refs += _ref(ref_lid, rtype, indent="    ", comment=comment)
    if sources:
        for identifier, rtype, text in [(RAW_SOURCE, "data_to_raw_source_product",
                                         "PDS3 merged MAG/ER Level-0 telemetry, PPI volumes LP_0001-LP_0019")] + \
                [(s, "data_to_derived_source_product", "PDS3 ancillary data on the same volumes")
                 for s in ANCILLARY_SOURCES]:
            refs += ["    <Source_Product_External>",
                     f"      <external_source_product_identifier>{x(identifier)}</external_source_product_identifier>",
                     f"      <reference_type>{rtype}</reference_type>",
                     f"      <description>{x(text)}</description>", "    </Source_Product_External>"]
    if refs:
        out.append("  <Reference_List>\n" + "\n".join(refs) + "\n  </Reference_List>\n")
    vars_by_name = {v["name"]: v for v in variables}
    entries = sorted(layout["variables"].values(), key=lambda e: e["offset"])
    lines = ["  <File_Area_Observational>", "    <File>", f"      <file_name>{x(path.name)}</file_name>",
             f"      <creation_date_time>{meta.get('creation_date_time') or now_iso()}</creation_date_time>",
             f'      <file_size unit="byte">{path.stat().st_size}</file_size>',
             f"      <md5_checksum>{md5(path)}</md5_checksum>", "    </File>",
             "    <Header>", "      <name>CDF internal records</name>", '      <offset unit="byte">0</offset>',
             f'      <object_length unit="byte">{layout["header_length"]}</object_length>',
             f"      <parsing_standard_id>CDF {layout['version']} ISTP/IACG</parsing_standard_id>",
             "      <description>CDF magic number, CDF descriptor record and global descriptor record. Variable "
             "descriptors and attributes are interleaved with the data arrays below; read them with the NASA CDF "
             "library or cdflib.</description>", "    </Header>"]
    for entry in entries:
        lines += _array(entry, vars_by_name[entry["name"]])
    out.append("\n".join(lines + ["  </File_Area_Observational>"]) + "\n")
    out.append("</Product_Observational>\n")
    return "".join(out)


def collection_label(*, lid, vid, title, collection_type, inventory_path, members, meta, description,
                     instruments=("mag", "er"), start=None, stop=None, references=()):
    """Product_Collection plus its CSV inventory. ``members`` = [(status 'P'/'S', lidvid)]."""
    inventory_path = Path(inventory_path)
    text = "".join(f"{status},{lidvid}\r\n" for status, lidvid in members)
    inventory_path.write_bytes(text.encode("ascii"))
    longest = max((len(lidvid) for _, lidvid in members), default=1)
    out = [_head("Product_Collection"),
           identification(lid, vid, title, "Product_Collection", meta, citation=description),
           context_block("Context_Area", instruments, "collection", start=start, stop=stop)]
    if references:
        refs = []
        for ref_lid, rtype, comment in references:
            refs += _ref(ref_lid, rtype, indent="    ", comment=comment)
        out.append("  <Reference_List>\n" + "\n".join(refs) + "\n  </Reference_List>\n")
    out.append("\n".join([
        "  <Collection>", f"    <collection_type>{collection_type}</collection_type>",
        f"    <description>{x(description)}</description>", "  </Collection>",
        "  <File_Area_Inventory>", "    <File>", f"      <file_name>{inventory_path.name}</file_name>",
        f"      <creation_date_time>{now_iso()}</creation_date_time>",
        f'      <file_size unit="byte">{inventory_path.stat().st_size}</file_size>',
        f"      <records>{len(members)}</records>", f"      <md5_checksum>{md5(inventory_path)}</md5_checksum>",
        "    </File>", "    <Inventory>", '      <offset unit="byte">0</offset>',
        "      <parsing_standard_id>PDS DSV 1</parsing_standard_id>", f"      <records>{len(members)}</records>",
        "      <record_delimiter>Carriage-Return Line-Feed</record_delimiter>",
        "      <field_delimiter>Comma</field_delimiter>", "      <Record_Delimited>", "        <fields>2</fields>",
        "        <groups>0</groups>", "        <Field_Delimited>", "          <name>Member_Status</name>",
        "          <field_number>1</field_number>", "          <data_type>ASCII_String</data_type>",
        "          <maximum_field_length unit=\"byte\">1</maximum_field_length>", "        </Field_Delimited>",
        "        <Field_Delimited>", "          <name>LIDVID_LID</name>", "          <field_number>2</field_number>",
        "          <data_type>ASCII_LIDVID_LID</data_type>",
        f"          <maximum_field_length unit=\"byte\">{longest}</maximum_field_length>", "        </Field_Delimited>",
        "      </Record_Delimited>", "      <reference_type>inventory_has_member_product</reference_type>",
        "    </Inventory>", "  </File_Area_Inventory>", "</Product_Collection>"]) + "\n")
    return "".join(out)


def document_label(*, lid, vid, title, path, meta, description, document_name, standard="UTF-8 Text"):
    path = Path(path)
    return "".join([
        _head("Product_Document"), identification(lid, vid, title, "Product_Document", meta),
        context_block("Context_Area", ("mag", "er"), "document"),
        "\n".join(["  <Document>", f"    <document_name>{x(document_name)}</document_name>",
                   f"    <author_list>{x(meta['author_list'])}</author_list>",
                   f"    <publication_date>{meta['release_date']}</publication_date>",
                   f"    <description>{x(description)}</description>", "    <Document_Edition>",
                   "      <edition_name>Text</edition_name>", "      <language>English</language>",
                   "      <files>1</files>", "      <Document_File>", f"        <file_name>{x(path.name)}</file_name>",
                   f"        <creation_date_time>{now_iso()}</creation_date_time>",
                   f'        <file_size unit="byte">{path.stat().st_size}</file_size>',
                   f"        <md5_checksum>{md5(path)}</md5_checksum>",
                   f"        <document_standard_id>{standard}</document_standard_id>", "      </Document_File>",
                   "    </Document_Edition>", "  </Document>", "</Product_Document>"]) + "\n"])


def bundle_label(*, lid, vid, title, readme_path, collections, meta, description, start, stop):
    """``collections`` = [(collection lidvid, reference_type)]."""
    readme_path = Path(readme_path)
    lines = [_head("Product_Bundle"), identification(lid, vid, title, "Product_Bundle", meta, citation=description),
             context_block("Context_Area", ("mag", "er"), "bundle", start=start, stop=stop),
             "\n".join(["  <Bundle>", "    <bundle_type>Archive</bundle_type>",
                        f"    <description>{x(description)}</description>", "  </Bundle>",
                        "  <File_Area_Text>", "    <File>", f"      <file_name>{readme_path.name}</file_name>",
                        f"      <creation_date_time>{now_iso()}</creation_date_time>",
                        f'      <file_size unit="byte">{readme_path.stat().st_size}</file_size>',
                        f"      <md5_checksum>{md5(readme_path)}</md5_checksum>", "    </File>",
                        "    <Stream_Text>", '      <offset unit="byte">0</offset>',
                        "      <parsing_standard_id>UTF-8 Text</parsing_standard_id>",
                        "      <record_delimiter>Carriage-Return Line-Feed</record_delimiter>",
                        "    </Stream_Text>", "  </File_Area_Text>"]) + "\n"]
    for lidvid, rtype in collections:
        lines.append("\n".join(["  <Bundle_Member_Entry>", f"    <lidvid_reference>{x(lidvid)}</lidvid_reference>",
                                "    <member_status>Primary</member_status>",
                                f"    <reference_type>{rtype}</reference_type>", "  </Bundle_Member_Entry>"]) + "\n")
    lines.append("</Product_Bundle>\n")
    return "".join(lines)
