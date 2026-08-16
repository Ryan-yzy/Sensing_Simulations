"""Extract labelled ZTE CDF curves from the R4-2611910 attachments."""

import argparse
import csv
import posixpath
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List
from zipfile import ZipFile

import openpyxl


_DOCUMENT_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PACKAGE_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_SPREADSHEET_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_CHART_NS = "http://schemas.openxmlformats.org/drawingml/2006/chart"
_DRAWING_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"


def _resolve_part(base_part: str, target: str) -> str:
    if target.startswith("/"):
        return target.lstrip("/")
    return posixpath.normpath(posixpath.join(posixpath.dirname(base_part), target))


def _rels_part(part: str) -> str:
    directory, filename = posixpath.split(part)
    return posixpath.join(directory, "_rels", filename + ".rels")


def _relationship_targets(archive: ZipFile, part: str) -> Dict[str, str]:
    rels_name = _rels_part(part)
    if rels_name not in archive.namelist():
        return {}
    root = ET.fromstring(archive.read(rels_name))
    return {
        rel.attrib["Id"]: _resolve_part(part, rel.attrib["Target"])
        for rel in root.findall("{%s}Relationship" % _PACKAGE_REL_NS)
    }


def _sheet_chart_axis_titles(path: Path) -> Dict[str, str]:
    """Map sheet names to their non-CDF chart-axis title using OOXML rels."""

    titles = {}
    with ZipFile(str(path)) as archive:
        workbook_part = "xl/workbook.xml"
        workbook = ET.fromstring(archive.read(workbook_part))
        workbook_rels = _relationship_targets(archive, workbook_part)
        namespace = {
            "s": _SPREADSHEET_NS,
            "r": _DOCUMENT_REL_NS,
            "c": _CHART_NS,
            "a": _DRAWING_NS,
        }
        for sheet in workbook.findall("s:sheets/s:sheet", namespace):
            sheet_name = sheet.attrib["name"]
            rel_id = sheet.attrib["{%s}id" % _DOCUMENT_REL_NS]
            sheet_part = workbook_rels[rel_id]
            sheet_rels = _relationship_targets(archive, sheet_part)
            drawing_parts = [
                target
                for target in sheet_rels.values()
                if "/drawings/" in target
            ]
            axis_titles = []
            for drawing_part in drawing_parts:
                drawing = ET.fromstring(archive.read(drawing_part))
                drawing_rels = _relationship_targets(archive, drawing_part)
                for chart_ref in drawing.findall(".//c:chart", namespace):
                    chart_id = chart_ref.attrib["{%s}id" % _DOCUMENT_REL_NS]
                    chart_part = drawing_rels[chart_id]
                    chart = ET.fromstring(archive.read(chart_part))
                    for title in chart.findall(".//c:title", namespace):
                        text = "".join(
                            node.text or ""
                            for node in title.findall(".//a:t", namespace)
                        ).strip()
                        if text and "cdf" not in text.lower():
                            axis_titles.append(text)
            titles[sheet_name] = " | ".join(dict.fromkeys(axis_titles))
    return titles


def extract_workbook(path: Path) -> List[Dict[str, object]]:
    """Extract A27:A127 and ZTE B27:B127 without modifying the workbook."""

    path = Path(path)
    workbook = openpyxl.load_workbook(str(path), data_only=True, read_only=True)
    chart_titles = _sheet_chart_axis_titles(path)
    mode = "monostatic" if "monostatic" in path.name.lower() else "bistatic"
    sheet_curves = []
    for sheet_name in workbook.sheetnames:
        worksheet = workbook[sheet_name]
        percentiles = [worksheet.cell(row, 1).value for row in range(27, 128)]
        values = [worksheet.cell(row, 2).value for row in range(27, 128)]
        if percentiles != list(range(101)):
            continue
        if not all(isinstance(value, (int, float)) for value in values):
            continue
        sheet_curves.append(
            {
                "sheet": sheet_name,
                "sheet_label": str(worksheet["A1"].value or "").strip(),
                "series_label": str(worksheet["B25"].value or "").strip(),
                "chart_axis_title": chart_titles.get(sheet_name, ""),
                "percentiles": percentiles,
                "values": values,
            }
        )

    first_curve_by_values = {}
    rows = []
    for curve in sheet_curves:
        anomalies = ["carrier_frequency_conflict_6.4_vs_7_ghz"]
        values_key = tuple(float(value) for value in curve["values"])
        if values_key in first_curve_by_values:
            anomalies.append("duplicate_curve:%s" % first_curve_by_values[values_key])
        else:
            first_curve_by_values[values_key] = curve["sheet"]
        label = curve["sheet_label"].lower().replace(" ", "")
        if label.endswith("step:") or not curve["sheet_label"]:
            anomalies.append("ambiguous_sheet_label")
        for percentile, value in zip(curve["percentiles"], curve["values"]):
            rows.append(
                {
                    "mode": mode,
                    "workbook": path.name,
                    "sheet": curve["sheet"],
                    "sheet_label": curve["sheet_label"],
                    "series_label": curve["series_label"],
                    "chart_axis_title": curve["chart_axis_title"],
                    "percentile": int(percentile),
                    "zte_value": float(value),
                    "anomaly": ";".join(anomalies),
                }
            )
    return rows


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "mode",
        "workbook",
        "sheet",
        "sheet_label",
        "series_label",
        "chart_axis_title",
        "percentile",
        "zte_value",
        "anomaly",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("sources/RAN4_120_ZTE_ISAC_coexistence/extracted"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reference"))
    args = parser.parse_args()
    workbooks = sorted(args.source_dir.rglob("*calibration*.xlsx"))
    if not workbooks:
        raise SystemExit("no calibration workbooks found")
    for workbook_path in workbooks:
        rows = extract_workbook(workbook_path)
        mode = "monostatic" if "monostatic" in workbook_path.name.lower() else "bistatic"
        output_path = args.output_dir / ("r4_2611910_%s_cdfs.csv" % mode)
        _write_csv(output_path, rows)
        print("wrote %s (%d rows)" % (output_path, len(rows)))


if __name__ == "__main__":
    main()
