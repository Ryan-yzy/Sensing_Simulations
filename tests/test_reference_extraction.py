from pathlib import Path

import pytest

from scripts.extract_reference_cdfs import extract_workbook


def test_reference_extractor_keeps_percentile_labels_and_anomalies():
    sources = list(
        Path("sources/RAN4_120_ZTE_ISAC_coexistence/extracted").rglob(
            "*monostatic*.xlsx"
        )
    )
    if not sources:
        pytest.skip("local R4-2611910 attachment is not distributed with the code")
    source = sources[0]
    rows = extract_workbook(source)
    median = next(
        row
        for row in rows
        if row["sheet"] == "UMa, Step.1" and row["percentile"] == 50
    )
    assert abs(median["zte_value"] - 96.682911901314) < 1e-9
    assert median["sheet_label"].startswith("1st step:BS-ST pathloss")
    assert "one way pathloss" in median["chart_axis_title"].lower()
    assert "carrier_frequency_conflict_6.4_vs_7_ghz" in median["anomaly"]

    repeated = next(
        row
        for row in rows
        if row["sheet"] == "UMa, Step.4" and row["percentile"] == 50
    )
    assert "duplicate_curve" in repeated["anomaly"]
