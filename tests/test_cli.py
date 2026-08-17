import pytest

from zte_isac_sim.cli import _parse_range, build_parser


def test_cli_separates_reference_and_tracking_configs():
    parser = build_parser()
    reference = parser.parse_args(["calibrate-reference"])
    snapshot = parser.parse_args(["snapshot"])
    sweep = parser.parse_args(["sweep"])

    assert reference.config.name == "r4_2611910_reference.yaml"
    assert snapshot.config.name == "single_sector_tracking_detection.yaml"
    assert sweep.config.name == "single_sector_tracking_detection.yaml"
    assert hasattr(snapshot, "extra_noise_degradation_db")
    assert not hasattr(snapshot, "aci_degradation_db")


def test_cli_range_parser_supports_singletons_and_inclusive_steps():
    assert _parse_range("2") == [2.0]
    assert _parse_range("-5:5:5") == [-5.0, 0.0, 5.0]
    with pytest.raises(Exception, match="range step"):
        _parse_range("0:5:-1")
