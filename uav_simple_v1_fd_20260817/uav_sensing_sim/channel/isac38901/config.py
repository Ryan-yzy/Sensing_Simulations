"""Separated standard-calibration and engineering UAV channel profiles."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .rcs import DEBUG_RCS_DBMS, SMALL_UAV_MODEL1_RCS_DBMS


@dataclass(frozen=True)
class StandardReference:
    """Traceable identifiers for the minimal Rel-19 submodel."""

    standard_version: str = "3GPP TR 38.901 V19.4.0"
    release: int = 19
    scenario: str = "ISAC-UAV / UMa-AV"
    sensing_mode: str = "TRP monostatic"
    target_type: str = "small-size UAV"
    target_size_m: tuple[float, float, float] = (0.3, 0.4, 0.2)
    num_spst: int = 1
    reference_channel: str = "TR 36.777 Annex A/B"
    target_channel_clause: str = "TR 38.901 Clause 7.9"


@dataclass(frozen=True)
class ChannelProfile:
    """Large-scale target-channel controls; waveform controls live elsewhere."""

    name: str
    fc_hz: float
    bandwidth_hz: float
    bs_height_m: float
    uav_height_m: float
    rcs_dbsm: float
    shadow_fading_enabled: bool
    antenna_profile: str
    tx_power_dbm: float
    noise_figure_db: float
    propagation_model: str = "uma_av_los"
    background_enabled: bool = False
    fast_fading_enabled: bool = False
    share_monostatic_lsp: bool = True
    retain_los_los_path: bool = True
    standard: StandardReference = StandardReference()


def calibration_6ghz_minimal() -> ChannelProfile:
    """Return the 6 GHz fixed-RCS large-scale calibration profile."""

    return ChannelProfile(
        name="calibration_6ghz_minimal",
        fc_hz=6e9,
        bandwidth_hz=100e6,
        bs_height_m=25.0,
        uav_height_m=200.0,
        rcs_dbsm=SMALL_UAV_MODEL1_RCS_DBMS,
        shadow_fading_enabled=True,
        antenna_profile="isotropic",
        tx_power_dbm=56.0,
        noise_figure_db=5.0,
    )


def engineering_4ghz_ofdm() -> ChannelProfile:
    """Return the 4 GHz engineering profile with the 1 m² debug RCS."""

    return ChannelProfile(
        name="engineering_4ghz_ofdm_debug_rcs",
        fc_hz=4e9,
        bandwidth_hz=100e6,
        bs_height_m=25.0,
        uav_height_m=200.0,
        rcs_dbsm=DEBUG_RCS_DBMS,
        shadow_fading_enabled=False,
        antenna_profile="ideal_beam",
        tx_power_dbm=37.0,
        noise_figure_db=5.0,
        propagation_model="free_space",
    )


def engineering_4ghz_ofdm_standard_rcs() -> ChannelProfile:
    """Return the engineering profile after switching to the fixed UAV RCS."""

    return replace(
        engineering_4ghz_ofdm(),
        name="engineering_4ghz_ofdm_standard_rcs",
        rcs_dbsm=SMALL_UAV_MODEL1_RCS_DBMS,
        propagation_model="uma_av_los",
    )
