"""Minimal TR 38.901 Rel-19 UAV ISAC target-channel API."""

from .config import (
    ChannelProfile,
    StandardReference,
    calibration_6ghz_minimal,
    engineering_4ghz_ofdm,
    engineering_4ghz_ofdm_standard_rcs,
)
from .geometry import MonostaticGeometry, compute_monostatic_geometry
from .random_streams import RandomStreams
from .rcs import (
    DEBUG_RCS_DBMS,
    SMALL_UAV_MODEL1_RCS_DBMS,
    dbsm_to_square_metres,
    square_metres_to_dbsm,
)
from .target_link import (
    SPEED_OF_LIGHT_MPS,
    build_free_space_channel,
    build_minimal_uma_av_channel,
)
from .types import ChannelRealization, Path
from .uma_av import (
    uma_av_los_pathloss_db,
    uma_av_los_shadow_fading_std_db,
    validate_high_altitude_los_domain,
)


__all__ = [name for name in globals() if not name.startswith("_")]
