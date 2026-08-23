"""Deterministic RCS Model-1 values for the minimal UAV channel."""

from __future__ import annotations

import math


DEBUG_RCS_DBMS = 0.0
"""One square metre, used only for physical scaling and pipeline debugging."""

SMALL_UAV_MODEL1_RCS_DBMS = -12.81
"""TR 38.901 Rel-19 small-UAV deterministic Model-1 RCS component."""


def dbsm_to_square_metres(rcs_dbsm: float) -> float:
    """Convert dBsm to square metres."""

    if not math.isfinite(rcs_dbsm):
        raise ValueError("rcs_dbsm must be finite")
    return 10.0 ** (rcs_dbsm / 10.0)


def square_metres_to_dbsm(rcs_square_metres: float) -> float:
    """Convert a strictly positive radar cross section to dBsm."""

    if not math.isfinite(rcs_square_metres) or rcs_square_metres <= 0.0:
        raise ValueError("rcs_square_metres must be finite and positive")
    return 10.0 * math.log10(rcs_square_metres)
