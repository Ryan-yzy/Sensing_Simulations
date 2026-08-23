"""SI-unit path contracts between the UAV channel and waveform layers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Path:
    delay_s: float
    doppler_hz: float
    complex_gain: complex
    aod_rad: tuple[float, float]
    aoa_rad: tuple[float, float]
    kind: str
    target_id: int | None
    spst_id: int | None
    metadata: dict[str, Any]

    @property
    def power_gain(self) -> float:
        """Return the linear target-channel power gain."""

        return float(abs(self.complex_gain) ** 2)


@dataclass(frozen=True)
class ChannelRealization:
    paths: tuple[Path, ...]
    profile_name: str
    metadata: dict[str, Any]
