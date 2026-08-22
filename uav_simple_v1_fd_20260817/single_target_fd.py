"""Backward-compatible facade for the modular UAV sensing simulation.

Existing imports such as ``import single_target_fd as sim`` continue to work;
new code may import the focused ``uav_sensing_sim`` package directly.
"""

from uav_sensing_sim import *  # noqa: F401,F403 - compatibility re-export
from uav_sensing_sim.cli import (
    build_parser,
    execute_all,
    execute_multi,
    execute_position_monte_carlo,
    main,
)


if __name__ == "__main__":
    raise SystemExit(main())
