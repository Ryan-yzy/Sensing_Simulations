"""Public API for the modular UAV frequency-domain sensing simulation."""

from .config import (
    Beam,
    Detection,
    PositionMonteCarloConfig,
    SimConfig,
    Target,
    beam_contains,
    build_beams,
    default_config,
    derived_axes,
    ideal_beam_voltage_gain,
    make_target,
    propagate_target,
    slow_times_for_beam,
    validate_config,
    validate_position_monte_carlo_config,
)
from .monte_carlo import (
    build_position_trial_row,
    run_position_monte_carlo,
    sample_random_beam,
    sample_target_position_in_beam,
    summarize_position_monte_carlo,
)
from .model import (
    actual_re_snr_db,
    db_to_linear,
    dbm_to_w,
    make_qpsk_reference,
    noise_power_per_re,
    reference_re_snr_db,
    reference_received_power_w,
    rx_ula_steering,
    rx_upa_steering,
    simulate_fd_echo,
    simulate_fd_echo_multi,
    simulate_target_component,
    snr_definition,
    target_amplitude,
    target_reference_voltage_magnitude,
    target_voltage_magnitude,
    thermal_noise_power_per_re_w,
)
from .plotting import (
    print_demo_summary,
    print_scene_summary,
    save_demo_plots,
    save_scene_plots,
    scene_summary,
)
from .processing import (
    DOPPLER_AXIS,
    RANGE_AXIS,
    RX_AXIS,
    SC_AXIS,
    SLOW_AXIS,
    bins_to_measurement,
    ca_cfar_2d,
    cfar_training_cell_count,
    cfar_valid_cut_count,
    detections_from_peaks,
    doppler_process,
    estimate_angles_bartlett,
    estimate_azimuth_fft,
    estimate_channel,
    extract_local_peaks,
    extract_spatial_snapshot,
    make_rd_power,
    range_doppler_cube,
    range_process,
    select_strongest_peak,
)
from .simulation import (
    associate_detections_to_targets,
    default_multi_targets,
    evaluate_detection,
    expected_rd_noise_power,
    run_eight_beam_scan,
    run_multi_target_demo,
    run_one_beam_drop,
    run_single_target_demo,
    run_snr_sweep,
)
from .cli import build_parser, execute_position_monte_carlo


__all__ = [name for name in globals() if not name.startswith("_")]
