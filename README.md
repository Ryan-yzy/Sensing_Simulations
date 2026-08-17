# Single-sector tracking-stage ISAC detection baseline

This repository implements a reproducible OFDM sensing baseline for one base
station, one sector, and one tracked point target. The tracker already has a
direction prior: the target lies inside the current transmit beam, and the
receiver uses the same fixed direction for coherent multi-port beamforming.

The baseline evaluates target detection and false detections. It does not claim
angle, range, velocity, or three-dimensional position-estimation accuracy.

## Processing chain

```text
multi-port received RE grid
  -> per-port LS channel estimate
  -> unit-norm fixed tracking-beam coherent combining
  -> range IFFT and slow-time Doppler FFT
  -> single-channel power map
  -> single-look 2D CA-CFAR
  -> connected-component peaks
  -> truth-gate association and Pd/PF1_map/PF2_map statistics
```

The received grid remains three-dimensional, so target spatial phase and the
16-port coherent gain are explicit. At beam centre, unit-norm receive weights
provide `10*log10(16) = 12.04 dB` of signal-power gain while preserving the
variance of independent, equal-variance port noise.

## Quick start

```powershell
python -m pip install -e .
python -m pytest -q

# One tracking-stage target snapshot
python -m zte_isac_sim.cli snapshot `
  --snr-db-per-port-at-beam-center 0 `
  --extra-noise-degradation-db 0

# Small smoke sweep; formal probability evaluation should use >=1000 trials
python -m zte_isac_sim.cli sweep `
  --snr-db-per-port-at-beam-center=-5:5:5 `
  --extra-noise-degradation-db=0:6:3 `
  --trials 20

# Preserve and check the proposal-aligned R4 reference calibration
python -m zte_isac_sim.cli calibrate-reference
```

After editable installation, the same commands are available through
`zte-isac-sim`.

## Configuration split

- `configs/single_sector_tracking_detection.yaml` contains only the focused
  tracking PHY, fixed-beam, noise, CFAR, matching, and evaluation settings.
- `configs/r4_2611910_reference.yaml` retains the R4 source parameters used by
  the system-level calibration and reference CDF checks.
- `configs/r4_2611910_baseline.yaml` is retained for compatibility with the
  initial repository revision.

The input SNR is `snr_db_per_port_at_beam_center`: before receive beamforming,
for one receive port and one occupied RE, when the target is at transmit-beam
centre. For an offset target, the theoretical beamformer-output SNR is

```text
input per-port SNR
+ 10*log10(rx_ports)
+ Tx relative beam gain
+ Rx relative beam gain
- extra Gaussian-noise degradation.
```

`extra_noise_degradation_db` is a Gaussian stress model. It does not represent
a generated adjacent-channel waveform, ACLR/ACS/ACIR, blocking, or RF
nonlinearity.

## Detection metrics

- `Pd`: fraction of target-present maps with at least one cluster inside the
  configured truth gate.
- `Pmiss`: `1 - Pd`.
- `PF1_map`: fraction of complete target-free maps with any CFAR cluster.
- `PF2_map`: fraction of target-present maps with any cluster outside the truth
  gate.
- `false_clusters_per_empty_map` and `false_clusters_per_target_map`: average
  false-cluster counts using their respective map populations.
- `detected_cluster_fraction_false`: false clusters divided by all clusters in
  target-present maps; this is not the same denominator as `PF2_map`.

`pfa_cell` controls the CA-CFAR threshold directly. `PF1_map` is measured by
Monte Carlo through the same multi-port noise, tracking weights, OFDM grid,
windowing, RD transform, CFAR, and clustering chain used for target-present
trials. No independent-cell conversion from a map-level target is applied.

Twenty trials are a smoke test only. KPI checks remain
`insufficient_trials` until the configured formal evaluation count is reached;
formal output includes a 95% lower bound for `Pd` and upper bounds for
`PF1_map` and `PF2_map`.

## Model boundaries

The echo generator is a fast post-FFT frequency-domain approximation. It
assumes one point target, one path, delay shorter than the actual cyclic prefix,
negligible intra-symbol Doppler/ICI, and a narrowband array. Every call checks
the actual target delay against the CP. Normalized Doppler above 0.1 is marked
`intra_symbol_doppler_not_modelled`.

The configured `2.1 lambda` vertical port spacing has spatial grating-lobe
ambiguity. The main detector does not estimate or search angle. An optional
spatial FFT is retained only as a diagnostic and never enters `kpi_pass`.

The full Chinese modification recommendation used for this revision is stored
under `docs/recommendations/`, alongside the task-by-task implementation plan
under `docs/superpowers/plans/`.
