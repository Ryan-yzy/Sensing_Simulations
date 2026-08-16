# R4-2611910 simulation evidence and limitations

## Evidence strength

- **RAN1 Agreement reproduced in R4-2601848:** UMa-AV scenario, 7 sites × 3
  sectors, center-site target drops, 500 m ISD, 25 m BS, five UAVs per sector,
  altitude 25–300 m, speed 0–180 km/h, both 3D minimum distances of 10 m,
  100 MHz / 30 kHz, 36.777 Alternative 3 channel assumptions, and 5 dB BS NF.
- **ZTE/Sanechips proposal R4-2611910:** ideal target-directed sensing beam,
  simplified PHY sensing chain, AWGN/additional Gaussian ACI, 2D CA-CFAR,
  spatial FFT, separate `P_F1`/`P_F2`, and zero TRP–TRP sync error.
- **Engineering defaults:** 273 RB, 4096-point FFT, 384-sample sensing guard
  interval, QPSK known symbols, Blackman-Harris range/Doppler windows, CFAR
  training/guard sizes, fixed seeds, and representative point-target sweeps.

The attachment antenna profile retains `Msub=3`, `dv,sub=0.7λ`, the 3°
subarray downtilt, `M=2`, `N=8`, `dh=0.5λ`, `dv=2.1λ`, and 6° mechanical
downtilt. Ideal steering changes array/subarray weights; the physical element
pattern remains fixed to the panel.

R4-2611910 is marked “Document for: Approval” for RAN4#120.  It is not treated
as an Agreement.  The meeting dates in the contribution are 24–28 August 2026.

## Calibration evidence

The attachments state 6.4 GHz while Figure 2.1.1 is labelled 7 GHz.  Several
worksheets repeat identical curves or have labels inconsistent with the chart
axis and numeric scale.  The extractor preserves workbook, sheet, A1 label,
series label, chart-axis title, percentile, value, and anomaly flags.

Hard calibration uses only the unambiguous monostatic Step.1 one-way pathloss
curve.  The ideal-steering Step.5 curve is used as a wider-tolerance company
proposal cross-check because its sheet label is incomplete but its series and
chart-axis labels are explicit.  Other monostatic curves remain
`reference_only`.

## Implemented statistical definitions

The R4-2611910 single-look CA-CFAR factor is retained exactly.  After summing
independent receive-port powers, noise is Gamma-distributed; a beta-prime
quantile generalizes the threshold and reduces exactly to the proposal equation
for one look.

The configured 5% false-alarm value is interpreted as strict target-free map
`P_F1`.  It is converted to a per-cell probability using the number of
available non-edge CFAR cells.  `P_F2` is the number of unmatched clustered
detections divided by all clustered detections in target-present trials.

## Open limitations

1. The Gaussian ACI approximation captures SINR degradation but not spectral
   structure, timing, or cyclostationarity of an aggressor waveform.
2. Vertical receive-port spacing is 2.1 wavelengths, so spatial FFT estimates
   are ambiguous without a beam-direction prior or another disambiguation
   mechanism.  The code reports this explicitly.
3. The waveform simulator uses the post-FFT occupied-subcarrier representation,
   mathematically equivalent to CP removal/FFT while delay fits the configured
   guard interval.  The configuration validator enforces that condition for
   the monostatic UMa geometry.
4. KPI sweeps are point-target Monte Carlo tests.  Multi-target association,
   micro-Doppler, multipath clusters, tracking, and structured bistatic geometry
   remain future work and must not be inferred from the current results.
