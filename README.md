# ZTE RAN4 ISAC coexistence simulation baseline

This repository implements a reproducible Python baseline around ZTE/Sanechips
R4-2611910 and the RAN1 evaluation Agreements reproduced in R4-2601848.  The
R4-2611910 proposals are company proposals, not RAN4 meeting consensus.

## Quick start

```powershell
python -m pip install -e .
python -m pytest -q
python -m zte_isac_sim.cli calibrate
python -m zte_isac_sim.cli snapshot --snr-db 15 --aci-degradation-db 0
```

The official contribution attachments under `sources/` are local evidence and
are not redistributed. If those files are available locally, refresh the
checked-in labelled reference curves with `python scripts\extract_reference_cdfs.py`.

After the editable install, the same commands are also available through
`zte-isac-sim`.

## Correctness guardrails

- UAVs are generated as complete drops with five targets per sector and the
  RAN1 3D minimum-distance constraints.
- UMa-AV LOS, pathloss, and shadowing follow TR 36.777 applicability ranges.
- The official XLSX attachments are extracted read-only.  Only unambiguous
  curves are used as numeric checks; copied or unclear sheets remain labelled
  as reference-only.
- The target-channel propagation term is kept separate from transmit antenna
  gain, preventing receive-array gain from being counted twice.
- The baseline 384-sample sensing guard interval covers the maximum configured
  monostatic slant range.
- Noncoherent port combining uses a Gamma-aware CA-CFAR threshold.  The strict
  target-free `P_F1` map target is converted to a cell-level probability; it is
  not incorrectly applied independently to every range-Doppler cell.
- `P_F1` and `P_F2` are reported separately.  Fewer than 20 PHY trials are
  marked `insufficient_trials` rather than declared KPI-compliant.

Outputs are deterministic and written below `outputs/calibrate`,
`outputs/snapshot`, or `outputs/sweep`.

## Known limitations

The ACI model is homogeneous complex Gaussian noise, as proposed for the first
baseline, and therefore does not represent a structured adjacent-channel
waveform.  The 2.1-wavelength vertical port spacing has spatial grating-lobe
ambiguity; results expose `vertical_spatial_aliasing` and should not be used for
full-altitude vertical KPI claims without a documented beam-prior or ambiguity
resolution rule.  The automated KPI sweep currently evaluates one
representative point target, not a complete multi-target scene or tracker.
