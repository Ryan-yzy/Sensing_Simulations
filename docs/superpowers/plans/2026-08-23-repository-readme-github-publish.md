# Repository README and GitHub Publish Implementation Plan

> 历史设计记录：技术方案、验收示例及复选框反映当时状态。当前执行方法见 [workflow.md](../../../workflow.md)。

**Goal:** Replace the stale root README with an accurate repository guide, version all reproducible source/test/config/documentation content, and publish the complete reviewed tree to the existing GitHub branch.

**Architecture:** Present the repository as two related Python simulation baselines: the packaged `zte_isac_sim` RAN4/reference-and-tracking implementation and the actively maintained `uav_simple_v1_fd_20260817` UAV-Simple-v7 implementation. Keep generated outputs, local environments, editor state, standards source packages, and the redundant 85 MB snapshot ZIP outside Git while committing all code, tests, reference CSVs, configs, and engineering documentation.

**Tech Stack:** Markdown, Python 3.10+, NumPy, SciPy, Matplotlib, PyYAML, pytest, Git, GitHub.

---

### Task 1: Audit the repository publication boundary

**Files:**
- Modify: `.gitignore`
- Verify: entire repository working tree

- [ ] **Step 1: Inspect branch, remote, tracked changes, untracked files, and largest files**

Run:

```powershell
git status --short
git branch --show-current
git remote -v
Get-ChildItem -Recurse -File -Force | Sort-Object Length -Descending | Select-Object -First 40 Length, FullName
```

Expected: current branch is `agent/single-sector-tracking-detection`; `origin` is `https://github.com/Ryan-yzy/Sensing_Simulations.git`; the 85 MB `uav_simple_v1_fd_20260817.zip`, local virtual environment, and generated output arrays are identified as non-source artifacts.

- [ ] **Step 2: Add explicit local-artifact exclusions**

Append exactly these repository-root patterns:

```gitignore
.vscode/
/uav_simple_v1_fd_20260817.zip
```

The existing `__pycache__/`, `.pytest_cache/`, `.venv/`, `sources/`, and `outputs/` patterns remain in force.

- [ ] **Step 3: Scan versionable files for credential-shaped content**

Run `rg --files-with-matches` for private-key headers, GitHub personal access token prefixes, AWS access-key prefixes, and common password/API-key assignments while excluding `.git`, `.venv`, `sources`, and `outputs`.

Expected: no versionable source or documentation file is reported.

### Task 2: Write the detailed root README

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Replace the obsolete UAV-Simple-v3-only introduction**

The README title becomes `# Sensing Simulations：3GPP/RAN4 UAV ISAC 仿真仓库` and immediately explains that the repository contains:

```text
1. src/zte_isac_sim: R4-2611910 reference calibration and single-sector tracking baseline.
2. uav_simple_v1_fd_20260817: actively maintained UAV-Simple-v7 TD-OFDM baseline with dual UAV channels.
```

- [ ] **Step 2: Document architecture, physics, and processing contracts**

Include tables for the two implementations, repository tree, the legacy/free-space and Rel-19 minimal fixed-RCS channels, standard-vs-engineering profiles, array/waveform defaults, FD oracle vs TD engine, CFO/SFO/phase-noise models, range-Doppler/CA-CFAR/Bartlett processing, Monte Carlo outputs, and explicit model limitations.

- [ ] **Step 3: Add reproducible setup and command examples**

Use these commands:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
zte-isac-sim calibrate-reference
zte-isac-sim snapshot
zte-isac-sim sweep --trials 20
python uav_simple_v1_fd_20260817\single_target_fd.py demo
python uav_simple_v1_fd_20260817\single_target_fd.py mc-position --trials 100
```

State that Python 3.10+ is the practical minimum because the source uses modern built-in generic and union type syntax.

- [ ] **Step 4: Document verification and data policy**

Include:

```powershell
python -m pytest tests -q
python -m pytest uav_simple_v1_fd_20260817\tests -q
```

Explain that `outputs/`, `.venv/`, `.vscode/`, `sources/`, caches, and the redundant snapshot ZIP are intentionally not published; generated outputs must record seeds, profile names, engine names, and channel metadata.

### Task 3: Verify the complete repository state

**Files:**
- Test: `tests/`
- Test: `uav_simple_v1_fd_20260817/tests/`

- [ ] **Step 1: Run the packaged RAN4/reference suite**

Run: `python -m pytest tests -q`

Expected: all root-package tests pass.

- [ ] **Step 2: Run the UAV-Simple-v7 suite**

Run: `python -m pytest uav_simple_v1_fd_20260817/tests -q`

Expected: all 90 UAV-Simple tests pass; the known `pyreadline` deprecation warning may remain.

- [ ] **Step 3: Verify README commands and CLI discovery**

Run:

```powershell
python -m pip install -e .
zte-isac-sim --help
python uav_simple_v1_fd_20260817\single_target_fd.py --help
```

Expected: the root CLI exposes `calibrate-reference`, `snapshot`, and `sweep`; the UAV CLI exposes `demo`, `multi`, `scan`, `sweep`, `mc-position`, and `all`.

- [ ] **Step 4: Review the exact staged publication set**

Run:

```powershell
git status --short
git diff --cached --check
git diff --cached --stat
```

Historical acceptance: the 2026-08-23 publication included reproducible project content and excluded generated/local artifacts. For current changes, stage only the files belonging to the current task; the commands above inspect an already prepared staging set.

### Historical publication scope

The original task published the reviewed repository snapshot to the then-current `agent/single-sector-tracking-detection` branch. That branch name and the old publication checklist are historical context, not a reusable authorization or a current publishing destination.

Current commit grouping, target selection, and publication verification are described in [workflow.md](../../../workflow.md). The source/test/config inclusion and generated-artifact exclusions above remain evidence of the original task's scope.
