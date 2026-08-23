# Repository README and GitHub Publish Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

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
git add -A
git status --short
git diff --cached --check
git diff --cached --stat
```

Expected: all reproducible source, tests, configs, reference CSVs, README files, and plans are staged; `.vscode`, the root snapshot ZIP, ignored output arrays, standards sources, caches, and virtual environments are absent.

### Task 4: Commit and publish to GitHub

**Files:**
- Commit: all staged repository content
- Remote branch: `origin/agent/single-sector-tracking-detection`

- [ ] **Step 1: Create one repository publication commit**

Run:

```powershell
git commit -m "feat: publish UAV sensing simulation updates"
```

Expected: Git creates one commit containing the detailed README and the complete reviewed working tree.

- [ ] **Step 2: Push the current branch to the configured GitHub origin**

Run:

```powershell
git push origin agent/single-sector-tracking-detection
```

Expected: GitHub advances the remote branch to the new commit.

- [ ] **Step 3: Verify local/remote commit equality and a clean versionable tree**

Run:

```powershell
git rev-parse HEAD
git ls-remote origin refs/heads/agent/single-sector-tracking-detection
git status --short --branch
```

Expected: local HEAD equals the remote branch SHA; only ignored local artifacts remain outside Git and `git status` reports no versionable changes.

## Self-review

- Spec coverage: the plan covers the detailed repository README, complete source/test/config/doc inclusion, artifact and secret screening, both test suites, commit creation, GitHub push, and remote verification.
- Placeholder scan: all README sections, ignore patterns, commands, branch names, remote names, expected CLI commands, and commit message are concrete.
- Scope consistency: README examples use the packaged root CLI only after editable installation and use the standalone UAV entry point directly; publication verification targets the current GitHub branch rather than altering `main`.
