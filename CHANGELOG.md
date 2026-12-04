# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!--
The rules for this file:
  * entries are sorted newest-first.
  * summarize sets of changes - don't reproduce every git log comment here.
  * don't ever delete anything.
  * keep the format consistent:
    * do not use tabs but use spaces for formatting
    * 79 char width
    * YYYY-MM-DD date format (following ISO 8601)
  * accompany each entry with github issue/PR number (Issue #xyz)
-->

## [Unreleased]

### Authors
<!-- GitHub usernames of contributors to this release -->
- rsexton2

### Added
<!-- New added features -->
- `glyco plot` overlays the per-frame results of several finished runs in
  one figure, labelled by directory or by the parameters that differ.
  (PR #TBD)
- `glyco plot` writes each figure as PNG, SVG and PDF. The SVG keeps text
  as text and has no artist groups, so it can be edited in vector software.
  (PR #TBD)
- `glyco plot --write-script` writes `redraw.py`, a script that redraws the
  figure from its plotted data. (PR #TBD)
- `residue_frames.csv`: the glycan count of every residue in every analysed
  frame. (PR #TBD)
- Per-frame statistics in `frame_summary.csv`: `time`, `run_index`,
  `frame_in_run`, `n_counted_residues`, `total_glycan_count`,
  `mean_glycan_count`, `mean_surface_glycan_count` and `max_glycan_count`.
  (PR #TBD)
- `frame_sasa.csv` of `glyco sasa` has `time`, `run_index`, `frame_in_run`
  and exposure columns. (PR #TBD)
- Documentation pages for the calculations and for the output files, and a
  Linux environment for building the docs (`docs/environment.yml`).
  (PR #TBD)

### Fixed
<!-- Bug fixes -->
- Parallel runs no longer print a leaked-semaphore warning at exit.
  (PR #TBD)
- Lower peak memory in the blocking test: pairs are processed in batches of
  2000. (PR #TBD)
- Pylint findings: file encodings, mutable default arguments and a
  duplicated function. (PR #TBD)

### Changed
<!-- Changes in existing functionality -->
- The analysed frames of a CPU run are processed in parallel with `-j` /
  `--n-workers`. The results are the same as for a serial run. (PR #TBD)
- The sphere blocking test uses a numba kernel and a grid of blockers. On the
  gper test system it takes about 9-11 s on one core, down from 33-39 s, with
  identical output. (PR #TBD)
- The package is split into subpackages (`cli`, `parsers`, `glyco`, `sasa`,
  `output`, `viewers`, `plotting`). Command-line behaviour is unchanged.
  (PR #TBD)
- `cupy` is installed in `environment.yml` on platforms other than macOS.
  (PR #TBD)

### Deprecated
<!-- Soon-to-be removed features -->

### Removed
<!-- Removed features -->
