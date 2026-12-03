# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

GlyCoKit (package `glycokit`) analyses glycan coverage (GLYCO, "GLYcan COverage") of protein surface residues in MD structures/trajectories, built on MDAnalysis. All functionality is exposed through one console script, `glyco` (`glycokit.cli:main`, also `python -m glycokit`).

## Commands

```bash
conda env create -f environment.yml   # or: pip install -e ".[test]"  (extras: app, test, doc)
pip install -e .

pytest                                # testpaths = glycokit/tests
pytest glycokit/tests/test_utils.py::test_name   # single test
pytest -n auto --dist loadgroup --glyco-order slow-first   # parallel (pytest-xdist)
pytest -m "not slow"                  # skip expensive tests
pytest -m legacy --glyco-structure=test_PROR.pdb --glyco-compare=/path/compare.py   # legacy GLYCO comparison

glyco run|standardize|app|sasa|plot ...   # CLI; `glyco <cmd> --help`
```

Formatting: black, line length 80 (`pyproject.toml`); pre-commit config in `.pre-commit-config.yaml`; `.pylintrc` present. CI (`.github/workflows`) runs a matrix over OS, Python 3.11–3.14, and MDAnalysis release/develop.

## Architecture

- **`cli/`** — the `glyco` entry point. `cli/__init__.py` holds the dispatcher (`main`, `COMMANDS` mapping subcommand → (handler, description), usage). Each handler lives in its own module: `run.py` (`_run_glyco`, the job runner), `sasa.py`, `plot.py`, `standardize.py`, `app.py` (`_run_app`, which starts Streamlit). Handlers import their analysis module inside the function so `glyco --help` stays fast. `cli/__main__.py` makes `python -m glycokit.cli` work. `glycokit.cli:main` is the console script. The `ValueError` from `standardize` is reported by `cli/__init__.py` without a traceback.
- **`parsers/`** — argparse parsers, one module per subcommand: `base.py` (`base_parser`, the `glyco run` options), `standardize.py`, `compare.py`, `sasa.py`, `plot.py`; `_options.py` holds the shared helpers. `__init__.py` re-exports the public parsers. `_cli_common.py` holds the shared building blocks and must stay stdlib-only and import no other glycokit module (the parsers import it). The Streamlit `app.py` generates its parameter widgets from `parsers.base_parser`, so a new CLI option shows up in the app too.
- **`glyco/`** — GLYCO coverage analysis. `analysis.py` has `GlycoAnalysis(GlycoWriterMixin, BlockingMixin, SelectionMixin, SasaHostMixin, ResidueOutputMixin, AnalysisBase)`: construction, parameters, `run` and the per-frame flow. The mixins are `writers.py` (glyco-only CSV and run-config writers), `blocking.py` (visibility and blocker tests), `selection.py` (selection checks) and `freesasa.py` (FreeSASA step). `__init__.py` re-exports `GlycoAnalysis`, `load_universe` and `pdb_atom_ids`, since `--glyco-module` defaults to `glycokit.glyco`. `__main__.py` keeps `python -m glycokit.glyco` (forwards to `glyco run`; `compare.py` uses that command by default). Counting modes are selected by `--mode` / `--blocking` (`default` with `vdw` or `cylinder`; `v1`/`box` and `v2`/`cylinder` reproduce the original GLYCO and GLYCO-2 scripts); allowed combinations are in `config._BLOCKING_TESTS`.
- **`residue_output.py`** — `ResidueOutputMixin`, shared by `GlycoAnalysis` and `sasa.FreesasaAnalysis`. It holds the class attributes, hooks and the `__init_subclass__` contract, and is composed from the mixins in **`output/`**: `frames.py` (analysed frames), `tables.py` (CSV helpers), `pdb_writers.py` (B-factor and statistics PDBs), `statistics.py` (histograms, rankings), `scripts.py` (VMD/ChimeraX) and `plots.py` (time series, top residues, histograms, and the figure helpers). The host class must provide `u`, `outdir`, `_residue_column_atoms` and `_residue_values`.
- **`sasa/`** — `glyco sasa`: `analysis.py` has `FreesasaAnalysis` (per-residue FreeSASA, parallel across frames, one single-threaded process per worker); `outputs.py` has the output file names and `planned_outputs`. `__init__.py` re-exports both.
- **`viewers/`** — plain-function backends: `scripts.py` writes the VMD and ChimeraX scripts for per-residue values, and `structure_io.py` writes PDB output that keeps chain and segment IDs (MDAnalysis' PDBWriter would overwrite them).
- **`plotting/runs.py`** — `glyco plot`: overlays `frame_summary.csv` from several finished runs.
- **`utils.py`** holds the numerical kernels (numba `njit`/`prange` such as `box_pairs`, scipy cKDTree helpers) and backend selection. **`_gpu.py`** are optional CUDA kernels (cupy/numba-cuda); import it only when the CUDA backend is requested (cupy is excluded on macOS).
- **`standardize/`** — normalises input structures (reading, residue/glycan labelling, link detection, writing, `*_std.pdb` plus JSON/CSV reports); `glyco standardize` runs it via `_run_standardize`.
- **`app.py`** — Streamlit front end; `glyco app` launches it through `cli/app.py`. It talks to the CLI via env vars: `GLYCO_STREAMLIT=1` (plain output) and the `GLYCO_PROGRESS_FILE` JSON written by `progress.py`.
- **`console.py`** — colour/styling (honours `NO_COLOR`, `FORCE_COLOR`, `--color`); `warnlog.py`, `progress.py` are shared reporting. `config.py` holds constants (output file names, mode tables, exception tuples).
- Packaged data: `glycokit/data/legacy_pdbs/*.pdb`; sample inputs also live in `glycokit/data/`.

## Testing notes

- `glycokit/tests/conftest.py` is large and provides custom options: `--glyco-structure`, `--glyco-system` (topology,trajectory), `--glyco-max-frames`, `--glyco-modes`, `--glyco-order`, `--glyco-compare*`. Values resolve as pytest option > `GLYCO_COMPARE_<NAME>` env var > default. Custom markers: `glyco_kind`, `glyco_modes`, `slow`, `legacy`.
- `test_legacy.py` is slow and runs the legacy GLYCO tools via `compare.py` (needs external paths); `glyco_cases.py` defines the per-mode test specs (`MODE_SPECS`).
- The Numba cache dir is set in conftest so the parallel v1 box kernel compiles once per machine; `tests/.numba_cache` should be gitignored.
