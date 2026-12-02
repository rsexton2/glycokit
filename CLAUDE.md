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

- **`cli.py`** holds the dispatcher and every subcommand handler (`_run_glyco`, `_run_sasa`, `_run_plot`, `_run_standardize`, `_run_app`). `COMMANDS` maps subcommand → (handler, description). Handlers import their analysis module inside the function so `glyco --help` stays fast. Analysis modules contain no argv handling; the one exception is a `python -m glycokit.glyco` shim at the bottom of `glyco.py` that forwards to `glyco run` (`compare.py` uses that command by default).
- **`parsers.py`** builds the argparse parsers (`base_parser`, shared option groups). `_cli_common.py` holds the shared building blocks and must stay stdlib-only and import no other glycokit module (parsers.py imports it). The Streamlit `app.py` generates its parameter widgets from `parsers.base_parser`, so a new CLI option shows up in the app too.
- **`glyco.py`** — `GlycoAnalysis(GlycoWriterMixin, BlockingMixin, SelectionMixin, SasaHostMixin, ResidueOutputMixin, AnalysisBase)`: construction, parameters, `run` and the per-frame flow. The mixins live in `glyco_output.py` (glyco-only CSV and run-config writers), `blocking.py` (visibility and blocker tests), `selection.py` (selection checks) and `glyco_sasa.py` (FreeSASA step). Counting modes are selected by `--mode` / `--blocking` (`default` with `vdw` or `cylinder`; `v1`/`box` and `v2`/`cylinder` reproduce the original GLYCO and GLYCO-2 scripts); allowed combinations are in `config._BLOCKING_TESTS`.
- **`utils.py`** holds the numerical kernels (numba `njit`/`prange` such as `box_pairs`, scipy cKDTree helpers) and backend selection. **`_gpu.py`** are optional CUDA kernels (cupy/numba-cuda); import it only when the CUDA backend is requested (cupy is excluded on macOS).
- **`residue_output.py`** — `ResidueOutputMixin`, shared by `GlycoAnalysis` and `mdafreesasa.FreesasaAnalysis`. It holds the class attributes, hooks and the `__init_subclass__` contract, and is composed from the mixins in **`output/`**: `frames.py` (analysed frames), `tables.py` (CSV helpers), `pdb_writers.py` (B-factor and statistics PDBs), `statistics.py` (histograms, rankings), `scripts.py` (VMD/ChimeraX) and `plots.py` (time series, top residues, histograms, and the figure helpers). The host class must provide `u`, `outdir`, `_residue_column_atoms` and `_residue_values`. `viewer_scripts.py` and `structure_io.py` are the plain-function backends (structure_io preserves chain/segment IDs that MDAnalysis' PDBWriter would overwrite).
- **`sasa.py` / `mdafreesasa.py`** — `glyco sasa`: per-residue FreeSASA, parallel across frames (one single-threaded process per worker).
- **`standardize/`** — normalises input structures (reading, residue/glycan labelling, link detection, writing, `*_std.pdb` plus JSON/CSV reports); `glyco standardize` runs it via `_run_standardize`. `ValueError` from it is reported by `cli.py` without a traceback.
- **`plot_runs.py`** — `glyco plot`: overlays `frame_summary.csv` from several finished runs.
- **`app.py`** — Streamlit front end; `glyco app` launches it through `_run_app` in `cli.py`. It talks to the CLI via env vars: `GLYCO_STREAMLIT=1` (plain output) and the `GLYCO_PROGRESS_FILE` JSON written by `progress.py`.
- **`console.py`** — colour/styling (honours `NO_COLOR`, `FORCE_COLOR`, `--color`); `warnlog.py`, `progress.py` are shared reporting. `config.py` holds constants (output file names, mode tables, exception tuples).
- Packaged data: `glycokit/data/legacy_pdbs/*.pdb`; sample inputs also live in `glycokit/data/`.

## Testing notes

- `glycokit/tests/conftest.py` is large and provides custom options: `--glyco-structure`, `--glyco-system` (topology,trajectory), `--glyco-max-frames`, `--glyco-modes`, `--glyco-order`, `--glyco-compare*`. Values resolve as pytest option > `GLYCO_COMPARE_<NAME>` env var > default. Custom markers: `glyco_kind`, `glyco_modes`, `slow`, `legacy`.
- `test_legacy.py` is slow and runs the legacy GLYCO tools via `compare.py` (needs external paths); `glyco_cases.py` defines the per-mode test specs (`MODE_SPECS`).
- The Numba cache dir is set in conftest so the parallel v1 box kernel compiles once per machine; `tests/.numba_cache` should be gitignored.
