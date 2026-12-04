"""
Unit and regression tests for the glycokit package.

Inputs come from conftest.py options, e.g.
    pytest --glyco-structure=a.pdb
    pytest --glyco-structure=a.pdb --glyco-modes=default,v2
    pytest -n auto --dist loadgroup --glyco-order slow-first

The analysis is the only expensive thing here, so it runs

  * once per (structure, mode): the cached ``runner`` run, shared by
    every test that checks the numbers;
  * once per (structure, mode) on the LAST analysed frame: frame
    slicing, CLI parity, -j parity and the get_blockers checks all ask
    for that same frame, so they share one cache entry (_one_frame);
  * once per session on one frame (``api_run``): the tests that check
    the API rather than the numbers;
  * once for the first trajectory (structure, mode): the in-memory
    Universe check, which runner() cannot cache.

Tests restricted to one combination skip (rather than parametrise down)
so they stay in the (case, mode) xdist group and reuse its cached run.
Tests that only read selections use the session-cached ``loaded``
Universes instead of parsing the topology again.

Fast inner loop:
    pytest -m "not slow" --glyco-modes default
"""

# pytest fixtures arrive as arguments, so these limits don't fit tests
# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals

import contextlib
import csv
import hashlib
import inspect
import itertools
import json
import logging
import math
from collections import Counter
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pytest
from MDAnalysis.coordinates.memory import MemoryReader

from glycokit import cli
from glycokit.cli import run as cli_run
from glycokit.config import RESIDUE_FRAMES_NAME
from glycokit.glyco import GlycoAnalysis
from glycokit.tests.glyco_cases import MODE_SPECS
from glycokit.tests.sasa_probe import capture
from glycokit.utils import _parser_defaults

EXPECTED_FILES = (
    "b_factors.pdb", "b_factors.npy", "frame_summary.csv", RESIDUE_FRAMES_NAME,
    "residue_summary.csv", "excluded_glycan_atoms.csv", "run_config.json",
)
EXCLUSION_REASONS = {"outside_distance_cutoff", "blocked_for_all_start_atoms"}
#: files the CLI and the library must write byte for byte identically
COMPARED_CSVS = (
    "residue_summary.csv", "excluded_glycan_atoms.csv", "frame_summary.csv",
    RESIDUE_FRAMES_NAME,
)

# blocking test each mode resolves to when --blocking is not given
RESOLVED_BLOCKING = {"default": "vdw", "v1": "box", "v2": "cylinder"}
BLOCKER_MODES = ("default", "default-cylinder", "v2")

#: glycan residue names of LEGACY_PDB (from its file name)
LEGACY_GLYCANS = "AMA BGL BMA"


@pytest.fixture(name="cuda_device")
def fixture_cuda_device():
    """Skip at setup, not at import: the check loads cupy and the driver."""
    from glycokit.utils import (
        gpu_status,  # pylint: disable=import-outside-toplevel
    )

    status = gpu_status()
    if not status[0]:
        pytest.skip(f"no usable CUDA GPU: {status[1:] or ''}")


@pytest.fixture(scope="session", name="_gpu_subset")
def fixture_gpu_subset(glyco, _parsed_universe):
    """A few glycan residues plus the protein around them.

    small_universe is protein-only, so the glycan selection would be
    empty and construction would fail with '0 atoms selected'.
    """
    gly = _parsed_universe.select_atoms(f"resname {LEGACY_GLYCANS}")
    if not gly:
        pytest.skip(f"LEGACY_PDB has no {LEGACY_GLYCANS} residues")
    gly = gly.residues[:2].atoms
    near = _parsed_universe.select_atoms(
        "byres (protein and around 12 group gly)", gly=gly)
    return mda.Merge(near, gly)


@pytest.fixture(name="gpu_universe")
def fixture_gpu_universe(_gpu_subset):
    """Fresh copy per test; run() moves the trajectory."""
    return _gpu_subset.copy()


def _gpu_kwargs(blocking):
    # explicit selections: the parser defaults are tuned for a whole PDB and
    # may select nothing in a merged subset
    return {
        "blocking": blocking, "skip_sasa": True, "prot_sel": "protein",
        "gly_sel": f"resname {LEGACY_GLYCANS}", "block_sel": "protein",
        "outdir": "unused"}


@pytest.mark.parametrize("blocking", ["vdw", "cylinder"])
def test_gpu_matches_cpu(cuda_device, gpu_universe, blocking):
    """The CUDA kernel classifies the same pairs as _visibility().

    Compares the two implementations directly on one frame: both take
    their cutoff pairs from the same CPU KD-tree, so only the blocking
    test differs.  --skip-sasa removes the FreeSASA pass and makes every
    residue a start residue, so more pairs reach the blocking test.
    """
    from glycokit import _gpu  # pylint: disable=import-outside-toplevel

    a = GlycoAnalysis(gpu_universe, device="cpu", **_gpu_kwargs(blocking))
    a.run(write=False)

    start_idx = a.surface_start_indices(0)
    mode, blk = a._mode, a._blocking  # pylint: disable=protected-access
    cand_c, vis_c, nb_c, *_ = a._visibility(start_idx, mode, blk)  # pylint: disable=protected-access
    cand_g, vis_g, nb_g, _mean = _gpu.GpuBlocking(a).visibility(
        start_idx, mode, blk)

    assert len(cand_c), "no candidate pairs: widen the shell in _gpu_subset"
    if nb_c == 0:
        pytest.skip(
            "nothing is blocked in this subset, so only the shared CPU "
            "cutoff-pair search was compared; widen the shell")

    assert nb_g == nb_c
    np.testing.assert_array_equal(cand_g, cand_c)
    np.testing.assert_array_equal(vis_g, vis_c)


# --------------------------------------------------------------------------
# helpers: constant-memory file comparison
# --------------------------------------------------------------------------


def file_digest(path, algorithm="sha256"):
    """Streamed digest; memory use does not depend on file size."""
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, algorithm).hexdigest()


def _first_difference(a, b, width=200):
    """(line number, line in a, line in b) of the first difference, streamed."""
    with (open(a, newline="", encoding="utf-8") as
          fa, open(b, newline="", encoding="utf-8") as fb,
          ):
        for n, (la, lb) in enumerate(itertools.zip_longest(fa, fb), 1):
            if la != lb:
                return (
                    n, (la or "<EOF>")[:width].rstrip("\n"),
                    (lb or "<EOF>")[:width].rstrip("\n"),
                )
    return None


def assert_same_file(a, b, label=None):
    """Byte-identical check without reading either file into memory."""
    a, b = Path(a), Path(b)
    label = label or a.name
    for p in (a, b):
        assert p.is_file(), f"{label}: missing {p}"
    if a.stat().st_size == b.stat().st_size and file_digest(a) == file_digest(
            b):
        return
    diff = _first_difference(a, b)
    where = (
        f"first difference at line {diff[0]}:\n  {a}: {diff[1]}\n"
        f"  {b}: {diff[2]}" if diff else "files differ only in line endings")
    pytest.fail(
        f"{label}: files differ ({a.stat().st_size} vs {b.stat().st_size} "
        f"bytes); {where}", pytrace=False,
    )


def iter_csv(path):
    """Stream CSV rows as dicts instead of materialising the whole file."""
    with open(path, newline="", encoding="utf-8") as handle:
        yield from csv.DictReader(handle)


@contextlib.contextmanager
def open_csv(path):
    """``(header, row iterator)`` of a CSV.

    csv.reader with column indices is markedly faster than DictReader,
    which matters for excluded_glycan_atoms.csv (up to one row per
    residue and glycan atom), and it also keeps duplicate column names
    apart, which residue_frames.csv can have.
    """
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        yield next(reader, []), reader


def pdb_bfactors(path):
    """B-factor column of every ATOM/HETATM record, in file order.

    Read directly instead of through MDAnalysis: parsing a topology of
    tens of thousands of atoms costs seconds, and this also checks the
    column formatting.
    """
    with open(path, encoding="utf-8") as handle:
        return np.array(
            [
                float(line[60:66]) for line in handle
                if line.startswith(("ATOM  ", "HETATM"))
            ])


def _approx_equal(got, expected, rel=1e-5):
    """Compare a CSV float with a computed one; NaN equals NaN.

    The CSV outputs keep six significant digits (utils._fmt_float), so the
    rounding error is up to 5e-6 relative for values >= 0.5.
    """
    if math.isnan(expected):
        return math.isnan(got)
    return got == pytest.approx(expected, rel=rel, abs=1e-9)


# --------------------------------------------------------------------------
# helpers: fixtures
# --------------------------------------------------------------------------


@pytest.fixture(scope="session", name="first_case")
def fixture_first_case(pytestconfig):
    """The first configured structure; skips without structures."""
    if not pytestconfig.glyco_cases:
        pytest.skip("no structures given")
    return pytestconfig.glyco_cases[0]


@pytest.fixture(scope="session", name="first_combo")
def fixture_first_combo(pytestconfig):
    """first_combo(kind=None) -> the first (case id, mode) pytest generates.

    Mirrors pytest_generate_tests (cases outer, modes inner) and honours
    the per-case 'modes' restriction, so a test limited to one
    combination is limited to one that actually exists.
    """

    def get(kind=None):
        for case in pytestconfig.glyco_cases:
            if kind is not None and case.kind != kind:
                continue
            allowed = case.settings.get("modes")
            for mode in pytestconfig.glyco_modes:
                if allowed is None or mode in allowed:
                    return case.id, mode
        return None, None

    return get


@pytest.fixture(scope="session", name="loaded")
def fixture_loaded(glyco):
    """Session cache of parsed Universes, one per structure.

    Parsing the topology is slow and several tests only read selections
    from it.  Read-only: a test that calls run() or changes topology
    attributes must load its own Universe.
    """
    cache = {}

    def load(case):
        key = (case.top, tuple(case.traj or ()))
        if key not in cache:
            cache[key] = glyco.load_universe(case.top, list(case.traj) or None)
        return cache[key]

    return load


@pytest.fixture(scope="session", name="api_run")
def fixture_api_run(glyco, glyco_params, first_case):
    """One single-frame analysis shared by every API-level test.

    These tests check behaviour that does not depend on the structure,
    the mode or the number of frames, so none of them may trigger a run
    of its own.  Its own Universe: run() moves the trajectory and fills
    results, so the ``loaded`` cache must not be used.
    """
    analysis = _make_analysis(glyco, glyco_params, first_case)
    analysis.run(frames=[0], write=False)
    return analysis


def _skip_unless_first(case, mode, combo, what):
    """Skip outside the first (structure, mode).

    `what` is plumbing that cannot depend on either, so checking it once
    saves a whole analysis per remaining combination.
    """
    case_id, first_mode = combo
    if case_id is None:
        pytest.skip("no (structure, mode) combination configured")
    if (case.id, mode) != (case_id, first_mode):
        pytest.skip(f"{what} is checked once, for {case_id} / {first_mode}")


# --------------------------------------------------------------------------
# helpers: analysis results
# --------------------------------------------------------------------------


def _make_analysis(glyco, glyco_params, case, universe=None, **overrides):
    """GlycoAnalysis for ``case`` with the case parameters plus ``overrides``."""
    if universe is None:
        universe = glyco.load_universe(case.top, list(case.traj) or None)
    return glyco.GlycoAnalysis(universe, **{**glyco_params(case), **overrides})


def _analyzed(analysis):
    """Trajectory frame index of each analyzed frame (public result)."""
    return np.asarray(analysis.results.trajectory_frames)


def _one_frame(case, mode, runner):
    """``(run, frames argument)`` of the cached one-frame run of ``case``.

    Every test that needs a single frame asks for the LAST analysed one,
    so they all share this cache entry instead of each paying for a run
    of its own.  A single-frame input is its own answer; the frames
    argument is returned because runner() keys "auto" and None
    separately, so only the original argument is a cache hit.
    """
    full = runner(case, mode)
    analyzed = _analyzed(full.analysis)
    if len(analyzed) == 1:
        return full, "auto"
    frames = [int(analyzed[-1])]
    return runner(case, mode, frames=frames), frames


def ca_keys(analysis):
    """(chain, resid+icode, resname) of every CA column, as the CSVs write them."""
    return analysis.residue_identity()


def unique_ca_keys(analysis):
    """CA keys; skips if they cannot identify residues uniquely."""
    keys = ca_keys(analysis)
    if len(set(keys)) != len(keys):
        pytest.skip(
            "(chain, resid, resname) is not unique for this structure; "
            "CSV rows cannot be matched to residues")
    return keys


def _last_k(analysis):
    return analysis.n_frames - 1


def _last_counts(analysis):
    return np.asarray(analysis.all_counts)[-1].astype(int)


def _last_analyzed(run):
    analyzed = _analyzed(run.analysis)
    if len(analyzed) < 2:
        pytest.skip("needs at least two analysed frames")
    return len(analyzed) - 1, int(analyzed[-1])


def _surface_mask(analysis):
    """Per-frame mask of the surface CA columns, as _frame_statistics
    builds it (NaN >= cutoff is False, so --skip-sasa needs its own
    branch)."""
    counts = np.asarray(analysis.all_counts)
    if analysis.skip_sasa:
        return np.ones_like(counts, dtype=bool)
    return np.asarray(analysis.results.sasa) >= analysis.area_cutoff


def _blocked_pair_count(analysis, blockers):
    """Unique (start atom, glycan atom) pairs, as n_blocked_pairs counts
    them.  Mirrors GlycoAnalysis._blocked_stats; keep the two in step."""
    if len(blockers) == 0:
        return 0
    n_gly = len(analysis.gly_atoms)
    key = (
        blockers[:, 0].astype(np.int64) * n_gly +
        blockers[:, 2].astype(np.int64))
    return len(np.unique(key))


def _assert_positive_radii(calls, label):
    bad = [
        (
            c["caller"][0], a.get("chain"), a.get("resnum"), a.get("resname"),
            a.get("name"), a["radius"],
        ) for c in calls for a in c["atoms"] if not a["radius"] > 0
    ]
    assert not bad, (
        f"{label}: zero/invalid radius passed to FreeSASA: {bad[:10]}")


def _mode_cli_args(mode):
    """glyco CLI flags of a test mode."""
    glyco_mode, blocking = MODE_SPECS[mode]
    return ["--mode", glyco_mode
            ] + (["--blocking", blocking] if blocking else [])


# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------


def test_parameters_are_declared():
    """Every base_parser() destination has a class annotation (keeps E1101
    meaningful)."""
    declared = set(inspect.get_annotations(GlycoAnalysis))
    destinations = set(_parser_defaults())
    missing = sorted(destinations - declared)
    stale = sorted(declared - destinations)
    assert not missing, f"parser destinations without an annotation: {missing}"
    assert not stale, f"annotations that are not parser destinations: {stale}"


def test_unknown_parameter_rejected(glyco, glyco_params, first_case, loaded):
    """Typos in keyword arguments fail instead of being ignored."""
    with pytest.raises(TypeError, match="vdw_scale"):
        glyco.GlycoAnalysis(
            loaded(first_case), **glyco_params(first_case), vdw_scal=0.8)


def test_histograms_stored_once(api_run):
    """The histograms are stored in results and reused by every caller."""
    values, hist = api_run.residue_histograms()
    again_values, again_hist = api_run.residue_histograms()

    assert hist is again_hist is api_run.results.residue_histograms
    assert values is again_values is api_run.results.count_values
    assert hist.shape[0] == len(api_run.prot_atoms)
    assert not hist.flags.writeable
    assert not values.flags.writeable


def test_histograms_before_run_raise(glyco, glyco_params, first_case, loaded):
    """residue_histograms() needs a finished run."""
    analysis = _make_analysis(
        glyco, glyco_params, first_case, universe=loaded(first_case))
    with pytest.raises(RuntimeError):
        analysis.residue_histograms()


def test_invalid_selection_reports_value_error(
        glyco, glyco_params, first_case, loaded):
    """An invalid selection is reported as ValueError, not an MDAnalysis error."""
    with pytest.raises(ValueError, match="invalid atom selection"):
        _make_analysis(
            glyco, glyco_params, first_case, universe=loaded(first_case),
            gly_sel="nosuchkeyword FOO")


def test_v1_without_record_types_warns(glyco, glyco_params, first_case):
    """v1 blockers fall back to all records when record_type is missing.

    Loads its own Universe: it deletes a topology attribute, so the
    session cache must not be used.
    """
    u = glyco.load_universe(first_case.top, list(first_case.traj) or None)
    if hasattr(u.atoms, "record_types"):
        u.del_TopologyAttr("record_types")
    with pytest.warns(UserWarning, match="record_type is unavailable"):
        _make_analysis(glyco, glyco_params, first_case, universe=u, mode="v1")


def test_bad_trajectory_load_is_value_error(glyco, first_case, tmp_path):
    """Without a parser, an unreadable trajectory is reported as ValueError."""
    bad = tmp_path / "bad.xtc"
    bad.write_bytes(b"not a trajectory")

    with pytest.raises(ValueError, match="could not load") as exc_info:
        # args is only used after a successful load, so None is enough here
        cli_run._run_job(  # pylint: disable=protected-access
            None,
            first_case.top,
            [str(bad)],
            str(tmp_path / "out"),
            verbose=False,
        )

    assert "with -b/--traj" in str(exc_info.value)  # trajectory-specific hint
    assert exc_info.value.__cause__ is not None  # original load error chained


def test_bad_trajectory_load_cli_exit(
        glyco_cli_args, first_case, tmp_path, capsys):
    """Through main(), an unreadable trajectory is a usage error (exit 2)."""
    bad = tmp_path / "bad.xtc"
    bad.write_bytes(b"not a trajectory")
    argv = [
        "-a", first_case.top, "-b",
        str(bad), *glyco_cli_args(first_case), "-o",
        str(tmp_path / "out"), "--force",
    ]
    try:
        with pytest.raises(SystemExit) as exc_info:
            cli.main(["run", *argv])
    finally:
        logging.captureWarnings(False)
    assert exc_info.value.code == 2
    assert "could not load" in capsys.readouterr().err


# --------------------------------------------------------------------------
# every input and mode: all of these share one cached run
# --------------------------------------------------------------------------


def test_outputs(case, mode, runner):
    """All output files exist, and run_config.json describes the run."""
    r = runner(case, mode)
    missing = [f for f in EXPECTED_FILES if not (r.outdir / f).is_file()]
    assert not missing, f"missing output files: {missing}"

    config = json.loads(
        (r.outdir / "run_config.json").read_text(encoding="utf-8"))
    glyco_mode, blocking = MODE_SPECS[mode]
    assert config["mode"] == glyco_mode
    assert config["blocking"] == (blocking or RESOLVED_BLOCKING[glyco_mode])
    assert config["trajectory_frames"] == _analyzed(r.analysis).tolist()


def test_counts_valid(case, mode, runner):
    a = runner(case, mode).analysis
    counts = np.asarray(a.all_counts)
    assert counts.shape == (a.n_frames, len(a.prot_atoms))
    assert np.issubdtype(counts.dtype, np.integer), counts.dtype
    assert np.all(counts >= 0)
    assert counts.max(initial=0) <= len(a.gly_atoms)


def test_buried_residues_have_zero_count(case, mode, runner):
    a = runner(case, mode).analysis
    buried = np.asarray(a.results.sasa) < a.area_cutoff
    assert np.all(np.asarray(a.all_counts)[buried] == 0)


def test_frame_summary(case, mode, runner):
    """One row per analyzed frame, and its statistics match the counts."""
    r = runner(case, mode)
    a = r.analysis
    analyzed = _analyzed(a).tolist()
    counts = np.asarray(a.all_counts)

    # every per-frame statistic vectorised once, instead of a
    # surface_start_indices() call per CSV row
    surface = _surface_mask(a)
    n_surface = surface.sum(axis=1)
    total = counts.sum(axis=1)
    nonzero = np.count_nonzero(counts, axis=1)
    if counts.shape[1]:
        mean = counts.mean(axis=1)
        biggest = counts.max(axis=1)
    else:
        mean = np.full(len(counts), np.nan)
        biggest = np.zeros(len(counts), dtype=np.int64)
    with np.errstate(invalid="ignore"):
        mean_surface = np.where(
            n_surface > 0,
            (counts * surface).sum(axis=1) / np.maximum(n_surface, 1), np.nan)

    n_rows = 0
    for k, row in enumerate(iter_csv(r.outdir / "frame_summary.csv")):
        assert k < a.n_frames, (
            f"frame_summary.csv has more than {a.n_frames} rows")
        assert int(row["analyzed_frame"]) == k
        assert int(row["trajectory_frame"]) == analyzed[k]
        assert int(row["n_surface_residues"]) == a.results.n_surface_residues[k]
        assert int(row["n_counted_residues"]) == nonzero[k]
        assert int(row["total_glycan_count"]) == total[k]
        assert int(row["max_glycan_count"]) == biggest[k]
        assert _approx_equal(float(row["mean_glycan_count"]), mean[k])
        assert _approx_equal(
            float(row["mean_surface_glycan_count"]), mean_surface[k])

        # provenance: one -b/--traj file per run_index, local frame in range
        assert int(row["run_index"]) >= 0
        assert int(row["frame_in_run"]) >= 0

        n_blocked = int(row["n_blocked_pairs"])
        mean_d = float(row["mean_blocked_distance"])
        assert n_blocked >= 0
        assert np.isnan(mean_d) == (n_blocked == 0)
        n_rows += 1
    assert n_rows == a.n_frames

    # the surface count itself: distinct residues among the surface start
    # atoms, checked outside the CSV loop
    for k in range(a.n_frames):
        start_idx = a.surface_start_indices(k)
        expected = len(np.unique(a.start_atoms.resindices[start_idx]))
        assert a.results.n_surface_residues[k] == expected


def test_residue_frames_matches_counts(case, mode, runner):
    """residue_frames.csv is the whole glycan_counts array."""
    r = runner(case, mode)
    a = r.analysis
    analyzed = _analyzed(a).tolist()
    counts = np.asarray(a.all_counts)
    labels = [
        f"{chain}:{resname}{resid}"
        for chain, resid, resname in a.residue_identity()
    ]

    with open_csv(r.outdir / RESIDUE_FRAMES_NAME) as (header, rows):
        assert header[:3] == ["analyzed_frame", "trajectory_frame", "time"]
        assert header[3:] == labels
        n_rows = 0
        for k, row in enumerate(rows):
            assert int(row[0]) == k
            assert int(row[1]) == analyzed[k]
            got = np.array([int(v) for v in row[3:]], dtype=np.int64)
            np.testing.assert_array_equal(got, counts[k], err_msg=f"frame {k}")
            n_rows += 1
    assert n_rows == a.n_frames


def test_bfactors_npy(case, mode, runner):
    r = runner(case, mode)
    np.testing.assert_array_equal(
        np.load(r.outdir / "b_factors.npy"), r.analysis.all_counts, strict=True)


def test_residue_summary_matches_counts(case, mode, runner):
    r = runner(case, mode)
    a = r.analysis
    keys = unique_ca_keys(a)
    k_last = _last_k(a)
    tf_last = int(_analyzed(a)[k_last])
    counts, sasa = _last_counts(a), np.asarray(a.results.sasa)[k_last]

    got = {}
    for row in iter_csv(r.outdir / "residue_summary.csv"):
        assert int(row["analyzed_frame"]) == k_last
        assert int(row["trajectory_frame"]) == tf_last
        key = (row["chain"], row["resid"], row["resname"])
        assert key not in got, f"duplicate residue row {key}"
        got[key] = (int(row["glycan_count"]), float(row["sasa"]))

    # zero-count residues are omitted in every mode
    expected = {k: int(c) for k, c in zip(keys, counts) if c}
    assert {k: v[0] for k, v in got.items()} == expected
    for key, s in zip(keys, sasa):
        if key in got:
            assert got[key][1] == pytest.approx(s, rel=1e-5, abs=1e-6), key


def test_excluded_atoms_consistent(case, mode, runner, glyco):
    """One row per glycan atom missing from each residue's visibility union.

    The table holds up to n_residues x n_glycan_atoms rows, so it is
    streamed with csv.reader.  Rows are written residue by residue, so
    duplicates are detected within the current residue only, which keeps
    memory at O(n_glycan_atoms) instead of O(rows); the per-row
    assertions are collected and reported once.
    """
    r = runner(case, mode)
    a = r.analysis
    keys = unique_ca_keys(a)
    n_gly = len(a.gly_atoms)
    count_of = {
        (c, rid): int(n)
        for (c, rid, _), n in zip(keys, _last_counts(a))
    }
    serials = {str(s) for s in glyco.pdb_atom_ids(a.gly_atoms)}

    per_residue = Counter()
    finished = set()
    current, seen = None, set()
    bad_reason, bad_serial, bad_count = set(), set(), set()
    unknown_residue, split_residue, duplicate = set(), set(), set()

    with open_csv(r.outdir / "excluded_glycan_atoms.csv") as (header, rows):
        i_chain = header.index("chain")
        i_resid = header.index("resid")
        i_count = header.index("glycan_count")
        i_serial = header.index("glycan_atom_serial")
        i_reason = header.index("reason")
        for row in rows:
            key = (row[i_chain], row[i_resid])
            if key != current:
                if current is not None:
                    finished.add(current)
                if key in finished:
                    split_residue.add(key)
                current, seen = key, set()
                if key not in count_of:
                    unknown_residue.add(key)
                elif int(row[i_count]) != count_of[key]:
                    bad_count.add(key)
            serial = row[i_serial]
            if serial in seen:
                duplicate.add((key, serial))
            seen.add(serial)
            if row[i_reason] not in EXCLUSION_REASONS:
                bad_reason.add(row[i_reason])
            if serial not in serials:
                bad_serial.add(serial)
            per_residue[key] += 1

    assert not bad_reason, f"unknown reason(s): {sorted(bad_reason)[:10]}"
    assert not bad_serial, f"unknown glycan serial(s): {sorted(bad_serial)[:10]}"
    assert not unknown_residue, (
        f"unknown residue(s): {sorted(unknown_residue)[:10]}")
    assert not bad_count, f"glycan_count mismatch: {sorted(bad_count)[:10]}"
    assert not duplicate, f"duplicate rows: {sorted(duplicate)[:10]}"
    assert not split_residue, (
        f"non-contiguous residue rows: {sorted(split_residue)[:10]}")

    wrong = {
        key: n
        for key, n in per_residue.items() if n != n_gly - count_of[key]
    }
    assert not wrong, f"wrong number of excluded atoms: {sorted(wrong)[:10]}"
    assert set(per_residue) == {k for k, n in count_of.items() if 0 < n < n_gly}
    assert not [w for w in r.warnings if "union size" in w]


def test_case_selections(case, case_settings, loaded):
    """Per-structure selections select atoms; legacy glycan names select the
    same atoms."""
    s = case_settings(case)
    u = loaded(case)  # read-only: no analysis needed
    glycans = u.select_atoms(s["gs"])
    assert len(glycans), f"{case.id}: gs {s['gs']!r} selects no atoms"
    assert len(u.select_atoms(f"({s['ps']}) and name CA")), (
        f"{case.id}: ps {s['ps']!r} selects no CA atoms")
    legacy = s["legacy_glycans"]
    if not legacy:
        pytest.skip("no legacy glycan names for this structure")
    too_long = [n for n in legacy if len(n) > 4]
    assert not too_long, (
        f"{case.id}: legacy tools read 4-character residue names: {too_long}")
    legacy_atoms = u.select_atoms("resname " + " ".join(legacy))
    assert set(legacy_atoms.indices) == set(glycans.indices), (
        f"{case.id}: gs {s['gs']!r} selects {len(glycans)} atoms "
        f"({sorted(set(glycans.resnames))}), but legacy names {list(legacy)} "
        f"select {len(legacy_atoms)}; glycokit and the legacy tools would see "
        f"different glycans")


@pytest.mark.slow
def test_cli_matches_library(
        case, mode, runner, glyco, glyco_cli_args, pytestconfig, tmp_path):
    """The CLI writes the same results as the library; FreeSASA gets valid radii.

    Compares one frame: this is argument wiring and output writing, not
    frame arithmetic (test_frame_summary and test_residue_frames_*
    cover the multi-frame tables), and the library side is the run the
    frame-slicing tests already cached.
    """
    r, _ = _one_frame(case, mode, runner)

    cli_dir = tmp_path / "cli"
    argv = ["-a", case.top]
    if case.traj:
        argv += ["-b", *case.traj]
    argv += [
        *glyco_cli_args(case), *_mode_cli_args(mode), "-o",
        str(cli_dir), "--force", "--write-excluded", "-j",
        str(pytestconfig.glyco_n_workers),
    ]
    if r.frames is not None:
        argv += ["--frames", *map(str, r.frames)]
    try:
        with capture(tmp_path / "radii_cli.json", require_calls=True) as probe:
            assert cli.main(["run", *argv]) == 0
    finally:
        logging.captureWarnings(False)

    _assert_positive_radii(probe["calls"], "CLI")
    for name in COMPARED_CSVS:
        assert_same_file(
            r.outdir / name, cli_dir / name, f"CLI vs library: {name}")
    np.testing.assert_array_equal(
        np.load(cli_dir / "b_factors.npy"), r.analysis.all_counts, strict=True)


def test_bfactors_pdb_per_residue(case, mode, runner):
    """Every atom of a residue has the same B-factor; other atoms have 0.

    Compares the whole column at once instead of looping over residues,
    and reads the column directly instead of re-parsing the PDB with
    MDAnalysis.
    """
    r = runner(case, mode)
    a = r.analysis
    k = -1 if a.bfactor_frame is None else a.bfactor_frame

    per_residue = np.zeros(len(a.u.residues))
    per_residue[a.prot_atoms.resindices] = np.asarray(a.all_counts)[k]
    expected = per_residue[a.u.atoms.resindices]
    if expected.max(initial=0) > 999.99:
        pytest.skip("counts exceed the PDB B-factor column width (999.99)")

    got = pdb_bfactors(r.outdir / "b_factors.pdb")
    assert got.shape == expected.shape, (
        f"b_factors.pdb has {got.size} atom records, the Universe has "
        f"{expected.size} atoms")
    bad = np.flatnonzero(np.abs(got - expected) > 0.01)
    assert not bad.size, (
        f"{bad.size} atom(s) have the wrong B-factor, first at index "
        f"{bad[0]}: {got[bad[0]]} != {expected[bad[0]]}")


@pytest.mark.slow
def test_n_workers_serial_equals_parallel(case, mode, runner, pytestconfig):
    """-j only changes how work is split (KD-tree threads, or v1 box processes).

    One frame is enough, because the split is per frame: whichever of
    1 / n is the session value is the cached single-frame run, so this
    costs exactly one extra run.
    """
    _, frames = _one_frame(case, mode, runner)
    n = pytestconfig.glyco_n_workers
    n = 2 if n == 1 else n
    serial = runner(case, mode, frames=frames, n_workers=1)
    parallel = runner(case, mode, frames=frames, n_workers=n)
    for name in ("glycan_counts", "n_blocked_pairs", "mean_blocked_distance"):
        np.testing.assert_array_equal(
            getattr(serial.analysis.results, name),
            getattr(parallel.analysis.results, name), err_msg=name,
        )
    assert_same_file(
        serial.outdir / "excluded_glycan_atoms.csv",
        parallel.outdir / "excluded_glycan_atoms.csv",
        f"serial vs parallel ({n} workers)",
    )


@pytest.mark.glyco_modes("v1")
def test_get_blockers_rejects_box_test(case, mode, runner):
    a = runner(case, mode).analysis
    with pytest.raises(ValueError, match="box test"):
        a.get_blockers()


# --------------------------------------------------------------------------
# trajectories
# --------------------------------------------------------------------------


@pytest.mark.glyco_kind("trajectory")
def test_frame_slicing_consistent(case, mode, runner):
    """Slicing to one frame gives that frame's results.

    Uses the last analysed frame, so an off-by-one in the frame mapping
    cannot pass, and so the single-frame run is the cache entry the CLI,
    -j and get_blockers tests reuse.
    """
    full = runner(case, mode)
    k, _ = _last_analyzed(full)
    single, _ = _one_frame(case, mode, runner)
    np.testing.assert_array_equal(
        single.analysis.all_counts[0], full.analysis.all_counts[k])
    np.testing.assert_allclose(
        single.analysis.residue_areas[0], full.analysis.residue_areas[k])


@pytest.mark.slow
@pytest.mark.glyco_kind("trajectory")
def test_trajectory_frame_equals_single_structure(
        case, mode, runner, glyco, first_combo):
    """A frame of the trajectory == a 1-frame Universe of the same coordinates.

    Checks that nothing depends on reader state, which does not depend
    on the structure or the mode, so it runs once: runner() cannot cache
    a run that is given its own Universe, so every combination would be
    a full extra analysis.  The per-mode frame arithmetic is covered by
    test_frame_slicing_consistent.
    """
    _skip_unless_first(
        case, mode, first_combo("trajectory"), "in-memory Universe parity")
    full = runner(case, mode)
    k, frame = _last_analyzed(full)
    u = glyco.load_universe(case.top, list(case.traj))
    ts = u.trajectory[frame]
    extra = {} if ts.dimensions is None else {"dimensions": ts.dimensions}
    u1 = mda.Universe(
        case.top,
        u.atoms.positions.copy()[None], format=MemoryReader, **extra)
    single = runner(case, mode, frames=None, universe=u1)
    np.testing.assert_array_equal(
        single.analysis.all_counts[0], full.analysis.all_counts[k])
    np.testing.assert_allclose(
        single.analysis.residue_areas[0], full.analysis.residue_areas[k])


@pytest.mark.glyco_kind("trajectory")
@pytest.mark.glyco_modes(*BLOCKER_MODES)
def test_get_blockers_ignores_trajectory_position(case, mode, runner):
    """
    After run(), moving the trajectory must not change get_blockers(): SASA and
    coordinates both come from the requested analyzed frame, and the
    trajectory position is restored.

    Also covers get_blockers(start_idx=...), which bypasses the run cache.
    """
    r = runner(case, mode)
    a = r.analysis
    k_last, _ = _last_analyzed(r)  # skips with < 2 frames
    other = int(_analyzed(a)[0])  # differs from the last frame
    traj = a.u.trajectory
    old = int(traj.frame)

    expected = a.get_blockers(frame_index=-1)
    try:
        traj[other]  # pylint: disable=pointless-statement
        cached = a.get_blockers()  # default options: cache path
        assert traj.frame == other, "get_blockers() moved the trajectory"
        explicit = a.get_blockers(start_idx=a.surface_start_indices(k_last))
        assert traj.frame == other, (
            "get_blockers(start_idx=...) moved the trajectory")
    finally:
        traj[old]  # pylint: disable=pointless-statement  # results are shared

    for label, (blockers, dists) in (("cached path", cached),
                                     ("explicit start_idx", explicit)):
        np.testing.assert_array_equal(blockers, expected[0], err_msg=label)
        np.testing.assert_array_equal(dists, expected[1], err_msg=label)
    if len(expected[0]) == 0:
        pytest.skip(
            "no blocked pairs in the last frame; positions checked, "
            "blocker comparison was trivial")


@pytest.mark.glyco_kind("trajectory")
@pytest.mark.glyco_modes(*BLOCKER_MODES)
def test_get_blockers_frame_index(case, mode, runner):
    """
    get_blockers(frame_index=...) of the full run.

    The cached frame (--bfactor-frame, i.e. the last) must equal the same
    frame analysed alone; that run is the one test_frame_slicing_consistent
    already paid for.  An uncached frame is recomputed, and its blocked
    pairs must agree with the statistics the run stored for it.
    """
    full = runner(case, mode)
    _last_analyzed(full)  # skips with < 2 frames
    a = full.analysis
    single, _ = _one_frame(case, mode, runner)

    got_b, got_d = a.get_blockers(frame_index=-1)  # cache path
    exp_b, exp_d = single.analysis.get_blockers()
    np.testing.assert_array_equal(got_b, exp_b)
    np.testing.assert_array_equal(got_d, exp_d)

    # frame 0 is not the cached frame, so this takes the recompute path
    first_b, first_d = a.get_blockers(frame_index=0)
    if getattr(a, "_device", "cpu") == "cpu":  # GPU frames store GPU results
        assert _blocked_pair_count(a, first_b) == a.results.n_blocked_pairs[0]
        if len(first_b):
            assert np.all(first_d < a.distance_cutoff)


# --------------------------------------------------------------------------
# device
# --------------------------------------------------------------------------


def _gpu_ok():
    from glycokit.utils import (
        gpu_status,  # pylint: disable=import-outside-toplevel
    )
    return gpu_status()[0]


gpu = pytest.mark.skipif(not _gpu_ok(), reason="no usable CUDA GPU")

#: glycan residue names of LEGACY_PDB (from its file name)
LEGACY_GLYCANS = "AMA BGL BMA"


def test_device_gpu_rejected_for_v1(universe):
    with pytest.raises(ValueError, match="only supported with --mode default"):
        GlycoAnalysis(universe, mode="v1", device="gpu", outdir="unused")


@pytest.mark.parametrize("verbose", [False, True])
def test_prepare_runs_freesasa_exactly_once(
        universe, tmp_path, verbose, monkeypatch):
    """FreeSASA runs once in _prepare, whatever -v does.

    The stub returns zero areas of the right shape instead of calling
    the real FreeSASA: this test counts calls, and zero areas leave no
    surface residues, so the rest of the run costs almost nothing.  The
    real FreeSASA path is covered by every runner() test.
    """
    calls = []

    def counting(self):
        calls.append(getattr(self, "_frame_index", 0))
        return np.zeros((self.n_frames, self._n_res_rows))

    monkeypatch.setattr(GlycoAnalysis, "_run_freesasa", counting)
    analysis = GlycoAnalysis(universe, outdir=str(tmp_path)).run(
        frames=[0], write=False, verbose=verbose)
    assert len(calls) == 1
    if analysis.area_cutoff > 0:  # zero areas: nothing is a surface residue
        assert np.all(analysis.results.n_surface_residues == 0)


def test_single_frame_uses_gpu(cuda_device, gpu_universe, monkeypatch):
    """_single_frame runs non-output frames on the GPU, with equal results."""
    from glycokit import _gpu  # pylint: disable=import-outside-toplevel

    xyz = gpu_universe.atoms.positions.copy()
    gpu_universe.load_new(np.stack([xyz, xyz]), format=MemoryReader)

    calls = []
    original = _gpu.GpuBlocking.visibility

    def counting(self, *args, **kwargs):
        calls.append(0)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(_gpu.GpuBlocking, "visibility", counting)
    a = GlycoAnalysis(gpu_universe, device="gpu", **_gpu_kwargs("vdw"))
    a.run(write=False)

    assert len(calls) == 1, (
        "the GPU kernel never ran; _single_frame computes the "
        "--bfactor-frame frame on the CPU, and that is the last frame")
    counts = np.asarray(a.results.glycan_counts)
    np.testing.assert_array_equal(counts[0], counts[1])
