"""ResidueOutputMixin and its integration with GlycoAnalysis / FreesasaAnalysis."""

from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pytest

from glycokit import cli, sasa
from glycokit.output import plots
from glycokit.config import OUTPUT_FILES
from glycokit.glyco import GlycoAnalysis
from glycokit.sasa.analysis import FreesasaAnalysis
from glycokit.output.plots import (
    DUPLICATE_ATOL, _part_labels, _time_unit,
)
from glycokit.residue_output import ResidueOutputMixin
from glycokit.tests._helpers import (
    HOSTS, LEGACY_PDB, REQUIRED_METHODS, all_axes, chained, chained_timed,
    run_host, same_name_parts,
)

# pylint: disable=protected-access

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def _stub_hooks(names):
    return {name: (lambda self: None) for name in names}


@pytest.fixture(name="isolated_registry")
def fixture_isolated_registry(monkeypatch):
    """Copy of the registry, so classes defined in a test don't leak out."""
    reg = ResidueOutputMixin._registry
    monkeypatch.setattr(ResidueOutputMixin, "_registry", type(reg)(reg))
    return ResidueOutputMixin._registry


# ------------------------------------------------------------------ registry


def test_registry_matches_expected_hosts():
    assert set(ResidueOutputMixin._registry) == set(HOSTS)


@pytest.mark.parametrize("missing", REQUIRED_METHODS)
def test_missing_hook_rejected_at_definition(missing, isolated_registry):
    hooks = [n for n in REQUIRED_METHODS if n != missing]
    with pytest.raises(TypeError, match=missing):
        type("Incomplete", (ResidueOutputMixin, ), _stub_hooks(hooks))
    assert not any(c.__name__ == "Incomplete" for c in isolated_registry)


def test_abstract_subclass_not_registered(isolated_registry):
    cls = type("Abstract", (ResidueOutputMixin, ), {}, abstract=True)
    assert cls not in isolated_registry


def test_complete_subclass_registered(isolated_registry):
    cls = type(
        "Complete", (ResidueOutputMixin, ), _stub_hooks(REQUIRED_METHODS))
    assert cls in isolated_registry


def test_inherited_hooks_accepted(isolated_registry):
    base = type("Base", (ResidueOutputMixin, ), _stub_hooks(REQUIRED_METHODS))
    child = type("Child", (base, ), {})  # no hooks of its own
    assert child in isolated_registry


# ----------------------------------------------------------- runtime contract


@pytest.mark.parametrize("cls", HOSTS, ids=lambda c: c.__name__)
def test_hooks_resolve(cls, universe):
    obj = run_host(cls, universe)
    cols, vals = obj._residue_column_atoms(), obj._residue_values()
    assert vals.ndim == 2 and vals.shape == (obj.n_frames, len(cols))
    # columns must belong to the analysed system: the writers set its
    # tempfactors
    assert cols.universe is universe


@pytest.mark.parametrize("cls", HOSTS, ids=lambda c: c.__name__)
def test_writers_need_run(cls, universe, tmp_path):
    obj = (
        GlycoAnalysis(universe, outdir=str(tmp_path)) if cls is GlycoAnalysis
        else cls(universe.select_atoms("protein"), 1.4, outdir=str(tmp_path)))
    with pytest.raises(RuntimeError):
        obj.write_vmd_user_script()


@pytest.mark.parametrize("bad", [1.5, True, "0"])
def test_bfactor_frame_must_be_an_integer(universe, bad):
    obj = run_host(GlycoAnalysis, universe)
    with pytest.raises(ValueError, match="must be an integer"):
        obj._resolve_frame_index(bad)


def test_bfactor_frame_range(universe):
    obj = run_host(GlycoAnalysis, universe)
    assert obj._resolve_frame_index(None) == obj.n_frames - 1
    assert obj._resolve_frame_index(-1) == obj.n_frames - 1
    with pytest.raises(IndexError, match="out of range"):
        obj._resolve_frame_index(obj.n_frames)


# -------------------------------------------------------------------- outputs


def test_glyco_run_writes_outputs(tmp_path, universe):
    GlycoAnalysis(universe, outdir=str(tmp_path)).run()
    assert (tmp_path / "b_factors.pdb").is_file()
    assert (tmp_path / "b_factors.npy").is_file()


def test_glyco_sasa_cli(tmp_path):
    out = tmp_path / "out"
    assert cli.main(
        [
            "sasa", "-a",
            str(LEGACY_PDB), "-o",
            str(out), "-y", "--sel", "protein and resid 1:30",
        ]) == 0
    for name in sasa.OUTPUT_NAMES:
        assert (out / name).is_file()


def test_stats_pdb_has_stats(tmp_path, universe):
    g = GlycoAnalysis(universe, outdir=str(tmp_path), write_stats=True)
    g.run()
    written = mda.Universe(str(tmp_path / "b_factors_stats.pdb"))
    mode = g.residue_statistics()["mode"]
    # compare on the very atoms that carry the columns, not on "name CA"
    ca_tempfactors = np.asarray(written.atoms.tempfactors)[g.prot_atoms.indices]
    np.testing.assert_allclose(ca_tempfactors, np.nan_to_num(mode), atol=0.01)


def test_statistics_pdb_restores_tempfactors(tmp_path, universe):
    g = run_host(GlycoAnalysis, universe)
    g.outdir = str(tmp_path)
    g.write_bfactors(output=tmp_path / "b.pdb")
    before = g.u.atoms.tempfactors.copy()
    g.write_statistics_pdb(output=tmp_path / "s.pdb")
    np.testing.assert_array_equal(g.u.atoms.tempfactors, before)


def test_glyco_output_files_manifest(tmp_path, universe):
    GlycoAnalysis(
        universe, outdir=str(tmp_path), write_stats=True, write_plots=True,
        write_vmd=True).run()
    files = {p.name for p in tmp_path.iterdir() if p.is_file()}
    assert files <= set(OUTPUT_FILES) | {"b_factors.npy"}


# ------------------------------------------------------------ viewer scripts


@pytest.mark.parametrize("cls", HOSTS, ids=lambda c: c.__name__)
def test_viewer_scripts_for_hosts(cls, universe, tmp_path):
    obj = run_host(cls, universe)
    vmd = obj.write_vmd_user_script(tmp_path / "u.vmd").read_text(encoding="utf-8")
    assert vmd.count("$sel set user {") == obj.n_frames

    n_cols = len(obj._residue_column_atoms())
    cxc = obj.write_chimerax_script(
        output=tmp_path / "v.cxc", values=np.arange(n_cols, dtype=float),
        attribute="test_value").read_text(encoding="utf-8").splitlines()
    assert any(l.startswith("color byattribute test_value") for l in cxc)
    assert (tmp_path / "v.defattr").is_file()


def test_viewer_values_shape_checked(universe, tmp_path):
    obj = run_host(GlycoAnalysis, universe)
    with pytest.raises(ValueError, match="expected"):
        obj.write_vmd_user_script(tmp_path / "x.vmd", values=[1.0, 2.0])


def test_chimerax_script_rejects_a_missing_structure(universe, tmp_path):
    obj = run_host(GlycoAnalysis, universe)
    with pytest.raises(FileNotFoundError):
        obj.write_chimerax_script(
            structure=tmp_path / "nope.pdb", output=tmp_path / "x.cxc")


# ---------------------------------------------------------------------- plots


@pytest.mark.parametrize("cls", HOSTS, ids=lambda c: c.__name__)
def test_plot_timeseries_for_hosts(cls, universe, tmp_path):
    pytest.importorskip("matplotlib")
    obj = run_host(cls, universe)
    assert obj.plot_timeseries(output=tmp_path / "a.png").stat().st_size > 0
    assert obj.plot_timeseries(residues=[0, 1],
                               output=tmp_path / "b.png").is_file()


def test_plot_timeseries_rejects_bad_input(universe, tmp_path):
    pytest.importorskip("matplotlib")
    obj = run_host(GlycoAnalysis, universe)
    out = tmp_path / "x.png"
    with pytest.raises(ValueError, match="reduce"):
        obj.plot_timeseries(output=out, reduce="max")
    with pytest.raises(ValueError, match="1 to 8 residues"):
        obj.plot_timeseries(output=out, residues=list(range(9)))
    with pytest.raises(ValueError, match="out of range"):
        obj.plot_timeseries(output=out, residues=[10_000])
    with pytest.raises(ValueError, match="trajectories must be"):
        obj.plot_timeseries(output=out, trajectories="joined")


def test_plot_top_residues_rejects_bad_n(universe, tmp_path):
    pytest.importorskip("matplotlib")
    obj = run_host(GlycoAnalysis, universe)
    for n in (0, 10):
        with pytest.raises(ValueError, match="n must be 1 to 9"):
            obj.plot_top_residues(output=tmp_path / "x.png", n=n)


def test_glyco_write_plots(tmp_path, universe):
    pytest.importorskip("matplotlib")
    GlycoAnalysis(universe, outdir=str(tmp_path), write_plots=True).run()
    assert (tmp_path / "glyco_timeseries.png").is_file()
    assert (tmp_path / "residue_histograms.png").is_file()
    assert (tmp_path / "glyco_top_residues.png").is_file()


@pytest.mark.parametrize("traj_mode", ["concatenated", "separate"])
@pytest.mark.parametrize("n", [4, 9])
def test_plot_top_residues_with_margins(tmp_path, traj_mode, n, monkeypatch):
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel

    figs = []
    monkeypatch.setattr(plt, "close", figs.append)
    obj = run_host(FreesasaAnalysis, chained(tmp_path))
    out = obj.plot_top_residues(
        output=tmp_path / f"{traj_mode}{n}.png", n=n, trajectories=traj_mode)
    assert out.stat().st_size > 0

    shown = min(n, len(obj._residue_column_atoms()))
    visible = [a for a in all_axes(figs[0]) if a.get_visible()]
    # a series axis and a margin histogram per shown residue; the legend is
    # a figure legend (no axis)
    assert len(visible) == 2 * shown
    hists = [a for a in visible if a.patches]
    assert len(hists) == shown


@pytest.mark.parametrize("traj_mode", ["concatenated", "separate"])
def test_plot_timeseries_chained(tmp_path, traj_mode):
    pytest.importorskip("matplotlib")
    obj = run_host(FreesasaAnalysis, chained_timed(tmp_path, restart=True))
    assert obj.plot_timeseries(
        output=tmp_path / f"{traj_mode}.png",
        trajectories=traj_mode).stat().st_size > 0
    assert obj.plot_timeseries(
        residues=[0, 1], output=tmp_path / f"r_{traj_mode}.png",
        trajectories=traj_mode).is_file()


# ----------------------------------------------------------------- plot axis


def test_concatenated_axis_drops_duplicate_first_frame(tmp_path):
    axis = run_host(FreesasaAnalysis,
                    chained(tmp_path))._plot_axis("concatenated")
    assert axis.keep.tolist() == [True, True, True, False, True, True]
    assert axis.x[axis.keep].tolist() == [0, 1, 2, 3, 4]
    assert "1 duplicate frame(s) removed" in axis.label


def test_separate_axis_keeps_every_part(tmp_path):
    axis = run_host(FreesasaAnalysis, chained(tmp_path))._plot_axis("separate")
    assert axis.keep.all() and axis.x.tolist() == [0, 1, 2, 0, 1, 2]
    assert axis.seg.tolist() == [0, 0, 0, 1, 1, 1]
    assert axis.label == "frame within segment" and len(axis.names) == 2


def test_no_duplicate_without_overlap(tmp_path):
    axis = run_host(FreesasaAnalysis,
                    chained(tmp_path,
                            duplicate=False))._plot_axis("concatenated")
    assert axis.keep.all() and axis.x.tolist() == list(range(6))
    assert "duplicate" not in axis.label


@pytest.mark.parametrize("restart", [True, False])
def test_concatenated_time_axis_has_no_jump(tmp_path, restart):
    obj = run_host(FreesasaAnalysis, chained_timed(tmp_path, restart))
    axis = obj._plot_axis("concatenated")
    assert axis.keep.tolist() == [True, True, True, False, True, True]
    assert axis.x[axis.keep].tolist() == [0, 10, 20, 30, 40]
    assert axis.label.startswith("time (ps, concatenated)")


def test_single_part_axis_uses_frames_without_time_info(universe):
    axis = run_host(GlycoAnalysis, universe)._plot_axis()
    assert axis.label == "trajectory frame"
    assert len(axis.names) == 1 and not axis.renamed


def test_plot_axis_rejects_unknown_mode(universe):
    with pytest.raises(ValueError, match="trajectories must be"):
        run_host(GlycoAnalysis, universe)._plot_axis("joined")


@pytest.mark.parametrize(
    "span, unit, factor",
    [(500.0, "ps", 1.0), (5e4, "ns", 1e-3), (2e6, "µs", 1e-6)])
def test_time_unit(span, unit, factor):
    f, label = _time_unit(span)
    assert label == unit and f == pytest.approx(factor)


# -------------------------------------------------------------- part labels


@pytest.mark.parametrize(
    "paths, expected, renamed", [
        (["a/x.xtc", "b/y.xtc"], ["x.xtc", "y.xtc"], False),
        (["run1/traj.xtc", "run2/traj.xtc"], ["run_1", "run_2"], True),
        (["a.xtc", "b.xtc", "a.xtc"], ["run_1", "run_2", "run_3"], True),
        (["a.xtc", None], ["run_1", "run_2"], True),
    ])
def test_part_labels(paths, expected, renamed):
    assert _part_labels(paths) == (expected, renamed)


def test_same_file_names_get_run_labels(tmp_path):
    pytest.importorskip("matplotlib")
    u = same_name_parts(tmp_path)  # keep u in scope
    obj = run_host(FreesasaAnalysis, u)
    axis = obj._plot_axis("separate")
    assert axis.names == ["run_1", "run_2"] and axis.renamed

    obj.outdir = str(tmp_path)
    obj.plot_timeseries(output=tmp_path / "ts.png", trajectories="separate")
    table = (tmp_path / "trajectory_runs.csv").read_text(encoding="utf-8").splitlines()
    assert table[0] == "label,file,n_frames"
    assert table[1].startswith("run_1,")


# ------------------------------------------------------- segment bookkeeping


def test_segment_info_restores_the_frame(tmp_path):
    obj = run_host(FreesasaAnalysis, chained(tmp_path))
    _ = obj.u.trajectory[3]
    obj._segment_info()
    assert obj.u.trajectory.frame == 3


def test_duplicate_detection_needs_a_position_copy(tmp_path):
    """Without the .copy() in _segment_info, every part looks duplicated."""
    info = run_host(FreesasaAnalysis, chained(tmp_path,
                                              duplicate=False))._segment_info()
    assert info["duplicates"] == set()
    assert info["lengths"].tolist() == [3, 3]
    assert info["starts"].tolist() == [0, 3]


def test_duplicate_atol_is_defined_once():
    source = Path(plots.__file__).read_text(encoding="utf-8")
    assert source.count("\nDUPLICATE_ATOL = ") == 1
    assert DUPLICATE_ATOL == 0.02
