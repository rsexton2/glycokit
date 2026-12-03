"""Tests of the glyco sasa command (glycokit.sasa)."""
import io

import numpy as np
import pytest

from glycokit import cli, sasa, utils
from glycokit.cli import sasa as cli_sasa
from glycokit.sasa.analysis import FreesasaAnalysis
from glycokit.parsers import sasa_parser
from glycokit.tests._helpers import LEGACY_PDB

TOP = str(LEGACY_PDB)
BASE = ["-a", TOP, "-y", "--sel", "protein and resid 1:30"]  # small and fast


def _args(*flags, top="x.pdb"):
    return sasa_parser().parse_args(["-a", top, *flags])


def _written(outdir):
    return {p.name
            for p in outdir.iterdir()
            if p.is_file()} - {"mdanalysis_warnings.log"}


# ------------------------------------------------------------ planned_outputs


def test_planned_outputs_default():
    assert sasa.planned_outputs(_args()) == list(sasa.OUTPUT_NAMES)


@pytest.mark.parametrize(
    "flags, extra", [
        (["--write-atom-areas"], {sasa.ATOM_AREAS_NAME}),
        (["--write-stats"], set(sasa.STATS_NAMES)),
        (["--write-chimerax"], {*sasa.STATS_NAMES, sasa.CHIMERAX_NAME}),
        (["--write-vmd"], {sasa.VMD_NAME}),
    ])
def test_planned_outputs_flags(flags, extra):
    assert set(sasa.planned_outputs(
        _args(*flags))) == (set(sasa.OUTPUT_NAMES) | extra)


def test_planned_outputs_vmd_structure_for_unreadable_topology():
    names = sasa.planned_outputs(_args("--write-vmd", top="run.tpr"))
    assert "sasa_user_structure.pdb" in names


def test_planned_outputs_plots():
    """Fails until sasa_timeseries.png is listed."""
    names = sasa.planned_outputs(_args("--write-plots"))
    assert {"sasa_timeseries.png", "sasa_top_residues.png"} <= set(names)


def test_planned_outputs_has_no_duplicates():
    """Fails until the second VMD_NAME append is removed."""
    names = sasa.planned_outputs(
        _args(
            "--write-vmd", "--write-chimerax", "--write-atom-areas",
            "--write-plots"))
    assert len(names) == len(set(names))


def test_script_names_come_from_analysis():
    assert sasa.VMD_NAME == "sasa_user.vmd"
    assert sasa.CHIMERAX_NAME == "sasa_stats.cxc"
    assert sasa.PLOT_NAME == "sasa_timeseries.png"
    assert "sasa_bfactors_stats.pdb" in sasa.STATS_NAMES


# ------------------------------------------------------------ frame checks


@pytest.mark.parametrize(
    "changes, message", [
        ({
            "frame_list": [0],
            "frame_start": 1
        }, "not allowed with --start"),
        ({
            "frame_step": 0
        }, "--step cannot be 0"),
        ({
            "frame_list": [0, -1]
        }, "must be non-negative"),
    ])
def test_check_frame_options(capsys, changes, message):
    args = _args()
    for key, value in changes.items():
        setattr(args, key, value)
    with pytest.raises(SystemExit) as exc:
        cli_sasa._check_frame_options(sasa_parser(), args)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_check_frame_options_accepts_valid():
    cli_sasa._check_frame_options(
        sasa_parser(), _args("--start", "1", "--step", "2"))
    cli_sasa._check_frame_options(sasa_parser(), _args("--frames", "0", "3"))


def test_check_frames_in_range(capsys):
    cli_sasa._check_frames_in_range(sasa_parser(), _args("--frames", "0", "4"), 5)
    with pytest.raises(SystemExit):
        cli_sasa._check_frames_in_range(
            sasa_parser(), _args("--frames", "0", "5"), 5)
    assert "valid values are 0 to 4" in capsys.readouterr().err


# ------------------------------------------------------------ main: errors


def _main_error(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["sasa", *argv])
    assert exc.value.code == 2  # argparse error, not a traceback
    return capsys.readouterr().err


@pytest.mark.parametrize(
    "extra, message", [
        (["--step", "0"], "--step cannot be 0"),
        (["--frames", "-1"], "must be non-negative"),
        (["--frames", "99"], "out of range"),
    ])
def test_glyco_sasa_bad_frames(tmp_path, capsys, extra, message):
    argv = ["-a", TOP, "-o", str(tmp_path / "o"), "-y", *extra]
    assert message in _main_error(argv, capsys)


@pytest.mark.parametrize(
    "selection, message", [
        ("resname NOPE", "selected 0 heavy atoms"),
        ("bogus_keyword", "invalid --sel"),
    ])
def test_glyco_sasa_bad_selection(tmp_path, capsys, selection, message):
    argv = ["-a", TOP, "-o", str(tmp_path / "o"), "-y", "--sel", selection]
    assert message in _main_error(argv, capsys)


def test_main_missing_topology(capsys, tmp_path):
    missing = str(tmp_path / "missing.pdb")
    assert f"no such file: {missing!r}" in _main_error(["-a", missing], capsys)


def test_main_missing_trajectory(capsys, tmp_path):
    err = _main_error(
        ["-a", TOP, "-b",
         str(tmp_path / "x.xtc"), "-o",
         str(tmp_path / "o")], capsys)
    assert "no such file" in err and "x.xtc" in err


def test_main_frame_conflict_before_file_checks(capsys):
    err = _main_error(
        ["-a", "missing.pdb", "--frames", "0", "--start", "1"], capsys)
    assert "not allowed with --start" in err


def test_main_bad_bfactor_frame_fails_before_run(capsys, tmp_path, monkeypatch):

    def no_run(*_a, **_k):
        raise AssertionError("FreeSASA must not run")

    monkeypatch.setattr(FreesasaAnalysis, "run_parallel", no_run)
    _main_error(
        [
            *BASE, "-o",
            str(tmp_path / "o"), "--frames", "0", "--bfactor-frame", "100000"
        ], capsys)


def test_glyco_sasa_write_plots_needs_matplotlib(tmp_path, monkeypatch, capsys):
    # patch the glycokit helper, not importlib itself: a global find_spec
    # stub also breaks pytest's own import hooks
    monkeypatch.setattr(utils, "_has_matplotlib", lambda: False)
    err = _main_error(
        [*BASE, "-o", str(tmp_path / "o"), "--write-plots"], capsys)
    assert "needs matplotlib" in err


# ------------------------------------------------------------ main: overwriting


def test_main_refuses_to_overwrite_without_tty(tmp_path, monkeypatch):
    out = tmp_path / "o"
    out.mkdir()
    (out / "residue_sasa.csv").write_text("old")
    monkeypatch.setattr("sys.stdin", io.StringIO())  # no TTY, no -y
    argv = ["-a", TOP, "-o", str(out), "--sel", "protein and resid 1:30"]
    assert cli.main(["sasa", *argv]) == 1
    assert (out / "residue_sasa.csv").read_text(encoding="utf-8") == "old"


def test_main_force_overwrites(tmp_path):
    out = tmp_path / "o"
    argv = [*BASE, "-o", str(out), "--frames", "0"]
    assert cli.main(["sasa", *argv]) == 0
    (out / "frame_sasa.csv").write_text("old")
    assert cli.main(["sasa", *argv]) == 0  # BASE contains -y
    assert (out / "frame_sasa.csv").read_text(encoding="utf-8") != "old"


def test_main_default_outdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["sasa", *BASE, "--frames", "0"]) == 0
    assert (tmp_path / f"sasa_{LEGACY_PDB.stem}" / "frame_sasa.csv").is_file()


# ------------------------------------------------------------ main: outputs


def _run(tmp_path, *flags):
    out = tmp_path / "out"
    argv = [*BASE, "-o", str(out), "--frames", "0", *flags]
    assert cli.main(["sasa", *argv]) == 0
    return out, sasa_parser().parse_args(argv)


def test_main_default_outputs(tmp_path):
    out, _ = _run(tmp_path)
    assert _written(out) == set(sasa.OUTPUT_NAMES)


def test_main_writes_exactly_the_planned_files(tmp_path):
    out, args = _run(
        tmp_path, "--write-stats", "--write-vmd", "--write-chimerax",
        "--write-atom-areas")
    assert _written(out) == set(sasa.planned_outputs(args))


def test_planned_outputs_covers_every_written_file(tmp_path):
    """All flags including plots; fails until planned_outputs is fixed."""
    pytest.importorskip("matplotlib")
    out, args = _run(
        tmp_path, "--write-stats", "--write-plots", "--write-vmd",
        "--write-chimerax", "--write-atom-areas")
    planned = sasa.planned_outputs(args)
    assert len(planned) == len(set(planned))
    assert _written(out) == set(planned)


def test_glyco_sasa_chimerax_implies_stats(tmp_path):
    out, _ = _run(tmp_path, "--write-chimerax")
    for name in (*sasa.STATS_NAMES, sasa.CHIMERAX_NAME):
        assert (out / name).is_file()


def test_glyco_sasa_write_plots(tmp_path):
    pytest.importorskip("matplotlib")
    out, _ = _run(tmp_path, "--write-plots")
    assert (out / sasa.PLOT_NAME).stat().st_size > 0
    assert (out / FreesasaAnalysis._top_residues_plot_name).is_file()  # pylint: disable=protected-access


def test_main_atom_areas_shape(tmp_path):
    out, _ = _run(tmp_path, "--write-atom-areas")
    areas = np.load(out / sasa.ATOM_AREAS_NAME)
    assert areas.ndim == 2 and areas.shape[0] == 1
    assert np.all(areas >= 0)
