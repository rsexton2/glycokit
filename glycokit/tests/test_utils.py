"""Tests of glycokit.utils."""
import argparse
import io
import os
import types
import warnings

import numba
import numpy as np
import pytest

from glycokit import utils
from glycokit.config import (
    _BOX_PREFILTER_EPS, DEFAULT_OUTDIR_NAME, OUTPUT_FILES, VMD_SCRIPT_NAME,
)
from glycokit.parsers import base_parser


class Fail(Exception):
    pass


def fail(message):
    raise Fail(message)


def _cfg(**changes):
    cfg = argparse.Namespace(**utils._parser_defaults())
    cfg.structures = []
    for key, value in changes.items():
        setattr(cfg, key, value)
    return cfg


# ------------------------------------------------------------ helpers
@pytest.mark.parametrize(
    "value, text",
    [(1 / 3, "0.333333"), (float("nan"), "nan"), (1e7, "1e+07"), (2, "2")])
def test_fmt_float(value, text):
    assert utils._fmt_float(value) == text


def test_package_versions_keys():
    assert set(utils._package_versions()) == {
        "python", "glycokit", "MDAnalysis", "numpy", "scipy", "numba"
    }


def test_prepare_plotting(monkeypatch):
    monkeypatch.delenv("MPLBACKEND", raising=False)
    monkeypatch.setattr(utils, "_has_matplotlib", lambda: True)
    utils.prepare_plotting(fail)
    assert os.environ["MPLBACKEND"] == "Agg"
    monkeypatch.setattr(utils, "_has_matplotlib", lambda: False)
    with pytest.raises(Fail, match="needs matplotlib"):
        utils.prepare_plotting(fail)


def test_resid_labels(make_universe):
    u = make_universe(["N", "N"], resids=[52, 52], icodes=["", "A"])
    assert list(utils._resid_labels(u.atoms)) == ["52", "52A"]
    plain = make_universe(["N"], resids=[7])
    assert list(utils._resid_labels(plain.atoms)) == ["7"]


def _one(n):
    return np.zeros(n, dtype=int)


@pytest.mark.parametrize(
    "blocker, expected", [
        ([5, 1, 0], True), ([5, 1.4, 0], True),  # radius inclusive
        ([5, 2, 0], False), ([0, 0.5, 0], False),  # end caps strict
        ([10, 0.5, 0], False),
    ])
def test_cylinder_blocked(blocker, expected):
    P, G, B = np.array([[10., 0,
                         0]]), np.array([[0., 0,
                                          0]]), np.array([blocker], float)
    assert utils._cylinder_blocked(P, G, B, _one(1), _one(1), _one(1),
                                   1.4)[0] == expected


@pytest.mark.parametrize(
    "blocker, exclude, expected", [
        ([5, 0.5, 0], True, True), ([5, 2, 0], True, False),
        ([11, 0, 0], True, True),  # closed segment: touches at the glycan
        ([0.5, 0, 0], True, False),  # contains the start atom
        ([0.5, 0, 0], False, True),
    ])
def test_sphere_blocked(blocker, exclude, expected):
    P, G, B = np.array([[0., 0,
                         0]]), np.array([[10., 0,
                                          0]]), np.array([blocker], float)
    hit = utils._sphere_blocked(
        P, G, B, _one(1), _one(1), _one(1), np.array([1.0]),
        exclude_start_overlap=exclude)
    assert hit[0] == expected


def test_first_altloc(make_universe):
    u = make_universe(
        ["A", "B", "C", "D", "E"], resindex=[0, 0, 0, 1, 1],
        altLocs=["", "A", "B", "B", "A"])
    assert list(utils._first_altloc(u.atoms).indices) == [0, 1, 3]
    plain = make_universe(["A", "B"])
    assert utils._first_altloc(plain.atoms) == plain.atoms


def test_legacy_coords():
    out = utils._legacy_coords(np.array([[1.23456, 2.0, -0.0004]], np.float32))
    assert out.dtype == np.float64
    np.testing.assert_allclose(out, [[1.235, 2.0, -0.0]], atol=1e-12)


def test_build_x_buckets_truncates():
    pos = [[0.5, 0, 0], [1.2, 0, 0], [-0.5, 0, 0], [0.9, 0, 0]]
    assert utils._build_x_buckets(pos) == {0: (0, 2, 3), 1: (1, )}
    assert utils._build_x_buckets(np.empty((0, 3))) == {}


def test_build_box_grid_empty():
    lo, dims, order, cs, ce = utils.build_box_grid(np.empty((0, 3)))
    assert list(lo) == list(dims) == [0, 0, 0]
    assert order.size == cs.size == ce.size == 0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_box_pairs_matches_reference(seed):
    rng = np.random.default_rng(seed)
    P, G, B = (rng.uniform(0, 12, (n, 3)) for n in (6, 5, 40))
    own, b_id = np.arange(6) % 3, rng.integers(0, 3, 40)
    cutoff = 8.0

    utils._init_box_worker(
        P, np.arange(6), [(int(o), ) for o in own], G, B,
        [(int(b), ) for b in b_id], utils._build_x_buckets(B), cutoff, len(G))
    cand, vis, n_blocked, dist_sum = utils._box_chunk((0, len(P)))

    status, n_blk, d_sum = utils.box_pairs(
        P, own.astype(np.int64), G, B, b_id.astype(np.int64),
        *utils.build_box_grid(B), cutoff, _BOX_PREFILTER_EPS, 2)
    flat = status.ravel()  # index = start * n_gly + glycan
    np.testing.assert_array_equal(np.flatnonzero(flat > 0), cand)
    np.testing.assert_array_equal(np.flatnonzero(flat == 1), vis)
    assert n_blk.sum() == n_blocked
    assert d_sum.sum() == pytest.approx(dist_sum)


def test_set_box_threads_clamps():
    original = numba.get_num_threads()
    try:
        utils.set_box_threads(0)
        assert numba.get_num_threads() == 1
        utils.set_box_threads(10**6)
        assert numba.get_num_threads() == numba.config.NUMBA_DEFAULT_NUM_THREADS  # pylint: disable=no-member
    finally:
        numba.set_num_threads(original)


# ------------------------------------------------------------ atoms
def test_pdb_atom_ids(make_universe):
    u = make_universe(["A", "B"], ids=[10, 20])
    assert list(utils.pdb_atom_ids(u.atoms)) == [10, 20]
    no_ids = types.SimpleNamespace(indices=np.array([0, 4]))
    assert list(utils.pdb_atom_ids(no_ids)) == [1, 5]


def test_heavy_atoms(make_universe):
    names = ["N", "H", "HB2", "1HB", "NH1", "OH", "CA"]
    u = make_universe(names)
    assert list(utils.heavy_atoms(u.atoms).names) == ["N", "NH1", "OH", "CA"]
    assert list(utils.heavy_atoms(u.atoms, legacy=True).names) == ["N", "CA"]
    with_el = make_universe(["X1", "D1", "C"], elements=["H", "D", "C"])
    assert list(utils.heavy_atoms(with_el.atoms).names) == ["C"]


def test_find_structures(tmp_path):
    for name in ("b.pdb", "a.pdb", "c.gro", "d.txt"):
        (tmp_path / name).touch()
    found = utils.find_structures(str(tmp_path), ["pdb", "gro", "pdb"])
    assert [os.path.basename(f) for f in found] == ["a.pdb", "b.pdb", "c.gro"]


# ------------------------------------------------------------ validation
def test_parser_defaults_read_only_and_complete():
    defaults = utils._parser_defaults()
    assert dict(defaults) == vars(base_parser().parse_args([]))
    with pytest.raises(TypeError):
        defaults["mode"] = "v1"


@pytest.mark.parametrize(
    "start, stop, step, expected", [
        (5, 5, None, True), (6, 5, 1, True), (0, 5, None, False),
        (5, 1, -1, False), (-1, 0, None, False), (None, 5, None, False),
    ])
def test_empty_forward_slice(start, stop, step, expected):
    assert utils._empty_forward_slice(start, stop, step) is expected


@pytest.mark.parametrize(
    "changes, message", [
        ({
            "frame_list": [1],
            "frame_start": 0
        }, "not allowed with --start"),
        ({
            "indir": "d",
            "frame_step": 2
        }, "not meaningful with --indir"),
        ({
            "frame_step": 0
        }, "--step cannot be 0"),
        ({
            "frame_start": 4,
            "frame_stop": 2
        }, "must be less than --stop"),
        ({
            "frame_list": [0, -1]
        }, "must be non-negative"), ({
            "frame_list": ["x"]
        }, "must be integers"),
    ])
def test_validate_frames_rejects(changes, message):
    with pytest.raises(Fail, match=message):
        utils._validate_frames(_cfg(**changes), fail)


@pytest.mark.parametrize(
    "frames, expected", [(["3", 1], [3, 1]), ([], None), (None, None)])
def test_validate_frames_normalizes(frames, expected):
    cfg = _cfg(frame_list=frames)
    utils._validate_frames(cfg, fail)
    assert cfg.frame_list == expected


@pytest.mark.parametrize(
    "name, value, message", [
        ("distance_cutoff", float("nan"), "--dc must be positive"),
        ("vdw_scale", 0, "--vdw-scale must be positive"),
        ("vdw_probe", -0.1, "--vdw-probe must be non-negative"),
        ("n_workers", 0, "--n-workers must be -1"),
        ("n_workers", True, "--n-workers must be -1"),
        ("n_workers", 2.0, "--n-workers must be -1"),
    ])
def test_validate_numbers_rejects(name, value, message):
    with pytest.raises(Fail, match=message):
        utils._validate_numbers(_cfg(**{name: value}), fail)


def test_validate_numbers_accepts_defaults_and_none():
    utils._validate_numbers(_cfg(), fail)
    utils._validate_numbers(_cfg(distance_cutoff=None, n_workers=-1), fail)


@pytest.mark.parametrize(
    "bmode, blocking, expected", [
        ("default", None, "vdw"), ("default", "cylinder", "cylinder"),
        ("v1", None, "box"), ("v2", None, "cylinder"),
    ])
def test_validate_mode_resolves_blocking(bmode, blocking, expected):
    assert utils._validate_mode(
        _cfg(mode=bmode, blocking=blocking), fail) == expected


@pytest.mark.parametrize(
    "changes, message", [
        ({
            "mode": "v3"
        }, "--mode must be one of"),
        (
            {
                "mode": "v1",
                "blocking": "cylinder"
            }, "not available with --mode v1"),
        (
            {
                "mode": "v1",
                "write_blockers": True
            }, "--write-blockers is not supported"),
    ])
def test_validate_mode_rejects(changes, message):
    with pytest.raises(Fail, match=message):
        utils._validate_mode(_cfg(**changes), fail)


def test_validate_mode_warns_on_non_pdb_legacy_input():
    with pytest.warns(UserWarning, match="needs PDB record types"):
        utils._validate_mode(_cfg(mode="v2", top="x.gro"), fail)


@pytest.mark.parametrize(
    "changes, message", [
        ({
            "device": "tpu"
        }, "--device must be one of"),
        ({
            "device": "gpu",
            "mode": "v1"
        }, "only supported with --mode default"),
    ])
def test_validate_device_rejects(changes, message):
    with pytest.raises(Fail, match=message):
        utils._validate_device(_cfg(**changes), fail)


@pytest.mark.parametrize(
    "changes, blocking, message", [
        (
            {
                "vdw_scale": 0.8
            }, "cylinder",
            "--vdw-scale: no effect with --mode default --blocking cylinder"),
        ({
            "cylinder_radius": 2.0
        }, "vdw", "--cr: no effect"),
        ({
            "sasa_hetatm": True
        }, "vdw", "--sasa-hetatm: no effect"),
        (
            {
                "skip_sasa": True,
                "area_cutoff": 10.0
            }, "vdw", "--ac: no effect with --skip-sasa"),
        ({
            "skip_sasa": True,
            "mode": "v1"
        }, "box", "surface residues differ"),
    ])
def test_warn_ignored_options(changes, blocking, message):
    with pytest.warns(UserWarning, match=message):
        utils._warn_ignored_options(_cfg(**changes), blocking)


def test_warn_ignored_options_silent_by_default():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        utils._warn_ignored_options(_cfg(), "vdw")


def test_validate_inputs(tmp_path):
    top = tmp_path / "t.pdb"
    top.touch()
    for changes, message in [
        ({}, "one of -a/--top"), ({"top": str(top), "indir":
                                   str(tmp_path)}, "mutually exclusive"),
        ({"traj": ["x.xtc"], "indir": None},
         "one of -a/--top"), ({"top": "missing.pdb"}, "-a/--top: no such file"),
        ({"top": str(top), "traj": ["missing.xtc"]}, "-b/--traj: no such file"),
        ({"indir": str(tmp_path / "nope")},
         "no such directory"), ({"indir": str(tmp_path), "in_types":
                                 "gro"}, "no files with extension"),
    ]:
        with pytest.raises(Fail, match=message):
            utils._validate_inputs(_cfg(**changes), fail)

    cfg = _cfg(indir=str(tmp_path), in_types=" .pdb , gro")
    utils._validate_inputs(cfg, fail)
    assert cfg.structures == [str(top)]


def test_validate_arguments_fills_outdir(tmp_path):
    top = tmp_path / "model.pdb"
    top.touch()
    cfg = _cfg(top=str(top), frame_list=["2"])
    utils.validate_arguments(cfg, fail)
    assert cfg.outdir == "glyco_model" and cfg.frame_list == [2]


def test_resolve_glycan_selection_keeps_given():
    assert utils.resolve_glycan_selection(
        None, "resname NAG", fail) == "resname NAG"


# ------------------------------------------------------------ output dir
def test_default_outdir(tmp_path):
    assert utils.default_outdir(
        _cfg(indir=str(tmp_path))) == f"glyco_{tmp_path.name}"
    assert utils.default_outdir(_cfg(top="a/b/model.pdb")) == "glyco_model"
    assert utils.default_outdir(_cfg()) == DEFAULT_OUTDIR_NAME


def test_planned_outputs(tmp_path):
    always = {n for n, flag in OUTPUT_FILES.items() if flag is None}
    names = {os.path.basename(p) for p in utils.planned_outputs("o", _cfg())}
    assert names == always

    vmd = {
        os.path.basename(p)
        for p in utils.planned_outputs("o", _cfg(write_vmd=True))
    }
    assert vmd == always | {
        VMD_SCRIPT_NAME, "load_user_attributes_structure.pdb"
    }

    top = tmp_path / "t.pdb"
    top.touch()
    vmd = {
        os.path.basename(p)
        for p in utils.planned_outputs("o", _cfg(write_vmd=True, top=str(top)))
    }
    assert vmd == always | {VMD_SCRIPT_NAME}


def test_confirm_overwrite(tmp_path, monkeypatch, capsys):
    assert utils.confirm_overwrite(str(tmp_path / "new"), _cfg())
    assert utils.confirm_overwrite(
        str(tmp_path), _cfg())  # nothing to overwrite
    (tmp_path / "residue_summary.csv").touch()

    assert utils.confirm_overwrite(str(tmp_path), _cfg(force=True))
    assert "--force given" in capsys.readouterr().out

    monkeypatch.setattr(utils.sys, "stdin", io.StringIO())  # no TTY
    assert not utils.confirm_overwrite(str(tmp_path), _cfg())
    assert "pass --force" in capsys.readouterr().err

    tty = io.StringIO()
    tty.isatty = lambda: True
    monkeypatch.setattr(utils.sys, "stdin", tty)
    monkeypatch.setattr("builtins.input", lambda _q: "y")
    assert utils.confirm_overwrite(str(tmp_path), _cfg())


@pytest.mark.parametrize(
    "answers, expected",
    [(["maybe", "YES"], True), (["n"], False), ([""], False), ([], False), ])
def test_ask_yes_no(monkeypatch, capsys, answers, expected):
    it = iter(answers)

    def fake_input(_q):
        try:
            return next(it)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", fake_input)
    assert utils._ask_yes_no("? ") is expected
    if "maybe" in answers:
        assert "Please answer" in capsys.readouterr().out


# ------------------------------------------------------------ device / workers
def test_resolve_device(monkeypatch, capsys):
    assert utils.resolve_device("cpu", "default", fail) == "cpu"
    assert utils.resolve_device("auto", "v1", fail) == "cpu"
    with pytest.raises(Fail, match="only supported with --mode default"):
        utils.resolve_device("gpu", "v1", fail)

    monkeypatch.setattr(utils, "gpu_status", lambda: (True, ""))
    assert utils.resolve_device("auto", "default", fail) == "gpu"

    monkeypatch.setattr(utils, "gpu_status", lambda: (False, "no CUDA"))
    with pytest.raises(Fail, match="--device gpu: no CUDA"):
        utils.resolve_device("gpu", "default", fail)
    assert utils.resolve_device("auto", "default", fail) == "cpu"
    assert "no usable GPU (no CUDA)" in capsys.readouterr().out


def test_resolve_workers():
    assert utils.resolve_workers(3) == 3
    assert utils.resolve_workers("4") == 4
    assert utils.resolve_workers(-1) >= 1
