"""Argument validation in glycokit.utils (no analysis is run)."""

import math
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

import glycokit
from glycokit.parsers import base_parser
from glycokit.utils import (
    _empty_forward_slice, _validate_frames, _validate_inputs,
    _validate_mode, _validate_numbers, resolve_device, resolve_workers,
    validate_arguments,
)

PDB = Path(glycokit.__file__).parent / "data" / "gper_std.pdb"


class Rejected(Exception):
    """Raised by the ``fail`` callback in these tests."""


def fail(message):
    raise Rejected(message)


def cfg_from(*argv):
    """Every base_parser destination, parsed from ``argv``."""
    return SimpleNamespace(**vars(base_parser().parse_args(list(argv))))


def cfg_top(**changes):
    """Parsed defaults for a single structure, with overrides."""
    cfg = cfg_from("-a", str(PDB))
    for name, value in changes.items():
        setattr(cfg, name, value)
    return cfg


# -------------------------------------------------------- forward slice ---

@pytest.mark.parametrize("start, stop, step, empty", [
    (5, 5, None, True),      # empty forward range
    (5, 2, None, True),
    (0, 10, None, False),
    (5, 2, -1, False),       # reverse slices are not empty
    (None, 4, None, False),  # open start is not empty
    (-1, 4, None, False),    # negative indices are not checked here
])
def test_empty_forward_slice(start, stop, step, empty):
    assert _empty_forward_slice(start, stop, step) is empty


# ------------------------------------------------------------- inputs ---

def test_inputs_need_a_top_or_an_indir():
    cfg = cfg_top(top=None, indir=None)
    with pytest.raises(Rejected, match="one of"):
        _validate_inputs(cfg, fail)


def test_indir_and_top_are_exclusive():
    cfg = cfg_top(indir="somewhere")
    with pytest.raises(Rejected, match="mutually exclusive"):
        _validate_inputs(cfg, fail)


def test_traj_without_top_is_rejected(tmp_path):
    # the "one of" check runs first, so a lone -b/--traj reports that
    cfg = cfg_top(top=None, indir=None, traj=[str(tmp_path / "x.xtc")])
    with pytest.raises(Rejected, match="one of"):
        _validate_inputs(cfg, fail)


def test_missing_top_file_is_rejected(tmp_path):
    cfg = cfg_top(top=str(tmp_path / "missing.pdb"))
    with pytest.raises(Rejected, match="no such file"):
        _validate_inputs(cfg, fail)


def test_missing_traj_file_is_rejected(tmp_path):
    cfg = cfg_top(traj=[str(tmp_path / "missing.xtc")])
    with pytest.raises(Rejected, match="no such file"):
        _validate_inputs(cfg, fail)


def test_indir_must_exist(tmp_path):
    cfg = cfg_top(top=None, indir=str(tmp_path / "nope"))
    with pytest.raises(Rejected, match="no such directory"):
        _validate_inputs(cfg, fail)


def test_indir_without_matching_files_is_rejected(tmp_path):
    cfg = cfg_top(top=None, indir=str(tmp_path), in_types="pdb")
    with pytest.raises(Rejected, match="no files"):
        _validate_inputs(cfg, fail)


def test_indir_collects_structures_by_extension(tmp_path):
    (tmp_path / "a.pdb").write_text("", encoding="utf-8")
    (tmp_path / "b.txt").write_text("", encoding="utf-8")
    cfg = cfg_top(top=None, indir=str(tmp_path), in_types=".pdb, ")
    _validate_inputs(cfg, fail)
    assert [Path(s).name for s in cfg.structures] == ["a.pdb"]


def test_valid_top_passes():
    cfg = cfg_top()
    _validate_inputs(cfg, fail)  # no exception


# --------------------------------------------------------------- mode ---

def test_unknown_mode_is_rejected():
    with pytest.raises(Rejected, match="--mode must be one of"):
        _validate_mode(cfg_top(mode="v9"), fail)


def test_blocking_not_allowed_for_the_mode_is_rejected():
    cfg = cfg_top(mode="v1", blocking="vdw")
    with pytest.raises(Rejected, match="not available"):
        _validate_mode(cfg, fail)


def test_write_blockers_is_rejected_for_the_box_test():
    cfg = cfg_top(mode="v1", blocking=None, write_blockers=True)
    with pytest.raises(Rejected, match="--write-blockers"):
        _validate_mode(cfg, fail)


@pytest.mark.parametrize("counting, choice, expected", [
    ("default", None, "vdw"),
    ("default", "cylinder", "cylinder"),
    ("v1", None, "box"),
    ("v2", None, "cylinder"),
])
def test_resolved_blocking_test(counting, choice, expected):
    cfg = cfg_top(mode=counting, blocking=choice, write_blockers=False)
    assert _validate_mode(cfg, fail) == expected


def test_legacy_mode_warns_about_non_pdb_inputs(tmp_path):
    cfg = cfg_top(top=str(tmp_path / "model.gro"), mode="v2", blocking=None,
                  write_blockers=False)
    with pytest.warns(UserWarning, match="needs PDB"):
        _validate_mode(cfg, fail)


def test_warn_false_silences_the_legacy_warning(tmp_path):
    cfg = cfg_top(top=str(tmp_path / "model.gro"), mode="v2", blocking=None,
                  write_blockers=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _validate_mode(cfg, fail, warn=False)


# ------------------------------------------------------------- frames ---

def test_frames_and_slice_are_exclusive():
    cfg = cfg_top(frame_list=["1"], frame_start=0)
    with pytest.raises(Rejected, match="not allowed"):
        _validate_frames(cfg, fail)


def test_frames_are_meaningless_with_indir(tmp_path):
    cfg = cfg_top(top=None, indir=str(tmp_path), frame_list=["1"])
    with pytest.raises(Rejected, match="--indir"):
        _validate_frames(cfg, fail)


def test_zero_step_is_rejected():
    cfg = cfg_top(frame_step=0)
    with pytest.raises(Rejected, match="cannot be 0"):
        _validate_frames(cfg, fail)


def test_empty_slice_is_rejected():
    cfg = cfg_top(frame_start=5, frame_stop=5)
    with pytest.raises(Rejected, match="must be less than"):
        _validate_frames(cfg, fail)


def test_non_integer_frames_are_rejected():
    cfg = cfg_top(frame_list=["one"])
    with pytest.raises(Rejected, match="must be integers"):
        _validate_frames(cfg, fail)


def test_negative_frames_are_rejected():
    cfg = cfg_top(frame_list=["-3"])
    with pytest.raises(Rejected, match="non-negative"):
        _validate_frames(cfg, fail)


def test_frames_are_normalised_to_integers():
    cfg = cfg_top(frame_list=["2", "7"])
    _validate_frames(cfg, fail)
    assert cfg.frame_list == [2, 7]


def test_no_frames_sets_none():
    cfg = cfg_top(frame_list=None)
    _validate_frames(cfg, fail)
    assert cfg.frame_list is None


# ------------------------------------------------------------ numbers ---

@pytest.mark.parametrize("name, flag", [
    ("distance_cutoff", "--dc"),
    ("area_cutoff", "--ac"),
    ("sasa_probe", "--pr"),
])
@pytest.mark.parametrize("value", [0, -1.0, math.nan])
def test_positive_numbers_reject_zero_negative_and_nan(name, flag, value):
    cfg = cfg_top(**{name: value})
    with pytest.raises(Rejected, match=flag.replace("-", "\\-")):
        _validate_numbers(cfg, fail)


def test_negative_vdw_probe_is_rejected():
    with pytest.raises(Rejected, match="--vdw-probe"):
        _validate_numbers(cfg_top(vdw_probe=-0.1), fail)


def test_zero_vdw_probe_is_accepted():
    _validate_numbers(cfg_top(vdw_probe=0.0), fail)


@pytest.mark.parametrize("workers", [0, -2, True, 1.5])
def test_worker_count_must_be_minus_one_or_positive_integer(workers):
    with pytest.raises(Rejected, match="--n-workers"):
        _validate_numbers(cfg_top(n_workers=workers), fail)


def test_minus_one_workers_is_accepted():
    _validate_numbers(cfg_top(n_workers=-1), fail)


# ----------------------------------------------------- resolve helpers ---

def test_resolve_workers_passes_positive_counts_through():
    assert resolve_workers(3) == 3


def test_resolve_workers_minus_one_uses_available_cpus():
    assert resolve_workers(-1) >= 1


def test_cpu_device_is_always_cpu():
    assert resolve_device("cpu", "default", fail) == "cpu"


def test_gpu_device_is_rejected_for_legacy_modes():
    with pytest.raises(Rejected, match="only supported with --mode default"):
        resolve_device("gpu", "v1", fail)


def test_auto_device_falls_back_to_cpu_for_legacy_modes():
    assert resolve_device("auto", "v1", fail) == "cpu"


# ----------------------------------------------------- whole validation ---

def test_validate_arguments_fills_the_default_outdir():
    cfg = cfg_top(outdir="")
    validate_arguments(cfg, fail, warn=False)
    assert cfg.outdir
    assert cfg.structures == []
