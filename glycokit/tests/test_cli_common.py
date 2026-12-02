"""Tests of glycokit._cli_common (argparse types, shared options, helpers).

positive_float, non_negative_float and n_workers_int are tested in
test_parsers.py.
"""
import argparse
import ast
import inspect
import sys

import pytest

from glycokit import _cli_common as cc


def _action(parser, dest):
    for action in parser._actions:  # pylint: disable=protected-access
        if action.dest == dest:
            return action
    raise KeyError(dest)


# ------------------------------------------------------------------ types
@pytest.mark.parametrize("text, expected", [("0", 0), ("7", 7), (" 3 ", 3)])
def test_non_negative_int_accepts(text, expected):
    assert cc.non_negative_int(text) == expected


def test_non_negative_int_rejects_negative():
    with pytest.raises(argparse.ArgumentTypeError, match="must be >= 0"):
        cc.non_negative_int("-1")


@pytest.mark.parametrize("text", ["abc", "1.5", ""])
def test_non_negative_int_rejects_non_integers(text):
    with pytest.raises(ValueError):
        cc.non_negative_int(text)


@pytest.mark.parametrize(
    "text, expected", [("A", "A"), ("z", "z"), ("0", "0"), (" b ", "b")])
def test_chain_id_accepts(text, expected):
    assert cc.chain_id(text) == expected


@pytest.mark.parametrize("text", ["", "AB", "-", " ", "é", "_"])
def test_chain_id_rejects(text):
    with pytest.raises(argparse.ArgumentTypeError,
                       match="must be one character"):
        cc.chain_id(text)


@pytest.mark.parametrize(
    "text, expected", [("A", "A"), ("PROA", "PROA"), ("  G1 ", "G1")])
def test_segid_accepts(text, expected):
    assert cc.segid(text) == expected


@pytest.mark.parametrize("text", ["", "   ", "ABCDE"])
def test_segid_rejects(text):
    with pytest.raises(argparse.ArgumentTypeError,
                       match="must be 1-4 characters"):
        cc.segid(text)


@pytest.mark.parametrize(
    "text, expected", [
        ("HSD=HIS", ("HSD", "HIS")), (" CYX = CYS ", ("CYX", "CYS")),
        ("X=ABCD", ("X", "ABCD")),
    ])
def test_resname_pair_accepts(text, expected):
    assert cc.resname_pair(text) == expected


@pytest.mark.parametrize("text", ["HSD", "=HIS", "HSD=", "="])
def test_resname_pair_rejects_malformed(text):
    with pytest.raises(argparse.ArgumentTypeError, match="expected OLD=NEW"):
        cc.resname_pair(text)


def test_resname_pair_rejects_long_new_name():
    with pytest.raises(argparse.ArgumentTypeError, match="longer than 4"):
        cc.resname_pair("HSD=HISTI")


def test_resname_pair_splits_on_first_equals_sign():
    # Documents current behaviour: everything after the first '=' is NEW.
    assert cc.resname_pair("A=B=C") == ("A", "B=C")


@pytest.mark.parametrize(
    "text, expected", [
        ("BGL,BMA AMA", ("BGL", "BMA", "AMA")), ("NAG", ("NAG", )),
        ("NAG,,NAG  BMA,NAG", ("NAG", "BMA")),  # duplicates removed, order kept
        ("  NAG\tBMA\n", ("NAG", "BMA")),
    ])
def test_name_list_accepts(text, expected):
    assert cc.name_list(text) == expected


@pytest.mark.parametrize("text", ["", "   ", ",,", " , "])
def test_name_list_rejects_empty(text):
    with pytest.raises(argparse.ArgumentTypeError, match="no names given"):
        cc.name_list(text)


@pytest.mark.parametrize(
    "text, expected", [
        ("glyco run", ("glyco", "run")),
        ("python -m glycokit.glyco", ("python", "-m", "glycokit.glyco")),
        ("'my tool' --x", ("my tool", "--x")),
    ])
def test_command_line_accepts(text, expected):
    assert cc.command_line(text) == expected


@pytest.mark.parametrize("text", ["", "   "])
def test_command_line_rejects_empty(text):
    with pytest.raises(argparse.ArgumentTypeError, match="empty command"):
        cc.command_line(text)


def test_command_line_unbalanced_quote_is_value_error():
    # shlex raises ValueError; argparse reports "invalid command_line value"
    with pytest.raises(ValueError, match="No closing quotation"):
        cc.command_line("'unclosed")


def test_type_errors_become_usage_errors():
    parser = argparse.ArgumentParser()
    parser.add_argument("--x", type=cc.positive_float)
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--x", "0"])
    assert exc.value.code == 2


# -------------------------------------------------------- SHARED_OPTIONS
def test_shared_options_entries_are_complete():
    for key, spec in cc.SHARED_OPTIONS.items():
        assert set(spec) == {"flags", "dest", "type", "metavar"}, key
        assert spec["flags"] and all(
            f.startswith("-") for f in spec["flags"]), key
        assert callable(spec["type"]), key


def test_shared_option_flags_are_unique():
    flags = [f for spec in cc.SHARED_OPTIONS.values() for f in spec["flags"]]
    assert len(flags) == len(set(flags))


def test_add_shared_option_does_not_mutate_registry():
    before = {k: dict(v) for k, v in cc.SHARED_OPTIONS.items()}
    parser = argparse.ArgumentParser()
    cc.add_shared_option(parser, "N_WORKERS", "help", dest="other", default=3)
    assert cc.SHARED_OPTIONS == before
    assert parser.parse_args([]).other == 3
    assert parser.parse_args(["-j", "-1"]).other == -1
    assert parser.parse_args(["--n-workers", "4"]).other == 4


def test_add_shared_option_uses_registry_dest_and_type():
    parser = argparse.ArgumentParser()
    cc.add_shared_option(parser, "PROBE", "probe help", default=1.4)
    action = _action(parser, "sasa_probe")
    assert action.option_strings == ["--pr", "--probe-radius", "--probe"]
    assert action.help == "probe help"
    assert action.metavar == "ANGSTROM"
    assert parser.parse_args(["--probe", "1.2"]).sasa_probe == 1.2
    with pytest.raises(SystemExit):
        parser.parse_args(["--pr", "0"])


# --------------------------------------------------------- parser class
def _small_parser():
    parser = cc.glyco_parser(
        "prog", "line one\n  indented line", "epilog\n  kept")
    parser.add_argument(
        "--distance-cutoff", type=float, default=5.0, help="cutoff")
    return parser


def test_help_on_no_args_prints_help_and_exits_1(monkeypatch, capsys):
    parser = _small_parser()
    monkeypatch.setattr(sys, "argv", ["prog"])
    with pytest.raises(SystemExit) as exc:
        parser.parse_args()
    assert exc.value.code == 1
    assert "usage: prog" in capsys.readouterr().err


def test_sys_argv_with_arguments_is_parsed(monkeypatch):
    parser = _small_parser()
    monkeypatch.setattr(sys, "argv", ["prog", "--distance-cutoff", "7"])
    assert parser.parse_args().distance_cutoff == 7.0


def test_explicit_empty_list_returns_defaults(monkeypatch):
    parser = _small_parser()
    monkeypatch.setattr(sys, "argv", ["prog"])  # must be ignored
    assert parser.parse_args([]).distance_cutoff == 5.0


def test_formatter_keeps_raw_description_and_appends_defaults(monkeypatch):
    monkeypatch.setenv("COLUMNS", "200")  # no wrapping inside "(default: ...)"
    text = _small_parser().format_help()
    assert "  indented line" in text
    assert "epilog\n  kept" in text
    assert "(default: 5.0)" in text


def test_abbreviations_are_rejected():
    with pytest.raises(SystemExit):
        _small_parser().parse_args(["--distance", "1"])


# -------------------------------------------------------- shared helpers
def test_add_frame_slicing():
    parser = argparse.ArgumentParser()
    group = cc.add_frame_slicing(parser, "; extra")
    assert group.title == "trajectory slicing"
    assert group.description.endswith("; extra")
    ns = parser.parse_args(
        ["--frames", "0", "3", "--start", "1", "--stop", "9", "--step", "2"])
    assert (ns.frame_list, ns.frame_start, ns.frame_stop,
            ns.frame_step) == ([0, 3], 1, 9, 2)
    defaults = parser.parse_args([])
    assert all(
        getattr(defaults, d) is None
        for d in ("frame_list", "frame_start", "frame_stop", "frame_step"))
    assert not hasattr(
        defaults, "start")  # AnalysisBase owns start/stop/step/frames


def test_add_frame_output():
    parser = argparse.ArgumentParser()
    cc.add_frame_output(parser, "a.pdb and b.csv")
    assert "a.pdb and b.csv" in _action(parser, "bfactor_frame").help
    ns = parser.parse_args(["-y", "--bfactor-frame", "-1"])
    assert ns.force is True and ns.bfactor_frame == -1
    ns = parser.parse_args([])
    assert ns.force is False and ns.bfactor_frame is None


def test_add_write_plots():
    parser = argparse.ArgumentParser()
    cc.add_write_plots(parser, "plot.png")
    assert "plot.png" in _action(parser, "write_plots").help
    assert parser.parse_args(["--write-plots"]).write_plots is True
    assert parser.parse_args([]).write_plots is False


@pytest.mark.parametrize(
    "adder, flag, dest, choices, default", [
        (
            cc.add_plot_trajectories, "--plot-trajectories",
            "plot_trajectories", ("concatenated", "separate"), "concatenated"),
        (
            cc.add_progress, "--progress", "progress",
            ("auto", "on", "off"), "auto"),
        (cc.add_color, "--color", "color", cc.COLOR_CHOICES, "auto"),
    ])
def test_choice_helpers(adder, flag, dest, choices, default):
    parser = argparse.ArgumentParser()
    adder(parser)
    assert tuple(_action(parser, dest).choices) == tuple(choices)
    assert getattr(parser.parse_args([]), dest) == default
    for choice in choices:
        assert getattr(parser.parse_args([flag, choice]), dest) == choice
    with pytest.raises(SystemExit):
        parser.parse_args([flag, "bogus"])


# ------------------------------------------------------ module contract
@pytest.mark.skipif(
    sys.version_info < (3, 10), reason="needs sys.stdlib_module_names")
def test_cli_common_imports_standard_library_only():
    """Checks the source, not the runtime imports (conftest imports MDAnalysis)."""
    tree = ast.parse(inspect.getsource(cc))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative imports are not allowed"
            modules.add(node.module.split(".")[0])
    assert modules <= set(sys.stdlib_module_names), modules
