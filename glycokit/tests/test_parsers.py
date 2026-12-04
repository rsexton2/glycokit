"""
Tests of the glyco command-line parsers (glycokit.parsers) and the argparse
type functions they use (defined in glycokit._cli_common).
"""

import argparse
import math
import sys
from pathlib import Path

import pytest

from glycokit._cli_common import (
    SHARED_OPTIONS, n_workers_int, non_negative_float, positive_float,
)
from glycokit.config import (
    _BLOCKING_TESTS, COMPARE_DEFAULTS, COMPARE_ENV_PREFIX, OUTPUT_FILES,
)
from glycokit.parsers import (
    base_parser, compare_parser, sasa_parser, standardize_parser,
)
from glycokit.standardize import StandardizeOptions

NAN_SPELLINGS = ("nan", "NaN", "-nan")


def _action(parser, dest):
    for action in parser._actions:  # pylint: disable=protected-access
        if action.dest == dest:
            return action
    raise KeyError(dest)


def _help(parser):
    """Help text with whitespace normalised (independent of terminal width)."""
    return " ".join(parser.format_help().split())


# --------------------------------------------------------------------------
# type functions called directly
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [("1", 1.0), ("0.5", 0.5), ("30", 30.0), ("1e-6", 1e-6), (" 2.5 ", 2.5), ],
)
def test_positive_float_accepts(text, expected):
    value = positive_float(text)
    assert isinstance(value, float)
    assert value == expected


@pytest.mark.parametrize(
    "text", ["0", "0.0", "-0.0", "-1", "-1e-9", *NAN_SPELLINGS])
def test_positive_float_rejects_non_positive(text):
    with pytest.raises(argparse.ArgumentTypeError, match="must be positive"):
        positive_float(text)


@pytest.mark.parametrize(
    "text, expected",
    [("0", 0.0), ("-0.0", 0.0), ("0.0", 0.0), ("1.4", 1.4), ("1e-9", 1e-9), ],
)
def test_non_negative_float_accepts(text, expected):
    value = non_negative_float(text)
    assert isinstance(value, float)
    assert value == expected


@pytest.mark.parametrize("text", ["-1", "-1e-9", *NAN_SPELLINGS])
def test_non_negative_float_rejects(text):
    with pytest.raises(argparse.ArgumentTypeError, match="must be >= 0"):
        non_negative_float(text)


@pytest.mark.parametrize("func", [positive_float, non_negative_float])
@pytest.mark.parametrize("text", ["", "abc", "1,5", "1.2.3"])
def test_float_types_reject_non_numbers(func, text):
    # ValueError (not ArgumentTypeError): argparse reports it as
    # "invalid <type name> value"
    with pytest.raises(ValueError):
        func(text)


@pytest.mark.parametrize("func", [positive_float, non_negative_float])
def test_float_types_accept_infinity(func):
    """inf passes both types (inf > 0); documented here so a change is deliberate."""
    assert math.isinf(func("inf"))


@pytest.mark.parametrize(
    "text, expected", [("-1", -1), ("1", 1), ("8", 8), (" 4 ", 4)])
def test_n_workers_int_accepts(text, expected):
    value = n_workers_int(text)
    assert isinstance(value, int) and not isinstance(value, bool)
    assert value == expected


@pytest.mark.parametrize("text", ["0", "-2", "-100"])
def test_n_workers_int_rejects_out_of_range(text):
    with pytest.raises(argparse.ArgumentTypeError, match="must be -1 or >= 1"):
        n_workers_int(text)


@pytest.mark.parametrize("text", ["", "2.5", "1e3", "two", "nan"])
def test_n_workers_int_rejects_non_integers(text):
    with pytest.raises(ValueError):
        n_workers_int(text)


# --------------------------------------------------------------------------
# every parser
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "factory", [base_parser, standardize_parser, compare_parser, sasa_parser])
def test_help_renders(factory):
    """Catches bad '%' escapes in help strings and broken formatters."""
    assert "usage:" in factory().format_help()


# --------------------------------------------------------------------------
# base_parser: values are checked at parse time
# --------------------------------------------------------------------------


def _parse(argv):
    return base_parser().parse_args(argv)


def _parse_error(argv, capsys):
    """Parse ``argv``, expect an argparse error, return its stderr text."""
    with pytest.raises(SystemExit) as exc:
        _parse(argv)
    assert exc.value.code == 2
    return capsys.readouterr().err


POSITIVE_OPTIONS = [
    ("--dc", "distance_cutoff"), ("--distance-cutoff", "distance_cutoff"),
    ("--cr", "cylinder_radius"), ("--vdw-scale", "vdw_scale"),
    ("--ac", "area_cutoff"), ("--pr", "sasa_probe"),
]


@pytest.mark.parametrize("flag, dest", POSITIVE_OPTIONS)
def test_base_parser_positive_options_accept(flag, dest):
    assert getattr(_parse([flag, "2.5"]), dest) == 2.5


@pytest.mark.parametrize("flag, dest", POSITIVE_OPTIONS)
@pytest.mark.parametrize("value", ["0", "-1", "nan"])
def test_base_parser_positive_options_reject(flag, dest, value, capsys):
    err = _parse_error([flag, value], capsys)
    assert "must be positive" in err
    assert flag in err or dest.replace("_", "-") in err


def test_base_parser_vdw_probe(capsys):
    assert _parse(["--vdw-probe", "0"]).vdw_probe == 0.0
    assert _parse(["--vdw-probe", "0.3"]).vdw_probe == 0.3
    assert "must be >= 0" in _parse_error(["--vdw-probe", "-0.1"], capsys)


@pytest.mark.parametrize("flag", ["-j", "--n-workers"])
def test_base_parser_n_workers_accepts(flag):
    assert _parse([flag, "-1"]).n_workers == -1
    assert _parse([flag, "4"]).n_workers == 4


@pytest.mark.parametrize(
    "value, message", [
        ("0", "must be -1 or >= 1"), ("-2", "must be -1 or >= 1"),
        ("2.5", "invalid n_workers_int value"),
    ],
)
def test_base_parser_n_workers_rejects(value, message, capsys):
    assert message in _parse_error(["-j", value], capsys)


def test_base_parser_defaults_unchanged():
    """Numeric defaults are not passed through ``type`` and keep their values."""
    d = vars(_parse([]))
    assert d["distance_cutoff"] == 30.0
    assert d["cylinder_radius"] == 1.4
    assert d["vdw_scale"] == 1.0
    assert d["vdw_probe"] == 0.0
    assert d["area_cutoff"] == 30.0
    assert d["sasa_probe"] == 1.4
    assert d["n_workers"] == 1
    assert isinstance(d["n_workers"], int)


EXPECTED_RUN_DEFAULTS = {
    "top": None,
    "traj": None,
    "indir": None,
    "in_types": "pdb,gro,cif,mmcif",
    "prot_sel": "protein",
    "block_sel": "protein",
    "gly_sel": None,
    "mode": "default",
    "blocking": None,
    "distance_cutoff": 30.0,
    "cylinder_radius": 1.4,
    "vdw_scale": 1.0,
    "vdw_probe": 0.0,
    "area_cutoff": 30.0,
    "sasa_probe": 1.4,
    "sasa_env": None,
    "skip_sasa": False,
    "sasa_hetatm": False,
    "frame_list": None,
    "frame_start": None,
    "frame_stop": None,
    "frame_step": None,
    "outdir": None,
    "force": False,
    "bfactor_frame": None,
    "write_vmd": False,
    "write_excluded": False,
    "write_blockers": False,
    "write_stats": False,
    "write_chimerax": False,
    "write_plots": False,
    "plot_trajectories": "concatenated",
    "verbose": False,
    "n_workers": 1,
    "device": "auto",
    "color": "auto",
    "progress": "auto",
}


def test_base_parser_all_defaults():
    """Strict on purpose: update this dict when an option is added or changed."""
    assert vars(_parse([])) == EXPECTED_RUN_DEFAULTS


def test_base_parser_option_types():
    """The checked options really use the custom types."""
    expected = {
        "distance_cutoff": positive_float,
        "cylinder_radius": positive_float,
        "vdw_scale": positive_float,
        "area_cutoff": positive_float,
        "sasa_probe": positive_float,
        "vdw_probe": non_negative_float,
        "n_workers": n_workers_int,
    }
    # pylint: disable=protected-access
    types = {a.dest: a.type for a in base_parser()._actions}
    for dest, func in expected.items():
        assert types[dest] is func, f"{dest}: type is {types[dest]!r}"


def test_base_parser_help_on_no_args(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["glyco"])
    with pytest.raises(SystemExit) as exc:
        base_parser().parse_args()
    assert exc.value.code == 1
    assert "usage: glyco run" in capsys.readouterr().err


def test_base_parser_help_shows_defaults_and_percent_sign():
    text = _help(base_parser())
    assert "(default: 30.0)" in text
    assert "95% interval" in text


def test_base_parser_typical_command_line():
    a = _parse(
        [
            "-a", "top.pdb", "-b", "run1.xtc", "run2.xtc", "--gs",
            "resname NAG BMA", "-j", "-1", "--blocking", "cylinder", "--cr",
            "1.2", "--vdw-scale", "0.8", "--vdw-probe", "0", "--bs",
            "protein and not resname PRO", "--frames", "0", "5", "10", "-o",
            "out", "-y", "--write-stats",
        ])
    assert a.top == "top.pdb"
    assert a.traj == ["run1.xtc", "run2.xtc"]
    assert a.gly_sel == "resname NAG BMA"
    assert a.n_workers == -1
    assert a.blocking == "cylinder" and a.cylinder_radius == 1.2
    assert a.vdw_scale == 0.8 and a.vdw_probe == 0.0
    assert a.block_sel == "protein and not resname PRO"
    assert a.frame_list == [0, 5, 10]
    assert a.outdir == "out" and a.force and a.write_stats


@pytest.mark.parametrize("flag", ["--bs", "--block-sel"])
def test_base_parser_block_selection_aliases(flag):
    assert _parse([flag, "all"]).block_sel == "all"


def test_base_parser_mode_choices_match_config():
    parser = base_parser()
    assert set(_action(parser, "mode").choices) == set(_BLOCKING_TESTS)
    assert tuple(_action(parser,
                         "blocking").choices) == _BLOCKING_TESTS["default"]


@pytest.mark.parametrize(
    "argv", [
        ["--mode", "v3"], ["--blocking", "box"
                           ],  # box is only reachable through --mode v1
        ["--device", "tpu"], ["--frames"], ["--frames", "x"],
        ["--plot-trajectories", "stacked"], ["--distance", "5"
                                             ],  # abbreviations are disabled
        ["--unknown"],
    ])
def test_base_parser_rejects_invalid_arguments(argv, capsys):
    _parse_error(argv, capsys)


@pytest.mark.parametrize(
    "filename, dest",
    [(name, dest) for name, dest in OUTPUT_FILES.items() if dest is not None])
def test_output_file_flags_exist_in_run(filename, dest):
    action = _action(base_parser(), dest)
    assert action.default is False, filename
    assert action.const is True, filename  # store_true


def test_base_parser_does_not_enforce_input_exclusivity():
    """Documented in the help text but checked later, not by argparse."""
    a = _parse(["-a", "t.pdb", "--indir", "d"])
    assert a.top == "t.pdb" and a.indir == "d"


# --------------------------------------------------------------------------
# flags shared by glyco run and compare.py
# --------------------------------------------------------------------------

_SHARED_VALUES = {
    "PROTEIN_SELECTION": ("protein and chain A", "protein and chain A"),
    "GLYCAN_SELECTION": ("resname NAG", "resname NAG"),
    "N_WORKERS": ("2", 2),
}


@pytest.mark.parametrize("key", sorted(SHARED_OPTIONS))
def test_shared_flags_agree_between_run_and_compare(key):
    text, expected = _SHARED_VALUES.get(key, ("2.5", 2.5))
    for flag in SHARED_OPTIONS[key]["flags"]:
        run_ns = base_parser().parse_args([flag, text])
        cmp_ns = compare_parser().parse_args([flag, text])
        assert getattr(run_ns, SHARED_OPTIONS[key]["dest"]) == expected, flag
        assert getattr(cmp_ns, key.lower()) == expected, flag


# --------------------------------------------------------------------------
# compare_parser: environment defaults go through the same types
# --------------------------------------------------------------------------


def test_compare_parser_cli_values(capsys):
    args = compare_parser().parse_args(["--dc", "26.5", "-j", "-1"])
    assert args.distance_cutoff == 26.5
    assert args.n_workers == -1
    with pytest.raises(SystemExit):
        compare_parser().parse_args(["--dc", "0"])
    assert "must be positive" in capsys.readouterr().err


EXPECTED_COMPARE_DEFAULTS = {
    "pdb":
    Path("../data/gper_std.pdb"),  # string default goes through type=Path
    "glycans": None,
    "protein_selection": "protein",
    "glycan_selection": "",
    "distance_cutoff": 30.0,
    "area_cutoff": 30.0,
    "probe": 1.4,
    "cylinder_radius": 1.4,
    "sasa_tolerance": 0.006,
    "glyco_command": ("glyco", "run"),  # split by command_line
    "n_workers": 8,
    "v1_root": Path("/home/r2/opt/GLYCO"),
    "v2_root": Path("/home/r2/opt/GLYCO-2"),
    "v1_env": "GLYCO",
    "v2_env": "GLYCO2",
    "no_normalize": False,
    "keep_output": False,
    "json_summary": None,
    "print_config": False,
}


def test_compare_parser_all_defaults():
    assert vars(compare_parser().parse_args([])) == EXPECTED_COMPARE_DEFAULTS


@pytest.mark.parametrize("name", sorted(COMPARE_DEFAULTS))
def test_compare_parser_help_names_env_and_builtin(name):
    action = _action(compare_parser(), name.lower())
    expected = f"[{COMPARE_ENV_PREFIX}{name}; built-in {COMPARE_DEFAULTS[name]!r}]"
    assert action.help.endswith(expected)


@pytest.mark.parametrize(
    "env, value, dest, expected", [
        ("GLYCO_COMPARE_DISTANCE_CUTOFF", "26.5", "distance_cutoff", 26.5),
        ("GLYCO_COMPARE_N_WORKERS", "-1", "n_workers", -1),
        ("GLYCO_COMPARE_SASA_TOLERANCE", "0.01", "sasa_tolerance", 0.01),
        ("GLYCO_COMPARE_GLYCANS", "NAG,BMA NAG", "glycans", ("NAG", "BMA")),
        (
            "GLYCO_COMPARE_GLYCO_COMMAND", "python -m glycokit.glyco",
            "glyco_command", ("python", "-m", "glycokit.glyco")),
        ("GLYCO_COMPARE_PDB", "x.pdb", "pdb", Path("x.pdb")),
        ("GLYCO_COMPARE_V1_ENV", "myenv", "v1_env", "myenv"),
        (
            "GLYCO_COMPARE_PROTEIN_SELECTION", "protein and chain A",
            "protein_selection", "protein and chain A"),
    ],
)
def test_compare_parser_env_defaults_converted(
        compare_env, env, value, dest, expected):
    compare_env.setenv(env, value)
    assert getattr(compare_parser().parse_args([]), dest) == expected


@pytest.mark.parametrize(
    "env, value, message", [
        ("GLYCO_COMPARE_DISTANCE_CUTOFF", "0", "must be positive"),
        ("GLYCO_COMPARE_N_WORKERS", "0", "must be -1 or >= 1"),
        ("GLYCO_COMPARE_SASA_TOLERANCE", "nan", "must be positive"),
        ("GLYCO_COMPARE_GLYCANS", " , ", "no names given"),
        (
            "GLYCO_COMPARE_GLYCO_COMMAND", "'unclosed",
            "invalid command_line value"),
    ],
)
def test_compare_parser_env_defaults_rejected(
        compare_env, capsys, env, value, message):
    """Invalid environment defaults fail like invalid options."""
    compare_env.setenv(env, value)
    with pytest.raises(SystemExit) as exc:
        compare_parser().parse_args([])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_compare_parser_blank_env_uses_builtin(compare_env):
    compare_env.setenv(COMPARE_ENV_PREFIX + "N_WORKERS", "   ")
    assert compare_parser().parse_args([]).n_workers == 8


def test_compare_parser_cli_overrides_env(compare_env):
    compare_env.setenv(COMPARE_ENV_PREFIX + "N_WORKERS", "4")
    assert compare_parser().parse_args(["-j", "2"]).n_workers == 2


def test_compare_parser_reads_env_when_built(compare_env):
    parser = compare_parser()
    compare_env.setenv(COMPARE_ENV_PREFIX + "N_WORKERS", "4")
    assert parser.parse_args([]).n_workers == 8


def test_compare_parser_help_shows_builtin_even_when_env_is_set(compare_env):
    compare_env.setenv(COMPARE_ENV_PREFIX + "N_WORKERS", "4")
    action = _action(compare_parser(), "n_workers")
    assert action.default == "4"
    assert "built-in 8" in action.help


def test_compare_parser_run_options():
    a = compare_parser().parse_args(
        [
            "--no-normalize", "--keep-output", "--json-summary", "out.json",
            "--print-config",
        ])
    assert a.no_normalize and a.keep_output and a.print_config
    assert a.json_summary == Path("out.json")


def test_compare_parser_epilog_mentions_prefix():
    assert COMPARE_ENV_PREFIX in compare_parser().epilog


# --------------------------------------------------------------------------
# standardize_parser
# --------------------------------------------------------------------------


def test_standardize_parser_defaults_match_options():
    a = standardize_parser().parse_args(["in.pdb"])
    o = StandardizeOptions()
    assert a.glycan_guess == o.glycan_guess
    assert a.glycan_chain == o.glycan_chain
    assert a.glycan_chain_mode == o.glycan_chain_mode
    assert a.glycan_segid == o.glycan_segid
    assert a.glycan_resid_start == o.glycan_resid_start
    assert a.glycan_record == o.glycan_record
    assert a.glycan_placement == o.glycan_placement
    assert a.ter_before_glycans == o.ter_before_glycans
    assert a.link_cutoff == o.link_cutoff
    assert a.gap_cutoff == o.gap_cutoff
    assert a.protein_chain_default == o.protein_chain_default
    assert a.chain_overflow == o.chain_overflow
    assert a.caps == o.caps
    assert a.long_resnames == o.long_resnames
    assert a.altloc == o.altloc
    assert a.frame == o.frame
    assert a.conect == o.conect
    assert (not a.no_keep_cryst1) == o.keep_cryst1
    assert (not a.no_renumber_solvent) == o.renumber_blank_other
    assert (not a.no_terminal_oxygens) == o.terminal_oxygens
    assert (None if a.keep_his_names else "HIS") == o.histidine
    assert (
        "warn" if a.allow_incomplete else "error") == o.incomplete_sidechains


EXPECTED_STANDARDIZE_DEFAULTS = {
    "topology": "model.pdb",
    "out": None,
    "traj": None,
    "topology_format": None,
    "frame": 0,
    "glycan_guess": "auto",
    "glycan_resnames": None,
    "not_glycan": None,
    "glycan_chain_mode": "attached",
    "glycan_chain": "G",
    "glycan_segid": None,
    "glycan_resid_start": 1,
    "glycan_record": "keep",
    "glycan_placement": "auto",
    "ter_before_glycans": False,
    "link_cutoff": 2.0,
    "protein_chain_default": "A",
    "chain_overflow": "segid",
    "no_renumber_solvent": False,
    "keep_his_names": False,
    "no_terminal_oxygens": False,
    "caps": "keep",
    "resname_map": [],
    "long_resnames": "warn",
    "allow_incomplete": False,
    "gap_cutoff": 2.0,
    "altloc": "keep",
    "conect": "het",
    "no_keep_cryst1": False,
    "cryst1": None,
    "color": "auto",
}


def test_standardize_parser_all_defaults():
    """Strict: catches options added to the parser but not to StandardizeOptions."""
    a = standardize_parser().parse_args(["model.pdb"])
    assert vars(a) == EXPECTED_STANDARDIZE_DEFAULTS


def test_standardize_parser_requires_topology(capsys):
    with pytest.raises(SystemExit) as exc:
        standardize_parser().parse_args([])
    assert exc.value.code == 2
    assert "TOPOLOGY" in capsys.readouterr().err


def test_standardize_parser_list_options():
    a = standardize_parser().parse_args(
        [
            "model.pdb", "--resname-map", "HSD=HIS", "CYX=CYS",
            "--glycan-resnames", "0GA", "4YB", "--not-glycan", "NAD",
            "--cryst1", "10", "20", "30",
        ])
    assert a.resname_map == [("HSD", "HIS"), ("CYX", "CYS")]
    assert a.glycan_resnames == ["0GA", "4YB"]
    assert a.not_glycan == ["NAD"]
    assert a.cryst1 == [10.0, 20.0, 30.0]


def test_standardize_parser_glycan_labels():
    a = standardize_parser().parse_args(
        [
            "model.pdb", "--glycan-chain-mode", "single", "--glycan-chain", "x",
            "--glycan-segid", "GLYC", "--glycan-resid-start", "100",
        ])
    assert (
        a.glycan_chain_mode, a.glycan_chain, a.glycan_segid,
        a.glycan_resid_start) == ("single", "x", "GLYC", 100)


@pytest.mark.parametrize(
    "argv", [
        ["--glycan-chain", "AB"], ["--glycan-chain", "-"],
        ["--glycan-segid", "ABCDE"], ["--protein-chain-default", "AA"],
        ["--frame", "-1"], ["--link-cutoff", "0"], ["--gap-cutoff", "-2"],
        ["--resname-map", "HSD"], ["--resname-map", "HSD=HISTI"],
        ["--cryst1", "10", "0", "30"], ["--glycan-guess", "maybe"],
        ["--glycan-placement", "start"], ["--glycan-record", "HET"],
        ["--caps", "drop"], ["--altloc", "last"], ["--conect", "some"],
        ["--long-resnames", "ignore"], ["--chain-overflow", "wrap"],
    ])
def test_standardize_parser_rejects_invalid_arguments(argv):
    with pytest.raises(SystemExit) as exc:
        standardize_parser().parse_args(["model.pdb", *argv])
    assert exc.value.code == 2


# --------------------------------------------------------------------------
# sasa_parser
# --------------------------------------------------------------------------


def _sasa(argv):
    return sasa_parser().parse_args(["-a", "in.pdb", *argv])


EXPECTED_SASA_DEFAULTS = {
    "top": "in.pdb",
    "traj": None,
    "selection": "protein",
    "sasa_probe": 1.4,
    "area_cutoff": 30.0,
    "write_atom_areas": False,
    "frame_list": None,
    "frame_start": None,
    "frame_stop": None,
    "frame_step": None,
    "outdir": None,
    "force": False,
    "bfactor_frame": None,
    "write_stats": False,
    "stats_bin_width": 5.0,
    "write_vmd": False,
    "write_chimerax": False,
    "write_plots": False,
    "plot_trajectories": "concatenated",
    "n_workers": 1,
    "color": "auto",
    "progress": "auto",
}


def test_sasa_parser_defaults():
    """Strict on purpose: update this dict when an option is added or changed."""
    assert vars(_sasa([])) == EXPECTED_SASA_DEFAULTS


def test_sasa_parser_typical_command_line():
    a = sasa_parser().parse_args(
        [
            "--top", "top.pdb", "-b", "a.xtc", "b.xtc", "--selection",
            "protein and chain A", "--probe-radius", "1.2", "-j", "-1",
            "--bfactor-frame", "0",
        ])
    assert a.top == "top.pdb" and a.traj == ["a.xtc", "b.xtc"]
    assert a.selection == "protein and chain A"
    assert a.sasa_probe == 1.2 and a.n_workers == -1 and a.bfactor_frame == 0


@pytest.mark.parametrize("argv", [["--pr", "-1"], ["-j", "0"], ["--sel"]])
def test_sasa_parser_rejects_invalid_arguments(argv):
    with pytest.raises(SystemExit) as exc:
        _sasa(argv)
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "flag, dest", [
        ("--write-vmd", "write_vmd"), ("--write-chimerax", "write_chimerax"),
        ("--write-stats", "write_stats"), ("--write-plots", "write_plots"),
        ("--write-atom-areas", "write_atom_areas"),
    ])
def test_sasa_parser_write_flags_are_switches(flag, dest):
    assert getattr(_sasa([flag]), dest) is True
    with pytest.raises(SystemExit) as exc:  # they take no value
        _sasa([flag, "o/x"])
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "argv", [
        ["--chimerax-stat", "mode"], ["--vmd-frame-offset", "1"],
        ["--chimerax-palette", "white:red"], ["--chimerax-structure", "s.pdb"],
    ])
def test_sasa_parser_has_no_per_viewer_options(argv, capsys):
    """These were removed; the viewers are plain switches now."""
    with pytest.raises(SystemExit) as exc:
        _sasa(argv)
    assert exc.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_sasa_parser_stats_bin_width_must_be_positive(capsys):
    assert _sasa(["--stats-bin-width", "2.5"]).stats_bin_width == 2.5
    with pytest.raises(SystemExit):
        _sasa(["--stats-bin-width", "0"])
    assert "must be positive" in capsys.readouterr().err


def test_sasa_parser_requires_a_topology(capsys):
    with pytest.raises(SystemExit) as exc:
        sasa_parser().parse_args([])
    assert exc.value.code == 2
    assert "-a" in capsys.readouterr().err


def test_sasa_viewer_flags_match_glyco_run():
    # pylint: disable=protected-access
    def kinds(parser):
        names = ("write_vmd", "write_chimerax", "write_stats", "write_plots")
        return {a.dest: type(a) for a in parser._actions if a.dest in names}

    assert kinds(sasa_parser()) == kinds(base_parser())
    assert len(kinds(base_parser())) == 4


@pytest.mark.parametrize("parser", [base_parser, sasa_parser])
def test_write_plots_default_off(parser):
    argv = ["-a", "in.pdb"]
    assert parser().parse_args(argv).write_plots is False
    assert parser().parse_args([*argv, "--write-plots"]).write_plots is True


@pytest.mark.parametrize("parser", [base_parser, sasa_parser])
def test_plot_trajectories_option(parser):
    argv = ["-a", "in.pdb"]
    assert parser().parse_args(argv).plot_trajectories == "concatenated"
    assert parser().parse_args(
        [*argv, "--plot-trajectories",
         "separate"]).plot_trajectories == "separate"
    with pytest.raises(SystemExit):
        parser().parse_args([*argv, "--plot-trajectories", "joined"])


@pytest.mark.parametrize("parser", [base_parser, sasa_parser])
def test_frame_slicing_dests_are_shared(parser):
    a = parser().parse_args(
        ["-a", "in.pdb", "--start", "1", "--stop", "9", "--step", "2"])
    assert (a.frame_start, a.frame_stop, a.frame_step) == (1, 9, 2)
    assert a.frame_list is None
    for name in ("start", "stop", "step", "frames"):  # AnalysisBase's own names
        assert not hasattr(a, name)
