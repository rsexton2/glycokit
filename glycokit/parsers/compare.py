"""
compare_parser: options of the legacy comparison (tests/compare.py).
"""


import argparse
from pathlib import Path

from glycokit._cli_common import command_line, name_list, positive_float
from glycokit.config import COMPARE_ENV_PREFIX
from glycokit.parsers._options import _add, _add_shared


def compare_parser():
    """
    Command-line parser of compare.py.

    Value options with an ``env`` name default to ``GLYCO_COMPARE_<NAME>``
    when that variable is set, otherwise to :data:`COMPARE_DEFAULTS`. The
    analysis options share their flags with ``glyco run``
    (:data:`glycokit._cli_common.SHARED_OPTIONS`); their dests stay the
    lower-case environment names.

    :rtype: argparse.ArgumentParser
    """
    parser = argparse.ArgumentParser(
        prog="compare.py", description=(
            "Compare glycokit's reproduction modes with the legacy tools:\n"
            "  glyco --mode v1  versus  GLYCO v1 (glyco_mod.py)\n"
            "  glyco --mode v2  versus  GLYCO-2  (glycomod.py)\n\n"
            "Gating checks: residue counts, residue SASA and excluded glycan "
            "atoms for both pairs.\nThe v1 versus v2 cross-comparison is "
            "informational only."),
        epilog=(
            f"Value options default to the environment variable "
            f"{COMPARE_ENV_PREFIX}<NAME> (shown in brackets) when it is set; "
            "command-line options override it."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )

    inputs = parser.add_argument_group("input")
    _add(inputs, ("--pdb", ), "input PDB file", env="PDB", type=Path)
    _add(
        inputs, ("--glycans", ),
        "glycan residue names for the legacy tools (comma/space separated, "
        "at most 4 characters each)", env="GLYCANS", type=name_list,
    )

    params = parser.add_argument_group(
        "analysis parameters (shared by all four programs)")
    _add_shared(params, "PROTEIN_SELECTION", "glyco --ps selection")
    _add_shared(
        params, "GLYCAN_SELECTION",
        "MDAnalysis selection of the glycan atoms. None: the residue names "
        "detected by the glyco standardize glycan guesser (name lists and "
        "sugar-ring test, as --glycan-guess auto)",
    )
    _add_shared(params, "DISTANCE_CUTOFF", "glycan distance cutoff (A)")
    _add_shared(params, "AREA_CUTOFF", "surface SASA cutoff (A^2)")
    _add_shared(params, "PROBE", "FreeSASA probe radius (A)")
    _add_shared(
        params, "CYLINDER_RADIUS",
        "cylinder radius (A): glyco --cr (--mode v2) and GLYCO-2 -cyl_radius",
    )
    _add(
        params, ("--sasa-tolerance", ),
        "allowed per-residue SASA difference (A^2)", env="SASA_TOLERANCE",
        type=positive_float,
    )

    tools = parser.add_argument_group("programs")
    _add(
        tools, ("--glyco-command", ),
        "command that runs glycokit, e.g. 'glyco'",
        env="GLYCO_COMMAND", type=command_line,
    )
    _add_shared(
        tools, "N_WORKERS", "glyco -j/--n-workers (-1 = all processors)")
    _add(
        tools, ("--v1-root", ), "GLYCO v1 source directory", env="V1_ROOT",
        type=Path)
    _add(
        tools, ("--v2-root", ), "GLYCO-2 source directory", env="V2_ROOT",
        type=Path)
    _add(tools, ("--v1-env", ), "conda environment of GLYCO v1", env="V1_ENV")
    _add(tools, ("--v2-env", ), "conda environment of GLYCO-2", env="V2_ENV")

    run = parser.add_argument_group("run and output")
    _add(
        run, ("--no-normalize", ),
        "run all tools on the original PDB instead of a normalized copy "
        "(first MODEL, no ANISOU)", action="store_true",
    )
    _add(
        run, ("--keep-output", ),
        "keep the temporary output directories after the run",
        action="store_true",
    )
    _add(
        run, ("--json-summary", ),
        "write the configuration and check results as JSON", type=Path,
        default=None, metavar="PATH",
    )
    _add(
        run, ("--print-config", ), "print the resolved configuration and exit",
        action="store_true",
    )
    return parser
