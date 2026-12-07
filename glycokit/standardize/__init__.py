"""glyco_standardize -- normalise structure inputs for GLYCO / glycokit.

(Paste the original module docstring here unchanged.)
"""

from glycokit.standardize.core import (
    default_output_prefix,
    normalise_output_prefix,
    standardize,
    verify,
)
from glycokit.standardize.glycans import glycan_selection, guess_glycans
from glycokit.standardize.model import Residue, StandardizeOptions
from glycokit.standardize.writing import hy36


def main(argv=None):
    """Run ``glyco standardize`` with ``argv``; returns the exit status."""
    import sys

    from glycokit.cli import main as cli_main

    return cli_main(["standardize", *(sys.argv[1:] if argv is None else argv)])


__all__ = [
    "Residue",
    "StandardizeOptions",
    "default_output_prefix",
    "hy36",
    "main",
    "normalise_output_prefix",
    "standardize",
    "verify",
]
