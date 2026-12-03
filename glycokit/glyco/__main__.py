"""Run ``python -m glycokit.glyco``: the same as ``glyco run``."""

import sys

from glycokit.cli import main as cli_main

sys.exit(cli_main(["run", *sys.argv[1:]]))
