"""
plot_runs_parser: options of glyco plot.
"""


from glycokit._cli_common import (
    add_color, add_option, add_plot_trajectories, glyco_parser,
)
from glycokit.config import (
    FRAME_NAME, PLOT_RUNS_NAME, PLOT_SCRIPT_NAME, SASA_FRAME_NAME,
    SASA_Y_COLUMNS, X_COLUMNS, Y_COLUMNS,
)


def plot_runs_parser():
    parser = glyco_parser(
        "glyco plot",
        "Overlay the per-frame results of several finished glyco runs in "
        "one figure.", "example:\n"
        "  glyco plot glyco_a glyco_b -o compare.png\n"
        "  glyco plot runs/dc* --label-by params --x time\n"
        "  glyco plot runs/* --plot-trajectories separate\n"
        "  glyco plot sasa_a sasa_b --x-column time -o sasa.png\n"
        "  glyco plot glyco_a glyco_b --write-script\n",
    )
    parser.add_argument(
        "outdirs", nargs="+", metavar="OUTDIR",
        help="output directory of a finished glyco run (repeatable)")
    add_option(
        parser, ("--x", ), "x axis of the time series", dest="x",
        choices=tuple(X_COLUMNS), default="frame")
    add_option(
        parser, ("--x-column", ), f"column of {FRAME_NAME} used as the x "
        f"axis (default: the first recognised column)", dest="x_column",
        default=None, metavar="NAME")
    add_option(
        parser, ("--y-column", ), f"column of {FRAME_NAME} or "
        f"{SASA_FRAME_NAME} used as the y axis (default: {Y_COLUMNS[0]} for "
        f"glyco runs, {SASA_Y_COLUMNS[0]} for glyco sasa runs)",
        dest="y_column", default=None,
        metavar="NAME")
    add_plot_trajectories(parser)
    add_option(
        parser, ("--label-by", ), "legend labels: path (the output directory "
        "name), params (the parameters that differ between the runs), or "
        "auto (params when they differ, else path)", dest="label_by",
        choices=("path", "params", "auto"), default="path")
    add_option(
        parser, ("--title", ), "figure title", dest="title", default=None)
    add_option(
        parser, ("-o", "--output"), "figure to write: PNG, plus SVG (editable "
        "text) and PDF with the same name", dest="output",
        default=PLOT_RUNS_NAME, metavar="PATH")
    add_option(
        parser, ("--write-script",), f"also write {PLOT_SCRIPT_NAME} in the "
        "current directory: a Python script that redraws this figure from its "
        "data, for fine-tuning (run it with python)", dest="write_script",
        action="store_true")
    add_option(
        parser, ("-y", "--force"), "overwrite without prompting", dest="force",
        action="store_true")
    add_color(parser)
    return parser
