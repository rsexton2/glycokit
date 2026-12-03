"""
plot_runs_parser: options of glyco plot.
"""


from glycokit._cli_common import (
    add_color, add_option, add_plot_trajectories, glyco_parser,
)
from glycokit.config import (
    FRAME_NAME, PLOT_RUNS_NAME, SASA_FRAME_NAME, SASA_Y_COLUMNS, X_COLUMNS,
    Y_COLUMNS,
)


def plot_runs_parser():
    parser = glyco_parser(
        "glyco plot-runs",
        "Overlay the per-frame results of several finished glyco runs in "
        "one figure.", "example:\n"
        "  glyco plot-runs glyco_a glyco_b -o compare.png\n"
        "  glyco plot-runs runs/dc* --label-by params --x time\n"
        "  glyco plot-runs runs/* --plot-trajectories separate\n"
        "  glyco plot-runs sasa_a sasa_b --x-column time -o sasa.png\n",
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
        parser, ("-o", "--output"), "PNG to write", dest="output",
        default=PLOT_RUNS_NAME, metavar="PATH")
    add_option(
        parser, ("-y", "--force"), "overwrite without prompting", dest="force",
        action="store_true")
    add_color(parser)
    return parser
