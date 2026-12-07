"""
Handler of glyco plot (combine plots from finished runs).
"""


from pathlib import Path

from glycokit.console import error, info, set_color_mode, written


def _run_plot(argv=None):
    """
    Entry point of ``glyco plot``.

    :param argv: Arguments (default: ``sys.argv[1:]``).
    :type argv: list[str] or None
    :return: Exit status (0 on success, 1 on failure or declined overwrite).
    :rtype: int
    """
    from glycokit.parsers import plot_runs_parser
    from glycokit.plotting.runs import (
        bin_width, load_runs, plot_paths, write_plot, x_label, y_label,
    )
    from glycokit.config import PLOT_SCRIPT_NAME
    from glycokit.plotting.script import write_script
    from glycokit.utils import confirm_overwrite, prepare_plotting

    parser = plot_runs_parser()
    cfg = parser.parse_args(argv)
    set_color_mode(cfg.color)
    prepare_plotting(parser.error)  # sets MPLBACKEND before matplotlib

    output = Path(cfg.output)
    script = Path(PLOT_SCRIPT_NAME) if cfg.write_script else None
    try:
        series = load_runs(cfg.outdirs, cfg)
        column = series[0].column
        multi = max(s.parts for s in series) > 1
        factor, xlabel = x_label(
            series[0].x_column, cfg.plot_trajectories, series, multi)
        if factor != 1.0:
            for s in series:
                s.x = [v * factor for v in s.x]
        paths = plot_paths(output)
        if not confirm_overwrite(str(output.parent or "."), cfg,
                                 names=[p.name for p in paths]):
            return 1
        if script is not None and script.exists() and not confirm_overwrite(
                str(script.parent or "."), cfg, names=[script.name]):
            return 1
        settings = dict(
            xlabel=xlabel, ylabel=y_label(column), title=cfg.title,
            width=bin_width(series, column))
        write_plot(series, output, **settings)
        if script is not None:
            write_script(script, series, output, **settings)
    except (OSError, ValueError) as exc:
        error(f"glyco plot: {exc}")
        return 1

    info(f"{len(series)} line(s), {sum(len(s.x) for s in series)} point(s)")
    for path in paths:
        written("Run comparison", path, base=output.parent or ".")
    if script is not None:
        written("Plot script", script, base=script.parent or ".")
    return 0
