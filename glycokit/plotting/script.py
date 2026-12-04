"""
Python script that redraws a glyco plot, for fine-tuning (glyco plot --write-script).

The script holds the plotted values, colours and bin edges as literals, so
it runs without the run directories and draws the same figure as glyco plot.
Changes are made by editing the generated script.  It needs numpy, matplotlib
and glycokit (for the SVG ungrouping).
"""


from pathlib import Path

import numpy as np

from glycokit.plotting.runs import hist_edges

#: formats written by the script, the same as glyco plot writes
SCRIPT_FORMATS = ("png", "svg", "pdf")

_TEMPLATE = '''\
"""
Figure written by glyco plot --write-script.

Edit the settings below and the code, then run:  python {script_name}
The figure is saved as {output_name} with suffixes png, svg and pdf.
The values are copied from the runs and do not change if the runs do.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from glycokit.plotting.svg import ungroup_svg

OUTPUT = Path({output!r})
TITLE = {title!r}
XLABEL = {xlabel!r}
YLABEL = {ylabel!r}
FIGSIZE = (8.0, 4.0)
DPI = 150
MARGINAL = True  # right-hand histogram of the values
LINE_STYLE = dict(lw=1)  # style of the data lines

# one dict per line: label, x and y values (None marks a missing value)
SERIES = {series}
COLORS = {colors!r}
HIST_EDGES = {edges}


def _values(seq):
    return np.array([np.nan if v is None else v for v in seq], dtype=float)


def main():
    if MARGINAL:
        fig, axs = plt.subplot_mosaic(
            [["series", "hist"]], width_ratios=(4, 1), layout="constrained",
            figsize=FIGSIZE)
        ax, hax = axs["series"], axs["hist"]
    else:
        fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
        hax = None

    for s, color in zip(SERIES, COLORS):
        x = _values(s["x"])
        y = _values(s["y"])
        ax.plot(
            x, y, color=color, label=s["label"],
            marker="o" if x.size < 2 else None, **LINE_STYLE)

    if hax is not None:
        single = len(SERIES) == 1
        for s, color in zip(SERIES, COLORS):
            y = _values(s["y"])
            y = y[np.isfinite(y)]
            if y.size:
                hax.hist(
                    y, bins=HIST_EDGES, orientation="horizontal", color=color,
                    histtype="stepfilled" if single else "step",
                    alpha=0.5 if single else 1.0)
        hax.set_xlabel("frames")
        hax.tick_params(axis="y", labelleft=False)

    ax.set_xlabel(XLABEL)
    ax.set_ylabel(YLABEL)
    if TITLE:
        ax.set_title(TITLE, fontsize="medium")
    ax.legend(fontsize="small")

    with plt.rc_context({{"svg.fonttype": "none", "pdf.fonttype": 42}}):
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        for ext in {formats!r}:
            fig.savefig(
                OUTPUT.with_suffix(f".{{ext}}"),
                dpi=DPI if ext == "png" else None)
            if ext == "svg":
                ungroup_svg(OUTPUT.with_suffix(".svg"))
            print(f"wrote {{OUTPUT.with_suffix(f'.{{ext}}')}}")
    plt.close(fig)


if __name__ == "__main__":
    main()
'''


def _literal(value):
    """Python source of a number, string or list, with NaN as None."""
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_literal(v) for v in value) + "]"
    if isinstance(value, str):
        return repr(value)
    if value is None or not np.isfinite(value):
        return "None"
    return repr(float(value))


def _series_literal(series):
    """Python source of the SERIES list."""
    lines = ["["]
    for s in series:
        lines.append(
            "    {"
            f"'label': {s.label!r}, "
            f"'x': {_literal(list(s.x))}, "
            f"'y': {_literal(list(s.y))}"
            "},")
    lines.append("]")
    return "\n".join(lines)


def _edges(series, width):
    """Histogram bin edges shared by all series (as plot_series uses)."""
    pooled = np.concatenate([np.asarray(s.y, dtype=float) for s in series])
    return hist_edges(pooled, width)


def script_text(series, output, *, xlabel, ylabel, title, width,
                script_name="plot.py"):
    """
    Source of the plotting script for `series`.

    :param series: :class:`glycokit.plotting.runs.Series` list, as plotted.
    :param output: Figure path the script saves to (suffix replaced per
        format).
    :param width: Bin width of the marginal histogram (None: whole numbers).
    :rtype: str
    """
    import matplotlib as mpl

    colors = [mpl.colors.to_hex(c) for c in _colors(len(series))]
    return _TEMPLATE.format(
        script_name=script_name,
        output_name=Path(output).with_suffix(".png").name,
        output=str(Path(output).resolve()),
        title=title or "",
        xlabel=xlabel,
        ylabel=ylabel,
        series=_series_literal(series),
        colors=colors,
        edges=_literal(_edges(series, width).tolist()),
        formats=SCRIPT_FORMATS,
    )


def _colors(n):
    """The colours of the figure, from the matplotlib property cycle."""
    from glycokit.output.plots import part_colors
    return part_colors(n)


def write_script(path, series, output, **kwargs):
    """
    Write the plotting script to `path`.

    :return: The path written.
    :rtype: pathlib.Path
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = script_text(series, output, script_name=path.name, **kwargs)
    path.write_text(text, encoding="utf-8")
    return path
