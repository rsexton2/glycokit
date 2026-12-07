"""
Overlay the per-frame results of several finished glyco runs in one figure.

Reads frame_summary.csv, so runs that differ in parameters, trajectory
or structure can be compared without recomputing anything.  The figure
follows ResidueOutputMixin.plot_timeseries: a 4:1 series / marginal
mosaic, one line per run from the axes property cycle, and one
horizontal histogram per run on shared bin edges.

Several -b/--traj files per run are drawn with the same
--plot-trajectories meaning as --write-plots: concatenated (one
continuous x-axis) or separate (one line per file, x-axis from each
file's start).  matplotlib is imported lazily, after prepare_plotting()
has set the backend.
"""


import csv
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from glycokit.config import (
    CONFIG_NAME, FRAME_TABLES, SASA_FRAME_NAME, SASA_Y_COLUMNS, X_COLUMNS,
    Y_COLUMNS,
)
from glycokit.console import info, warning
from glycokit.output.plots import _time_unit
from glycokit.residue_output import ResidueOutputMixin


#: figure of ResidueOutputMixin.plot_timeseries
FIGSIZE = (8.0, 4.0)
DPI = 150

#: y column -> axis label, worded like the hosts' _plot_label
Y_LABELS = {
    "mean_surface_glycan_count": "glycan count (surface mean)",
    "mean_glycan_count": "glycan count (mean)",
    "total_glycan_count": "glycan count (total)",
    "max_glycan_count": "glycan count (max)",
    "n_counted_residues": "residues with a nonzero count",
    "n_surface_residues": "surface residues",
    "n_blocked_pairs": "blocked pairs",
    "mean_blocked_distance": "blocked pair distance (A)",
    "mean_residue_sasa": "residue SASA (mean, Å²)",
    "total_sasa": "SASA (total, Å²)",
    "max_residue_sasa": "residue SASA (largest, Å²)",
    "n_exposed_residues": "exposed residues",
    "exposed_fraction": "exposed fraction",
    "n_buried_residues": "buried residues",
    "polar_sasa": "polar SASA (Å²)",
    "apolar_sasa": "apolar SASA (Å²)",
}
#: whole-number columns: one histogram bin per value while the range is
#: narrow enough (n_surface_residues spans hundreds, so it is capped)
_INTEGER_COLUMNS = frozenset(
    {
        "total_glycan_count", "max_glycan_count", "n_counted_residues",
        "n_surface_residues", "n_blocked_pairs", "n_exposed_residues",
        "n_buried_residues",
    })
#: marginal histogram bins.  residue_output's 10..60 is far too many for
#: a frame summary, which holds one sample per analyzed frame.
HIST_MIN_BINS = 4
HIST_MAX_BINS = 20

#: run_config.json keys never used to label a run: plumbing, paths,
#: output switches, and the selection strings, which are far too long
#: for a legend entry
_UNINTERESTING = frozenset(
    {
        # top level of run_config.json
        "program", "versions", "device", "trajectory_frames", "parameters",
        "effective_selections", "trajectory_files",
        # selections (flattened out of "parameters")
        "prot_sel", "gly_sel", "block_sel", "sasa_env",
        # paths and plumbing
        "top", "traj", "indir", "structures", "outdir", "in_types", "force",
        "verbose", "color", "progress", "n_workers", "bfactor_frame",
        # output switches
        "write_blockers", "write_chimerax", "write_excluded", "write_plots",
        "write_stats", "write_vmd", "plot_trajectories",
    })


@dataclass
class Series:
    """One line in the figure."""
    label: str  # legend entry
    x: list
    y: list
    run: str = ""  # output directory label, without :part
    column: str = ""  # y column the values came from
    parts: int = 1  # -b/--traj files in this run's table
    times: list = field(default_factory=list)
    x_column: str = ""  # column the x values came from (sets the x label)


# ---------------------------------------------------------------- discovery


def _csv_names(outdir):
    return sorted({p.name for p in Path(outdir).rglob("*.csv")})


def find_tables(outdir, names=FRAME_TABLES):
    """
    The frame table(s) below `outdir`: every file of the first name in
    `names` that is present, in path order.

    glyco run writes frame_summary.csv and glyco sasa writes
    frame_sasa.csv; a directory with both reads the glyco one.
    --indir writes one subfolder per structure, each with its own table,
    so a run directory can hold several.

    :rtype: list[pathlib.Path]
    :raises FileNotFoundError: No such directory, or no table in it.
    """
    outdir = Path(outdir)
    if not outdir.is_dir():
        raise FileNotFoundError(f"not a directory: {outdir}")
    for name in names:
        direct = outdir / name
        if direct.is_file():
            return [direct]
        found = sorted(p for p in outdir.rglob(name) if p.is_file())
        if found:
            return found
    raise FileNotFoundError(
        f"{outdir}: no {' or '.join(names)}; the directory contains "
        f"{_csv_names(outdir) or 'no CSV files'}. Check that the run "
        f"finished")


def read_config(outdir):
    """`run_config.json` of a run, with "parameters" flattened in.

    :rtype: dict
    """
    try:
        with open(Path(outdir) / CONFIG_NAME, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    if isinstance(data.get("parameters"), dict):
        return {**data, **data["parameters"]}
    return data


def _flat(value, limit=24):
    """Short, printable form of a config value."""
    if isinstance(value, (list, tuple)):
        text = ",".join(str(v) for v in value)
    else:
        text = str(value)
    return text if len(text) <= limit else text[:limit - 1] + "..."


def differing_keys(configs, skip=_UNINTERESTING):
    """Config keys whose value is not the same in every run.

    :rtype: list[str]
    """
    shared = [c for c in configs if c]
    if len(shared) < 2:
        return []
    keys = set().union(*(c.keys() for c in shared)) - set(skip)
    return sorted(k for k in keys if len({_flat(c.get(k)) for c in shared}) > 1)


def _path_labels(paths):
    """Shortest distinct labels: name, then parent/name, ...

    :rtype: list[str]
    """
    parts = [Path(p).resolve().parts for p in paths]
    labels = [p[-1] for p in parts]
    for depth in range(1, 1 + max(len(p) for p in parts)):
        labels = [os.path.join(*p[-depth:]) for p in parts]
        if len(set(labels)) == len(labels):
            break
    out, seen = [], {}
    for label in labels:  # identical paths cannot be told apart
        n = seen.get(label, 0)
        seen[label] = n + 1
        out.append(label if not n else f"{label} #{n + 1}")
    return out


def run_labels(outdirs, configs, label_by="path"):
    """
    Legend label per run: the output directory name, or the parameters
    that differ between the runs.

    :rtype: list[str]
    """
    names = _path_labels(outdirs)
    if label_by == "path":
        return names
    keys = differing_keys(configs)
    if label_by == "params" and not keys:
        warning(
            f"--label-by params: no differing parameters in {CONFIG_NAME}; "
            f"using directory names")
    return [
        (" ".join(f"{k}={_flat(c[k])}"
                  for k in keys if k in c) or n) if c and keys else n
        for c, n in zip(configs, names)
    ]


# ------------------------------------------------------------------- input


def _column(header, requested, candidates, axis, path):
    """Resolve one column name against the real header."""
    if requested is not None:
        if requested not in header:
            raise ValueError(
                f"{path}: no column {requested!r}; the file has {header}")
        return requested
    for name in candidates:
        if name in header:
            return name
    raise ValueError(
        f"{path}: none of the expected {axis} columns {list(candidates)} is "
        f"present; the file has {header}. Pass --{axis}-column to choose one")


def _number(text):
    """Float, or nan for blanks and the 'nan' written by _fmt_float."""
    text = (text or "").strip()
    if not text:
        return math.nan
    try:
        return float(text)
    except ValueError:
        return math.nan


def _rows(path):
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


# -------------------------------------------------------------- x handling


def _part_name(index, files):
    """Legend name of the -b/--traj file ``index``: its file name if the
    run recorded it (run_config.json "trajectory_files"), else its number.
    """
    if 0 <= index < len(files) and files[index]:
        return files[index]
    return f"part {index + 1}"


def _group_by_run(rows, files=()):
    """Contiguous groups of rows sharing a -b/--traj file, in order.

    :param files: Trajectory file names by run_index (may be empty).
    :rtype: list[tuple[str, list]]
    """
    out, key = [], object()
    for row in rows:
        this = row.get("run_index")
        if this != key:
            index = int(float(this)) if _number(this) == _number(this) else 0
            out.append((_part_name(index, files), []))
            key = this
        out[-1][1].append(row)
    return out


def _drop_duplicate_boundaries(groups, label=""):
    """
    Concatenated mode: drop a file's first frame when it repeats the
    previous file's last one.

    Detected by an equal frame time, which only works for trajectory
    files that continue one clock.  --write-plots compares coordinates
    instead (residue_output.DUPLICATE_ATOL), so a restarting file keeps
    its repeated frame here.

    :rtype: list[tuple[str, list]]
    """
    out, dropped = [], 0
    for name, rows in groups:
        if out and rows:
            prev = out[-1][1]
            a, b = _number(prev[-1].get("time")), _number(rows[0].get("time"))
            # both values are finite here, so the equality is exact
            # pylint: disable-next=nan-comparison
            if prev and math.isfinite(a) and math.isfinite(b) and a == b:
                rows = rows[1:]
                dropped += 1
        out.append((name, rows))
    if dropped:
        info(f"{label}: {dropped} repeated boundary frame(s) left out")
    return out


def _concatenate_times(groups):
    """
    One increasing time axis from each file's own clock.

    frame_summary.csv holds the time the ChainReader reported, which
    restarts with every file that has its own clock; those files are
    placed end to end, as _concatenated_times does for --write-plots.

    :rtype: list[float]
    """
    out, prev_end = [], None
    for times in groups:
        t = list(times)
        if prev_end is not None and t and all(map(math.isfinite, t[:2])):
            if t[0] <= prev_end:
                dt = (t[1] - t[0]) if len(t) > 1 else 0.0
                shift = prev_end - t[0] + dt
                t = [v + shift for v in t]
        finite = [v for v in t if math.isfinite(v)]
        if finite:
            prev_end = finite[-1]
        out.extend(t)
    return out


#: columns whose values are frame numbers
_FRAME_COLUMNS = frozenset(
    {"trajectory_frame", "analyzed_frame", "frame_in_run"})


def x_label(column, trajectories, series, multi):
    """
    ``(factor, label)`` of the x axis for the x column ``column``, worded
    like PlotAxis.label. Only the ``time`` column gets a time unit; any
    other column that is not a frame number is labelled with its name.

    :param str column: :attr:`Series.x_column` of the series.
    :rtype: tuple[float, str]
    """
    if column != "time":
        if column not in _FRAME_COLUMNS:
            return 1.0, column or "value"
        if multi and trajectories == "separate":
            return 1.0, "frame within segment"
        if multi:
            return 1.0, "frame (concatenated trajectory)"
        return 1.0, "trajectory frame"

    spans = [
        float(np.ptp(np.asarray(s.x, dtype=float))) for s in series
        if len(s.x) > 1
    ]
    factor, unit = _time_unit(max(spans) if spans else 0.0)
    if multi and trajectories == "separate":
        return factor, f"time since segment start ({unit})"
    if multi:
        return factor, f"time ({unit}, concatenated)"
    return factor, f"time ({unit})"


def y_label(column):
    """Axis label of a y column; the column name itself if unknown."""
    return Y_LABELS.get(column) or column or "value"


# -------------------------------------------------------------------- load


def _read_table(table, label, cfg):
    """Series of one frame_summary.csv.

    :rtype: list[Series]
    """
    header, rows = _rows(table)
    if not rows:
        warning(f"{label}: {table.name} has no rows; skipped")
        return []
    y_names = SASA_Y_COLUMNS if table.name == SASA_FRAME_NAME else Y_COLUMNS
    yc = _column(header, cfg.y_column, y_names, "y", table)
    xc = _column(header, cfg.x_column, X_COLUMNS[cfg.x], "x", table)
    is_time = xc == "time"  # --x time, or --x-column time
    files = read_config(table.parent).get("trajectory_files") or ()
    groups = (_group_by_run(rows, files) if "run_index" in header
              else [("", rows)])
    n_parts = len(groups)
    if len(rows) == 1:
        warning(
            f"{label}: {table.name} has one row, so this run is a single "
            f"point rather than a time series (one structure, or one "
            f"analyzed frame)")

    if cfg.plot_trajectories == "separate" and n_parts > 1:
        # frame_in_run restarts with every file: the default frame axis
        local = ("frame_in_run" if "frame_in_run" in header
                 and cfg.x_column is None and not is_time else None)
        out = []
        for name, part in groups:
            raw = [_number(r.get(xc)) for r in part]
            if is_time or cfg.x_column is not None:
                # each segment starts at 0 on the chosen axis
                finite = [v for v in raw if math.isfinite(v)]
                origin = finite[0] if finite else 0.0
                xs = [v - origin for v in raw]
            elif local is not None:
                xs = [_number(r[local]) for r in part]
            else:
                xs = list(range(len(part)))
            out.append(
                Series(
                    f"{label}:{name}", xs, [_number(r[yc]) for r in part],
                    run=label, column=yc, parts=n_parts, x_column=xc))
        return out

    if n_parts > 1:
        groups = _drop_duplicate_boundaries(groups, label)
    flat = [r for _, part in groups for r in part]
    if not flat:
        warning(f"{label}: no frames left after deduplication; skipped")
        return []

    if is_time and n_parts > 1:
        xs = _concatenate_times(
            [[_number(r.get(xc)) for r in part] for _, part in groups])
    else:
        xs = [_number(r[xc]) for r in flat]
    return [
        Series(
            label, xs, [_number(r[yc]) for r in flat], run=label, column=yc,
            parts=n_parts, x_column=xc)
    ]


def load_runs(outdirs, cfg):
    """
    A Series per run, per structure subfolder, and per -b/--traj file in
    separate mode.

    :rtype: list[Series]
    :raises ValueError: No run produced any per-frame values.
    """
    outdirs = list(dict.fromkeys(Path(d) for d in outdirs))
    configs = [read_config(d) for d in outdirs]
    labels = run_labels(outdirs, configs, cfg.label_by)

    series = []
    for outdir, label in zip(outdirs, labels):
        tables = find_tables(outdir)
        for table in tables:
            name = label
            sub = table.parent.relative_to(outdir)
            if sub != Path("."):  # --indir: one folder per structure
                name = f"{label}/{sub}"
            series += _read_table(table, name, cfg)
    if not series:
        raise ValueError("no run produced any per-frame values")
    return series


# ----------------------------------------------------------------- plotting


def hist_edges(
        values, width=None, min_bins=HIST_MIN_BINS, max_bins=HIST_MAX_BINS):
    """
    Bin edges of a marginal histogram, limited to the data.

    The algorithm of ResidueOutputMixin._hist_edges with the bin limits
    as parameters: `width` None gives one bin per whole number,
    otherwise `width` divided by a whole number k, with at least
    `min_bins` and at most `max_bins` bins over the data.

    :rtype: numpy.ndarray
    """
    a = np.asarray(values, dtype=float)
    finite = a[np.isfinite(a)]
    if not finite.size:
        return np.array([-0.5, 0.5])
    lo, hi = float(finite.min()), float(finite.max())
    if width is None:  # discrete counts
        return np.arange(np.floor(lo), np.floor(hi) + 2) - 0.5

    width = float(width)
    span = hi - lo
    k = 1
    if span > 0:
        target = max(1, min(min_bins, finite.size))
        h_auto = float(np.diff(np.histogram_bin_edges(finite, bins="auto"))[0])
        h = min(h_auto, span / target)
        k = max(1, int(np.ceil(width / h)))
        k = min(k, max(1, int(max_bins * width / span)))
    i0 = int(np.floor(lo * k / width))
    i1 = int(np.floor(hi * k / width))
    return np.arange(i0, i1 + 2) * (width / k)


def bin_width(
        series, column="", min_bins=HIST_MIN_BINS, max_bins=HIST_MAX_BINS):
    """
    ``width`` for :func:`hist_edges`, or None for one bin per value.

    The count follows the shortest run, because every run is drawn as
    its own histogram on the shared edges: pooling the runs would
    over-bin each individual curve.

    :rtype: float or None
    """
    per_run = [np.asarray(s.y, dtype=float) for s in series]
    per_run = [a[np.isfinite(a)] for a in per_run]
    per_run = [a for a in per_run if a.size]  # all-NaN runs have no bins
    if not per_run:
        return None
    vals = np.concatenate(per_run)
    span = float(np.ptp(vals))
    if span == 0:
        return None
    integer = (
        column in _INTEGER_COLUMNS or bool(np.all(vals == np.round(vals))))
    if integer and span <= max_bins:
        return None  # one bin per whole number
    n = min(a.size for a in per_run)
    auto = len(np.histogram_bin_edges(vals, bins="auto")) - 1
    sturges = int(np.ceil(np.log2(max(n, 2)) + 1))
    n_bins = int(np.clip(min(auto, sturges), min_bins, max_bins))
    width = span / n_bins
    return float(np.ceil(width)) if integer else width


def _marginal(hax, data, colors, bins):
    """
    Right-margin histogram, one entry per series.

    Overlaid step outlines for several series and one filled histogram
    for a single one, as plot_timeseries draws its residue series.
    """
    single = len(data) == 1
    for r, values in enumerate(data):
        a = np.asarray(values, dtype=float)
        a = a[np.isfinite(a)]
        if not a.size:
            continue
        hax.hist(
            a, bins=bins, orientation="horizontal", color=colors[r],
            histtype="stepfilled" if single else "step",
            alpha=0.5 if single else 1.0)


def plot_series(
        series, xlabel="", ylabel="", title=None, ax=None, hax=None,
        marginal=True, width=None, figsize=FIGSIZE):
    """
    Overlay `series` in the figure ResidueOutputMixin.plot_timeseries
    draws.

    One line in the main panel and one histogram in the marginal per
    entry, in the same colour, plus one legend entry.  All entries share
    one set of bin edges, so the marginals are comparable.

    :param bool marginal: Draw the distribution panel on the right.
    :param width: Bin width; None means one bin per whole number.
    :type width: float or None
    :return: ``(ax, hax)``; ``hax`` is None without the marginal.
    :rtype: tuple
    :raises ValueError: Empty `series`.
    """
    import matplotlib.pyplot as plt  # after prepare_plotting()

    if not series:
        raise ValueError("nothing to plot")

    if ax is None:
        if marginal:
            _fig, axs = plt.subplot_mosaic(
                [["series", "hist"]], width_ratios=(4, 1), sharey=False,
                layout="constrained", figsize=figsize)
            ax, hax = axs["series"], axs["hist"]
        else:
            _fig, ax = plt.subplots(figsize=figsize, layout="constrained")
            hax = None
    elif marginal and hax is None:
        hax = ax.inset_axes([1.02, 0, 0.25, 1])

    colors = ResidueOutputMixin._part_colors(len(series))
    bins = None
    if hax is not None:
        pooled = np.concatenate([np.asarray(s.y, dtype=float) for s in series])
        bins = hist_edges(pooled, width)

    for r, s in enumerate(series):
        x = np.asarray(s.x, dtype=float)
        ax.plot(
            x, np.asarray(s.y, dtype=float), lw=1, ls="-", color=colors[r],
            marker="o" if x.size < 2 else None, label=s.label)

    if hax is not None:
        _marginal(hax, [s.y for s in series], colors, bins)
        hax.set_xlabel("frames")
        hax.tick_params(axis="y", labelleft=False)

    ax.set_xlabel(xlabel)
    if not ylabel:
        warning("no y-axis label: the y column was not resolved")
    ax.set_ylabel(ylabel or "value")
    if title:
        ax.set_title(title, fontsize="medium")
    ax.legend(fontsize="small")
    return ax, hax


PLOT_FORMATS = ("png", "svg", "pdf")


def plot_paths(output):
    """
    The files written for ``output``: the same name with each of
    :data:`PLOT_FORMATS` as suffix (``compare.png`` gives ``compare.png``,
    ``compare.svg`` and ``compare.pdf``).

    :rtype: list[pathlib.Path]
    """
    output = Path(output)
    return [output.with_suffix(f".{fmt}") for fmt in PLOT_FORMATS]


def write_plot(series, output, dpi=DPI, **kwargs):
    """
    Plot `series` and save the figure as PNG, SVG and PDF (see
    :func:`plot_paths`).

    SVG keeps text as text (``svg.fonttype: none``) and is ungrouped (see
    :func:`glycokit.plotting.svg.ungroup_svg`), so each element is a single
    object in a vector editor.  PDF embeds TrueType fonts.

    :return: The PNG path (the requested output, suffix ``.png``).
    :rtype: pathlib.Path
    """
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    from glycokit.plotting.svg import ungroup_svg

    paths = plot_paths(output)
    ax, _hax = plot_series(series, **kwargs)
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
        for path in paths:
            ax.figure.savefig(path, dpi=dpi if path.suffix == ".png" else None)
            if path.suffix == ".svg":
                ungroup_svg(path)
    plt.close(ax.figure)
    return paths[0]
