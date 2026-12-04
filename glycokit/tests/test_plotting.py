"""glyco plot (glycokit.plotting.runs): discovery, loading, labels, figure, CLI."""

import csv
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

from glycokit import cli
from glycokit.config import CONFIG_NAME, FRAME_NAME, SASA_FRAME_NAME
from glycokit.parsers import plot_runs_parser
from glycokit.plotting import runs
from glycokit.plotting.script import script_text
from glycokit.plotting.runs import (
    HIST_MAX_BINS, HIST_MIN_BINS, Series, bin_width, find_tables, hist_edges,
    load_runs, read_config, run_labels, x_label, y_label, write_plot,
)
from glycokit.tests._helpers import LEGACY_PDB

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MEAN = "mean_surface_glycan_count"
HEADER = [
    "analyzed_frame", "trajectory_frame", "time", "run_index",
    "frame_in_run", "n_surface_residues", "n_counted_residues",
    "total_glycan_count", "mean_glycan_count", MEAN, "max_glycan_count",
    "n_blocked_pairs", "mean_blocked_distance",
]


@pytest.fixture(autouse=True)
def _agg_backend(monkeypatch):
    """The CLI sets this too; set it so direct calls never need a display."""
    monkeypatch.setenv("MPLBACKEND", "Agg")


def frame(k, value, time=None, run_index=0, column=MEAN):
    """One frame_summary.csv row; fields the plots do not read are blank."""
    return {
        "analyzed_frame": k, "trajectory_frame": k,
        "time": "" if time is None else time, "run_index": run_index,
        "frame_in_run": k, column: value,
    }


def write_run(outdir, rows, header=tuple(HEADER), config=None):
    """A run directory: frame_summary.csv and optionally run_config.json."""
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / FRAME_NAME, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: "" for name in header} | row)
    if config is not None:
        (outdir / CONFIG_NAME).write_text(json.dumps(config), encoding="utf-8")
    return outdir


def parse(*argv):
    """glyco plot options, as the CLI parses them."""
    return plot_runs_parser().parse_args(list(argv))


# ---------------------------------------------------------------- discovery


def test_find_tables_direct_file(tmp_path):
    write_run(tmp_path / "run", [frame(0, 1)])
    assert find_tables(tmp_path / "run") == [tmp_path / "run" / FRAME_NAME]


def test_find_tables_nested_in_path_order(tmp_path):
    """--indir writes one subfolder per structure; each table is found."""
    for name in ("b_struct", "a_struct"):
        write_run(tmp_path / "run" / name, [frame(0, 1)])
    found = find_tables(tmp_path / "run")
    assert [p.parent.name for p in found] == ["a_struct", "b_struct"]


def test_find_tables_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="not a directory"):
        find_tables(tmp_path / "absent")


def test_find_tables_names_the_csv_files_present(tmp_path):
    """An unfinished run has CSVs but no frame summary; say which ones."""
    tmp_path.joinpath("residue_summary.csv").write_text("x\n")
    with pytest.raises(FileNotFoundError) as err:
        find_tables(tmp_path)
    assert "residue_summary.csv" in str(err.value)
    assert "finished" in str(err.value)


# ------------------------------------------------------------------- config


def test_read_config_flattens_parameters(tmp_path):
    write_run(
        tmp_path, [frame(0, 1)],
        config={"program": "glyco", "parameters": {"distance_cutoff": 23}})
    cfg = read_config(tmp_path)
    assert cfg["distance_cutoff"] == 23
    assert cfg["program"] == "glyco"


@pytest.mark.parametrize("content", [None, "{not json"])
def test_read_config_missing_or_invalid_is_empty(tmp_path, content):
    if content is not None:
        (tmp_path / CONFIG_NAME).write_text(content, encoding="utf-8")
    assert read_config(tmp_path) == {}


def test_differing_keys_ignore_plumbing_and_selections():
    configs = [
        {"distance_cutoff": 23, "prot_sel": "protein", "outdir": "a"},
        {"distance_cutoff": 10, "prot_sel": "protein and name CA", "outdir": "b"},
    ]
    assert runs.differing_keys(configs) == ["distance_cutoff"]


def test_differing_keys_need_two_configs():
    assert runs.differing_keys([{"distance_cutoff": 23}]) == []
    assert runs.differing_keys([{}, {"distance_cutoff": 10}]) == []


def test_path_labels_are_shortest_distinct(tmp_path):
    labels = runs._path_labels([tmp_path / "a" / "run", tmp_path / "b" / "run"])
    assert labels == ["a/run", "b/run"]


def test_path_labels_number_identical_paths(tmp_path):
    p = tmp_path / "run"
    # pylint: disable-next=unbalanced-tuple-unpacking
    first, second = runs._path_labels([p, p])
    assert first == str(p)
    assert second == f"{p} #2"


def test_run_labels_by_params_uses_differing_values(tmp_path):
    outdirs = [tmp_path / "x", tmp_path / "y"]
    configs = [
        {"distance_cutoff": 23, "prot_sel": "protein"},
        {"distance_cutoff": 10, "prot_sel": "protein"},
    ]
    assert run_labels(outdirs, configs, "params") == [
        "distance_cutoff=23", "distance_cutoff=10"]


def test_run_labels_params_without_difference_warns(tmp_path, capsys):
    outdirs = [tmp_path / "x", tmp_path / "y"]
    configs = [{"distance_cutoff": 23}, {"distance_cutoff": 23}]
    labels = run_labels(outdirs, configs, "params")
    assert labels == ["x", "y"]
    assert "no differing parameters" in capsys.readouterr().err


# ---------------------------------------------------------------- histograms


def test_hist_edges_discrete_one_bin_per_integer():
    edges = hist_edges([1, 2, 2, 5], width=None)
    assert edges.tolist() == [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    assert np.histogram([1, 2, 2, 5], edges)[0].sum() == 4


def test_hist_edges_continuous_counts_every_value():
    values = np.random.default_rng(0).normal(10.0, 3.0, 200)
    edges = hist_edges(values, width=1.0)
    assert edges[0] <= values.min() and edges[-1] >= values.max()
    assert np.histogram(values, edges)[0].sum() == values.size
    assert len(edges) - 1 <= HIST_MAX_BINS + 2


def test_hist_edges_without_finite_values():
    assert hist_edges([math.nan, math.nan]).tolist() == [-0.5, 0.5]


def test_bin_width_constant_values_use_one_bin():
    s = [Series("a", [0, 1], [3.0, 3.0])]
    assert bin_width(s, column="x") is None


def test_bin_width_all_nan_series_uses_no_bins():
    """e.g. mean_blocked_distance when no frame has a blocked pair."""
    s = [Series("a", [0, 1], [math.nan, math.nan])]
    assert bin_width(s, column="mean_blocked_distance") is None


def test_bin_width_small_integer_range_is_one_bin_per_value():
    s = [Series("a", [0, 1, 2], [0, 1, 4])]
    assert bin_width(s, column="total_glycan_count") is None


def test_bin_width_large_integer_range_is_whole_numbers_and_bounded():
    s = [Series("a", list(range(100)), list(range(100)))]
    width = bin_width(s, column="total_glycan_count")
    assert width == math.ceil(width)
    n_bins = math.ceil(99 / width)
    assert HIST_MIN_BINS <= n_bins <= HIST_MAX_BINS


# -------------------------------------------------------------------- labels


@pytest.mark.parametrize("trajectories, multi, expected", [
    ("concatenated", False, "trajectory frame"),
    ("concatenated", True, "frame (concatenated trajectory)"),
    ("separate", True, "frame within segment"),
])
def test_x_label_frame(trajectories, multi, expected):
    series = [Series("a", [0, 1], [1, 2], x_column="trajectory_frame")]
    assert x_label("trajectory_frame", trajectories, series, multi) == (
        1.0, expected)


def test_x_label_time_is_scaled_to_a_readable_unit():
    series = [Series("a", [0.0, 2.5e6], [1, 2], x_column="time")]  # 2.5 us
    factor, label = x_label("time", "concatenated", series, True)
    assert label.startswith("time (") and label.endswith(", concatenated)")
    assert 2.5e6 * factor >= 1


def test_x_label_other_column_is_named():
    series = [Series("a", [0, 1], [1, 2], x_column="n_surface_residues")]
    assert x_label("n_surface_residues", "concatenated", series, False) == (
        1.0, "n_surface_residues")


def test_x_column_time_labels_and_scales_the_axis(tmp_path, capsys):
    """--x-column time alone (without --x time) must label the axis as time."""
    rows = [frame(0, 1, time=0), frame(1, 2, time=2000)]
    run = write_run(tmp_path / "run", rows)
    cfg = parse(str(run), "--x-column", "time")
    series = load_runs([run], cfg)
    assert series[0].x_column == "time"
    factor, label = x_label(
        series[0].x_column, cfg.plot_trajectories, series, False)
    assert label.startswith("time (")
    assert 2000 * factor >= 1  # axis scaled, not the raw frame values


def test_x_column_time_separate_segments_start_at_zero(tmp_path):
    rows = [
        frame(0, 1, time=10, run_index=0),
        frame(1, 2, time=12, run_index=0),
        frame(2, 3, time=500, run_index=1),
        frame(3, 4, time=503, run_index=1),
    ]
    run = write_run(tmp_path / "run", rows)
    cfg = parse(str(run), "--x-column", "time",
                "--plot-trajectories", "separate")
    # pylint: disable-next=unbalanced-tuple-unpacking
    a, b = load_runs([run], cfg)
    assert a.x == [0, 2] and b.x == [0, 3]
    assert a.x_column == b.x_column == "time"


def test_x_column_time_concatenated_parts_are_placed_end_to_end(tmp_path):
    """An explicit time x column gets the same joining as --x time."""
    rows = [
        frame(0, 1, time=0, run_index=0),
        frame(1, 2, time=1, run_index=0),
        frame(2, 3, time=0, run_index=1),  # restarting clock
        frame(3, 4, time=1, run_index=1),
    ]
    run = write_run(tmp_path / "run", rows)
    (s,) = load_runs([run], parse(str(run), "--x-column", "time"))
    assert s.x == [0, 1, 2, 3]


def test_y_label_known_and_unknown_columns():
    assert y_label(MEAN) == "glycan count (surface mean)"
    assert y_label("made_up_column") == "made_up_column"
    assert y_label("") == "value"


# -------------------------------------------------------------------- loading


def test_read_table_single_run_uses_default_columns(tmp_path):
    write_run(tmp_path, [frame(0, 1.5), frame(1, 2.5)])
    (table,) = find_tables(tmp_path)
    (s,) = runs._read_table(table, "r", parse(str(tmp_path)))
    assert s.label == "r" and s.column == MEAN
    assert s.x == [0.0, 1.0] and s.y == [1.5, 2.5]


def test_blank_values_become_nan(tmp_path):
    write_run(tmp_path, [frame(0, ""), frame(1, 2.0)])
    (table,) = find_tables(tmp_path)
    (s,) = runs._read_table(table, "r", parse(str(tmp_path)))
    assert math.isnan(s.y[0]) and s.y[1] == 2.0


def test_default_y_column_falls_back_to_next_candidate(tmp_path):
    header = ["trajectory_frame", "total_glycan_count"]
    write_run(tmp_path, [{"trajectory_frame": 0, "total_glycan_count": 7}],
              header=header)
    (table,) = find_tables(tmp_path)
    (s,) = runs._read_table(table, "r", parse(str(tmp_path)))
    assert s.column == "total_glycan_count" and s.y == [7.0]


def test_unknown_requested_y_column_is_rejected(tmp_path):
    write_run(tmp_path, [frame(0, 1)])
    (table,) = find_tables(tmp_path)
    cfg = parse(str(tmp_path), "--y-column", "nope")
    with pytest.raises(ValueError, match="no column 'nope'"):
        runs._read_table(table, "r", cfg)


def test_no_recognised_y_column_asks_for_one(tmp_path):
    write_run(tmp_path, [{"trajectory_frame": 0}], header=["trajectory_frame"])
    (table,) = find_tables(tmp_path)
    with pytest.raises(ValueError, match="--y-column"):
        runs._read_table(table, "r", parse(str(tmp_path)))


def test_single_row_warns_that_it_is_a_point(tmp_path, capsys):
    write_run(tmp_path, [frame(0, 4)])
    (table,) = find_tables(tmp_path)
    (s,) = runs._read_table(table, "r", parse(str(tmp_path)))
    assert len(s.x) == 1
    assert "single point" in capsys.readouterr().err


def test_empty_table_is_skipped_and_reported(tmp_path, capsys):
    write_run(tmp_path, [])
    (table,) = find_tables(tmp_path)
    assert not runs._read_table(table, "r", parse(str(tmp_path)))
    assert "has no rows" in capsys.readouterr().err


def test_concatenated_parts_drop_repeated_boundary_frame(tmp_path, capsys):
    """Two files that share a frame at the join: the repeat is plotted once."""
    rows = [
        frame(0, 1, time=0, run_index=0),
        frame(1, 2, time=1, run_index=0),
        frame(2, 3, time=2, run_index=0),
        frame(3, 3, time=2, run_index=1),  # repeats a's last frame
        frame(4, 4, time=3, run_index=1),
        frame(5, 5, time=4, run_index=1),
    ]
    write_run(tmp_path, rows)
    (table,) = find_tables(tmp_path)
    cfg = parse(str(tmp_path), "--x", "time")
    (s,) = runs._read_table(table, "r", cfg)
    assert s.y == [1, 2, 3, 4, 5]
    assert s.x == [0, 1, 2, 3, 4]
    assert "repeated boundary frame" in capsys.readouterr().out


def test_concatenated_parts_with_restarting_clock_are_placed_end_to_end(tmp_path):
    rows = [
        frame(0, 1, time=0, run_index=0),
        frame(1, 2, time=1, run_index=0),
        frame(2, 3, time=2, run_index=0),
        frame(3, 4, time=0, run_index=1),  # second file's clock restarts
        frame(4, 5, time=1, run_index=1),
        frame(5, 6, time=2, run_index=1),
    ]
    write_run(tmp_path, rows)
    (table,) = find_tables(tmp_path)
    (s,) = runs._read_table(table, "r", parse(str(tmp_path), "--x", "time"))
    assert s.x == [0, 1, 2, 3, 4, 5]
    assert s.y == [1, 2, 3, 4, 5, 6]


def test_separate_parts_each_start_at_zero(tmp_path):
    rows = [
        frame(0, 1, time=10, run_index=0),
        frame(1, 2, time=11, run_index=0),
        frame(2, 3, time=100, run_index=1),
        frame(3, 4, time=101, run_index=1),
    ]
    write_run(tmp_path, rows, config={"trajectory_files": ["a.xtc", "b.xtc"]})
    (table,) = find_tables(tmp_path)
    cfg = parse(str(tmp_path), "--x", "time", "--plot-trajectories", "separate")
    a, b = runs._read_table(table, "r", cfg)
    assert a.label == "r:a.xtc" and b.label == "r:b.xtc"
    assert a.x == [0, 1] and b.x == [0, 1]
    assert b.y == [3, 4]


# ------------------------------------------------------------------ load_runs


def test_load_runs_labels_structure_subfolders(tmp_path):
    run = tmp_path / "run"
    write_run(run / "s1", [frame(0, 1)])
    write_run(run / "s2", [frame(0, 2)])
    series = load_runs([run], parse(str(run)))
    assert [s.label for s in series] == ["run/s1", "run/s2"]


def test_load_runs_drops_repeated_directory_arguments(tmp_path):
    run = write_run(tmp_path / "run", [frame(0, 1)])
    assert len(load_runs([run, run], parse(str(run)))) == 1


def test_load_runs_without_any_values_raises(tmp_path):
    empty = write_run(tmp_path / "run", [])
    with pytest.raises(ValueError, match="no run produced any per-frame values"):
        load_runs([empty], parse(str(empty)))


def test_load_runs_missing_table_raises(tmp_path):
    (tmp_path / "run").mkdir()
    with pytest.raises(FileNotFoundError):
        load_runs([tmp_path / "run"], parse(str(tmp_path / "run")))


# -------------------------------------------------------------------- figure


def test_write_plot_writes_a_png(tmp_path):
    series = [Series("a", [0, 1, 2], [1, 3, 2], run="a", column=MEAN)]
    out = write_plot(series, tmp_path / "out" / "plot.png", dpi=50,
                     xlabel="frame", ylabel="count", title="t")
    assert out.read_bytes()[:8] == PNG_SIGNATURE


def test_write_plot_also_writes_editable_svg_and_pdf(tmp_path):
    series = [Series("a", [0, 1, 2], [1, 3, 2], run="a", column=MEAN)]
    out = write_plot(series, tmp_path / "plot.png", dpi=50,
                     xlabel="frame", ylabel="count", title="title text")
    assert out == tmp_path / "plot.png"
    assert runs.plot_paths(out) == [tmp_path / f"plot.{ext}"
                                    for ext in ("png", "svg", "pdf")]
    assert out.read_bytes()[:8] == PNG_SIGNATURE
    svg = (tmp_path / "plot.svg").read_text(encoding="utf-8")
    assert svg.startswith("<?xml") or "<svg" in svg
    assert "title text" in svg  # text stays text (svg.fonttype none)
    assert (tmp_path / "plot.pdf").read_bytes()[:5] == b"%PDF-"


def test_plot_series_without_marginal_has_no_histogram_axes():
    import matplotlib.pyplot as plt

    series = [Series("a", [0, 1], [1, 2])]
    ax, hax = runs.plot_series(series, marginal=False)
    try:
        assert hax is None
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ["a"]
    finally:
        plt.close(ax.figure)


def test_plot_series_one_line_per_series_and_shared_marginal():
    import matplotlib.pyplot as plt

    series = [
        Series("one", [0, 1, 2], [1, 2, 3]),
        Series("two", [0, 1, 2], [2, 2, 4]),
    ]
    ax, hax = runs.plot_series(series)
    try:
        assert [line.get_label() for line in ax.get_lines()] == ["one", "two"]
        assert hax is not None
        assert hax.get_xlabel() == "frames"
    finally:
        plt.close(ax.figure)


def test_write_plot_all_nan_values(tmp_path):
    series = [Series("a", [0, 1], [math.nan, math.nan], column=MEAN)]
    out = write_plot(series, tmp_path / "nan.png", dpi=50,
                     width=bin_width(series, MEAN))
    assert out.read_bytes()[:8] == PNG_SIGNATURE


def test_plot_series_rejects_nothing_to_plot():
    with pytest.raises(ValueError, match="nothing to plot"):
        runs.plot_series([])


# ------------------------------------------------------------------------ CLI


def test_cli_plot_overlays_runs(tmp_path, capsys):
    a = write_run(tmp_path / "a", [frame(0, 1), frame(1, 2)])
    b = write_run(tmp_path / "b", [frame(0, 3), frame(1, 4)])
    out = tmp_path / "compare.png"
    assert cli.main(["plot", str(a), str(b), "-o", str(out), "-y"]) == 0
    assert out.read_bytes()[:8] == PNG_SIGNATURE
    assert "2 line(s)" in capsys.readouterr().out


def test_cli_plot_time_axis_and_parameter_labels(tmp_path):
    a = write_run(
        tmp_path / "a", [frame(0, 1, time=0), frame(1, 2, time=2000)],
        config={"parameters": {"distance_cutoff": 23}})
    b = write_run(
        tmp_path / "b", [frame(0, 3, time=0), frame(1, 4, time=2000)],
        config={"parameters": {"distance_cutoff": 10}})
    out = tmp_path / "time.png"
    assert cli.main([
        "plot", str(a), str(b), "--x", "time", "--label-by", "params",
        "--y-column", "total_glycan_count", "-o", str(out), "-y",
    ]) == 0
    assert out.is_file()


def test_cli_plot_reports_missing_run(tmp_path, capsys):
    out = tmp_path / "x.png"
    assert cli.main(["plot", str(tmp_path / "absent"), "-o", str(out),
                     "-y"]) == 1
    assert "not a directory" in capsys.readouterr().err
    assert not out.exists()


def test_cli_plot_keeps_existing_output_without_force(tmp_path):
    """Without a terminal the overwrite is refused, so the file is kept."""
    a = write_run(tmp_path / "a", [frame(0, 1)])
    out = tmp_path / "existing.png"
    out.write_bytes(b"old")
    assert cli.main(["plot", str(a), "-o", str(out)]) == 1
    assert out.read_bytes() == b"old"


# --------------------------------------------- real runs (glyco run -> plot)


def test_plot_of_real_runs(tmp_path):
    """glyco run writes the table that glyco plot reads; two cutoffs overlay."""
    outdirs = []
    for dc in (23, 10):
        out = tmp_path / f"dc{dc}"
        argv = [
            "run", "-a", str(LEGACY_PDB), "--gs", "resname NAG BMA MAN",
            "--dc", str(dc), "-o", str(out), "--force", "-j", "1",
        ]
        assert cli.main(argv) == 0
        outdirs.append(str(out))

    series = load_runs(outdirs, parse(*outdirs, "--label-by", "params"))
    assert len(series) == 2
    assert [s.label for s in series] == [
        "distance_cutoff=23.0", "distance_cutoff=10.0"]
    assert all(len(s.y) == 1 for s in series)

    out = tmp_path / "compare.png"
    assert cli.main(["plot", *outdirs, "--label-by", "params",
                     "-o", str(out), "-y"]) == 0
    assert out.read_bytes()[:8] == PNG_SIGNATURE


# ------------------------------------------------------- glyco sasa output


def test_find_tables_prefers_glyco_table_in_a_shared_directory(tmp_path):
    write_run(tmp_path, [frame(0, 1)])
    write_run(tmp_path / "sasa_part", [frame(0, 1)])
    (tmp_path / "sasa_part" / FRAME_NAME).rename(
        tmp_path / "sasa_part" / SASA_FRAME_NAME)
    (table,) = find_tables(tmp_path)
    assert table.name == FRAME_NAME


def test_find_tables_reads_sasa_table_alone(tmp_path):
    (tmp_path / SASA_FRAME_NAME).write_text(
        "analyzed_frame,trajectory_frame,time,total_sasa\n0,0,0,1\n")
    assert find_tables(tmp_path) == [tmp_path / SASA_FRAME_NAME]


def test_sasa_table_defaults_to_residue_sasa(tmp_path):
    header = ["analyzed_frame", "trajectory_frame", "time", "run_index",
              "frame_in_run", "total_sasa", "mean_residue_sasa"]
    (tmp_path / SASA_FRAME_NAME).write_text(
        ",".join(header) + "\n0,0,0,0,0,10,2.5\n1,1,1,0,1,12,3.0\n")
    (s,) = load_runs([tmp_path], parse(str(tmp_path)))
    assert s.column == "mean_residue_sasa" and s.y == [2.5, 3.0]
    assert s.x == [0.0, 1.0]  # trajectory_frame
    assert y_label("exposed_fraction") == "exposed fraction"


def test_plot_of_real_sasa_runs(tmp_path):
    """glyco sasa writes the table and config that glyco plot reads."""
    outdirs = []
    for probe in (1.4, 1.2):
        out = tmp_path / f"probe{probe}"
        assert cli.main([
            "sasa", "-a", str(LEGACY_PDB), "--pr", str(probe), "-o", str(out),
            "--force", "-j", "1",
        ]) == 0
        outdirs.append(str(out))

    series = load_runs(outdirs, parse(*outdirs, "--label-by", "params"))
    assert [s.label for s in series] == [
        "probe_radius=1.4", "probe_radius=1.2"]
    assert {s.column for s in series} == {"mean_residue_sasa"}
    assert all(len(s.y) == 1 for s in series)  # one frame per run

    out = tmp_path / "sasa.png"
    assert cli.main(["plot", *outdirs, "--label-by", "params",
                     "--y-column", "total_sasa", "-o", str(out), "-y"]) == 0
    assert out.read_bytes()[:8] == PNG_SIGNATURE


def test_script_text_is_python_with_data_and_no_extra_lines(tmp_path):
    series = [
        Series("a", [0, 1, 2], [1, math.nan, 2], run="a", column=MEAN),
    ]
    text = script_text(series, tmp_path / "plot.png", xlabel="frame",
                       ylabel="count", title=None, width=None)
    compile(text, "plot.py", "exec")  # valid Python
    assert "'label': 'a'" in text
    assert "None" in text  # the missing value
    assert "average" not in text.lower()


def test_cli_plot_write_script_default_name_in_current_directory(
        tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    a = write_run(tmp_path / "a", [frame(0, 1), frame(1, 2), frame(2, 6)])
    b = write_run(tmp_path / "b", [frame(0, 3), frame(1, 4), frame(2, 5)])
    out = tmp_path / "compare.png"
    assert cli.main(["plot", str(a), str(b), "-o", str(out),
                     "--write-script", "-y"]) == 0
    assert (tmp_path / "redraw.py").is_file()
    assert "Plot script" in capsys.readouterr().out


def test_cli_plot_write_script_reproduces_the_figure(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a = write_run(tmp_path / "a", [frame(0, 1), frame(1, 2), frame(2, 6)])
    b = write_run(tmp_path / "b", [frame(0, 3), frame(1, 4), frame(2, 5)])
    out = tmp_path / "compare.png"
    assert cli.main(["plot", str(a), str(b), "-o", str(out),
                     "--write-script", "-y"]) == 0
    svg = out.with_suffix(".svg")
    assert "stroke-dasharray" not in svg.read_text(encoding="utf-8")
    before = matplotlib_image(out)

    subprocess.run([sys.executable, "redraw.py"], check=True, cwd=tmp_path,
                   env=os.environ | {"MPLBACKEND": "Agg"})
    assert "stroke-dasharray" not in svg.read_text(encoding="utf-8")
    assert np.array_equal(before, matplotlib_image(out))


def matplotlib_image(path):
    """Pixels of a PNG, for comparing two figures."""
    import matplotlib.image as mpimg
    return mpimg.imread(path)


def test_write_plot_svg_is_ungrouped_and_keeps_its_text(tmp_path):
    series = [Series("a", [0, 1, 2], [1, 3, 2], run="a", column=MEAN)]
    out = write_plot(series, tmp_path / "plot.png", dpi=50,
                     xlabel="frame", ylabel="count", title="title text")
    svg = out.with_suffix(".svg").read_text(encoding="utf-8")
    assert "<g" not in svg  # no artist groups left
    assert "ns0:" not in svg  # namespaces keep their plain prefixes
    assert "title text" in svg  # the text is still there
    assert "<text" in svg
