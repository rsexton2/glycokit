"""Tests of glycokit.residue_output (ResidueOutputMixin and its helpers)."""
import csv
import types

import MDAnalysis as mda
import numpy as np
import pytest

from glycokit.output import plots
from glycokit.sasa.analysis import FreesasaAnalysis
from glycokit.residue_output import ResidueOutputMixin

NS = types.SimpleNamespace


class Host(ResidueOutputMixin, abstract=True):
    """Minimal host; abstract=True keeps it out of ResidueOutputMixin._registry."""

    def __init__(
            self, columns, values, *, frames=None, outdir=None, width=None):
        self.u = columns.universe
        self.outdir = None if outdir is None else str(outdir)
        self._columns = columns
        self._values = np.asarray(values, dtype=float)
        self.n_frames = len(self._values)
        self.frames = (
            np.arange(self.n_frames) if frames is None else np.asarray(frames))
        self._width = width

    def _residue_column_atoms(self):
        return self._columns

    def _residue_values(self):
        return self._values

    def _stats_bin_width(self):
        return self._width


def _load_frames(u, n):
    """n in-memory frames; every coordinate of frame f equals f."""
    coords = np.stack(
        [np.full((u.atoms.n_atoms, 3), float(f)) for f in range(n)])
    u.load_new(coords, order="fac")
    return u


@pytest.fixture
def four_atoms(make_universe):
    """3 residues (ALA: 2 atoms, GLY, HOH); ALA and GLY are the columns."""

    def make(n_frames=1, **attrs):
        u = make_universe(
            ["N", "CA", "C", "O"], resindex=[0, 0, 1, 2],
            resnames=["ALA", "GLY", "HOH"], resids=[1, 2, 3], **attrs)
        return _load_frames(u, n_frames)

    return make


def _host(u, values, **kwargs):
    return Host(u.atoms[[0, 2]], values, **kwargs)


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


# ------------------------------------------------------------ registry


def test_concrete_host_must_implement_hooks(monkeypatch):
    monkeypatch.setattr(ResidueOutputMixin, "_registry", [])
    with pytest.raises(TypeError, match="must implement _residue_column_atoms, "
                       "_residue_values"):

        class Bad(ResidueOutputMixin):  # pylint: disable=unused-variable,abstract-method
            pass

    class Good(ResidueOutputMixin):

        def _residue_column_atoms(self):
            return None

        def _residue_values(self):
            return None

    assert ResidueOutputMixin._registry == [Good]


def test_registry_contents():
    assert FreesasaAnalysis in ResidueOutputMixin._registry
    assert Host not in ResidueOutputMixin._registry


# ------------------------------------------------------------ frame bookkeeping


def test_require_run(four_atoms):
    h = _host(four_atoms(), [[1, 2]])
    h._require_run()
    h.frames = None
    with pytest.raises(RuntimeError, match="Host: call run\\(\\) first"):
        h._require_run()


def test_analyzed_frames(four_atoms):
    h = _host(four_atoms(), [[1, 2], [3, 4]], frames=[5, 7])
    assert h._analyzed_frames().tolist() == [5, 7]
    assert h._viewer_frames() == [5, 7]
    h.frames = np.array([5])  # wrong length: fall back to 0..n-1
    assert h._analyzed_frames().tolist() == [0, 1]


@pytest.mark.parametrize(
    "index, expected", [(None, 2), (0, 0), (-1, 2), (-3, 0), (np.int64(1), 1)])
def test_resolve_frame_index(four_atoms, index, expected):
    h = _host(four_atoms(), np.zeros((3, 2)))
    assert h._resolve_frame_index(index) == expected


@pytest.mark.parametrize(
    "index, exc, message", [
        (3, IndexError, "out of range for 3 analyzed frame"),
        (-4, IndexError, "valid values are -3 to 2"),
        (True, ValueError, "must be an integer"),
        (1.0, ValueError, "must be an integer"),
        ("1", ValueError, "must be an integer"),
    ])
def test_resolve_frame_index_rejects(four_atoms, index, exc, message):
    h = _host(four_atoms(), np.zeros((3, 2)))
    with pytest.raises(exc, match=message):
        h._resolve_frame_index(index)


def test_resolve_frame_index_without_frames(four_atoms):
    h = _host(four_atoms(), np.zeros((3, 2)))
    with pytest.raises(ValueError, match="no frames to analyze"):
        h._resolve_frame_index(0, n=0)
    del h.n_frames
    with pytest.raises(RuntimeError, match="only defined after run"):
        h._resolve_frame_index(0)


def test_output_frame(four_atoms):
    h = _host(four_atoms(), np.zeros((3, 2)), frames=[10, 20, 30])
    assert h._output_frame(None) == (2, 30)
    assert h._output_frame(0) == (0, 10)


def test_at_analyzed_frame_moves_and_restores(four_atoms):
    u = four_atoms(n_frames=3)
    h = _host(u, np.zeros((2, 2)), frames=[0, 2])
    _ = u.trajectory[1]
    with h._at_analyzed_frame(1):
        assert u.trajectory.frame == 2
        assert np.all(u.atoms.positions == 2.0)
    assert u.trajectory.frame == 1
    with pytest.raises(RuntimeError):
        with h._at_analyzed_frame(0):
            raise RuntimeError
    assert u.trajectory.frame == 1


# ------------------------------------------------------------ small helpers


def test_rows_for():
    rows = ResidueOutputMixin._rows_for([5, 2, 9], [2, 2, 9, 5])
    assert rows.tolist() == [1, 1, 2, 0]


def test_atom_attr(make_universe):
    u = make_universe([" CA ", "N"])
    assert ResidueOutputMixin._atom_attr(u.atoms,
                                         "names").tolist() == ["CA", "N"]
    missing = ResidueOutputMixin._atom_attr(u.atoms, "chainIDs", "-")
    assert missing.tolist() == ["-", "-"] and missing.dtype == object


def test_identity_columns(four_atoms):
    h = _host(four_atoms(), [[1, 2]])
    names, cols = h._identity_columns(h._columns, prefix="res")
    assert names == [
        "res_chain", "res_resid", "res_resname", "res_atom_name",
        "res_atom_serial"
    ]
    assert [list(c) for c in cols[:4]
            ] == [["", ""], ["1", "2"], ["ALA", "GLY"], ["N", "C"]]
    names, cols = h._identity_columns(h._columns, atoms=False)
    assert names == ["chain", "resid", "resname"] and len(cols) == 3


def test_output_path(four_atoms, tmp_path):
    h = _host(four_atoms(), [[1, 2]])
    assert str(h._output_path(None, "x.csv")) == "x.csv"
    assert h._output_path(tmp_path / "y.csv", "x.csv") == tmp_path / "y.csv"
    h.outdir = str(tmp_path)
    assert h._output_path(None, "x.csv") == tmp_path / "x.csv"


def test_error_raises_requested_type(four_atoms):
    h = _host(four_atoms(), [[1, 2]])
    with pytest.raises(FileNotFoundError, match="boom"):
        h._error("boom", exc=FileNotFoundError)


@pytest.mark.parametrize(
    "dims, kept", [
        (None, False), ([1, 1, 1, 90, 90, 90], False),
        ([10, 20, 30, 90, 90, 90], True)
    ])
def test_strip_placeholder_cryst1(tmp_path, dims, kept):
    path = tmp_path / "x.pdb"
    path.write_text("CRYST1    1.000\nATOM      1\nEND\n", encoding="utf-8")
    ResidueOutputMixin._strip_placeholder_cryst1(path, dims)
    text = path.read_text(encoding="utf-8")
    assert ("CRYST1" in text) is kept
    assert "ATOM      1\nEND\n" in text


def test_write_csv(four_atoms, tmp_path, capsys):
    h = _host(four_atoms(), [[1, 2]], outdir=tmp_path)
    out = h._write_csv(
        None, "t.csv", ["a", "b"],
        [iter([[1, 2], [3, 4]]), ([5, 6] for _ in range(1))], "Test table")
    assert out == tmp_path / "t.csv"
    assert _read_csv(out) == [["a", "b"], ["1", "2"], ["3", "4"], ["5", "6"]]
    assert "(3 rows)" in capsys.readouterr().out


# ------------------------------------------------------------ B-factor PDBs


def test_write_bfactors(four_atoms, tmp_path):
    u = four_atoms(n_frames=2)
    h = _host(u, [[1, 2], [3, 4]], outdir=tmp_path)
    out = h.write_bfactors()  # last analyzed frame
    assert out == tmp_path / "b_factors.pdb"
    back = mda.Universe(str(out))
    np.testing.assert_allclose(back.atoms.tempfactors, [3, 3, 4, 0])
    np.testing.assert_allclose(back.atoms.positions, 1.0, atol=1e-3)  # frame 1
    np.testing.assert_array_equal(
        np.load(tmp_path / "b_factors.npy"), [[1, 2], [3, 4]])
    # no box: the placeholder CRYST1 record is removed (REMARK 285 mentions it)
    assert not any(ln.startswith("CRYST1") for ln in out.read_text(encoding="utf-8").splitlines())
    assert u.trajectory.frame == 0
    np.testing.assert_allclose(u.atoms.tempfactors, [3, 3, 4, 0])  # kept set


def test_write_bfactors_explicit_values_and_frame(four_atoms, tmp_path):
    h = _host(four_atoms(n_frames=2), [[1, 2], [3, 4]], outdir=tmp_path)
    out = h.write_bfactors(0, values=[[7, 8], [0, 0]], default_name="v.pdb")
    np.testing.assert_allclose(
        mda.Universe(str(out)).atoms.tempfactors, [7, 7, 8, 0])


def test_write_bfactors_warns_on_wide_values(four_atoms, tmp_path):
    h = _host(four_atoms(), [[1000, 1]], outdir=tmp_path)
    with pytest.warns(UserWarning, match="exceeds the PDB B-factor"):
        h.write_bfactors()


def test_write_statistics_pdb_restores_attributes(four_atoms, tmp_path):
    u = four_atoms(n_frames=3, tempfactors=[9] * 4, occupancies=[0.5] * 4)
    h = _host(u, [[0, 1], [0, 3], [2, 3]], outdir=tmp_path)
    out = h.write_statistics_pdb()
    assert out.name == "b_factors_stats.pdb"
    back = mda.Universe(str(out))
    np.testing.assert_allclose(back.atoms.tempfactors, [0, 0, 3, 0])  # mode
    np.testing.assert_allclose(back.atoms.occupancies, [2, 2, 2, 0])  # width
    np.testing.assert_allclose(u.atoms.tempfactors, 9)
    np.testing.assert_allclose(u.atoms.occupancies, 0.5)


# ------------------------------------------------------------ statistics


def test_residue_histograms_integer(four_atoms):
    h = _host(four_atoms(), [[0, np.nan], [0, 2], [1, 2], [3, np.nan]])
    centres, hist = h.residue_histograms()
    assert centres.tolist() == [0, 1, 2, 3]
    assert hist.tolist() == [[2, 1, 0, 1], [0, 0, 2, 0]]
    with pytest.raises(ValueError):
        hist[0, 0] = 5  # read-only
    with pytest.raises(ValueError):
        centres[0] = 5


def test_residue_statistics_integer(four_atoms):
    h = _host(four_atoms(), [[0, np.nan], [0, 2], [1, 2], [3, np.nan]])
    s = h.residue_statistics()
    np.testing.assert_array_equal(s["mode"], [0, 2])
    np.testing.assert_array_equal(s["lower"], [0, 2])
    np.testing.assert_array_equal(s["upper"], [3, 2])
    np.testing.assert_array_equal(s["width"], [3, 0])
    np.testing.assert_array_equal(s["n_frames"], [4, 2])
    assert h.residue_statistics(level=0.5)["upper"][0] == 1


def test_residue_statistics_all_nan_column(four_atoms):
    s = _host(four_atoms(), [[1, np.nan], [2, np.nan]]).residue_statistics()
    assert s["n_frames"].tolist() == [2, 0]
    assert all(np.isnan(s[k][1]) for k in ("mode", "lower", "upper", "width"))


def test_residue_statistics_with_bin_width(four_atoms):
    h = _host(four_atoms(), [[1.0, 0.0], [7.0, 0.0], [12.0, 0.0]], width=5.0)
    centres, _ = h.residue_histograms()
    np.testing.assert_allclose(centres, [2.5, 7.5, 12.5])
    s = h.residue_statistics()
    assert (s["mode"][0], s["lower"][0], s["upper"][0],
            s["width"][0]) == (2.5, 2.5, 12.5, 10.0)
    assert h._bin_labels(centres) == ["2.5", "7.5", "12.5"]
    assert _host(four_atoms(), [[0, 1]])._bin_labels(np.arange(2)) == ["0", "1"]


@pytest.mark.parametrize(
    "values, width, message", [
        ([[-1, 0]], None, "non-negative values"),
        ([[0.5, 0]], None, "need a bin width"),
        ([[-1.0, 0]], 5.0, "non-negative values"),
    ])
def test_statistics_reject_bad_values(four_atoms, values, width, message):
    with pytest.raises(ValueError, match=message):
        _host(four_atoms(), values, width=width).residue_histograms()


def test_stats_matrix_needs_2d(four_atoms):
    h = _host(four_atoms(), [[0, 1]])
    with pytest.raises(ValueError, match="2-D"):
        h.residue_histograms(values=[0, 1])


def test_statistics_csv_writers(four_atoms, tmp_path):
    h = _host(four_atoms(), [[0, 1], [0, 3], [2, 3]], outdir=tmp_path)
    hist = _read_csv(h.write_histograms_csv())
    assert hist[0] == ["chain", "resid", "resname", "0", "1", "2", "3"]
    assert hist[1] == ["", "1", "ALA", "2", "0", "1", "0"]
    assert hist[2] == ["", "2", "GLY", "0", "1", "0", "2"]

    stats = _read_csv(h.write_statistics_csv())
    assert stats[0] == [
        "chain", "resid", "resname", "mode", "lower", "upper", "width",
        "n_frames"
    ]
    assert [float(x) for x in stats[1][3:7]] == [0, 0, 2, 2]
    assert [float(x) for x in stats[2][3:7]] == [3, 1, 3, 2]
    assert stats[1][7] == stats[2][7] == "3"


# ------------------------------------------------------------ ranking / order


def _rank_host(four_atoms):
    u = four_atoms()
    return Host(u.atoms[[0, 2, 3]], [[1, 5, np.nan], [3, 5, np.nan]])


@pytest.mark.parametrize(
    "rank, kwargs, expected", [
        ("mean", {}, [1, 0, 2]), ("max", {}, [1, 0, 2]), ("std", {}, [0, 1, 2]),
        ("width", {}, [0, 1, 2]), ("mean", {
            "keep": [True, False]
        }, [1, 0, 2]),
    ])
def test_top_residues(four_atoms, rank, kwargs, expected):
    assert _rank_host(four_atoms).top_residues(3, rank,
                                               **kwargs).tolist() == expected


def test_top_residues_limits_and_rank(four_atoms):
    h = _rank_host(four_atoms)
    assert h.top_residues(1).tolist() == [1]
    with pytest.raises(ValueError, match="rank must be one of"):
        h.top_residues(rank="median")


def test_residue_order(make_universe):
    u = make_universe(["CA"] * 3, chainIDs=["B", "A", "A"], resids=[1, 90, 52])
    h = Host(u.atoms, np.zeros((1, 3)))
    assert h._residue_order([0, 1, 2]).tolist() == [2, 1, 0]
    u2 = make_universe(
        ["CA"] * 2, chainIDs=["A", "A"], resids=[52, 52], icodes=["B", "A"])
    assert Host(u2.atoms, np.zeros(
        (1, 2)))._residue_order([0, 1]).tolist() == [1, 0]


def test_reduce_columns():
    m = np.array([[1, np.nan], [np.nan, np.nan], [2, 4]])
    s = ResidueOutputMixin._reduce_columns(m, "sum")
    np.testing.assert_array_equal(s, [1, np.nan, 6])
    np.testing.assert_array_equal(
        ResidueOutputMixin._reduce_columns(m, "mean"), [1, np.nan, 3])


# ------------------------------------------------------------ time axes


@pytest.mark.parametrize(
    "paths, expected", [
        (["a/x.xtc", "b/y.xtc"], (["x.xtc", "y.xtc"], False)),
        (["a/md.xtc", "b/md.xtc"], (["run_1", "run_2"], True)),
        (["x.xtc", None], (["run_1", "run_2"], True)),
    ])
def test_part_labels(paths, expected):
    assert plots._part_labels(paths) == expected


@pytest.mark.parametrize(
    "span, label, factor",
    [(2e6, "µs", 1e-6), (5000, "ns", 1e-3), (10, "ps", 1.0), (0.5, "ps", 1.0)])
def test_time_unit(span, label, factor):
    f, lab = plots._time_unit(span)
    assert lab == label and f == pytest.approx(factor)


@pytest.mark.parametrize(
    "values, default, expected",
    [([np.nan, 2.0, np.inf], 0.0, 2.0), ([], 0.0, 0.0), ([np.nan], 1.0, 1.0)])
def test_finite_max(values, default, expected):
    assert plots._finite_max(values, default) == expected


@pytest.mark.parametrize(
    "reader, expected", [
        (NS(units={"time": "ps"}), True), (NS(units={"time": None}), False),
        (NS(units=None), False), (NS(), False)
    ])
def test_reader_has_time(reader, expected):
    assert plots._reader_has_time(reader) is expected


def _two_parts(raw_t0, duplicates=()):
    return {
        "starts": np.array([0, 3]),
        "lengths": np.array([3, 3]),
        "dt": np.ones(2),
        "chain_t0": np.array([0.0, 3.0]),
        "raw_t0": np.asarray(raw_t0, float),
        "duplicates": set(duplicates)
    }


@pytest.mark.parametrize(
    "raw_t0, dups, expected", [
        ([0, 0], (), [0, 1, 2, 3, 4, 5]),  # clocks restart: end to end
        ([0, 0], (1, ), [0, 1, 2, 2, 3, 4]),  # duplicate first frame: no gap
        ([0, 3], (), [0, 1, 2, 3, 4, 5]),  # continuation run: clocks kept
    ])
def test_concatenated_times(raw_t0, dups, expected):
    t = np.arange(6.0)
    seg = np.array([0, 0, 0, 1, 1, 1])
    out = ResidueOutputMixin._concatenated_times(
        t, seg, np.ones(6, bool), _two_parts(raw_t0, dups))
    np.testing.assert_allclose(out, expected)


def test_plot_axis_single_trajectory_without_time(four_atoms):
    h = _host(four_atoms(n_frames=3), np.zeros((2, 2)), frames=[0, 2])
    axis = h._plot_axis()
    np.testing.assert_array_equal(axis.x, [0.0, 2.0])
    assert axis.label == "trajectory frame"
    assert axis.seg.tolist() == [0, 0] and axis.keep.all()


def test_plot_axis_rejects_unknown_mode(four_atoms):
    with pytest.raises(ValueError, match="'concatenated' or 'separate'"):
        _host(four_atoms(), [[0, 0]])._plot_axis("joined")


def test_time_values_none_without_times(four_atoms):
    h = _host(four_atoms(n_frames=3), np.zeros((3, 2)))
    assert h._time_values() is None
    h.times = [0.0, 1.0]  # wrong length  # pylint: disable=attribute-defined-outside-init
    assert h._time_values() is None


def test_plot_x(four_atoms):
    h = _host(four_atoms(n_frames=3), np.zeros((2, 2)), frames=[0, 2])
    for mode in ("auto", "frame"):
        x, label = h._plot_x(mode)
        assert list(x) == [0, 2] and label == "trajectory frame"
    with pytest.raises(ValueError, match="no time information"):
        h._plot_x("time")
    with pytest.raises(ValueError, match="x must be"):
        h._plot_x("bogus")


# ------------------------------------------------------------ histogram helpers


def test_hist_edges_discrete():
    """Fails while hist_edges has no body (returns None)."""
    edges = plots.hist_edges(np.array([0, 1, 1, 4]))
    assert edges is not None, "hist_edges returns None"
    edges = np.asarray(edges, dtype=float)
    assert edges[0] <= 0 and edges[-1] >= 4
    np.testing.assert_allclose(np.diff(edges), 1.0)


def test_hist_edges_keep_statistics_bins():
    """Edges are width / k (k whole), aligned to the statistics bins."""
    edges = plots.hist_edges(np.linspace(0, 100, 50), width=5.0)
    assert edges is not None, "hist_edges returns None"
    edges = np.asarray(edges, dtype=float)
    step = np.diff(edges)
    np.testing.assert_allclose(step, step[0])
    k = 5.0 / step[0]
    assert k == pytest.approx(round(k)) and round(k) >= 1
    np.testing.assert_allclose(
        edges / step[0], np.round(edges / step[0]), atol=1e-9)
    assert 10 <= len(edges) - 1 <= 60
    assert edges[0] <= 0 and edges[-1] >= 100


class FakeAx:

    def __init__(self):
        self.calls = []

    def hist(self, *args, **kwargs):
        self.calls.append((args, kwargs))


def test_stacked_histogram():
    hax = FakeAx()
    plots.stacked_histogram(hax, [[np.nan], [np.nan]], ["r", "b"], 5)
    assert not hax.calls
    plots.stacked_histogram(hax, [[1, np.nan], [2]], ["r", "b"], 5)
    (data, ), kw = hax.calls[0]
    assert kw["stacked"] is True and kw["color"] == ["r", "b"]
    assert [list(d) for d in data] == [[1.0], [2.0]]
    plots.stacked_histogram(hax, [[3]], ["g"], 5)
    assert hax.calls[1][1]["color"] == "g"


def test_marginal_histogram():
    hax = FakeAx()
    plots.marginal_histogram(hax, [[1, 2]], ["r"], 5)
    assert hax.calls[0][1]["histtype"] == "stepfilled"
    hax = FakeAx()
    plots.marginal_histogram(
        hax, [[1], [np.nan], [2]], ["r", "g", "b"], 5,
        linestyles=["-", "--", ":"])
    assert [kw["color"]
            for _, kw in hax.calls] == ["r", "b"]  # empty set skipped
    assert {kw["histtype"] for _, kw in hax.calls} == {"step"}


# ------------------------------------------------------------ plots


@pytest.fixture
def plt():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    from matplotlib import pyplot  # pylint: disable=import-outside-toplevel
    yield pyplot
    pyplot.close("all")


@pytest.fixture
def plot_host(four_atoms, tmp_path):
    return _host(
        four_atoms(n_frames=3), [[1, 2], [3, 1], [2, 4]], outdir=tmp_path)


def test_part_colors_cycle(plt):  # pylint: disable=unused-argument,redefined-outer-name
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = plots.part_colors(len(cycle) + 1)
    assert colors[:len(cycle)] == cycle and colors[-1] == cycle[0]


def test_plot_timeseries(plt, plot_host, tmp_path):  # pylint: disable=unused-argument,redefined-outer-name
    out = plot_host.plot_timeseries()
    assert out == tmp_path / "residue_timeseries.png"
    assert out.stat().st_size > 0
    out = plot_host.plot_timeseries(
        [0, 1], output=tmp_path / "r.png", reduce="mean")
    assert out.is_file()


@pytest.mark.parametrize(
    "kwargs, message", [
        ({
            "reduce": "median"
        }, "reduce must be"), ({
            "residues": []
        }, "give 1 to 8 residues"), ({
            "residues": [5]
        }, "out of range"), ({
            "values": [1, 2, 3]
        }, "values must be"),
        ({
            "values": np.zeros((2, 2))
        }, "2 rows of values for 3 frames"),
    ])
def test_plot_timeseries_rejects(plt, plot_host, kwargs, message):  # pylint: disable=unused-argument,redefined-outer-name
    with pytest.raises(ValueError, match=message):
        plot_host.plot_timeseries(**kwargs)


def test_plot_top_residues(plt, plot_host, tmp_path):  # pylint: disable=unused-argument,redefined-outer-name
    out = plot_host.plot_top_residues(n=2)
    assert out == tmp_path / "top_residues.png"
    assert out.stat().st_size > 0


@pytest.mark.parametrize(
    "kwargs, message", [
        ({
            "n": 0
        }, "n must be 1 to 9"), ({
            "n": 10
        }, "n must be 1 to 9"),
        ({
            "values": np.zeros((2, 2))
        }, "values must be \\(3, n_columns\\)"),
        ({
            "rank": "median"
        }, "rank must be one of"),
    ])
def test_plot_top_residues_rejects(plt, plot_host, kwargs, message):  # pylint: disable=unused-argument,redefined-outer-name
    with pytest.raises(ValueError, match=message):
        plot_host.plot_top_residues(**kwargs)


# ------------------------------------------------------------ viewer scripts


@pytest.fixture
def ca_host(universe, tmp_path):
    ca = universe.select_atoms("protein and name CA")[:3]
    return Host(ca, [[1.0, 2.0, 3.0]], frames=[0], outdir=tmp_path)


def test_write_vmd_user_script(ca_host, tmp_path):  # pylint: disable=redefined-outer-name
    out = ca_host.write_vmd_user_script()
    assert out == tmp_path / "load_user_attributes.vmd"
    assert "$sel set user" in out.read_text(encoding="utf-8")
    assert not (tmp_path / "load_user_attributes_structure.pdb").exists()


def test_write_vmd_user_script_broadcasts_1d_values(ca_host):  # pylint: disable=redefined-outer-name
    text = ca_host.write_vmd_user_script(values=[4, 5, 6]).read_text(encoding="utf-8")
    assert text.count("$sel set user") == 1


def test_write_vmd_user_script_shape_errors(ca_host):  # pylint: disable=redefined-outer-name
    with pytest.raises(ValueError, match="expected \\(n_frames, 3\\)"):
        ca_host.write_vmd_user_script(values=np.zeros((1, 2)))
    ca_host._values = np.zeros((1, 2))  # hook values do not match the columns
    with pytest.raises(RuntimeError, match="expected \\(n_frames, 3\\)"):
        ca_host.write_vmd_user_script()


def test_write_chimerax_statistics_plan(ca_host, tmp_path):  # pylint: disable=redefined-outer-name
    with pytest.warns(UserWarning, match="all interval widths are 0"):
        out = ca_host.write_chimerax_script()
    assert out == tmp_path / "residue_stats.cxc"
    assert (tmp_path / "b_factors_stats.pdb").is_file()  # written first
    text = out.read_text(encoding="utf-8")
    assert "color byattribute bfactor" in text and "range 0," in text
    assert "cartoon byattribute occupancy" in text
    assert "trajectory statistics" in text


def test_write_chimerax_attribute_plan(ca_host, tmp_path):  # pylint: disable=redefined-outer-name
    out = ca_host.write_chimerax_script(values=[5.0, 6.0, 7.0])
    attr = tmp_path / "residue_stats.defattr"
    assert attr.read_text(encoding="utf-8").startswith("attribute: value\n")
    text = out.read_text(encoding="utf-8")
    assert "residue_stats.defattr" in text
    assert "color byattribute value" in text
    assert not (tmp_path / "b_factors_stats.pdb").exists()


def test_write_chimerax_missing_structure(ca_host, tmp_path):  # pylint: disable=redefined-outer-name
    with pytest.raises(FileNotFoundError, match="structure not found"):
        ca_host.write_chimerax_script(structure=tmp_path / "missing.pdb")
