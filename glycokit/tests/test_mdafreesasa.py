"""Tests of glycokit.sasa.analysis (FreesasaAnalysis); the CLI is in test_sasa.py."""
# pylint: disable=no-member  # fixtures are inferred as dict; the attributes exist
import csv
import pickle
import types

import MDAnalysis as mda
import numpy as np
import pytest
from MDAnalysis.analysis.base import Results

from glycokit.sasa import analysis as mfs
from glycokit import progress
from glycokit.progress import progress_backend_class
from glycokit.sasa.analysis import FreesasaAnalysis
from glycokit.utils import heavy_atoms

NS = types.SimpleNamespace


def _bare(**attrs):
    """FreesasaAnalysis without __init__ (no FreeSASA setup)."""
    obj = object.__new__(FreesasaAnalysis)
    obj.__dict__.update(attrs)
    return obj


def _area(num, resname, total):
    return NS(residueNumber=num, residueType=resname, total=total)


class FakeResult:
    """Stand-in for freesasa.Result."""

    def __init__(self, residues=None, atom_areas=(), total=0.0, n_atoms=None):
        self._residues = residues or {}
        self._atoms = list(atom_areas)
        self._total = total
        self._n = len(self._atoms) if n_atoms is None else n_atoms

    def residueAreas(self):
        return self._residues

    def nAtoms(self):
        return self._n

    def atomArea(self, i):
        return self._atoms[i]

    def totalArea(self):
        return self._total


def _small_traj(small_universe, n=6):
    """In-memory copy of small_universe with n slightly perturbed frames."""
    rng = np.random.default_rng(0)
    xyz = small_universe.atoms.positions
    return mda.Merge(small_universe.atoms).load_new(
        np.stack([xyz + rng.normal(0, 0.2, xyz.shape) for _ in range(n)]),
        order="fac")


# ------------------------------------------------------------ module helpers


@pytest.mark.parametrize(
    "name, expected",
    [("ALA", "ALA"), (" nag ", "NAG"), ("HSDX", "HSD"), ("bglc", "BGL")])
def test_freesasa_resname(name, expected):
    assert mfs._freesasa_resname(name) == expected


def test_optional_attr(make_universe):
    u = make_universe(["N", "CA"], resids=[4, 5])
    assert mfs._optional_attr(u.atoms, "resids", 0) == [4, 5]
    assert mfs._optional_attr(u.atoms, "icodes", "") == ["", ""]


def test_chain_labels_use_pdb_chain_map(make_universe):
    u = make_universe(["N", "N", "N"], chainIDs=["PROA", "PROB", ""])
    assert mfs._chain_labels(u.atoms) == ["A", "B", " "]
    assert mfs._chain_labels(
        u.atoms[1:2]) == ["B"]  # map built over the Universe


def test_chain_labels_without_chain_ids(make_universe):
    assert mfs._chain_labels(make_universe(["N", "CA"]).atoms) == [" ", " "]


def test_vdw_table_is_upper_case():
    assert all(k == k.upper() for k in mfs._VDW_RADII)


def test_progress_backend_uses_parallel_map(monkeypatch):
    calls = {}

    def fake_map(func, items, **kwargs):
        calls.update(kwargs, items=list(items))
        return ["done"]

    monkeypatch.setattr(progress, "parallel_map", fake_map)
    backend = progress_backend_class()(2, desc="d", verbose=True)
    assert not backend._get_warnings()
    assert backend.apply(len, [1, 2]) == ["done"]
    assert calls == {
        "n_workers": 2,
        "desc": "d",
        "unit": "part",
        "verbose": True,
        "items": [1, 2]
    }


# ------------------------------------------------------------ bare methods


def test_sum_areas_per_residue():
    obj = _bare(
        ag=NS(n_atoms=4), _resindex_inverse=np.array([0, 0, 1, 1]),
        _unique_resindices=np.array([3, 7]))
    np.testing.assert_allclose(obj.sum_areas_per_residue([1, 2, 3, 4]), [3, 7])
    with pytest.raises(ValueError, match="3 entries but atomgroup has 4"):
        obj.sum_areas_per_residue([1, 2, 3])


@pytest.mark.parametrize(
    "kwargs, expected", [
        ({}, 10), ({
            "step": 2
        }, 5), ({
            "start": 2,
            "stop": 8,
            "step": 3
        }, 2), ({
            "stop": 100
        }, 10), ({
            "start": -3
        }, 3), ({
            "frames": [1, 2, 3]
        }, 3), ({
            "frames": []
        }, 0), ({
            "frames": [True, False, True]
        }, 2),
    ])
def test_n_selected_frames(kwargs, expected):
    obj = _bare(ag=NS(universe=NS(trajectory=NS(n_frames=10))))
    assert obj.n_selected_frames(**kwargs) == expected


def test_n_selected_frames_step_zero():
    obj = _bare(ag=NS(universe=NS(trajectory=NS(n_frames=10))))
    with pytest.raises(ValueError, match="step cannot be 0"):
        obj.n_selected_frames(step=0)


def test_freesasa_residue_key():
    key = FreesasaAnalysis._freesasa_residue_key(
        " A", _area(" 52A", "nag", 1.0))
    assert key == ("A", "52A", "NAG")


def test_ordered_residue_areas_maps_by_key():
    obj = _bare(
        _residue_keys=[("B", "1", "NAG"), ("A", "2", "GLY"), ("A", "1", "ALA")])
    result = FakeResult(
        {
            "A": {
                "1": _area("1", "ALA", 10.0),
                "2": _area("2", "GLY", 20.0)
            },
            "B": {
                "1": _area("1", "NAG", 30.0)
            },
        })
    np.testing.assert_allclose(obj._ordered_residue_areas(result), [30, 20, 10])


def test_ordered_residue_areas_errors():
    obj = _bare(_residue_keys=[("A", "1", "ALA"), ("A", "2", "GLY")])
    dup = FakeResult(
        {
            "A": {
                "1": _area("1", "ALA", 1.0)
            },
            "A ": {
                "1": _area("1", "ALA", 1.0)
            }
        })
    with pytest.raises(ValueError, match="Duplicate FreeSASA residue key"):
        obj._ordered_residue_areas(dup)
    missing = FakeResult({"A": {"1": _area("1", "ALA", 1.0)}})
    with pytest.raises(ValueError, match="did not return areas"):
        obj._ordered_residue_areas(missing)


KEYS = [("A", "1", "ALA"), ("A", "2", "GLY")]
GOOD = {"A": {"1": _area("1", "ALA", 1.0), "2": _area("2", "GLY", 2.0)}}


def _shape_obj(result, keys=tuple(KEYS), n_atoms=3):
    obj = _bare(_residue_keys=list(keys), ag=NS(n_atoms=n_atoms))
    obj._compute_freesasa_result = lambda: result
    return obj


def test_check_residue_shapes_duplicate_keys_skip_calculation():
    obj = _shape_obj(None, keys=[KEYS[0], KEYS[0]])  # calc would crash on None
    valid, msg = obj._check_residue_shapes()
    assert not valid and "share a FreeSASA key" in msg


@pytest.mark.parametrize(
    "result, message", [
        (FakeResult(GOOD, n_atoms=2), "FreeSASA added 2 of 3 atoms"),
        (
            FakeResult({"A": {
                "1": _area("1", "ALA", 1.0)
            }}, n_atoms=3), "missing [('A', '2', 'GLY')]"),
        (
            FakeResult(
                {
                    **GOOD, "A ": {
                        "1": _area("1", "ALA", 1.0)
                    }
                }, n_atoms=3), "do not match"),  # same key set, one extra entry
    ])
def test_check_residue_shapes_failures(result, message):
    valid, msg = _shape_obj(result)._check_residue_shapes()
    assert not valid and message in msg


def test_check_residue_shapes_valid():
    assert _shape_obj(FakeResult(
        GOOD, n_atoms=3))._check_residue_shapes() == (True, "")


def _frame_obj(valid, keep, result, n_res=2):
    obj = _bare(
        ag=NS(n_atoms=4), structure_valid=valid, keep_atom_areas=keep,
        _unique_resindices=np.arange(n_res),
        _resindex_inverse=np.array([0, 0, 1, 1]), _residue_keys=list(KEYS),
        _frame_index=0, results=NS(
            residue_areas=np.zeros((1, n_res)), total_area=np.zeros(1),
            atom_areas=np.zeros((1, 4))))
    obj._compute_freesasa_result = lambda: result
    obj._calc_from_coords = lambda: result
    return obj


def test_single_frame_valid_structure():
    obj = _frame_obj(True, False, FakeResult(GOOD, total=3.0, n_atoms=4))
    obj._single_frame()
    np.testing.assert_allclose(obj.results.residue_areas[0], [1, 2])
    assert obj.results.total_area[0] == 3.0
    assert not obj.results.atom_areas.any()  # not read when not kept


def test_single_frame_coordinate_fallback():
    obj = _frame_obj(
        False, True, FakeResult(atom_areas=[1, 2, 3, 4], total=10.0))
    obj._single_frame()
    np.testing.assert_allclose(obj.results.residue_areas[0], [3, 7])
    np.testing.assert_allclose(obj.results.atom_areas[0], [1, 2, 3, 4])
    assert obj.results.total_area[0] == 10.0


def test_single_frame_wrong_atom_count():
    obj = _frame_obj(True, True, FakeResult(GOOD, atom_areas=[1, 2, 3]))
    with pytest.raises(ValueError, match="unexpected number of atom areas"):
        obj._single_frame()


def test_single_frame_wrong_residue_count():
    obj = _frame_obj(True, False, FakeResult(GOOD, n_atoms=4), n_res=3)
    with pytest.raises(ValueError, match="Unexpected number of residue areas"):
        obj._single_frame()


def test_make_params_clamps_threads():
    obj = _bare(probe_radius=1.2, n_threads=4)
    with pytest.warns(UserWarning, match="n_threads=4 ignored"):
        params = obj._make_params()
    assert obj.n_threads == 1 and params.nThreads() == 1
    assert params.probeRadius() == pytest.approx(1.2)


@pytest.mark.parametrize("keep", [False, True])
def test_aggregator_merges_frames(keep):
    agg = _bare(keep_atom_areas=keep)._get_aggregator()
    parts = []
    for n in (1, 2):
        r = Results(residue_areas=np.ones((n, 2)), total_area=np.ones(n))
        if keep:
            r.atom_areas = np.ones((n, 5))
        parts.append(r)
    merged = agg.merge(parts)
    assert merged.residue_areas.shape == (3, 2)
    assert merged.total_area.shape == (3, )
    if keep:
        assert merged.atom_areas.shape == (3, 5)


@pytest.mark.parametrize(
    "n_workers, n_parts, frames, workers, parts", [
        (4, None, None, 4, 10),  # 4 * 4 parts, capped at 10 frames
        (2, None, None, 2, 8),
        (4, 2, None, 4, 4),  # at least one part per worker
        (4, None, [0, 1], 2, 2),  # no more workers than frames
        (4, None, [0], None, None),  # one frame: serial
        (1, None, None, None, None),
    ])
def test_run_parallel_dispatch(n_workers, n_parts, frames, workers, parts):
    obj = _bare(ag=NS(universe=NS(trajectory=NS(n_frames=10))))
    obj.run = lambda **kw: kw
    kw = obj.run_parallel(n_workers, n_parts=n_parts, frames=frames)
    assert kw["frames"] == frames
    if workers is None:
        assert "backend" not in kw and "progressbar_kwargs" in kw
    else:
        assert kw["backend"].n_workers == workers
        assert kw["n_parts"] == parts and kw["unsupported_backend"] is True
        assert kw["backend"]._desc == "Running FreeSASA Analysis"


# ------------------------------------------------------------ radii


class FakeClassifier:

    def radius(self, resname, name):
        return {"CA": 1.87, "ZERO": 0.0}.get(name, -1.0)


def _radii_obj(u):
    return _bare(
        ag=u.atoms, _atom_names=list(u.atoms.names),
        _atom_resnames=[mfs._freesasa_resname(r) for r in u.atoms.resnames])


def test_executable_radii_sources(monkeypatch, make_universe):
    monkeypatch.setattr(mfs.freesasa, "Classifier", FakeClassifier)
    u = make_universe(
        ["CA", "C1", "NA"], resnames=["ALA", "NAG", "SOD"],
        elements=["C", "C", "Na"])
    radii, n_guessed, n_vdw = _radii_obj(u)._executable_radii()
    np.testing.assert_allclose(radii, [1.87, 1.70, mfs._VDW_RADII["NA"]])
    assert (n_guessed, n_vdw) == (1, 1)


@pytest.mark.parametrize("name, element", [("X1", "Xx"), ("ZERO", "C")])
def test_executable_radii_rejects_missing_or_zero(
        monkeypatch, make_universe, name, element):
    monkeypatch.setattr(mfs.freesasa, "Classifier", FakeClassifier)
    u = make_universe(
        ["CA", name], resnames=["ALA", "UNK"], elements=["C", element])
    with pytest.raises(RuntimeError,
                       match=f"no valid radius for 1 atom.*UNK:{name}"):
        _radii_obj(u)._executable_radii()


def test_atom_elements_guesses_blank(make_universe):
    u = make_universe(["N", "OG1", "SG"], elements=["", "", "S"])
    assert list(_bare(ag=u.atoms)._atom_elements()) == ["N", "O", "S"]
    plain = make_universe(["N", "C1"])
    assert list(_bare(ag=plain.atoms)._atom_elements()) == ["N", "C"]


# ------------------------------------------------------------ real calculations


@pytest.fixture
def protein(universe):
    ag = heavy_atoms(universe.select_atoms("protein"))
    assert len(ag)
    return ag


@pytest.mark.parametrize("width", [0, -1, float("nan")])
def test_stats_bin_width_must_be_positive(small_universe, width):
    with pytest.raises(ValueError, match="stats_bin_width must be positive"):
        FreesasaAnalysis(
            heavy_atoms(small_universe.atoms), 1.4, stats_bin_width=width)


def test_supported_backends():
    assert FreesasaAnalysis.get_supported_backends() == (
        "serial", "multiprocessing", "dask")


def test_init_sets_up_structure(protein):
    fsa = FreesasaAnalysis(protein, 1.4)
    assert fsa.radii_source == (
        "classifier" if fsa.structure_valid else "executable")
    assert (fsa.structure_message == "") is bool(fsa.structure_valid)
    assert np.all(fsa._fixed_radii > 0)
    np.testing.assert_array_equal(
        fsa._residue_column_atoms().resindices, np.unique(protein.resindices))


def test_init_threads(protein, recwarn):
    assert FreesasaAnalysis(protein, 1.4, n_threads=-1).n_threads == 1
    assert not [w for w in recwarn if "n_threads" in str(w.message)]


def test_threads_clamped_once(small_universe, recwarn):
    ag = heavy_atoms(small_universe.atoms)
    with pytest.warns(UserWarning, match="single-threaded"):
        fsa = FreesasaAnalysis(ag, 1.4, n_threads=8)
    assert fsa.n_threads == 1
    recwarn.clear()
    clone = pickle.loads(pickle.dumps(fsa))  # what a worker does
    assert clone.n_threads == 1
    assert not [w for w in recwarn if "n_threads" in str(w.message)]


def test_pickling_drops_and_rebuilds_params(small_universe):
    fsa = FreesasaAnalysis(heavy_atoms(small_universe.atoms), 1.2)
    assert "params" not in fsa.__getstate__()
    clone = pickle.loads(pickle.dumps(fsa))
    assert clone.params is not None
    assert clone.params.probeRadius() == pytest.approx(1.2)
    assert clone.structure_valid == fsa.structure_valid


def test_residue_columns_follow_ascending_resindex(small_universe):
    fsa = FreesasaAnalysis(heavy_atoms(small_universe.atoms), 1.4).run()
    cols = fsa._residue_column_atoms()  # pylint: disable=protected-access
    assert cols.resindices.tolist() == sorted(set(cols.resindices.tolist()))
    assert fsa.results.residue_areas.shape[1] == len(cols)


def test_run_shapes_and_sums(protein):
    fsa = FreesasaAnalysis(protein, 1.4, keep_atom_areas=True).run(frames=[0])
    assert fsa.results.residue_areas.shape == (1, len(protein.residues))
    assert fsa.results.atom_areas.shape == (1, protein.n_atoms)
    assert np.all(fsa.results.residue_areas >= 0)
    assert fsa.results.total_area[0] == pytest.approx(
        fsa.results.residue_areas[0].sum(), rel=1e-6)
    np.testing.assert_allclose(
        fsa.sum_areas_per_residue(fsa.results.atom_areas[0]),
        fsa.results.residue_areas[0], rtol=1e-6, atol=1e-6)


def test_coordinate_fallback_matches_structure_path(protein):
    valid = FreesasaAnalysis(protein, 1.4)
    if not valid.structure_valid:
        pytest.skip(f"structure check failed: {valid.structure_message}")
    fallback = FreesasaAnalysis(protein, 1.4)
    fallback.structure_valid = False
    valid.run(frames=[0])
    fallback.run(frames=[0])
    np.testing.assert_allclose(
        fallback.results.residue_areas, valid.results.residue_areas, rtol=1e-6,
        atol=1e-6)


def test_parallel_matches_serial(small_universe):
    ag = heavy_atoms(_small_traj(small_universe).atoms)
    ser = FreesasaAnalysis(ag, 1.4, keep_atom_areas=True).run()
    par = FreesasaAnalysis(ag, 1.4,
                           keep_atom_areas=True).run_parallel(2, n_parts=3)
    for key in ("residue_areas", "total_area", "atom_areas"):
        np.testing.assert_array_equal(ser.results[key], par.results[key])
    np.testing.assert_array_equal(ser.frames, par.frames)


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def test_csv_writers(protein, tmp_path):
    fsa = FreesasaAnalysis(protein, 1.4, outdir=tmp_path).run(frames=[0])
    frame = _read_csv(fsa.write_frame_sasa_csv(output=tmp_path / "f.csv"))
    assert frame[0] == [
        "analyzed_frame", "trajectory_frame", "time", "run_index",
        "frame_in_run", "total_sasa", "mean_residue_sasa",
        "max_residue_sasa", "n_exposed_residues", "exposed_fraction",
        "n_buried_residues", "polar_sasa", "apolar_sasa"]
    assert frame[1][:2] == ["0", "0"] and len(frame) == 2
    row = dict(zip(frame[0], frame[1]))
    assert float(row["time"]) == pytest.approx(
        fsa.results.frame_times[0], rel=1e-5, abs=1e-9)
    assert float(row["total_sasa"]) == pytest.approx(
        fsa.results.total_area[0], rel=1e-5)
    areas = fsa.results.residue_areas[0]
    assert float(row["max_residue_sasa"]) == pytest.approx(
        areas.max(), rel=1e-5)
    assert int(row["n_exposed_residues"]) == int(
        np.count_nonzero(areas >= fsa.area_cutoff))
    assert float(row["exposed_fraction"]) == pytest.approx(
        int(row["n_exposed_residues"]) / len(areas), rel=1e-5)
    assert float(row["polar_sasa"]) + float(row["apolar_sasa"]) == (
        pytest.approx(float(row["total_sasa"]), rel=1e-5))

    res = _read_csv(fsa.write_residue_sasa_csv(output=tmp_path / "r.csv"))
    assert res[0][:2] == ["analyzed_frame", "trajectory_frame"]
    assert res[0][-1] == "sasa"
    assert len(res) - 1 == len(protein.residues)
    np.testing.assert_allclose(
        [float(r[-1]) for r in res[1:]], fsa.results.residue_areas[0],
        rtol=1e-5, atol=1e-6)


def test_frame_sasa_loads_with_numpy(protein, tmp_path):
    """frame_sasa.csv is all numeric: np.loadtxt reads it after the header."""
    fsa = FreesasaAnalysis(protein, 1.4, outdir=tmp_path).run(frames=[0])
    path = fsa.write_frame_sasa_csv(output=tmp_path / "f.csv")
    table = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    assert table.shape == (1, 13)
    assert table[0, 5] == pytest.approx(fsa.results.total_area[0], rel=1e-5)


def test_area_cutoff_must_be_positive(protein):
    with pytest.raises(ValueError, match="area_cutoff"):
        FreesasaAnalysis(protein, 1.4, area_cutoff=0)
