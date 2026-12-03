"""Tests of glycokit.viewers.scripts (VMD and ChimeraX scripts)."""

import os
import types
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pytest

from glycokit.viewers import scripts as vs

NS = types.SimpleNamespace

# ------------------------------------------------------------ helpers


def test_resolve_structure(tmp_path):
    real = tmp_path / "t.pdb"
    real.touch()
    expected = os.path.abspath(real)
    assert vs.resolve_structure(NS(top=str(real))) == expected
    assert vs.resolve_structure(
        NS(top="missing.pdb"), NS(filename=real)) == expected
    assert vs.resolve_structure(NS(top=None), NS(filename=123)) is None
    assert vs.resolve_structure() is None


@pytest.mark.parametrize(
    "name, ok", [
        ("a.PDB", True), ("a.psf", True), ("a.prmtop", True), ("a.tpr", False),
        ("a", False),
    ])
def test_vmd_readable(name, ok):
    assert vs.vmd_readable(name) is ok


def test_structure_names():
    assert vs.vmd_structure_name("load_user_attributes.vmd") == \
        "load_user_attributes_structure.pdb"
    assert vs.needs_vmd_structure(NS(filename=None))
    assert vs.needs_vmd_structure(NS(filename="x.tpr"))
    assert not vs.needs_vmd_structure(NS(filename="x.psf"))


@pytest.mark.parametrize(
    "text, quoted", [
        ("abc", "{abc}"), ("a b", "{a b}"), ("$x[1]", "{$x[1]}"),
        ("a{b$c", '"a{b\\$c"'), ('q"}', '"q\\"}"'), ("C:\\", '"C:\\\\"'),
    ])
def test_tcl_quote(text, quoted):
    assert vs.tcl_quote(text) == quoted


def test_index_ranges():
    assert vs.index_ranges([*range(10), 15, 20, 21, 22]) == "0 to 9 15 20 to 22"
    assert vs.index_ranges([3, 1, 2, 2]) == "1 to 3"
    with pytest.raises(ValueError, match="no atoms"):
        vs.index_ranges([])


def test_residue_atom_rows(make_universe):
    u = make_universe(list("ABCDEF"), resindex=[0, 0, 0, 1, 1, 1])
    atoms, cols = vs.residue_atom_rows(u.atoms[[4, 1]])
    assert list(atoms.indices) == list(range(6))
    assert list(cols) == [1, 1, 1, 0, 0, 0]
    with pytest.raises(ValueError, match="two value columns"):
        vs.residue_atom_rows(u.atoms[[0, 1]])


def test_topology_file(tmp_path):
    with pytest.raises(ValueError, match="could not determine"):
        vs.topology_file(NS(filename=None))
    with pytest.raises(FileNotFoundError):
        vs.topology_file(NS(filename=str(tmp_path / "missing.pdb")))
    real = tmp_path / "t.pdb"
    real.touch()
    assert vs.topology_file(NS(filename=str(real))) == real.resolve()


def test_trajectory_files(tmp_path):
    a, b = tmp_path / "a.xtc", tmp_path / "b.xtc"
    a.touch()
    b.touch()
    chain = NS(trajectory=NS(filenames=[str(a), str(b)]))
    assert vs.trajectory_files(chain) == [a.resolve(), b.resolve()]
    assert vs.trajectory_files(
        NS(trajectory=NS(filename=str(a)))) == [a.resolve()]
    with pytest.raises(ValueError, match="trajectory filename"):
        vs.trajectory_files(NS(trajectory=NS(filename=None)))
    with pytest.raises(FileNotFoundError):
        vs.trajectory_files(NS(trajectory=NS(filename=str(tmp_path / "c.xtc"))))


@pytest.mark.parametrize(
    "row, text", [
        (np.array([1, 2, 3]), "1 2 3"), (np.array([True, False]), "1 0"),
        (np.array([1.5, np.nan, np.inf, 1e-7]), "1.5 -1 -1 1e-07"),
    ])
def test_tcl_numbers(row, text):
    assert vs._tcl_numbers(row, -1.0) == text


# ------------------------------------------------------------ VMD


def test_vmd_any_values(universe, tmp_path):
    ca = universe.select_atoms("protein and name CA")[:5]
    atoms, cols = vs.residue_atom_rows(ca)
    vals = np.arange(5, dtype=float)[None] / 2  # 0 .. 2
    text = vs.write_vmd_user_script(
        tmp_path / "x.vmd", atoms, vals, [0],
        columns=cols).read_text(encoding="utf-8")
    set_line = next(
        l for l in text.splitlines() if l.startswith("$sel set user"))
    assert len(set_line.split("{")[1].rstrip("}").split()) == len(atoms)
    assert "mol scaleminmax $molid 0 0 2\n" in text
    assert "$sel frame 0" in text


def test_write_vmd_user_script_basic(universe, tmp_path):
    text = vs.write_vmd_user_script(
        tmp_path / "u.vmd", universe.atoms[:3], [[1, 2, 3]], [0]).read_text(encoding="utf-8")
    topo = Path(universe.filename).resolve().as_posix()
    assert f"set molid [mol new {{{topo}}} waitfor all]" in text
    assert "mol addfile" not in text  # topology == trajectory is dropped
    assert f"set n_traj_frames {universe.trajectory.n_frames}" in text
    assert "mol scaleminmax $molid 0 0 3" in text
    assert "set sel [atomselect $molid {index 0 to 2}]" in text
    assert "$sel frame 0\n$sel set user {1 2 3}" in text


def test_write_vmd_fill_offset_and_scale(universe, tmp_path):
    text = vs.write_vmd_user_script(
        tmp_path / "u.vmd", universe.atoms[:3], [[np.nan, 1.5, 2]], [0],
        fill=-1, frame_offset=1).read_text(encoding="utf-8")
    assert "# Data frame 0 -> VMD frame 1\n$sel frame 1" in text
    assert "$sel set user {-1 1.5 2}" in text
    assert "mol scaleminmax $molid 0 0 2" in text


def test_vmd_rejects_bad_shapes(universe, tmp_path):
    ca = universe.select_atoms("protein and name CA")[:5]
    with pytest.raises(ValueError, match="columns"):
        vs.write_vmd_user_script(tmp_path / "x.vmd", ca, np.zeros((1, 3)), [0])
    with pytest.raises(ValueError, match="frames"):
        vs.write_vmd_user_script(tmp_path / "x.vmd", ca, np.zeros((2, 5)), [0])


@pytest.mark.parametrize(
    "values, frames, kwargs, message", [
        (np.zeros((1, 1, 3)), [0], {}, "1-D or 2-D"),
        ([[1, 2, 3]], [0, 1], {}, "1 rows of values but 2 frames"),
        ([[1, 2]], [0], {}, "pass columns="),
        ([[1, 2]], [0], {
            "columns": [0, 1]
        }, "one entry per atom"),
        ([[1, 2]], [0], {
            "columns": [0, 1, 5]
        }, "out of range"),
    ])
def test_write_vmd_rejects_bad_values(
        universe, tmp_path, values, frames, kwargs, message):
    with pytest.raises(ValueError, match=message):
        vs.write_vmd_user_script(
            tmp_path / "u.vmd", universe.atoms[:3], values, frames, **kwargs)


def test_write_vmd_rejects_duplicate_atoms(universe, tmp_path):
    with pytest.raises(ValueError, match="duplicates"):
        vs.write_vmd_user_script(
            tmp_path / "u.vmd", universe.atoms[[0, 0]], [[1, 2]], [0])


def test_vmd_needs_files(small_universe, tmp_path):
    ca = small_universe.select_atoms("name CA")  # Merge()d universe
    with pytest.raises(ValueError, match="topology"):
        vs.write_vmd_user_script(
            tmp_path / "x.vmd", ca, np.zeros((1, len(ca))), [0])


def test_write_vmd_without_topology_file_writes_structure(
        small_universe, tmp_path):
    """Fails with TypeError until the duplicate block is removed."""
    atoms = small_universe.atoms[:2]
    text = vs.write_vmd_user_script(
        tmp_path / "u.vmd", atoms, [[1, 2]], [0],
        structure_out=tmp_path / "s.pdb").read_text(encoding="utf-8")
    assert (tmp_path / "s.pdb").is_file()
    assert "written from the Universe" in text
    assert "mol addfile" not in text


def test_write_vmd_unreadable_topology(universe, tmp_path):
    """The header line appears twice until the duplicate block is removed."""
    kwargs = {"topology": tmp_path / "run.tpr"}
    with pytest.raises(ValueError, match="VMD cannot read run.tpr"):
        vs.write_vmd_user_script(
            tmp_path / "u.vmd", universe.atoms[:3], [[1, 2, 3]], [0], **kwargs)
    text = vs.write_vmd_user_script(
        tmp_path / "u.vmd", universe.atoms[:3], [[1, 2, 3]], [0],
        structure_out=tmp_path / "s.pdb", **kwargs).read_text(encoding="utf-8")
    assert (tmp_path / "s.pdb").is_file()
    assert f"mol new {{{(tmp_path / 's.pdb').resolve().as_posix()}}}" in text
    assert text.count("which VMD cannot read") == 1


def test_write_vmd_structure_uses_frame_0_and_restores(
        chained_universe, tmp_path):
    u = chained_universe
    frame0 = u.trajectory[0].positions.copy()
    _ = u.trajectory[2]
    out = vs.write_vmd_structure(u, tmp_path / "s.pdb")
    assert u.trajectory.frame == 2
    np.testing.assert_allclose(
        mda.Universe(str(out)).atoms.positions, frame0, atol=1e-3)


# ------------------------------------------------------------ ChimeraX


def test_chimerax_with_defattr(universe, tmp_path):
    ca = universe.select_atoms("protein and name CA")[:5]
    attr = vs.write_defattr(
        tmp_path / "v.defattr", ca, np.arange(5.0), "my_value")
    cxc = vs.write_chimerax_script(
        tmp_path / "v.cxc", universe.filename, attribute_files=[attr],
        color_attribute="r:my_value").read_text(encoding="utf-8").splitlines()
    assert cxc[0] == "close session"
    assert any(l.startswith("open ") and l.endswith('v.defattr"') for l in cxc)
    assert any(l.startswith("color byattribute r:my_value") for l in cxc)


def test_write_chimerax_script(tmp_path):
    structure = tmp_path / "s.pdb"
    structure.touch()
    attr = tmp_path / "w.defattr"
    out = vs.write_chimerax_script(
        tmp_path / "x.cxc", structure, color_range=(0, 10),
        worm_attribute="r:width", attribute_files=[attr],
        comments=["made by test"])
    assert out.read_text(encoding="utf-8") == "\n".join(
        [
            "# made by test", "close session",
            f'open "{structure.resolve().as_posix()}"',
            f'open "{attr.resolve().as_posix()}"', "hide atoms",
            "show cartoons", "color #1 lightgray",
            "color byattribute bfactor (#1 & protein) palette white:red "
            "range 0,10 noValueColor lightgray",
            "cartoon byattribute r:width (#1 & protein) min:0.25 max:2", "view"
        ]) + "\n"


def test_write_chimerax_script_missing_structure(tmp_path):
    with pytest.raises(FileNotFoundError):
        vs.write_chimerax_script(tmp_path / "x.cxc", tmp_path / "missing.pdb")


def test_write_defattr(make_universe, tmp_path):
    u = make_universe(
        ["CA"] * 3, chainIDs=["A", "A", "B"], resids=[1, 2, 3],
        icodes=["", "", "A"])
    out = vs.write_defattr(
        tmp_path / "w.defattr", u.atoms, [1.5, np.nan, 3], "width",
        chain_map={"B": "X"})
    assert out.read_text(encoding="utf-8") == (
        "attribute: width\nmatch mode: 1-to-1\nrecipient: residues\n"
        "\t#1/A:1\t1.5\n\t#1/X:3A\t3\n")

    plain = make_universe(["CA"], resids=[7])
    text = vs.write_defattr(tmp_path / "p.defattr", plain.atoms, [2],
                            "w").read_text(encoding="utf-8")
    assert text.endswith("\t#1:7\t2\n")


@pytest.mark.parametrize(
    "name, values, message", [
        ("1x", [1], "invalid attribute name"),
        ("a-b", [1], "invalid attribute name"),
        ("ok", [1, 2], "expected 1 values"),
    ])
def test_write_defattr_rejects(make_universe, tmp_path, name, values, message):
    u = make_universe(["CA"], resids=[1])
    with pytest.raises(ValueError, match=message):
        vs.write_defattr(tmp_path / "w.defattr", u.atoms, values, name)
