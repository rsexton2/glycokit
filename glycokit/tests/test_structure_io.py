"""PDB chain / segment ID handling (glycokit.viewers.structure_io)."""

import MDAnalysis as mda
import numpy as np
import pytest

from glycokit.viewers.structure_io import (
    _patch_ids, has_bonds, pdb_chain_map, pdb_ids, pdb_segid_map, write_pdb,
)
from glycokit.tests._helpers import (
    HOSTS, LEGACY_PDB, pdb_columns, per_residue_chains, run_host,
)


def _fresh():
    return mda.Universe(str(LEGACY_PDB))


# ------------------------------------------------------------- round trips


def test_chain_and_segids_round_trip(tmp_path):
    u = _fresh()
    u.segments.segids = [f"S{i:03d}" for i in range(len(u.segments))]
    back = mda.Universe(str(write_pdb(u.atoms, tmp_path / "x.pdb")))
    assert list(back.atoms.chainIDs) == list(u.atoms.chainIDs)
    assert list(back.atoms.segids) == list(u.atoms.segids)


def test_blank_chain_is_not_x(tmp_path):
    u = _fresh()
    u.atoms.chainIDs = np.full(u.atoms.n_atoms, "", dtype=object)
    chains, _ = pdb_columns(write_pdb(u.atoms, tmp_path / "x.pdb"))
    assert set(chains) == {""}


def test_default_segid_written_blank(tmp_path):
    u = _fresh()
    u.segments.segids = ["SYSTEM"] * len(u.segments)
    _, segids = pdb_columns(write_pdb(u.atoms, tmp_path / "x.pdb"))
    assert set(segids) == {""}


def test_long_segid_warns_and_is_cut(tmp_path):
    u = _fresh()
    u.segments.segids = ["GLYCAN"] * len(u.segments)
    with pytest.warns(UserWarning, match="segment IDs"):
        out = write_pdb(u.atoms, tmp_path / "x.pdb")
    assert set(pdb_columns(out)[1]) == {"GLYC"}


@pytest.mark.parametrize("cls", HOSTS, ids=lambda c: c.__name__)
def test_host_outputs_keep_ids(cls, tmp_path):
    u = _fresh()
    u.segments.segids = [f"P{i}" for i in range(len(u.segments))]
    obj = run_host(cls, u)
    for out in (obj.write_bfactors(output=tmp_path / "b.pdb"),
                obj.write_statistics_pdb(output=tmp_path / "s.pdb")):
        chains, segids = pdb_columns(out)
        assert chains == [str(c).strip() for c in u.atoms.chainIDs]
        assert segids == [str(s).strip() for s in u.atoms.segids]


# ------------------------------------------------------------- chain mapping


@pytest.mark.parametrize(
    "chains, expected", [
        # first character is the natural label when it is unique
        (["PROA", "PROB", "GLYC"], {
            "PROA": "A",
            "PROB": "B",
            "GLYC": "G"
        }),
        # single-character IDs (and the blank one) are kept
        (["A", "AB"], {
            "A": "A",
            "AB": "B"
        }),
        # the blank ID reserves no letter, so PROA keeps its first character
        (["", "PROA"], {
            "": "",
            "PROA": "P"
        }),
        # CHARMM segids: the tail tells them apart
        (["CHA", "CHB", ""], {
            "CHA": "A",
            "CHB": "B",
            "": ""
        }),
        # waters are a class of their own
        (
            ["PROA", "PROB", "SOD", "CLA", "TIP3"], {
                "PROA": "A",
                "PROB": "B",
                "SOD": "S",
                "CLA": "C",
                "TIP3": "W"
            }),
        # ... and never block a first character
        (["TIP3", "TRPA"], {
            "TIP3": "W",
            "TRPA": "T"
        }), (["WAT1", "SOL"], {
            "WAT1": "W",
            "SOL": "w"
        }),
    ])
def test_chain_map(chains, expected):
    mapping, msg = pdb_chain_map(chains)
    assert mapping == expected
    assert len(set(mapping.values())) == len(set(chains))
    assert msg is None or "become equal" not in msg


def test_chain_map_values_stay_unique_under_pressure():
    mapping, msg = pdb_chain_map(["AB", "BA", "AAB"])
    assert mapping == {
        "AB": "A",
        "BA": "B",
        "AAB": "C"
    }  # falls back to the pool
    assert "become equal" not in msg


def test_chain_map_pool_exhausted():
    ids = [f"Q{i:03d}" for i in range(63)]  # one more than the 62 PDB chain IDs
    mapping, msg = pdb_chain_map(ids)
    assert len(mapping) == 63
    assert len(set(mapping.values())) == 62
    assert "(+55 more)" in msg and "become equal" in msg


def test_chain_map_mentions_waters_in_its_message():
    _, msg = pdb_chain_map(["PROA", "PROB", "TIP3"])
    assert "waters as W" in msg and "segID column (73-76)" in msg


def test_unchanged_chains_give_no_message():
    assert pdb_chain_map(["A", "B", ""]) == ({"A": "A", "B": "B", "": ""}, None)


def test_write_pdb_uses_distinguishing_character(tmp_path):
    u = per_residue_chains(_fresh(), ["PROA", "PROB"])
    with pytest.warns(UserWarning, match="chain IDs longer"):
        out = write_pdb(u.atoms, tmp_path / "x.pdb")
    chains, segids = pdb_columns(out)
    assert set(chains) == {"A", "B"}
    expected_chains, expected_segids, _ = pdb_ids(u.atoms)
    assert chains == expected_chains
    assert segids == expected_segids


def test_write_pdb_maps_waters_to_w(tmp_path):
    u = per_residue_chains(_fresh(), ["PROA", "PROB", "TIP3"])
    with pytest.warns(UserWarning, match="chain IDs longer"):
        chains, _ = pdb_columns(write_pdb(u.atoms, tmp_path / "x.pdb"))
    assert set(chains) == {"A", "B", "W"}


def test_write_pdb_rejects_a_non_pdb_suffix(tmp_path):
    with pytest.raises(ValueError, match="writes PDB files"):
        write_pdb(_fresh().atoms, tmp_path / "x.gro")


def test_write_pdb_conect_only_for_whole_universe(make_universe, tmp_path):
    u = make_universe(["A", "B", "C"], resnames=["X", "X", "X"], bonds=[(0, 1)])
    whole = write_pdb(u.atoms, tmp_path / "whole.pdb").read_text(encoding="utf-8")
    part = write_pdb(u.atoms[:2], tmp_path / "part.pdb").read_text(encoding="utf-8")
    assert "CONECT" in whole and "CONECT" not in part


# ------------------------------------------------------------- segid mapping


@pytest.mark.parametrize(
    "segids, expected", [
        (["GLYCAN1", "GLYCAN2"], {
            "GLYCAN1": "GLY1",
            "GLYCAN2": "GLY2"
        }),
        (
            ["GLYCAN1", "GLYCAN10", "GLYCAN11"], {
                "GLYCAN1": "GLN1",
                "GLYCAN10": "GL10",
                "GLYCAN11": "GL11"
            }), (["SEGAXX", "SEGBXX"], {
                "SEGAXX": "SEGA",
                "SEGBXX": "SEGB"
            }),
        (
            ["GLY1", "GLYCAN1", "GLYCAN2"],  # GLY1 is reserved
            {
                "GLY1": "GLY1",
                "GLYCAN1": "GLN1",
                "GLYCAN2": "GLN2"
            }),
    ])
def test_segid_map_prefix_and_tail(segids, expected):
    mapping, msg = pdb_segid_map(segids)
    assert mapping == expected
    assert "become equal" not in msg


def test_segid_map_numbered_when_only_middle_differs():
    mapping, msg = pdb_segid_map(["AAAAQAAAA", "AAAARAAAA"])
    assert mapping == {"AAAAQAAAA": "AAA0", "AAAARAAAA": "AAA1"}
    assert "numbered" in msg


def test_segid_map_merges_when_nothing_fits():
    mapping, msg = pdb_segid_map(["ABA", "ACA"], width=1)
    assert mapping == {"ABA": "A", "ACA": "A"}
    assert "become equal" in msg


def test_short_segids_unchanged():
    assert pdb_segid_map(["PROA", "",
                          "W"]) == ({
                              "PROA": "PROA",
                              "": "",
                              "W": "W"
                          }, None)


def test_write_pdb_distinguishes_long_segids(tmp_path):
    u = _fresh()
    n = len(u.segments)
    u.segments.segids = [f"GLYCAN{i + 1}" for i in range(n)]
    with pytest.warns(UserWarning, match="segment IDs longer"):
        out = write_pdb(u.atoms, tmp_path / "x.pdb")
    _, segids = pdb_columns(out)
    assert len(set(segids)) == n  # still one segid per segment
    assert all(len(s) <= 4 for s in segids)


# ------------------------------------------------------------- atom helpers


def test_pdb_ids(make_universe):
    u = make_universe(
        ["N", "CA", "C"], chainIDs=["PROA", "PROA", "PROB"], segids=["SYSTEM"])
    chains, segids, messages = pdb_ids(u.atoms)
    assert chains == ["A", "A", "B"]
    assert segids == ["", "", ""]  # MDAnalysis' SYSTEM is written blank
    assert len(messages) == 1  # chain message only


def test_pdb_ids_without_attributes(make_universe):
    chains, segids, messages = pdb_ids(make_universe(["N", "CA"]).atoms)
    assert chains == ["", ""] and segids == ["", ""] and messages == []


def test_has_bonds(make_universe):
    assert not has_bonds(make_universe(["A", "B"]).atoms)
    assert has_bonds(make_universe(["A", "B"], bonds=[(0, 1)]).atoms)


def test_patch_ids(tmp_path):
    path = tmp_path / "x.pdb"
    path.write_text(
        "REMARK keep\n"
        "ATOM      1  N   ALA X   1       0.000   0.000   0.000\n"
        "HETATM    2  C1  NAG X   2       1.000   1.000   1.000\n"
        "END\n")
    _patch_ids(path, ["A", ""], ["PROA", ""])
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "REMARK keep" and lines[3] == "END"
    assert lines[1][21] == "A" and lines[1][72:76] == "PROA"
    assert lines[2][21] == " " and lines[2][72:76] == "    "
    assert len(lines[1]) == len(lines[2]) == 80


@pytest.mark.parametrize(
    "chains, message", [
        (["A"], "more atom records than atoms"),
        (["A", "A", "A"], "2 atom records for 3 atoms"),
    ])
def test_patch_ids_count_mismatch(tmp_path, chains, message):
    path = tmp_path / "x.pdb"
    path.write_text("ATOM      1  N\nATOM      2  C\n")
    with pytest.raises(RuntimeError, match=message):
        _patch_ids(path, chains, [""] * len(chains))
