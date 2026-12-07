"""Unit tests for the pure helpers of glycokit.standardize (no files read)."""

import string

import pytest

from glycokit.standardize.core import (
    default_output_prefix, normalise_output_prefix,
)
from glycokit.standardize.glycans import _base_kind, glycan_selection
from glycokit.standardize.labels import (
    _glycan_chain_for, _next_free, _unique_segid,
)
from glycokit.standardize.reading import _read_cryst1
from glycokit.standardize.writing import _charge, _fmt_name, _res_fields, hy36


# ----------------------------------------------------------- hybrid-36 ---

@pytest.mark.parametrize("value, width, text", [
    (0, 5, "    0"),
    (9999, 4, "9999"),
    (10000, 4, "A000"),
    (99999, 5, "99999"),
    (100000, 5, "A0000"),
])
def test_hy36_encodes_decimal_then_base36(value, width, text):
    assert hy36(value, width) == text


def test_hy36_switches_to_lower_case_after_the_upper_block():
    width = 4
    block = 26 * 36 ** (width - 1)
    assert hy36(10**width + block, width) == "a000"


def test_hy36_too_large_for_the_width_raises():
    width = 4
    limit = 10**width + 2 * 26 * 36 ** (width - 1)
    with pytest.raises(ValueError, match="too large"):
        hy36(limit, width)


# ------------------------------------------------------- PDB columns ---

@pytest.mark.parametrize("name, element, text", [
    ("CA", "C", " CA "),          # one-letter element: start in column 14
    ("CL", "CL", "CL  "),         # two-letter element: start in column 13
    ("HO1", "H", " HO1"),
    ("HE21", "H", "HE21"),        # four-character names are used as they are
])
def test_fmt_name_places_the_name_in_columns_13_to_16(name, element, text):
    assert _fmt_name(name, element) == text


@pytest.mark.parametrize("charge, text", [
    (0, "  "),
    (1, "1+"),
    (-2, "2-"),
])
def test_charge_column(charge, text):
    assert _charge(charge) == text


def test_res_fields_pads_short_and_long_residue_names():
    class Res:  # the attributes _res_fields reads
        resname = "NAG"
        chain = "A"
        resid = 12
        icode = ""

    assert _res_fields(Res) == ("NAG ", "A", "  12", " ")

    Res.resname = "LONGNAME"
    assert _res_fields(Res)[0] == "LONGNAME"


# ------------------------------------------------------------ glycans ---

def test_glycan_selection_lists_the_residue_names():
    assert glycan_selection(["NAG", "MAN"]) == "resname NAG MAN"
    assert glycan_selection([]) == ""


@pytest.mark.parametrize("resname, kind", [
    ("ALA", "protein"),
    ("HSE", "protein"),   # histidine alias
    ("ACE", "cap"),
    ("HOH", "solvent"),
    ("NAG", None),        # needs the structural classifier
])
def test_base_kind_from_the_residue_name(resname, kind):
    assert _base_kind(resname) == kind


def test_base_kind_is_case_insensitive():
    assert _base_kind("ala") == "protein"


# ------------------------------------------------------- chain labels ---

def test_next_free_returns_the_letter_when_it_is_free():
    assert _next_free("A", set()) == "A"


def test_next_free_skips_used_letters():
    assert _next_free("A", {"A", "B"}) == "C"


def test_next_free_wraps_around_the_pool():
    pool = string.ascii_uppercase + string.ascii_lowercase + string.digits
    assert _next_free("9", {"9"}) == pool[0]


def test_next_free_all_ids_used_raises():
    pool = set(string.ascii_uppercase + string.ascii_lowercase + string.digits)
    with pytest.raises(ValueError, match="no free"):
        _next_free("A", pool)


def test_unique_segid_truncates_and_records_the_id():
    used = set()
    assert _unique_segid("ABCDEFG", used) == "ABCD"
    assert used == {"ABCD"}


def test_unique_segid_appends_a_counter_when_taken():
    used = {"ABCD"}
    assert _unique_segid("ABCDEFG", used) == "ABC2"
    assert _unique_segid("ABCDEFG", used) == "ABC3"


def test_unique_segid_defaults_to_g_without_a_base():
    assert _unique_segid("", set()) == "G"


def test_glycan_chain_prefers_the_case_swapped_letter():
    assert _glycan_chain_for("A", set(), {}) == ("a", True)
    assert _glycan_chain_for("a", set(), {}) == ("A", True)


def test_glycan_chain_falls_back_when_the_preferred_letter_is_taken():
    chain, preferred = _glycan_chain_for("A", {"a"}, {})
    assert chain not in (None, "a") and preferred is False


def test_glycan_chain_for_a_digit_chain_uses_the_pool():
    chain, preferred = _glycan_chain_for("1", set(), {})
    assert chain is not None and preferred is False


def test_glycan_chain_none_when_every_letter_is_used():
    everything = set(string.ascii_lowercase + string.ascii_uppercase
                     + string.digits)
    assert _glycan_chain_for("A", everything, {}) == (None, False)


# -------------------------------------------------------------- files ---

def test_default_output_prefix_adds_the_tag():
    assert default_output_prefix("model.pdb") == "model_std"
    assert default_output_prefix("dir/model.pdb", tag="_x") == "dir/model_x"


def test_default_output_prefix_drops_compression_suffix():
    assert default_output_prefix("model.pdb.gz") == "model_std"


def test_normalise_output_prefix_drops_pdb_suffix_only():
    assert normalise_output_prefix("out.pdb") == "out"
    assert normalise_output_prefix("out.csv") == "out.csv"
    assert normalise_output_prefix("out") == "out"


def test_read_cryst1_returns_the_line_before_the_first_atom(tmp_path):
    path = tmp_path / "box.pdb"
    path.write_text(
        "CRYST1   10.000   10.000   10.000  90.00  90.00  90.00 P 1\n"
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000\n",
        encoding="utf-8")
    assert _read_cryst1(path).startswith("CRYST1")


def test_read_cryst1_is_none_after_the_first_atom(tmp_path):
    path = tmp_path / "nobox.pdb"
    path.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000\n"
        "CRYST1   10.000   10.000   10.000  90.00  90.00  90.00 P 1\n",
        encoding="utf-8")
    assert _read_cryst1(path) is None


def test_read_cryst1_only_reads_pdb_files(tmp_path):
    path = tmp_path / "box.gro"
    path.write_text("CRYST1 x\n", encoding="utf-8")
    assert _read_cryst1(path) is None
