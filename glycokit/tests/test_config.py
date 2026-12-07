"""Tests of glycokit.config."""
import pytest

from glycokit import config


@pytest.mark.parametrize("name", ["H", "H1", "HB2", "1HB", "2HG1", "HO2", "HA"])
def test_hydrogen_regex_matches_hydrogens(name):
    assert config._HYDROGEN_NAME.match(name)


@pytest.mark.parametrize(
    "name", ["NH1", "OH", "CH2", "CA", "N", "OG1", "NE2", "C1"])
def test_hydrogen_regex_ignores_heavy_atoms(name):
    assert not config._HYDROGEN_NAME.match(name)


def test_blocking_tests_per_mode():
    assert set(config._BLOCKING_TESTS) == {"default", "v1", "v2"}
    assert config._BLOCKING_TESTS["default"][0] == "vdw"
    assert config._BLOCKING_TESTS["v1"] == ("box", )
    assert config._BLOCKING_TESTS["v2"] == ("cylinder", )


def test_v2_resnames_extend_v1():
    v1, v2 = set(config._V1_RESNAMES.split()), set(config._V2_RESNAMES.split())
    assert v1 < v2
    assert v2 - v1 == {"HSE", "HSP"}
    assert len(config._V1_RESNAMES.split()) == len(v1)  # no duplicates


@pytest.mark.parametrize(
    "line, cat, msg", [
        ("file.py:123: UserWarning: message", "UserWarning", "message"),
        (
            "/a/b/c.py:7: DeprecationWarning: old: thing", "DeprecationWarning",
            "old: thing"),
        (r"C:\x\file.py:12: RuntimeWarning: boom", "RuntimeWarning", "boom"),
    ])
def test_warning_line_regex(line, cat, msg):
    match = config._WARNING_LINE.match(line)
    assert match and match["cat"] == cat and match["msg"] == msg


def test_warning_line_regex_rejects_plain_text():
    assert config._WARNING_LINE.match("just some text") is None


def test_output_files_special_names():
    assert config.OUTPUT_FILES[config.RESIDUE_FRAMES_NAME] is None
    assert config.OUTPUT_FILES[config.VMD_SCRIPT_NAME] == "write_vmd"


def test_compare_default_builtin(monkeypatch):
    monkeypatch.delenv("GLYCO_COMPARE_N_WORKERS", raising=False)
    assert config._compare_default(
        "N_WORKERS") == config.COMPARE_DEFAULTS["N_WORKERS"]


def test_compare_default_from_environment_is_stripped_string(monkeypatch):
    monkeypatch.setenv("GLYCO_COMPARE_N_WORKERS", "  4 ")
    assert config._compare_default("N_WORKERS") == "4"


@pytest.mark.parametrize("value", ["", "   "])
def test_compare_default_blank_environment_falls_back(monkeypatch, value):
    monkeypatch.setenv("GLYCO_COMPARE_PDB", value)
    assert config._compare_default("PDB") == config.COMPARE_DEFAULTS["PDB"]


def test_compare_default_unknown_name_raises():
    with pytest.raises(KeyError):
        config._compare_default("NOT_A_SETTING")
