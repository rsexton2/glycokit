"""glyco standardize end to end on the bundled glycan structures."""

import json
import shutil
from pathlib import Path

import pytest

import glycokit
from glycokit import cli
from glycokit.standardize import standardize

LEGACY = Path(glycokit.__file__).parent / "data" / "legacy_pdbs"

# a spread of glycan types: N-, O-linked, rare residue names, multi-chain
SAMPLE = [
    "19_1gya_one_glycan__NAG_BMA_MAN__23_all_bfactor.pdb",
    "20_6elc_O_link__NAG_GLC__10_all.pdb",
    "13_zika_frame_1__BGLN_BMAN_AMAN__23_all.pdb",
    "11_2020_1_glycan__ASM__23_all.pdb",
    "8_hiv_transition_frame_chain_16__AFU_BGL_AMA_BGA_ANE__26_all_bfactor.pdb",
    "15_5fyl_monomer_complex__NAG_BMA_MAN__10_all.pdb",
]
# protein residues with missing heavy atoms: standardize refuses them
INCOMPLETE = "14_sudan_3S88__NAG__10_all_bfactor.pdb"


def atom_records(path):
    """Number of ATOM and HETATM records in a PDB file."""
    with open(path, encoding="utf-8") as fh:
        return sum(1 for line in fh if line.startswith(("ATOM", "HETATM")))


@pytest.mark.parametrize("name", SAMPLE)
def test_standardize_writes_the_four_output_files(name, tmp_path):
    prefix = tmp_path / Path(name).stem
    report = standardize(LEGACY / name, out_prefix=str(prefix))

    assert Path(f"{prefix}.pdb").is_file()
    assert Path(f"{prefix}_report.json").is_file()
    assert Path(f"{prefix}_residues.csv").is_file()
    assert Path(f"{prefix}_atom_map.csv").is_file()

    assert report["n_residues"] > 0
    assert report["n_atoms_out"] == atom_records(f"{prefix}.pdb")
    with open(f"{prefix}_report.json", encoding="utf-8") as fh:
        assert json.load(fh)["n_atoms_out"] == report["n_atoms_out"]


def test_incomplete_residues_are_refused(tmp_path):
    with pytest.raises(ValueError, match="missing heavy atoms"):
        standardize(LEGACY / INCOMPLETE, out_prefix=str(tmp_path / "x"))


def test_default_output_prefix_is_next_to_the_input(tmp_path):
    src = tmp_path / "model.pdb"
    shutil.copy(LEGACY / SAMPLE[0], src)
    standardize(src)
    assert (tmp_path / "model_std.pdb").is_file()


def test_standardized_output_standardizes_again(tmp_path):
    first = tmp_path / "first"
    standardize(LEGACY / SAMPLE[0], out_prefix=str(first))
    second = tmp_path / "second"
    report = standardize(f"{first}.pdb", out_prefix=str(second))
    assert report["n_atoms_out"] == atom_records(f"{second}.pdb")


def test_glyco_standardize_command_runs(tmp_path, capsys):
    prefix = tmp_path / "cli_out"
    status = cli.main(["standardize", str(LEGACY / SAMPLE[0]),
                       "-o", str(prefix)])
    assert status == 0
    assert Path(f"{prefix}.pdb").is_file()
    assert capsys.readouterr().out  # the command reports what it wrote
