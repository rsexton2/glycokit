"""Shared helpers for the glycokit tests (not a test module, not conftest)."""

from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pytest

import glycokit
from glycokit.glyco import GlycoAnalysis
from glycokit.sasa.analysis import FreesasaAnalysis

LEGACY_PDB = (
    Path(glycokit.__file__).resolve().parent / "data" / "legacy_pdbs" /
    "19_1gya_one_glycan__NAG_BMA_MAN__23_all_bfactor.pdb")

#: concrete ResidueOutputMixin hosts, explicit so collection does not depend
#: on which modules happen to be imported first
HOSTS = (GlycoAnalysis, FreesasaAnalysis)

#: methods __init_subclass__ requires; keep in sync with residue_output.py
REQUIRED_METHODS = ("_residue_column_atoms", "_residue_values")


def run_host(cls, universe):
    """Build and run a small instance of each host class."""
    if cls is GlycoAnalysis:
        obj = GlycoAnalysis(universe, outdir="unused")
        obj.run(write=False)
        return obj
    if cls is FreesasaAnalysis:
        obj = FreesasaAnalysis(
            universe.select_atoms("protein and not name H*"), 1.4)
        obj.run()
        return obj
    return pytest.fail(f"add a constructor for {cls.__name__} to run_host()")


def chained(tmp_path, duplicate=True):
    """Two 3-frame XTC parts; part 2 may repeat part 1's last frame.

    Always 6 frames in total, so the duplicate case removes exactly one.
    """
    u0 = mda.Universe(str(LEGACY_PDB))
    ref = u0.atoms.positions.copy()
    start = 2 if duplicate else 3
    paths = []
    for i, ks in enumerate([range(0, 3), range(start, start + 3)]):
        path = tmp_path / f"part{i}.xtc"
        with mda.Writer(str(path), u0.atoms.n_atoms) as w:
            for k in ks:
                u0.atoms.positions = ref + k
                w.write(u0.atoms)
        paths.append(str(path))
    return mda.Universe(str(LEGACY_PDB), paths)


def chained_timed(tmp_path, restart):
    """Two XTC parts, dt = 10 ps; part 2 repeats part 1's last frame and
    either restarts its clock at 0 or continues it."""
    u0 = mda.Universe(str(LEGACY_PDB))
    ref = u0.atoms.positions.copy()
    paths = []
    for i, ks in enumerate([range(0, 3), range(2, 5)]):
        path = tmp_path / f"t{i}.xtc"
        with mda.Writer(str(path), u0.atoms.n_atoms) as w:
            for j, k in enumerate(ks):
                u0.atoms.positions = ref + k
                u0.trajectory.ts.time = 10.0 * (j if restart and i else k)
                w.write(u0.atoms)
        paths.append(str(path))
    return mda.Universe(str(LEGACY_PDB), paths)


def same_name_parts(tmp_path, n=2):
    """``n`` trajectories that all have the file name traj.xtc."""
    u0 = mda.Universe(str(LEGACY_PDB))
    paths = []
    for i in range(n):
        d = tmp_path / f"run{i + 1}"
        d.mkdir()
        with mda.Writer(str(d / "traj.xtc"), u0.atoms.n_atoms) as w:
            for _ in range(3):
                u0.atoms.positions += 1.0  # distinct frames, no duplicate
                w.write(u0.atoms)
        paths.append(str(d / "traj.xtc"))
    return mda.Universe(str(LEGACY_PDB), paths)


def all_axes(fig):
    """Axes of ``fig`` and of every (nested) subfigure, each once.

    plot_top_residues puts its panels in a subfigure when several
    trajectories are plotted.  Depending on the matplotlib version,
    Figure.axes also lists the subfigures' axes, so duplicates are removed.
    """
    out = list(fig.axes)
    for sub in getattr(fig, "subfigs", ()):
        out.extend(all_axes(sub))
    out = list({id(a): a for a in out}.values())
    return out


def pdb_columns(path):
    """``(chain, segid)`` column of every ATOM/HETATM record."""
    rows = [
        l.rstrip("\n").ljust(80) for l in path.read_text(encoding="utf-8").splitlines()
        if l.startswith(("ATOM  ", "HETATM"))
    ]
    return [r[21].strip() for r in rows], [r[72:76].strip() for r in rows]


def per_residue_chains(universe, labels):
    """Assign ``labels`` to the residues of ``universe`` in equal blocks."""
    n = len(universe.residues)
    edges = np.linspace(0, n, len(labels) + 1).astype(int)
    per_res = np.empty(n, dtype=object)
    for label, lo, hi in zip(labels, edges, edges[1:]):
        per_res[lo:hi] = label
    universe.atoms.chainIDs = per_res[universe.atoms.resindices]
    return universe
