"""
B-factor and statistics PDB writers.

PdbWriterMixin is composed into ResidueOutputMixin
(residue_output.py); its host requirements are listed there.
"""


import warnings

import MDAnalysis as mda
import numpy as np

from glycokit.console import written
from glycokit.viewers.structure_io import write_pdb


class PdbWriterMixin:
    """B-factor and statistics PDB writers."""

    def _ensure_topology_attr(self, name):
        try:
            getattr(self.u.atoms, name)
        except (AttributeError, mda.exceptions.NoDataError):
            self.u.add_TopologyAttr(name)

    def _ensure_tempfactors(self):
        self._ensure_topology_attr("tempfactors")

    def _ensure_occupancies(self):
        self._ensure_topology_attr("occupancies")

    @staticmethod
    def _strip_placeholder_cryst1(path, dims):
        """Remove the 1 A CRYST1 MDAnalysis writes for a Universe without a box.
        """
        if dims is None or np.allclose(np.asarray(dims[:3]), 1.0):
            lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
            path.write_text(
                "".join(l for l in lines if not l.startswith("CRYST1")),
                encoding="utf-8")

    def _residue_atom_rows(self):
        """All atoms of the column residues (sorted by index) and their column.
        """
        col_atoms = self._residue_column_atoms()
        atoms = col_atoms.residues.atoms
        cols = self._rows_for(col_atoms.resindices, atoms.resindices)
        order = np.argsort(atoms.indices, kind="stable")
        return atoms[order], cols[order]

    def write_bfactors(
            self, frame_index=None, output=None, *, values=None,
            default_name="b_factors.pdb", label="B-factors"):
        """
        PDB of one frame with each residue's value as B-factor, plus a .npy
        of all frames next to it.

        Every atom of a column residue (hydrogens included) gets that
        residue's value; all other atoms get 0. The values stay set as
        ``tempfactors`` on the Universe.

        :param values: (n_frames, n_columns) array; None uses the hook.
        """
        k, _ = self._output_frame(frame_index)
        matrix = np.asarray(
            self._residue_values() if values is None else values)
        output = self._output_path(output, default_name)
        self._ensure_tempfactors()

        row = matrix[k]
        finite = row[np.isfinite(row)]
        if finite.size and finite.max() > 999.99:
            warnings.warn(
                f"max B-factor value {finite.max():g} exceeds the PDB B-factor "
                f"column width (999.99); use {output.with_suffix('.npy').name} "
                "for the raw values", stacklevel=2,
            )
        atoms, cols = self._residue_atom_rows()
        self.u.atoms.tempfactors = np.zeros(self.u.atoms.n_atoms)
        atoms.tempfactors = row[cols]

        with self._at_analyzed_frame(k):
            write_pdb(self.u.atoms, output)
            dims = self.u.dimensions
        self._strip_placeholder_cryst1(output, dims)

        np.save(output.with_suffix(".npy"), matrix)
        written(label, output, base=self.outdir or ".")
        return output

    def write_statistics_pdb(
            self, frame_index=None, output=None, *, values=None,
            default_name=None, label="Statistics B-factors"):
        """
        PDB with B-factor = mode and occupancy = interval width.

        :param default_name: File name in ``outdir`` when ``output`` is None;
            None: :attr:`_stats_pdb_name`.
        """
        k, _ = self._output_frame(frame_index)
        stats = self.residue_statistics(values)
        output = self._output_path(output, default_name or self._stats_pdb_name)
        self._ensure_tempfactors()
        self._ensure_occupancies()
        for name in ("mode", "width"):
            finite = stats[name][np.isfinite(stats[name])]
            if finite.size and finite.max() > 999.99:
                warnings.warn(
                    f"max {name} {finite.max():g} exceeds the PDB "
                    "column width (999.99)", stacklevel=2)
        atoms, cols = self._residue_atom_rows()
        old_bf = self.u.atoms.tempfactors.copy()
        old_occ = self.u.atoms.occupancies.copy()
        try:
            self.u.atoms.tempfactors = np.zeros(self.u.atoms.n_atoms)
            self.u.atoms.occupancies = np.zeros(self.u.atoms.n_atoms)
            atoms.tempfactors = np.nan_to_num(stats["mode"][cols])
            atoms.occupancies = np.nan_to_num(stats["width"][cols])
            with self._at_analyzed_frame(k):
                write_pdb(self.u.atoms, output)
                dims = self.u.dimensions
        finally:
            self.u.atoms.tempfactors = old_bf
            self.u.atoms.occupancies = old_occ
        self._strip_placeholder_cryst1(output, dims)
        written(label, output, base=self.outdir or ".")
        return output
