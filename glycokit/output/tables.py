"""
Shared CSV writers and output-path helpers.

TableWriterMixin is composed into ResidueOutputMixin
(residue_output.py); its host requirements are listed there.
"""


import csv
from pathlib import Path

import MDAnalysis as mda
import numpy as np

from glycokit.console import written
from glycokit.utils import _fmt_float, _resid_labels, pdb_atom_ids


class TableWriterMixin:
    """Shared CSV writers and output-path helpers."""

    def _output_path(self, output, default_name):
        if output is not None:
            return Path(output)
        return Path(getattr(self, "outdir", None) or ".") / default_name

    def _report_written(self, label, path):
        """Called after each viewer file is written."""
        written(label, path, base=getattr(self, "outdir", None) or ".")

    @staticmethod
    def _rows_for(residue_resindices, atom_resindices):
        """Column (position in ``residue_resindices``) of each atom's residue.
        """
        residue_resindices = np.asarray(residue_resindices)
        order = np.argsort(residue_resindices)
        pos = np.searchsorted(residue_resindices, atom_resindices, sorter=order)
        return order[pos]

    @staticmethod
    def _atom_attr(atom_group, attribute, default=""):
        try:
            values = getattr(atom_group, attribute)
        except (AttributeError, mda.exceptions.NoDataError):
            return np.full(len(atom_group), default, dtype=object)
        return np.asarray([str(v).strip() for v in values], dtype=object)

    def _identity_columns(self, atom_group, prefix="", atoms=True):
        """Columns chain, resid, resname [, atom_name, atom_serial]."""
        p = f"{prefix}_" if prefix else ""
        names = [f"{p}chain", f"{p}resid", f"{p}resname"]
        cols = [
            self._atom_attr(atom_group, "chainIDs"),
            _resid_labels(atom_group),
            self._atom_attr(atom_group, "resnames"),
        ]
        if atoms:
            names += [f"{p}atom_name", f"{p}atom_serial"]
            cols += [
                self._atom_attr(atom_group, "names"),
                pdb_atom_ids(atom_group)
            ]
        return names, cols

    def _write_csv(self, output, default_name, header, batches, label):
        """Write ``header`` and every batch of rows; returns the path."""
        output = self._output_path(output, default_name)
        n = 0
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            for batch in batches:
                batch = list(batch)
                writer.writerows(batch)
                n += len(batch)
        written(label, output, n, base=self.outdir or ".")
        return output

    def _bin_labels(self, centres):
        if self._stats_bin_width() is None:
            return [str(int(v)) for v in centres]
        return [f"{v:g}" for v in centres]

    def _column_identities(self):
        names, cols = self._identity_columns(
            self._residue_column_atoms(), atoms=False)
        return names, list(zip(*(c.tolist() for c in cols)))

    def write_histograms_csv(
            self, output=None, *, values=None,
            default_name="residue_histograms.csv", label="Residue histograms"):
        """One row per column residue, one column per bin value."""
        centres, hist = self.residue_histograms(values)
        names, idents = self._column_identities()
        rows = ([*ident, *h] for ident, h in zip(idents, hist.tolist()))
        return self._write_csv(
            output, default_name, [*names, *self._bin_labels(centres)], [rows],
            label)

    def write_statistics_csv(
            self, output=None, *, values=None,
            default_name="residue_statistics.csv", label="Residue statistics"):
        stats = self.residue_statistics(values)
        names, idents = self._column_identities()
        keys = ("mode", "lower", "upper", "width")
        rows = (
            [
                *ident, *(_fmt_float(stats[k][i]) for k in keys),
                int(stats["n_frames"][i])
            ] for i, ident in enumerate(idents))
        return self._write_csv(
            output, default_name, [*names, *keys, "n_frames"], [rows], label)
