"""
FreeSASA step of GlycoAnalysis.

Runs FreeSASA over the analysed frames, maps the areas to the start
residues and checks the FreeSASA structure and coverage.

SasaHostMixin is one of the mixins that GlycoAnalysis inherits.
"""


import warnings

import numpy as np

from glycokit.config import _SELECTION_ERRORS
from glycokit.sasa.analysis import FreesasaAnalysis
from glycokit.utils import _first_altloc, heavy_atoms


class SasaHostMixin:
    """FreeSASA step of GlycoAnalysis."""

    def _run_freesasa(self):
        """
        Run FreeSASA over the analyzed frames and map its areas to the
        start residues.

        :return: Areas, shape (n_frames, n_start_residues); start residues
            missing from the SASA set get 0.
        :rtype: numpy.ndarray
        """
        if self._residue_resindices is None:
            raise RuntimeError(
                "_run_freesasa() called before the start-residue bookkeeping "
                "was built; it must run after _residue_resindices is set")

        sasa_ag = self._sasa_atoms()
        if len(sasa_ag) == 0:
            self._error("FreeSASA atom set is empty")
        sasa_res = np.unique(sasa_ag.resindices)

        # FreeSASA's Lee-Richards is single-threaded in this build; >1 thread
        # crashes the process. Parallelism is per frame only.
        fsa = FreesasaAnalysis(sasa_ag, self.sasa_probe)  # n_threads=1
        fsa.run_parallel(
            self.n_workers, verbose=self._verbose,
            progress_file=self.progress_file, **self._run_slice)

        self._diag(
            "[SASA diagnostic]", f"mode={self._mode}",
            f"universe_atoms={len(self.u.atoms)}", f"sasa_atoms={len(sasa_ag)}",
            f"sasa_residues={len(sasa_res)}",
            f"start_residues={self._n_res_rows}",
            f"structure_valid={fsa.structure_valid}",
        )
        self._check_sasa_structure(fsa)

        areas = np.asarray(fsa.results.residue_areas, dtype=float)
        if areas.shape != (self.n_frames, len(sasa_res)):
            raise RuntimeError(
                "Unexpected FreeSASA residue-area shape: got "
                f"{areas.shape}, expected {(self.n_frames, len(sasa_res))}")

        column_of = {int(r): i for i, r in enumerate(sasa_res)}
        missing = [
            int(r) for r in self._residue_resindices if int(r) not in column_of
        ]
        self._check_sasa_coverage(missing)

        residue_areas = np.zeros((self.n_frames, self._n_res_rows))
        for row, resindex in enumerate(self._residue_resindices):
            col = column_of.get(int(resindex))
            if col is not None:
                residue_areas[:, row] = areas[:, col]

        self._diag(
            "[SASA diagnostic]",
            "surface_residues=" \
            f"{int(np.count_nonzero(residue_areas[0] >= self.area_cutoff))}",
            f"area_cutoff={self.area_cutoff}",
        )
        return residue_areas

    def _sasa_atoms(self):
        """
        FreeSASA atom set.

        Legacy (v1/v2, without ``--sasa-env``): the freesasa executable's set
        on the whole PDB (heavy atoms of ATOM records, first altloc;
        ``--sasa-hetatm`` adds HETATM). Otherwise: start residues + blockers
        (+ ``--sasa-env``).

        :rtype: MDAnalysis.core.groups.AtomGroup
        """

        if self._legacy and not self.sasa_env:
            sel = "all" if self.sasa_hetatm else "record_type ATOM"
            try:
                return _first_altloc(heavy_atoms(self.u.select_atoms(sel)))
            except _SELECTION_ERRORS as e:
                self._error(
                    "could not build the legacy FreeSASA atom set "
                    f"(needs PDB record types; use --sasa-env): {e}")
        sel = f"({self._validated_prot_sel}) or ({self._validated_block_sel})"
        if self.sasa_env:
            sel += f" or ({self.sasa_env})"
        return heavy_atoms(self.u.select_atoms(sel))

    def _check_sasa_structure(self, fsa):
        """FreeSASA structure mismatch: error in legacy modes, else warning."""
        if fsa.structure_valid:
            return
        msg = (
            "FreeSASA structure did not match the MDAnalysis residues; SASA "
            "used MDAnalysis vdW radii instead of ProtOr, so areas will not "
            "match the freesasa executable")
        if self._legacy:
            self._error(msg)
        else:
            warnings.warn(msg, stacklevel=2)

    def _check_sasa_coverage(self, missing):
        """Start residues without SASA: buried in legacy modes, else error."""
        if not missing:
            return
        if self._legacy:
            warnings.warn(
                f"{len(missing)} start residue(s) are not in the FreeSASA "
                "set and are treated as buried (SASA 0): "
                f"{self._describe_residues(missing)}", stacklevel=2,
            )
        else:
            self._error(
                f"FreeSASA has no area for {len(missing)} start residue(s) "
                f"of the protein selection: {self._describe_residues(missing)}."
                "Add their atoms to the SASA set (e.g. with --sasa-env)")
