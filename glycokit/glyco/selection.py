"""
Atom-selection validation and reporting of GlycoAnalysis.

Checks the protein, glycan and blocker selections against the Universe,
applies the legacy v1/v2 residue filters and reports the result.

SelectionMixin is one of the mixins that GlycoAnalysis inherits.
"""


import warnings

from glycokit.config import _SELECTION_ERRORS, _V1_RESNAMES, _V2_RESNAMES


class SelectionMixin:
    """Atom-selection validation and reporting of GlycoAnalysis."""

    def _compat_selection(self, sel, blockers=False, mode=None):
        """
        Restrict a selection to the legacy residue names (v1 / v2 only).

        v1 uses ``_V1_RESNAMES`` and, for blockers, ATOM records only; v2
        uses ``_V2_RESNAMES``. Glycan selections are never passed here.

        :param str sel: Selection string.
        :param bool blockers: The selection is the blocker selection.
        :param mode: None follows the run.
        :type mode: str or None
        :rtype: str
        """
        mode = self._resolve_test(mode)[0]
        if not sel or mode == "default":
            return sel
        names = _V1_RESNAMES if mode == "v1" else _V2_RESNAMES
        sel = f"({sel}) and (resname {names})"
        if blockers and mode == "v1":
            candidate = f"({sel}) and record_type ATOM"
            try:
                self.u.select_atoms(candidate)
                return candidate
            except _SELECTION_ERRORS:
                warnings.warn(
                    "record_type is unavailable for this topology; "
                    "v1 blockers are NOT restricted to ATOM records",
                    stacklevel=2,
                )
        return sel

    def _validate_atom_selections(self):
        """
        Validate protein, glycan and blocker selections against the Universe.

        The user's ``prot_sel`` / ``gly_sel`` / ``block_sel`` are left
        unchanged. The effective selections (legacy filters applied in v1/v2)
        are stored in ``_validated_*_sel``. Idempotent, so it is called
        again in :meth:`_prepare` in case the mode was changed.

        :raises ValueError: On invalid selections (library use).
        """
        prot_sel = self._compat_selection((self.prot_sel or "").strip())
        gly_sel = (self.gly_sel or "").strip()
        block_sel = self._compat_selection(
            (self.block_sel or "").strip(), blockers=True)

        results = {}
        for name, selection in (("protein", prot_sel), ("glycan", gly_sel),
                                ("blockers", block_sel),
                                ):
            if not selection:
                results[name] = {
                    "valid": False,
                    "message": "Selection cannot be empty.",
                }
                continue
            try:
                atoms = self.u.select_atoms(f"({selection})")
            except _SELECTION_ERRORS as e:
                results[name] = {
                    "valid": False,
                    "message": f"Invalid selection ('{selection}'): {e}",
                }
                continue
            if len(atoms) == 0:
                results[name] = {
                    "valid": False,
                    "message": f"0 atoms selected ('{selection}')",
                }
            else:
                results[name] = {
                    "valid": True,
                    "message": f"{len(atoms):,} atoms"
                }

        if (results["protein"]["valid"]
                and len(self.u.select_atoms(f"({prot_sel}) and name CA")) == 0):
            results["protein"] = {
                "valid": False,
                "message": f"no CA atoms in protein selection ('{prot_sel}')",
            }

        self.selection_validation_results = results
        if not all(r["valid"] for r in results.values()):
            problems = "; ".join(
                f"{name}: {r['message']}" for name, r in results.items()
                if not r["valid"])
            self._error(f"invalid atom selection(s): {problems}")

        self._validated_prot_sel = prot_sel
        self._validated_gly_sel = gly_sel
        self._validated_block_sel = block_sel

        if self.sasa_env:
            try:
                self.u.select_atoms(f"({self.sasa_env})")
            except _SELECTION_ERRORS as e:
                self._error(
                    f"invalid --sasa-env selection ('{self.sasa_env}'): {e}")

    def selection_report(self):
        """
        Human-readable summary of the validated selections.

        :rtype: str
        """
        lines = ["Atom selections:"]
        for name, r in self.selection_validation_results.items():
            flag = "ok" if r["valid"] else "INVALID"
            lines.append(f"  {name}: {flag} - {r['message']}")
        return "\n".join(lines)
