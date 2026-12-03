"""
Output files of a GlycoAnalysis run that only glyco produces.

GlycoWriterMixin adds the per-frame summary, per-residue and per-frame
tables, the blocker and excluded-glycan-atom tables, and the run
configuration.  Shared writers (B-factors, statistics, histograms, scripts)
come from glycokit.output.

Host requirements (besides ResidueOutputMixin's): the analysis state set
by run()/_prepare() -- ``_run_names``, ``_run_index``, ``_frame_in_run``
(per-frame run bookkeeping), ``bfactor_frame``, ``parameters`` and the
blocker/excluded data of the last frame.
"""


import json
import warnings
from itertools import repeat

import numpy as np

from glycokit.config import RESIDUE_FRAMES_NAME
from glycokit.console import written
from glycokit.utils import _fmt_float, _package_versions


class GlycoWriterMixin:
    """Glyco-specific CSV and configuration writers (see module docstring)."""

    def write_blockers_csv(
            self, frame_index=None, output=None, chunk=100_000, mode=None,
            blocking=None):
        """
        blockers.csv: one row per (start atom, blocking atom, glycan atom) of
        one frame.

        :param frame_index: Analyzed-frame index; None means the last.
        :type frame_index: int or None
        :param output: Default ``<outdir>/blockers.csv``.
        :type output: str or pathlib.Path or None
        :param int chunk: Rows written per batch.
        :param mode: None follows the run.
        :type mode: str or None
        :param blocking: None follows the run.
        :type blocking: str or None
        :return: Path of the written file.
        :rtype: pathlib.Path
        :raises RuntimeError: Before :meth:`run`.
        :raises ValueError: For the box test (no blocking atoms).
        """
        k, tf = self._output_frame(frame_index)
        *_, blockers, distances = self._frame_result(
            k, mode, blocking, need_blockers=True)

        s_names, s_cols = self._identity_columns(self.start_atoms, "start")
        b_names, b_cols = self._identity_columns(self.blocker_atoms, "blocker")
        g_names, g_cols = self._identity_columns(self.gly_atoms, "glycan")
        header = [
            "analyzed_frame", "trajectory_frame", *s_names, *b_names, *g_names,
            "pair_distance",
        ]

        def batches():
            s_i, b_i, g_i = blockers.T
            for lo in range(0, len(blockers), chunk):
                hi = min(lo + chunk, len(blockers))
                s, b, g = s_i[lo:hi], b_i[lo:hi], g_i[lo:hi]
                yield zip(
                    repeat(k), repeat(tf), *(c[s].tolist() for c in s_cols),
                    *(c[b].tolist() for c in b_cols),
                    *(c[g].tolist() for c in g_cols),
                    [_fmt_float(x) for x in distances[lo:hi]],
                )

        return self._write_csv(
            output, "blockers.csv", header, batches(), "Blockers")

    def write_frame_summary(self, output=None):
        """
        frame_summary.csv: one row per analyzed frame.

        Carries the per-frame glycan-count statistics, the frame time and
        the -b/--traj file the frame came from, so a finished run can be
        plotted as a time series (one line per run, or one line per
        trajectory file) without rerunning it.

        :param output: Default ``<outdir>/frame_summary.csv``.
        :type output: str or pathlib.Path or None
        :rtype: pathlib.Path
        :raises RuntimeError: Before :meth:`run`.
        """
        self._require_run()
        r = self.results
        stats = self._frame_statistics()
        names = self._run_names

        def run_name(k):
            i = int(self._run_index[k])
            return names[i] if 0 <= i < len(names) else ""

        rows = (
            [
                k,
                int(tf),
                _fmt_float(r.frame_times[k]),
                int(self._run_index[k]),
                run_name(k),
                int(self._frame_in_run[k]),
                int(r.n_surface_residues[k]),
                int(stats["n_counted_residues"][k]),
                int(stats["total_glycan_count"][k]),
                _fmt_float(stats["mean_glycan_count"][k]),
                _fmt_float(stats["mean_surface_glycan_count"][k]),
                int(stats["max_glycan_count"][k]),
                int(r.n_blocked_pairs[k]),
                _fmt_float(r.mean_blocked_distance[k]),
            ] for k, tf in enumerate(self._analyzed_frames()))
        return self._write_csv(
            output, "frame_summary.csv", [
                "analyzed_frame", "trajectory_frame", "time", "run_index",
                "run", "frame_in_run", "n_surface_residues",
                "n_counted_residues", "total_glycan_count", "mean_glycan_count",
                "mean_surface_glycan_count", "max_glycan_count",
                "n_blocked_pairs", "mean_blocked_distance",
            ], [rows], "Frame summary",
        )

    def write_residue_csv(self, frame_index=None, output=None):
        """
        residue_summary.csv: glycan count and SASA of every residue with a
        nonzero count.

        Columns: analyzed_frame, trajectory_frame, chain, resid (with
        insertion code), resname, glycan_count, sasa.

        :param frame_index: Analyzed-frame index; None means the last.
        :type frame_index: int or None
        :param output: Default ``<outdir>/residue_summary.csv``.
        :type output: str or pathlib.Path or None
        :return: Path of the written file.
        :rtype: pathlib.Path
        :raises RuntimeError: Before :meth:`run`.
        """
        k, tf = self._output_frame(frame_index)
        names, cols = self._identity_columns(self.prot_atoms, atoms=False)
        counts, sasa = self.all_counts[k], self.results.sasa[k]
        keep = np.flatnonzero(counts > 0)
        rows = zip(
            repeat(k), repeat(tf), *(c[keep].tolist() for c in cols),
            counts[keep].tolist(), [_fmt_float(x) for x in sasa[keep]],
        )
        return self._write_csv(
            output, "residue_summary.csv", [
                "analyzed_frame", "trajectory_frame", *names, "glycan_count",
                "sasa"
            ], [rows], "Residue summary",
        )

    def write_residue_frames(self, output=None, chunk=500):
        """
        residue_frames.csv: the glycan count of every residue in every
        analyzed frame (one row per frame, one column per residue).

        The full ``results.glycan_counts`` array; residue_summary.csv
        holds only the --bfactor-frame frame.  Column labels follow the
        histogram plots (``chain:RESNAMEresid``).

        :param output: Default ``<outdir>/residue_frames.csv``.
        :type output: str or pathlib.Path or None
        :param int chunk: Frames written per batch.
        :rtype: pathlib.Path
        :raises RuntimeError: Before :meth:`run`.
        """
        self._require_run()
        labels = [
            f"{chain}:{resname}{resid}"
            for chain, resid, resname in self.residue_identity()
        ]
        counts = self.all_counts
        times = self.results.frame_times
        frames = self._analyzed_frames()

        def batches():
            for lo in range(0, self.n_frames, chunk):
                yield (
                    [
                        k,
                        int(frames[k]),
                        _fmt_float(times[k]), *counts[k].tolist()
                    ] for k in range(lo, min(lo + chunk, self.n_frames)))

        return self._write_csv(
            output, RESIDUE_FRAMES_NAME,
            ["analyzed_frame", "trajectory_frame", "time", *labels], batches(),
            "Per-residue time series",
        )

    def write_excluded_glycan_atoms_csv(
            self, frame_index=None, output=None, mode=None, blocking=None):
        """
        Glycan atoms missing from each surface residue's visibility union.

        One row per excluded glycan atom, for every surface residue whose
        count in the run is nonzero. ``reason`` is
        ``outside_distance_cutoff`` (no start atom of the residue within the
        cutoff) or ``blocked_for_all_start_atoms``. With a ``mode`` /
        ``blocking`` override, ``glycan_count`` still comes from the run and
        a warning is issued per residue whose recomputed union differs.

        :param frame_index: Analyzed-frame index; None means the last.
        :type frame_index: int or None
        :param output: Default ``<outdir>/excluded_glycan_atoms.csv``.
        :type output: str or pathlib.Path or None
        :param mode: None follows the run.
        :type mode: str or None
        :param blocking: None follows the run.
        :type blocking: str or None
        :return: Path of the written file.
        :rtype: pathlib.Path
        :raises RuntimeError: Before :meth:`run`.
        """
        k, tf = self._output_frame(frame_index)
        start_idx, cand_keys, vis_keys, _, _ = self._frame_result(
            k, mode, blocking)
        n_gly = len(self.gly_atoms)
        empty = np.empty(0, dtype=np.int64)

        candidates = self._group_by_residue(cand_keys, n_gly)
        visible = self._group_by_residue(vis_keys, n_gly)
        r_names, r_cols = self._identity_columns(self.prot_atoms, atoms=False)
        g_names, g_cols = self._identity_columns(self.gly_atoms, "glycan")
        ca_of_row = {int(r): i for i, r in enumerate(self._prot_atom_res_row)}
        surface_rows = (
            np.unique(self._start_res_row[start_idx])
            if len(start_idx) else empty)

        def batches():
            for row in surface_rows.tolist():
                ca = ca_of_row.get(row)
                if ca is None:
                    continue
                vis = visible.get(row, empty)
                is_visible = np.zeros(n_gly, dtype=bool)
                is_visible[vis] = True
                is_candidate = np.zeros(n_gly, dtype=bool)
                is_candidate[candidates.get(row, empty)] = True

                count = int(self.all_counts[k, ca])
                identity = [c[ca] for c in r_cols]
                if len(vis) != count:
                    warnings.warn(
                        f"Residue {identity[0]}:{identity[2]}{identity[1]}: "
                        f"union size {len(vis)} != reported count {count}",
                        stacklevel=3,
                    )
                if count == 0:
                    continue
                excluded = np.flatnonzero(~is_visible)
                if len(excluded) == 0:
                    continue

                reasons = np.where(
                    is_candidate[excluded], "blocked_for_all_start_atoms",
                    "outside_distance_cutoff",
                )
                yield zip(
                    repeat(k), repeat(tf), *(repeat(v) for v in identity),
                    repeat(count), *(c[excluded].tolist() for c in g_cols),
                    reasons.tolist(),
                )

        return self._write_csv(
            output, "excluded_glycan_atoms.csv", [
                "analyzed_frame", "trajectory_frame", *r_names, "glycan_count",
                *g_names, "reason",
            ], batches(), "Excluded glycan atoms",
        )

    @staticmethod
    def _group_by_residue(keys, n_gly):
        """Sorted unique keys -> ``{residue_row: glycan indices}``."""
        if len(keys) == 0:
            return {}
        rows = keys // n_gly
        uniq, first = np.unique(rows, return_index=True)
        return dict(zip(uniq.tolist(), np.split(keys % n_gly, first[1:])))

    def write_run_config(self, output=None):
        """
        run_config.json: mode, blocking test, effective selections, all
        parameters, analyzed frames and package versions.

        :param output: Default ``<outdir>/run_config.json``.
        :type output: str or pathlib.Path or None
        :rtype: pathlib.Path
        """
        self._require_run()
        output = self._output_path(output, "run_config.json")
        config = {
            "program": "glyco (GLYCO, GLYcan COverage)",
            "mode": self._mode,
            "blocking": self._blocking,
            "effective_selections": {
                "protein": self._validated_prot_sel,
                "glycan": self._validated_gly_sel,
                "blockers": self._validated_block_sel,
            },
            "parameters": {
                n: getattr(self, n)
                for n in self._param_names
            },
            "trajectory_frames": self._analyzed_frames().tolist(),
            "versions": _package_versions(),
            "device": self._device,
        }
        output.write_text(
            json.dumps(config, indent=2, default=str), encoding="utf-8")
        written("Run configuration", output, base=self.outdir)
        return output
