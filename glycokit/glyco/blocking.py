"""
Blocking (visibility) tests of GlycoAnalysis.

Which glycan starts are visible from each surface residue: cutoff pairs,
blocking atoms (sphere and cylinder tests) and the visible-start counts of a
frame.

BlockingMixin is one of the mixins that GlycoAnalysis inherits.
"""


import warnings

import MDAnalysis as mda
import numpy as np
from MDAnalysis.guesser.default_guesser import DefaultGuesser
from MDAnalysis.guesser.tables import vdwradii as VDW_RADII
from scipy.spatial import cKDTree

from glycokit.config import _BOX_PREFILTER_EPS, _KD_PAD
from glycokit.utils import (
    _build_blocker_grid, _cylinder_blocked, _grid_sphere_hits,
    _legacy_coords, _resid_labels, _sphere_blocked, box_pairs,
    build_box_grid, set_box_threads,
)


class BlockingMixin:
    """Blocking (visibility) tests of GlycoAnalysis."""

    def _cutoff_pairs(self, start_idx, ctx):
        """
        (start, glycan) pairs with ``norm < cutoff`` in the pair dtype of
        ``ctx``.

        float64, or float32 in v2 (GLYCO-2's ``c_worker``). A padded,
        inclusive float64 KD-tree prefilter precedes the exact test.

        :param numpy.ndarray start_idx: Indices into ``start_atoms``.
        :param dict ctx: Output of :meth:`_blocking_context`; its positions and
            glycan KD-tree are reused.
        :return: ``(i, g, dist, P, G)``: ``i`` indexes ``start_idx``, ``g``
            indexes ``gly_atoms``; ``P`` / ``G`` are in the pair dtype.
        :rtype: tuple[numpy.ndarray, ...]
        """
        dtype, G, gtree = ctx["dtype"], ctx["G"], ctx["gtree"]
        P = ctx["P_all"][np.asarray(start_idx, dtype=np.intp)]
        empty = np.empty(0, dtype=np.intp)
        no_dist = np.empty(0, dtype=dtype)
        if len(P) == 0 or gtree is None:
            return empty, empty, no_dist, P, G

        cutoff = float(self.distance_cutoff)
        neigh = gtree.query_ball_point(
            P.astype(np.float64), cutoff + _KD_PAD, **self._kd_query_kwargs())
        sizes = np.fromiter(map(len, neigh), dtype=np.intp, count=len(neigh))
        if sizes.sum() == 0:
            return empty, empty, no_dist, P, G
        i = np.repeat(np.arange(len(P), dtype=np.intp), sizes)
        g = np.concatenate(neigh).astype(np.intp, copy=False)
        d = np.linalg.norm(G[g] - P[i], axis=1)  # in the pair dtype
        keep = d < dtype(cutoff)
        return i[keep], g[keep], d[keep], P, G

    def _blocker_vdw_radii(self, default=1.7, overrides=None):
        """
        Per-atom van der Waals radii (Å) for ``blocker_atoms``.

        Looked up by element in MDAnalysis' ``vdwradii`` table; missing
        elements are guessed from atom names (names are never looked up
        directly: 'CA' there would be calcium). Unknown elements get
        ``default``.

        :param float default: Radius for elements missing from the table.
        :param overrides: Extra or replacement ``{element: radius}`` entries.
        :type overrides: dict or None
        :rtype: numpy.ndarray of float64
        """
        table = {str(k).upper(): float(v) for k, v in VDW_RADII.items()}
        if overrides:
            table.update(
                {
                    str(k).upper(): float(v)
                    for k, v in overrides.items()
                })

        atoms = self.blocker_atoms
        try:
            elements = np.asarray(atoms.elements, dtype=object)
        except (AttributeError, mda.exceptions.NoDataError):
            elements = np.full(len(atoms), "", dtype=object)

        missing = np.array([not str(e).strip() for e in elements], dtype=bool)
        if missing.any():
            guess = DefaultGuesser(self.u).guess_atom_element
            names = atoms.names
            for k in np.flatnonzero(missing):
                elements[k] = guess(names[k])

        radii = np.array(
            [table.get(str(e).strip().upper(), np.nan) for e in elements],
            dtype=np.float64,
        )
        unknown = np.isnan(radii)
        if unknown.any():
            bad = sorted({str(e) for e in elements[unknown]})
            warnings.warn(
                f"No vdW radius for element(s) {bad}; using {default} Å",
                stacklevel=2)
            radii[unknown] = default
        return radii

    def _blocking_context(
        self, mode, blocking, exclude_own_residue=None,
        exclude_start_overlap=True, radii=None, scale=None, probe=None,
    ):
        """
        Per-frame arrays and KD-trees shared by every start chunk.

        :param str mode: Resolved counting mode (v2 -> float32).
        :param str blocking: ``'vdw'`` or ``'cylinder'``.
        :param exclude_own_residue: None means True, except False in v2.
        :type exclude_own_residue: bool or None
        :param bool exclude_start_overlap: vdW only; see
          :func:`_sphere_blocked`.
        :param radii: vdW radii per blocker; None uses the cached radii.
        :type radii: numpy.ndarray or None
        :param scale: Radius scale (> 0); None uses ``vdw_scale``.
        :type scale: float or None
        :param probe: Added radius in Å (>= 0); None uses ``vdw_probe``.
        :type probe: float or None
        :rtype: dict
        :raises ValueError: On invalid ``radii``, ``scale`` or ``probe``.
        """
        v2 = mode == "v2"
        cyl = blocking == "cylinder"
        if exclude_own_residue is None:
            exclude_own_residue = not v2
        dtype = np.float32 if v2 else np.float64

        G = self.gly_atoms.positions.astype(dtype)
        G64 = G.astype(np.float64, copy=False)
        B = np.ascontiguousarray(self.blocker_atoms.positions, dtype=np.float64)
        ctx = {
            "v2": v2,
            "cylinder": cyl,
            "dtype": dtype,
            "exclude_own_residue": bool(exclude_own_residue),
            "exclude_start_overlap": bool(exclude_start_overlap),
            "P_all": self.start_atoms.positions.astype(dtype),
            "G": G,
            "G64": G64,
            "gtree": cKDTree(G64) if len(G64) else None,
            "B": B,
            "btree": cKDTree(B) if len(B) else None,
        }

        if cyl:
            ctx["radius"] = float(self.cylinder_radius)
            ctx["search_radius"] = ctx["radius"]
            return ctx

        if radii is None:
            if self._blocker_radii is None:
                self._blocker_radii = self._blocker_vdw_radii()
            radii = self._blocker_radii
        scale = float(self.vdw_scale if scale is None else scale)
        probe = float(self.vdw_probe if probe is None else probe)
        if scale <= 0:
            raise ValueError(f"vdW scale must be positive, got {scale}")
        if probe < 0:
            raise ValueError(f"vdW probe must be non-negative, got {probe}")
        R = scale * np.asarray(radii, dtype=np.float64) + probe
        if R.shape != (len(B), ):
            raise ValueError(
                f"radii must have shape ({len(B)},), got {R.shape}")
        ctx["R2"] = R * R
        ctx["r_max"] = float(R.max()) if len(R) else 0.0
        ctx["search_radius"] = ctx["r_max"]
        # grid for the compiled sphere search; the cell must be at least
        # twice the largest radius (see _grid_sphere_hits)
        ctx["exclude_start_overlap"] = bool(exclude_start_overlap)
        ctx["cell"] = 2.0 * ctx["r_max"] if ctx["r_max"] > 0 else 1.0
        ctx["grid"] = (_build_blocker_grid(B, ctx["cell"])
                       if len(B) else None)
        return ctx

    def _grid_hits(self, sub, i, g, dist, P64, ctx):
        """
        Sphere blocking hits for one start chunk, via the blocker grid.

        Same hits as the KD-tree path in :meth:`_blocking_hits`; the own-atom
        and own-residue exclusions are applied after the exact test.

        :return: Lists like :meth:`_blocking_hits` (one entry, or none).
        """
        origin, dims, order, cell_start = ctx["grid"]
        hit_k, hit_b = _grid_sphere_hits(
            P64, ctx["G64"], ctx["B"], ctx["R2"], origin, ctx["cell"], dims,
            order, cell_start, i, g, ctx["exclude_start_overlap"])
        if len(hit_k) == 0:
            return [], []
        i_r, g_r = i[hit_k], g[hit_k]
        keep = self.blocker_atoms.ix[hit_b] != self.start_atoms.ix[sub][i_r]
        if ctx["exclude_own_residue"]:
            keep &= (self._blocker_resindex[hit_b]
                     != self._start_resindex[sub][i_r])
        if not keep.any():
            return [], []
        jj, i_r, g_r = hit_b[keep], i_r[keep], g_r[keep]
        out = np.stack([sub[i_r], jj, g_r], axis=1)
        return [out], [dist[hit_k[keep]].astype(np.float64)]

    def _blocking_hits(self, sub, i, g, dist, P, ctx, chunk=2000):
        """
        Blocking test on precomputed cutoff pairs (vdW or cylinder, from
        ``ctx['cylinder']``).

        Broad phase: every point that can block a segment lies within
        ``half length + search_radius`` of its midpoint. Exact test:
        :func:`_cylinder_blocked` (radius ``cylinder_radius``, inclusive, in
        the pair dtype, so float32 in v2) or :func:`_sphere_blocked` (float64,
        radius ``vdw_scale * r_vdW + vdw_probe``). The start atom itself never
        blocks; its residue is ignored if ``ctx['exclude_own_residue']``.

        :param numpy.ndarray sub: Start-atom indices of this chunk.
        :param numpy.ndarray i: Pair start indices (local to ``sub``).
        :param numpy.ndarray g: Pair glycan indices.
        :param numpy.ndarray dist: Pair distances.
        :param numpy.ndarray P: Start coordinates of ``sub`` (pair dtype).
        :param dict ctx: Output of :meth:`_blocking_context`.
        :param int chunk: Pairs per batch.
        :return: Lists of ``(n, 3)`` blocker rows and float64 distances.
        :rtype: tuple[list, list]
        """
        cyl = ctx["cylinder"]
        B, btree = ctx["B"], ctx["btree"]
        P64 = P.astype(np.float64, copy=False)
        G64 = ctx["G64"]
        # exact-test coordinates: pair dtype for the cylinder (GLYCO-2 float32),
        # float64 for the sphere test
        P_test, G_test = (P, ctx["G"]) if cyl else (P64, G64)
        if not cyl and ctx["grid"] is not None:
            return self._grid_hits(sub, i, g, dist, P64, ctx)
        reach = ctx["search_radius"] + _KD_PAD
        kw = self._kd_query_kwargs()
        blocker_ix = self.blocker_atoms.ix
        sub_res = self._start_resindex[sub]
        sub_ix = self.start_atoms.ix[sub]

        out, dout = [], []
        for s in range(0, len(i), chunk):
            ic, gc, dc = i[s:s + chunk], g[s:s + chunk], dist[s:s + chunk]

            # broad phase around each segment midpoint
            mid = 0.5 * (P64[ic] + G64[gc])
            half = 0.5 * np.linalg.norm(P64[ic] - G64[gc], axis=1)
            cand = btree.query_ball_point(mid, half + reach, **kw)
            counts = np.fromiter(map(len, cand), dtype=np.intp, count=len(cand))
            if counts.sum() == 0:
                continue
            jj = np.concatenate(cand).astype(np.intp, copy=False)
            rep = np.repeat(np.arange(len(ic)), counts)

            # the start atom itself never blocks; optionally its residue
            mask = blocker_ix[jj] != sub_ix[ic[rep]]
            if ctx["exclude_own_residue"]:
                mask &= self._blocker_resindex[jj] != sub_res[ic[rep]]
            jj, rep = jj[mask], rep[mask]
            if len(jj) == 0:
                continue

            i_r, g_r = ic[rep], gc[rep]
            if cyl:
                hit = _cylinder_blocked(
                    P_test, G_test, B, i_r, g_r, jj, ctx["radius"])
            else:
                hit = _sphere_blocked(
                    P_test, G_test, B, i_r, g_r, jj, ctx["R2"][jj],
                    ctx["exclude_start_overlap"],
                )
            if hit.any():
                out.append(np.stack([sub[i_r[hit]], jj[hit], g_r[hit]], axis=1))
                dout.append(dc[rep][hit].astype(np.float64))
        return out, dout

    def _iter_blocked_chunks(
            self, start_idx, ctx, start_chunk=128, chunk=2000):
        """
        Yield cutoff pairs and their blockers per start chunk.

        Keep ``start_chunk`` small: the cutoff pairs of one chunk (Python
        neighbour lists and pair arrays) are the per-frame memory peak, which
        was about 1.3 GB per frame at 2000 starts on the HIV system.

        :return: Generator of ``(start_ids, gly_ids, rows, dists)``.
        :rtype: collections.abc.Iterator[tuple]
        """
        no_rows = np.empty((0, 3), dtype=np.intp)
        no_dist = np.empty(0, dtype=np.float64)
        for s0 in range(0, len(start_idx), start_chunk):
            sub = start_idx[s0:s0 + start_chunk]
            i, g, dist, P, _ = self._cutoff_pairs(sub, ctx=ctx)
            if len(i) == 0:
                continue
            rows, dists = no_rows, no_dist
            if ctx["btree"] is not None:
                out, dout = self._blocking_hits(sub, i, g, dist, P, ctx, chunk)
                if out:
                    rows, dists = np.concatenate(out), np.concatenate(dout)
            yield sub[i].astype(np.int64), g.astype(np.int64), rows, dists

    @staticmethod
    def _sort_blockers(row_parts, dist_parts):
        """
        Concatenate blockers and lexsort them by (start, blocker, glycan).

        :rtype: tuple[numpy.ndarray, numpy.ndarray]
        """
        if not row_parts:
            return np.empty((0, 3),
                            dtype=np.intp), np.empty(0, dtype=np.float64)
        res, dres = np.concatenate(row_parts), np.concatenate(dist_parts)
        order = np.lexsort((res[:, 2], res[:, 1], res[:, 0]))
        return res[order], dres[order]

    def get_blockers(
        self, start_idx=None, mode=None, blocking=None,
        exclude_own_residue=None, exclude_start_overlap=True, *,
        frame_index=None,
    ):
        """
        Blocking atoms of every (start atom, glycan atom) cutoff pair of one
        analyzed frame.

        Surface residues and coordinates always come from the same frame:
        the trajectory is moved to ``frame_index`` for the computation and
        restored afterwards.

        :param start_idx: Indices into ``start_atoms``; None uses the surface
            start atoms of the frame.
        :type start_idx: numpy.ndarray or None
        :param mode: None follows the run.
        :type mode: str or None
        :param blocking: ``'vdw'`` or ``'cylinder'``; None follows the run.
        :type blocking: str or None
        :param exclude_own_residue: None means True, except False in v2.
        :type exclude_own_residue: bool or None
        :param bool exclude_start_overlap: vdW only.
        :param frame_index: Analyzed-frame index (negative counts from the
            end); None means the last analyzed frame.
        :type frame_index: int or None
        :return: ``(blockers, distances)``: (n, 3) rows ``[start idx,
            blocker idx, glycan idx]`` and float64 pair distances.
        :rtype: tuple[numpy.ndarray, numpy.ndarray]
        :raises RuntimeError: Before :meth:`run`.
        :raises ValueError: For the box test (no blocking atoms), or an
            invalid mode / blocking combination.
        :raises IndexError: ``frame_index`` out of range (library use).
        """
        k, _ = self._output_frame(frame_index)
        mode, blocking = self._resolve_test(mode, blocking)
        self._require_blocking_atoms(blocking)

        # default options: the run cache of _frame_result is valid
        if start_idx is None and exclude_own_residue is None and \
                exclude_start_overlap:
            *_, blockers, dists = self._frame_result(
                k, mode, blocking, need_blockers=True)
            return blockers, dists

        with self._at_analyzed_frame(k):
            if start_idx is None:
                start_idx = self.surface_start_indices(k)
            *_, blockers, dists = self._visibility(
                start_idx, mode, blocking,
                exclude_own_residue=exclude_own_residue,
                exclude_start_overlap=exclude_start_overlap,
            )
        return blockers, dists

    @staticmethod
    def _require_blocking_atoms(blocking):
        """:raises ValueError: For the box test, which identifies no blocking
        atoms."""
        if blocking == "box":
            raise ValueError(
                "the v1 box test does not identify blocking atoms; "
                "pass mode='default' or mode='v2'")

    @staticmethod
    def _residue_keys(atom_group):
        """
        (resname, chain, resid+icode) per atom, as the legacy scripts key
        residues.

        :rtype: list[tuple[str, str, str]]
        """
        try:
            chains = [str(c).strip() for c in atom_group.chainIDs]
        except (AttributeError, mda.exceptions.NoDataError):
            chains = [""] * len(atom_group)
        return [
            (str(resname).strip(), chain_id, str(label))
            for resname, chain_id, label in zip(
                atom_group.resnames, chains, _resid_labels(atom_group))
        ]

    def _visibility(self, start_idx, mode, blocking, **ctx_kwargs):
        """
        Residue-level visibility for the current trajectory frame.

        :param numpy.ndarray start_idx: Indices into ``start_atoms``.
        :param str mode: Resolved counting mode.
        :param str blocking: Resolved blocking test.
        :param ctx_kwargs: exclude_own_residue / exclude_start_overlap for
        :meth:`_blocking_context` (vdW / cylinder only).
        :return: ``(cand_keys, vis_keys, n_blocked, mean_blocked_distance,
            blockers, distances)``; keys are ``residue_row * n_gly + glycan``;
            blockers / distances are None for the box test.
        :rtype: tuple
        """
        if blocking == "box":
            cand, vis, n_blocked, mean_d = self._box_visibility(start_idx)
            return cand, vis, n_blocked, mean_d, None, None

        start_idx = np.asarray(start_idx, dtype=np.intp)
        n_gly = len(self.gly_atoms)
        no_keys = np.empty(0, dtype=np.int64)
        if len(start_idx) == 0 or n_gly == 0:
            blockers, dists = self._sort_blockers([], [])
            return no_keys, no_keys, 0, np.nan, blockers, dists

        ctx = self._blocking_context(mode, blocking, **ctx_kwargs)
        cand_parts, vis_parts, row_parts, dist_parts = [], [], [], []
        for start_ids, gly_ids, rows, d in self._iter_blocked_chunks(start_idx,
                                                                     ctx):
            pair_key = start_ids * n_gly + gly_ids
            res_rows = self._start_res_row[start_ids].astype(np.int64)
            cand_parts.append(np.unique(res_rows * n_gly + gly_ids))
            if len(rows):
                blocked = np.unique(
                    rows[:, 0].astype(np.int64) * n_gly +
                    rows[:, 2].astype(np.int64))
                keep = ~np.isin(pair_key, blocked)
                res_rows, vis_gly = res_rows[keep], gly_ids[keep]
                row_parts.append(rows)
                dist_parts.append(d)
            else:
                vis_gly = gly_ids
            vis_parts.append(np.unique(res_rows * n_gly + vis_gly))

        cand = np.unique(np.concatenate(cand_parts)) if cand_parts else no_keys
        vis = np.unique(np.concatenate(vis_parts)) if vis_parts else no_keys
        blockers, dists = self._sort_blockers(row_parts, dist_parts)
        n_blocked, mean_d = self._blocked_stats(blockers, dists)
        return cand, vis, n_blocked, mean_d, blockers, dists

    def _blocked_stats(self, blockers, dists):
        """
        Unique blocked (start, glycan) pairs and their mean distance.

        :rtype: tuple[int, float]
        """
        if len(blockers) == 0:
            return 0, np.nan
        n_gly = len(self.gly_atoms)
        key = blockers[:, 0].astype(np.int64) * n_gly + blockers[:, 2].astype(
            np.int64)
        _, first = np.unique(key, return_index=True)
        return len(first), float(dists[first].mean())

    def _box_visibility(self, start_idx=None, workers=None, starts_per_task=32):
        """
        Original GLYCO v1 box test (cutoff ``int(distance_cutoff)``, strict
         '<').

        Runs :func:`box_pairs` (Numba), parallel over chunks of
        ``starts_per_task`` start atoms; the per-chunk distance sums are
        added in chunk order, as in the legacy process pool.

        :param start_idx: Indices into ``start_atoms``; None uses the surface
            start atoms of the current frame.
        :type start_idx: numpy.ndarray or None
        :param workers: Numba threads; None uses ``n_workers``.
        :type workers: int or None
        :param int starts_per_task: Start atoms per chunk.
        :return: ``(cand_keys, vis_keys, n_blocked, mean_blocked_distance)``
        :rtype: tuple[numpy.ndarray, numpy.ndarray, int, float]
        """
        if start_idx is None:
            start_idx = self.surface_start_indices()
        empty = np.empty(0, dtype=np.int64)
        n_gly = len(self.gly_atoms)
        if len(start_idx) == 0 or n_gly == 0:
            return empty, empty, 0, np.nan

        if self._start_residue_keys is None:
            self._start_residue_keys = self._residue_keys(self.start_atoms)
            self._blocker_residue_keys = self._residue_keys(self.blocker_atoms)
            # one shared dict: equal (resname, chain, resid) keys -> equal ids
            ids = {}
            self._start_res_id = np.array(
                [ids.setdefault(k, len(ids)) for k in self._start_residue_keys],
                dtype=np.int64,
            )
            self._blocker_res_id = np.array(
                [
                    ids.setdefault(k, len(ids))
                    for k in self._blocker_residue_keys
                ], dtype=np.int64,
            )

        start_idx = np.asarray(start_idx, dtype=np.int64)
        P = _legacy_coords(self.start_atoms.positions[start_idx])
        G = _legacy_coords(self.gly_atoms.positions)
        B = _legacy_coords(self.blocker_atoms.positions)

        if workers is None:
            workers = self._n_workers(processes=True)
        set_box_threads(workers)
        status, n_blk, d_sum = box_pairs(
            P, self._start_res_id[start_idx], G, B, self._blocker_res_id,
            *build_box_grid(B),  # blockers move, so rebuild per frame
            float(int(self.distance_cutoff)),  # v1: int(cutoff), strict '<'
            _BOX_PREFILTER_EPS, starts_per_task,
        )

        si, gi = np.nonzero(status)
        keys = self._start_res_row[start_idx][si].astype(np.int64) * n_gly + gi
        cand_keys = np.unique(keys)
        vis_keys = np.unique(keys[status[si, gi] == 1])
        n_blocked = int(n_blk.sum())
        dist_sum = sum(float(x) for x in d_sum)  # chunk order, as before
        mean_d = dist_sum / n_blocked if n_blocked else np.nan
        return cand_keys, vis_keys, n_blocked, mean_d

    def _counts_from_visible_keys(self, vis_keys):
        """
        Per-CA counts from visible ``residue_row * n_gly + glycan`` keys.

        :rtype: numpy.ndarray of int
        """
        counts = np.zeros(len(self.prot_atoms), dtype=np.int64)
        if len(vis_keys):
            n_gly = len(self.gly_atoms)
            per_res = np.bincount(vis_keys // n_gly, minlength=self._n_res_rows)
            counts = per_res[self._prot_atom_res_row].astype(np.int64)
        return counts
