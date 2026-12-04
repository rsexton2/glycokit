import functools
import glob
import importlib.util
import math
import os
import platform
import sys
import warnings
from importlib import metadata
from itertools import chain
from pathlib import Path
from types import MappingProxyType

import MDAnalysis as mda
import numba
import numpy as np
import scipy
from numba import njit, prange

from glycokit.viewers import scripts as vs
from glycokit.config import VMD_SCRIPT_NAME  # add to the existing import
from glycokit.config import (
    _BLOCKING_TESTS, _BOX_PREFILTER_EPS, _HYDROGEN_NAME, DEFAULT_OUTDIR_NAME,
    OUTPUT_FILES,
)
from glycokit.console import error, info, style
from glycokit.parsers import base_parser

# Per-process state of the reference (pure-Python) GLYCO v1 box test
_BOX_STATE = {}
_DEVICES = ("auto", "cpu", "gpu")
_GPU_MODES = ("default", )

# ============= Helpers =============


def _has_matplotlib():
    return importlib.util.find_spec("matplotlib") is not None


def prepare_plotting(fail):
    """
    CLI only: fail early if matplotlib is missing, and use the Agg backend
    unless the user set MPLBACKEND.

    :param callable fail: Called with a message if matplotlib is missing.
    """
    if not _has_matplotlib():
        fail("--write-plots needs matplotlib (pip install matplotlib)")
    os.environ.setdefault("MPLBACKEND", "Agg")


def _fmt_float(value):
    """Format a float for the CSV outputs (``nan`` stays ``nan``)."""
    return f"{float(value):.6g}"


def _package_versions():
    """Versions recorded in run_config.json."""
    try:
        glycokit_version = metadata.version("glycokit")
    except metadata.PackageNotFoundError:
        glycokit_version = None
    return {
        "python": platform.python_version(),
        "glycokit": glycokit_version,
        "MDAnalysis": mda.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "numba": numba.__version__,
    }


def _resid_labels(ag):
    """
    PDB-style residue numbers including the insertion code ('52', '52A').

    :param ag: Atoms to label.
    :type ag: MDAnalysis.core.groups.AtomGroup
    :rtype: numpy.ndarray (dtype object)
    """
    resids = np.asarray(ag.resids)
    try:
        icodes = [str(i).strip() for i in ag.icodes]
    except (AttributeError, mda.exceptions.NoDataError):
        icodes = [""] * len(resids)
    return np.asarray(
        [f"{int(r)}{i}" for r, i in zip(resids, icodes)], dtype=object)


def _cylinder_blocked(P, G, B, i, g, j, r):
    """
    GLYCO-2 ``c_count_points`` cylinder test.

    True where blocker ``B[j]`` lies inside the cylinder of radius ``r``
    around the segment ``G[g] -> P[i]``. End caps are strict; the radius is
    inclusive. float32 ``P``/``G`` reproduce GLYCO-2, float64 give the
    default test.

    :param numpy.ndarray P: Start-atom coordinates, shape (n, 3).
    :param numpy.ndarray G: Glycan-atom coordinates, shape (m, 3).
    :param numpy.ndarray B: Blocker coordinates, shape (k, 3).
    :param numpy.ndarray i: Row indices into ``P``.
    :param numpy.ndarray g: Row indices into ``G``.
    :param numpy.ndarray j: Row indices into ``B``.
    :param float r: Cylinder radius in Å.
    :return: Boolean mask, one entry per (i, g, j) triple.
    :rtype: numpy.ndarray
    """
    vec = P[i] - G[g]  # pt2 - pt1
    const = np.asarray(r, dtype=vec.dtype) * np.linalg.norm(vec, axis=1)
    q_pt1 = B[j] - G[g]
    q_pt2 = B[j] - P[i]
    return (
        (np.einsum("ij,ij->i", q_pt1, vec) > 0)
        & (np.einsum("ij,ij->i", q_pt2, vec) < 0)
        & (np.linalg.norm(np.cross(q_pt1, vec), axis=1) <= const))


@njit(cache=True)
def _sphere_kernel(P, G, B, i, g, j, R2, exclude_start_overlap):
    """
    Compiled sphere test, one triple at a time (see :func:`_sphere_blocked`).

    Same arithmetic as :func:`_sphere_blocked_numpy`: segment parameter
    clipped to [0, 1], squared distance to the closest point compared with
    ``R2`` (inclusive), and the start-overlap exclusion.
    """
    out = np.empty(len(i), dtype=np.bool_)
    for k in range(len(i)):
        pi, gi, bj = i[k], g[k], j[k]
        px, py, pz = P[pi, 0], P[pi, 1], P[pi, 2]
        dx, dy, dz = G[gi, 0] - px, G[gi, 1] - py, G[gi, 2] - pz
        cx, cy, cz = B[bj, 0] - px, B[bj, 1] - py, B[bj, 2] - pz
        seg_len2 = max(dx * dx + dy * dy + dz * dz, 1e-12)
        t = (cx * dx + cy * dy + cz * dz) / seg_len2
        t = min(max(t, 0.0), 1.0)
        ex, ey, ez = cx - t * dx, cy - t * dy, cz - t * dz
        hit = ex * ex + ey * ey + ez * ez <= R2[k]
        if exclude_start_overlap:
            hit = hit and (cx * cx + cy * cy + cz * cz > R2[k])
        out[k] = hit
    return out


def _sphere_blocked(P, G, B, i, g, j, R2, exclude_start_overlap=True):
    """
    Van der Waals sphere test (compiled; same result as
    :func:`_sphere_blocked_numpy`).

    :param numpy.ndarray P: Start-atom coordinates, shape (n, 3).
    :param numpy.ndarray G: Glycan-atom coordinates, shape (m, 3).
    :param numpy.ndarray B: Blocker coordinates, shape (k, 3).
    :param numpy.ndarray i: Row indices into ``P``.
    :param numpy.ndarray g: Row indices into ``G``.
    :param numpy.ndarray j: Row indices into ``B``.
    :param numpy.ndarray R2: Squared effective radius per triple.
    :param bool exclude_start_overlap: Ignore blockers overlapping the start atom.
    :return: Boolean mask, one entry per triple.
    :rtype: numpy.ndarray
    """
    return _sphere_kernel(
        np.ascontiguousarray(P, dtype=np.float64),
        np.ascontiguousarray(G, dtype=np.float64),
        np.ascontiguousarray(B, dtype=np.float64),
        np.asarray(i, dtype=np.intp), np.asarray(g, dtype=np.intp),
        np.asarray(j, dtype=np.intp),
        np.ascontiguousarray(R2, dtype=np.float64),
        bool(exclude_start_overlap))


def _sphere_blocked_numpy(P, G, B, i, g, j, R2, exclude_start_overlap=True):
    """
    Van der Waals sphere test, vectorised NumPy (reference for the kernel).

    True where the closed segment ``P[i] -> G[g]`` touches the sphere of
    squared radius ``R2`` around ``B[j]``. With ``exclude_start_overlap``,
    blockers whose sphere already contains the start atom never block.

    :param numpy.ndarray P: Start-atom coordinates, shape (n, 3).
    :param numpy.ndarray G: Glycan-atom coordinates, shape (m, 3).
    :param numpy.ndarray B: Blocker coordinates, shape (k, 3).
    :param numpy.ndarray i: Row indices into ``P``.
    :param numpy.ndarray g: Row indices into ``G``.
    :param numpy.ndarray j: Row indices into ``B``.
    :param numpy.ndarray R2: Squared effective radius per (i, g, j) triple.
    :param bool exclude_start_overlap: Ignore blockers overlapping the start atom.
    :return: Boolean mask, one entry per triple.
    :rtype: numpy.ndarray
    """
    p = P[i]
    d = G[g] - p  # start -> glycan
    cp = B[j] - p
    seg_len2 = np.maximum(np.einsum("ij,ij->i", d, d), 1e-12)
    t = np.clip(np.einsum("ij,ij->i", cp, d) / seg_len2, 0.0, 1.0)
    diff = cp - t[:, None] * d
    hit = np.einsum("ij,ij->i", diff, diff) <= R2
    if exclude_start_overlap:
        hit &= np.einsum("ij,ij->i", cp, cp) > R2
    return hit


def _build_blocker_grid(B, cell):
    """
    Uniform grid over blocker coordinates, for :func:`_grid_sphere_hits`.

    :param numpy.ndarray B: Blocker coordinates, shape (k, 3), k >= 1.
    :param float cell: Cell edge in Å (>= twice the largest blocker radius).
    :return: ``(origin, dims, order, cell_start)``: origin (3,), grid
        dimensions (3,), blocker indices sorted by cell, and the start offset of
        each cell in ``order`` (length ncells + 1).
    :rtype: tuple[numpy.ndarray, ...]
    """
    B = np.ascontiguousarray(B, dtype=np.float64)
    origin = B.min(axis=0) - cell
    dims = np.floor((B.max(axis=0) - origin) / cell).astype(np.int64) + 2
    c = np.floor((B - origin) / cell).astype(np.int64)
    flat = c[:, 0] + dims[0] * (c[:, 1] + dims[1] * c[:, 2])
    order = np.argsort(flat, kind="stable").astype(np.int64)
    counts = np.bincount(flat, minlength=int(np.prod(dims)))
    cell_start = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return origin, dims, order, cell_start


@njit(cache=True)
def _grid_sphere_hits(P, G, B, R2, origin, cell, dims, order, cell_start,
                      ip, gp, exclude_start_overlap):
    """
    Sphere-test hits over all (start, glycan) pairs, found through a grid.

    For each pair the segment is sampled every ``cell`` Å; the blockers in the
    3x3x3 cells around each sample are tested exactly (same arithmetic as
    :func:`_sphere_kernel`). This finds every blocker that touches the segment
    when ``cell >= 2 * max(radius)``, because a blocker within ``R`` of a point
    of the segment lies within ``R + cell/2 <= cell`` of the nearest sample.

    :return: ``(pair, blocker)`` index arrays of the hits, pair-major.
    :rtype: tuple[numpy.ndarray, numpy.ndarray]
    """
    n_blk = B.shape[0]
    stamp = np.full(n_blk, -1, dtype=np.int64)  # last pair that tested b
    cap = 1024
    hit_k = np.empty(cap, dtype=np.int64)
    hit_b = np.empty(cap, dtype=np.int64)
    nh = 0
    nx, ny, nz = dims[0], dims[1], dims[2]
    for k in range(len(ip)):
        pi, gi = ip[k], gp[k]
        ax, ay, az = P[pi, 0], P[pi, 1], P[pi, 2]
        dx, dy, dz = G[gi, 0] - ax, G[gi, 1] - ay, G[gi, 2] - az
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        n_steps = max(1, int(math.ceil(length / cell)))
        for s in range(n_steps + 1):
            t = s / n_steps
            qx, qy, qz = ax + t * dx, ay + t * dy, az + t * dz
            cx = int(math.floor((qx - origin[0]) / cell))
            cy = int(math.floor((qy - origin[1]) / cell))
            cz = int(math.floor((qz - origin[2]) / cell))
            for ox in range(-1, 2):
                x = cx + ox
                if x < 0 or x >= nx:
                    continue
                for oy in range(-1, 2):
                    y = cy + oy
                    if y < 0 or y >= ny:
                        continue
                    for oz in range(-1, 2):
                        z = cz + oz
                        if z < 0 or z >= nz:
                            continue
                        c = x + nx * (y + ny * z)
                        for idx in range(cell_start[c], cell_start[c + 1]):
                            b = order[idx]
                            if stamp[b] == k:
                                continue
                            stamp[b] = k
                            cx_, cy_, cz_ = B[b, 0] - ax, B[b, 1] - ay, B[b, 2] - az
                            seg2 = max(dx * dx + dy * dy + dz * dz, 1e-12)
                            tt = (cx_ * dx + cy_ * dy + cz_ * dz) / seg2
                            tt = min(max(tt, 0.0), 1.0)
                            ex = cx_ - tt * dx
                            ey = cy_ - tt * dy
                            ez = cz_ - tt * dz
                            hit = ex * ex + ey * ey + ez * ez <= R2[b]
                            if hit and exclude_start_overlap:
                                hit = (cx_ * cx_ + cy_ * cy_ + cz_ * cz_) > R2[b]
                            if hit:
                                if nh == cap:
                                    cap *= 2
                                    hit_k = np.resize(hit_k, cap)
                                    hit_b = np.resize(hit_b, cap)
                                hit_k[nh] = k
                                hit_b[nh] = b
                                nh += 1
    return hit_k[:nh], hit_b[:nh]


def _first_altloc(ag):
    """
    Keep blank altlocs plus the first altloc letter seen in each residue.

    :param ag: Atoms to filter.
    :type ag: MDAnalysis.core.groups.AtomGroup
    :rtype: MDAnalysis.core.groups.AtomGroup
    """
    try:
        alt = np.asarray(ag.altLocs, dtype=str)
    except (AttributeError, mda.exceptions.NoDataError):
        return ag
    keep = np.ones(len(ag), dtype=bool)
    first = {}
    for k, (res, a) in enumerate(zip(ag.resindices, alt)):
        if a.strip():
            first.setdefault(res, a)
            keep[k] = a == first[res]
    return ag[keep]


def _legacy_coords(positions):
    """
    float64 coordinates as GLYCO v1 parses them (``float(line[30:38])``).

    :param numpy.ndarray positions: Coordinates, shape (n, 3).
    :rtype: numpy.ndarray
    """
    return np.round(np.asarray(positions, dtype=np.float64), 3)


# ============= GLYCO v1 box test: reference implementation =============
# Pure Python, kept as the parity reference for box_pairs (see tests).


def _build_x_buckets(positions):
    """
    Reproduce glyco_mod.py's integer-x index (``gen_pro_dict``'s outdict2).

    :param numpy.ndarray positions: Coordinates, shape (n, 3).
    :return: Mapping ``int(x) -> tuple of row indices``.
    :rtype: dict[int, tuple[int, ...]]
    """
    positions = np.asarray(positions, dtype=np.float64)
    buckets = {}
    if positions.size:
        for index, x in enumerate(positions[:, 0].tolist()):
            buckets.setdefault(int(x), []).append(index)
    return {key: tuple(value) for key, value in buckets.items()}


def _init_box_worker(
    start_positions, start_rows, start_residue_keys, gly_positions,
    blocker_positions, blocker_residue_keys, blocker_x_buckets, cutoff, n_gly,
):
    """
    Initialize the reference box test with plain NumPy/Python data.

    :param numpy.ndarray start_positions: Start coordinates, shape (n, 3).
    :param numpy.ndarray start_rows: Residue row of each start atom.
    :param list start_residue_keys: (resname, chain, resid+icode) per start.
    :param numpy.ndarray gly_positions: Glycan coordinates, shape (m, 3).
    :param numpy.ndarray blocker_positions: Blocker coordinates, shape (k, 3).
    :param list blocker_residue_keys: Residue key per blocker atom.
    :param dict blocker_x_buckets: Output of :func:`_build_x_buckets`.
    :param float cutoff: Distance cutoff (GLYCO v1: ``int(cutoff)``).
    :param int n_gly: Number of glycan atoms.
    """
    _BOX_STATE.clear()
    _BOX_STATE.update(
        start_positions=np.asarray(start_positions, dtype=np.float64),
        start_rows=np.asarray(start_rows, dtype=np.int64),
        start_residue_keys=[tuple(k) for k in start_residue_keys],
        gly_positions=np.asarray(gly_positions, dtype=np.float64),
        blocker_positions=np.asarray(blocker_positions, dtype=np.float64),
        blocker_residue_keys=[tuple(k) for k in blocker_residue_keys
                              ], blocker_x_buckets=blocker_x_buckets,
        cutoff=float(cutoff), n_gly=int(n_gly),
    )


def _box_chunk(start_range):
    """
    GLYCO v1 ``check_protein()`` for a range of (local) start atoms.

    :param tuple start_range: Half-open range ``(lo, hi)``.
    :return: (candidate keys, visible keys, number of blocked pairs, sum of
        blocked pair distances); keys are ``residue_row * n_gly + glycan``.
    :rtype: tuple[numpy.ndarray, numpy.ndarray, int, float]
    """
    s = _BOX_STATE
    P, rows, skeys = s["start_positions"], s["start_rows"], s[
        "start_residue_keys"]
    G, B, bkeys = s["gly_positions"], s["blocker_positions"], s[
        "blocker_residue_keys"]
    buckets, cutoff, n_gly = s["blocker_x_buckets"], s["cutoff"], s["n_gly"]

    lo, hi = start_range
    candidate_keys, visible_keys = set(), set()
    n_blocked = 0
    blocked_distance_sum = 0.0

    for si in range(lo, hi):
        p = P[si]
        row = int(rows[si])
        own = skeys[si]

        # vectorized prefilter; the exact v1 test follows per pair
        d = G - p
        approx = np.sqrt(np.einsum("ij,ij->i", d, d))
        for gi in np.flatnonzero(approx < cutoff + _BOX_PREFILTER_EPS).tolist():
            difference = G[gi] - p
            distance = float(np.linalg.norm(difference))
            if distance >= cutoff:  # GLYCO: distance < cutoff
                continue

            key = row * n_gly + gi
            candidate_keys.add(key)
            if distance == 0.0:  # check_protein(): visible
                visible_keys.add(key)
                continue

            blocked = False
            for t in np.arange(0.0, 1.0, 1.0 / distance):
                point = p + t * difference
                x, y, z = int(point[0]), int(point[1]), int(point[2])
                for bi in chain(buckets.get(x, ()), buckets.get(x - 1, ()),
                                buckets.get(x + 1, ())):
                    bx, by, bz = B[bi]
                    if (abs(y - by) <= 1.0 and abs(z - bz) <= 1.0
                            and abs(x - bx) <= 1.0 and bkeys[bi] != own):
                        blocked = True
                        break
                if blocked:
                    break

            if blocked:
                n_blocked += 1
                blocked_distance_sum += distance
            else:
                visible_keys.add(key)

    return (
        np.asarray(sorted(candidate_keys), dtype=np.int64),
        np.asarray(sorted(visible_keys),
                   dtype=np.int64), n_blocked, blocked_distance_sum,
    )


# ============= GLYCO v1 box test: Numba implementation =============


def set_box_threads(n):
    """
    Set the Numba thread count for :func:`box_pairs`.

    Clamped to ``[1, NUMBA_NUM_THREADS]``: :func:`numba.set_num_threads`
    raises ``ValueError`` above the launched pool size.

    :param int n: Requested threads.
    """
    numba.set_num_threads(max(1, min(int(n), numba.config.NUMBA_NUM_THREADS)))  # pylint: disable=no-member


def build_box_grid(B):
    """
    Dense cell list of blockers keyed ``(int(bx), floor(by), floor(bz))``.

    x is truncated toward zero like the legacy ``int()`` buckets; y and z
    use floor. The 3x3x3 scan in :func:`_box_blocked` therefore finds a
    superset of the legacy candidates, and the exact test decides.

    :param numpy.ndarray B: Blocker coordinates, shape (k, 3).
    :return: ``(lo, dims, order, cell_start, cell_end)``
    :rtype: tuple[numpy.ndarray, ...]
    """
    if len(B) == 0:
        z = np.zeros(3, np.int64)
        e = np.empty(0, np.int64)
        return z, z, e, e, e
    ix = B[:, 0].astype(np.int64)  # trunc, like int()
    iy = np.floor(B[:, 1]).astype(np.int64)
    iz = np.floor(B[:, 2]).astype(np.int64)
    lo = np.array([ix.min(), iy.min(), iz.min()], np.int64)
    dims = np.array([ix.max(), iy.max(), iz.max()], np.int64) - lo + 1
    cid = ((ix - lo[0]) * dims[1] + (iy - lo[1])) * dims[2] + (iz - lo[2])
    order = np.argsort(cid, kind="stable")
    cells = np.arange(int(dims.prod()), dtype=np.int64)
    cs = np.searchsorted(cid[order], cells, "left")
    ce = np.searchsorted(cid[order], cells, "right")
    return lo, dims, order, cs, ce


@njit(cache=True)
def _box_blocked(p, diff, dist, own, B, b_id, lo, dims, order, cs, ce):
    """Exact GLYCO v1 box test for one (start, glycan) pair."""
    step = 1.0 / dist
    n = int(math.ceil(1.0 / step))  # == len(np.arange(0.0, 1.0, step))
    for k in range(n):
        t = k * step  # arange fills start + k*delta
        x = int(p[0] + t * diff[0])  # int() truncates toward zero
        y = int(p[1] + t * diff[1])
        z = int(p[2] + t * diff[2])
        for cx in range(x - 1, x + 2):
            gx = cx - lo[0]
            if gx < 0 or gx >= dims[0]:
                continue
            for cy in range(y - 1, y + 2):
                gy = cy - lo[1]
                if gy < 0 or gy >= dims[1]:
                    continue
                for cz in range(z - 1, z + 2):
                    gz = cz - lo[2]
                    if gz < 0 or gz >= dims[2]:
                        continue
                    c = (gx * dims[1] + gy) * dims[2] + gz
                    for s in range(cs[c], ce[c]):
                        bi = order[s]
                        if (abs(y - B[bi, 1]) <= 1.0
                                and abs(z - B[bi, 2]) <= 1.0
                                and abs(x - B[bi, 0]) <= 1.0
                                and b_id[bi] != own):
                            return True
    return False


@njit(parallel=True, cache=True)
def box_pairs(
        P, own_id, G, B, b_id, lo, dims, order, cs, ce, cutoff, eps, per_task):
    """
    GLYCO v1 box test for every (start, glycan) pair, parallel over chunks.

    :return: ``(status, n_blocked_per_chunk, dist_sum_per_chunk)``; status
        is 0 (outside cutoff), 1 (visible) or 2 (blocked), shape
        (n_starts, n_glycan).
    """
    n_s, n_g = P.shape[0], G.shape[0]
    n_chunks = (n_s + per_task - 1) // per_task
    status = np.zeros((n_s, n_g), np.int8)
    n_blk = np.zeros(n_chunks, np.int64)
    d_sum = np.zeros(n_chunks)
    lim = cutoff + eps
    for ci in prange(n_chunks):  # pylint: disable=not-an-iterable
        diff = np.empty(3)
        acc = 0.0
        nb = 0
        for si in range(ci * per_task, min((ci + 1) * per_task, n_s)):
            p = P[si]
            own = own_id[si]
            for gi in range(n_g):
                a = G[gi, 0] - p[0]
                b = G[gi, 1] - p[1]
                c = G[gi, 2] - p[2]
                if not math.sqrt(a * a + b * b + c * c) < lim:
                    continue  # conservative prefilter
                diff[0] = a
                diff[1] = b
                diff[2] = c
                d = math.sqrt(np.dot(diff, diff))  # must match np.linalg.norm
                if d >= cutoff:  # GLYCO: distance < cutoff
                    continue
                if d == 0.0 or not _box_blocked(p, diff, d, own, B, b_id, lo,
                                                dims, order, cs, ce):
                    status[si, gi] = 1
                else:
                    status[si, gi] = 2
                    nb += 1
                    acc += d
        n_blk[ci] = nb
        d_sum[ci] = acc
    return status, n_blk, d_sum


# ============= Atom helpers =============


def pdb_atom_ids(atom_group):
    """
    PDB-style (1-based) serial numbers for every atom in an AtomGroup.

    :param atom_group: Atoms to number.
    :type atom_group: MDAnalysis.core.groups.AtomGroup
    :rtype: numpy.ndarray of int64
    """
    try:
        return np.asarray(atom_group.ids, dtype=np.int64)
    except (AttributeError, mda.exceptions.NoDataError):
        return np.asarray(atom_group.indices, dtype=np.int64) + 1


def heavy_atoms(ag, legacy=False):
    """
    Return ``ag`` without hydrogens.

    Default: element H/D, or a name starting with H after optional digits.
    ``legacy=True``: the original GLYCO filter, dropping every atom with an
    'H' anywhere in its name (also NH1, OH, CH2, ...).

    :param ag: Atoms to filter.
    :type ag: MDAnalysis.core.groups.AtomGroup
    :param bool legacy: Use the original GLYCO name filter.
    :rtype: MDAnalysis.core.groups.AtomGroup
    """
    names = np.asarray(ag.names, dtype=str)
    if legacy:
        is_h = np.fromiter(
            ("H" in n for n in names), dtype=bool, count=len(names))
        return ag[~is_h]
    is_h = np.fromiter(
        (bool(_HYDROGEN_NAME.match(n)) for n in names), dtype=bool,
        count=len(names))
    try:
        elements = np.char.upper(np.asarray(ag.elements, dtype=str))
        is_h |= np.isin(elements, ("H", "D"))
    except (AttributeError, mda.exceptions.NoDataError):
        pass
    return ag[~is_h]


def find_structures(indir, extensions):
    """
    Independent structure files in ``indir`` matching ``extensions``.

    :param str indir: Directory to search (non-recursive).
    :param list[str] extensions: Extensions without the leading dot.
    :rtype: list[str]
    """
    files = []
    for ext in extensions:
        files.extend(sorted(glob.glob(os.path.join(indir, f"*.{ext}"))))
    return list(dict.fromkeys(files))


# ============= Argument validation =============


@functools.lru_cache(maxsize=1)
def _parser_defaults():
    """
    Defaults of every :func:`base_parser` destination, built once per process.

    Read-only, because the cached mapping is shared by every caller. Call
    ``_parser_defaults.cache_clear()`` after changing :func:`base_parser`
    at runtime (e.g. in tests).

    :rtype: types.MappingProxyType
    """
    return MappingProxyType(vars(base_parser().parse_args([])))


def _warn_ignored_options(cfg, blocking):
    """Warn about options that have no effect in the chosen mode."""
    defaults = _parser_defaults()

    def changed(name):
        return getattr(cfg, name) != defaults[name]

    ignored = []
    if blocking != "vdw":
        ignored += [
            flag for name, flag in (
                ("vdw_scale", "--vdw-scale"), ("vdw_probe", "--vdw-probe"),
            ) if changed(name)
        ]
    if blocking != "cylinder" and changed("cylinder_radius"):
        ignored.append("--cr")
    if cfg.mode == "default" and cfg.sasa_hetatm:
        ignored.append("--sasa-hetatm")
    if ignored:
        warnings.warn(
            f"{', '.join(ignored)}: no effect with --mode {cfg.mode} "
            f"--blocking {blocking}", stacklevel=3,
        )

    if getattr(cfg, "skip_sasa", False):
        unused = [
            flag for name, flag in (
                ("area_cutoff", "--ac"), ("sasa_probe", "--pr"),
                ("sasa_env", "--sasa-env"), ("sasa_hetatm", "--sasa-hetatm"),
            ) if changed(name)
        ]
        if unused:
            warnings.warn(
                f"{', '.join(unused)}: no effect with --skip-sasa",
                stacklevel=3)
        if cfg.mode != "default":
            warnings.warn(
                f"--skip-sasa with --mode {cfg.mode}: surface residues differ "
                "from the legacy tools, so results will not match them",
                stacklevel=3,
            )


def _validate_inputs(cfg, fail):
    """
    Validate -a/--top, -b/--traj and --indir, and set ``cfg.structures``.

    :param cfg: Parameters to validate (modified in place).
    :type cfg: argparse.Namespace or GlycoAnalysis
    :param callable fail: Called with a message on invalid input; must not
        return.
    """
    top_given = cfg.top is not None
    traj_given = bool(cfg.traj)
    indir_given = cfg.indir is not None

    if not top_given and not indir_given:
        fail("one of -a/--top(+-b/--traj) or --indir must be given")
    if indir_given and (top_given or traj_given):
        fail("--indir is mutually exclusive with -a/--top and -b/--traj")
    if traj_given and not top_given:
        fail("-b/--traj requires -a/--top")

    if top_given:
        if not os.path.isfile(cfg.top):
            fail(f"-a/--top: no such file: {cfg.top!r}")
        for t in cfg.traj or []:
            if not os.path.isfile(t):
                fail(f"-b/--traj: no such file: {t!r}")
        return

    if not os.path.isdir(cfg.indir):
        fail(f"--indir: no such directory: {cfg.indir!r}")
    extensions = [
        e.strip().lstrip(".") for e in cfg.in_types.split(",") if e.strip()
    ]
    structures = find_structures(cfg.indir, extensions)
    if not structures:
        fail(
            f"--indir: no files with extension(s) {extensions} found in {cfg.indir!r}"
        )
    cfg.structures = structures


def _validate_mode(cfg, fail, warn=True):
    """
    Validate --mode and --blocking and return the resolved blocking test.

    :param cfg: Parameters to validate.
    :type cfg: argparse.Namespace or GlycoAnalysis
    :param callable fail: Called with a message on invalid input; must not
        return.
    :param bool warn: Warn about legacy modes on non-PDB inputs.
    :return: The blocking test (``--blocking``, or the mode's default).
    :rtype: str
    """
    if cfg.mode not in _BLOCKING_TESTS:
        fail(
            f"--mode must be one of {sorted(_BLOCKING_TESTS)}, got {cfg.mode!r}"
        )
    allowed = _BLOCKING_TESTS[cfg.mode]
    if cfg.blocking is not None and cfg.blocking not in allowed:
        fail(
            f"--blocking {cfg.blocking} is not available with --mode {cfg.mode} "
            f"(allowed: {', '.join(allowed)})")
    blocking = cfg.blocking or allowed[0]
    if blocking == "box" and cfg.write_blockers:
        fail(
            "--write-blockers is not supported with --mode v1 (the box test "
            "does not identify blocking atoms); --write-excluded is supported")

    if cfg.mode != "default" and warn:
        files = [cfg.top] if cfg.top is not None else list(cfg.structures)
        non_pdb = [
            f for f in files if Path(f).suffix.lower() not in (".pdb", ".ent")
        ]
        if non_pdb:
            warnings.warn(
                f"--mode {cfg.mode} needs PDB record types; may fail for {non_pdb[:3]}",
                stacklevel=3,
            )
    return blocking


def _empty_forward_slice(start, stop, step):
    """True for a non-negative forward --start/--stop/--step that selects no frames."""
    if start is None or stop is None or start < 0 or stop < 0:
        return False
    return (step is None or step > 0) and start >= stop


def _validate_frames(cfg, fail):
    """
    Validate the frame selection and normalize ``cfg.frame_list``.

    :param cfg: Parameters to validate (modified in place).
    :type cfg: argparse.Namespace or GlycoAnalysis
    :param callable fail: Called with a message on invalid input; must not
        return.
    """
    start, stop, step = cfg.frame_start, cfg.frame_stop, cfg.frame_step
    slice_given = any(v is not None for v in (start, stop, step))
    frames_given = bool(cfg.frame_list)

    if frames_given and slice_given:
        fail("--frames is not allowed with --start/--stop/--step")
    if cfg.indir is not None and (frames_given or slice_given):
        fail(
            "--frames/--start/--stop/--step are not meaningful with --indir "
            "(each structure is a single, independent frame)")
    if step is not None and step == 0:
        fail("--step cannot be 0")
    if _empty_forward_slice(start, stop, step):
        fail(f"--start ({start}) must be less than --stop ({stop})")

    if not frames_given:
        cfg.frame_list = None
        return
    try:
        frame_ints = [int(f) for f in cfg.frame_list]
    except (TypeError, ValueError) as exc:
        fail(f"--frames must be integers, got {cfg.frame_list!r}")
        raise AssertionError("fail() must not return") from exc  # unreachable
    if any(f < 0 for f in frame_ints):
        fail("--frames must be non-negative")
    cfg.frame_list = frame_ints


def _validate_numbers(cfg, fail):
    """
    Validate the numeric parameters (cutoffs, radii, probe, worker count).

    ``not value > 0`` is deliberate: unlike ``value <= 0`` it also rejects NaN.

    :param cfg: Parameters to validate.
    :type cfg: argparse.Namespace or GlycoAnalysis
    :param callable fail: Called with a message on invalid input; must not
        return.
    """
    positive = {
        "distance_cutoff": "--dc",
        "area_cutoff": "--ac",
        "cylinder_radius": "--cr",
        "sasa_probe": "--pr",
        "vdw_scale": "--vdw-scale",
    }
    for name, flag in positive.items():
        value = getattr(cfg, name)
        if value is not None and not value > 0:  # pylint: disable=unnecessary-negation
            fail(f"{flag} must be positive, got {value}")

    probe = cfg.vdw_probe
    if probe is not None and not probe >= 0:  # pylint: disable=unnecessary-negation
        fail(f"--vdw-probe must be non-negative, got {probe}")

    n = cfg.n_workers
    if isinstance(n, bool) or not isinstance(n, int) or (n != -1 and n < 1):
        fail(f"--n-workers must be -1 or an integer >= 1, got {n!r}")


def resolve_glycan_selection(universe, gly_sel, fail):
    """
    ``gly_sel``, or the selection from the standardize glycan guesser if empty.

    :param callable fail: Called with a message if nothing is detected.
    :rtype: str
    """
    if gly_sel and gly_sel.strip():
        return gly_sel
    # standardize imports parsers; imported here to keep utils import-light
    # pylint: disable-next=import-outside-toplevel
    from glycokit.standardize import glycan_selection, guess_glycans

    names, _ = guess_glycans(universe)
    selection = glycan_selection(names)
    if not selection:
        fail("--gs not given and no glycan residues were detected; pass --gs")
    info(f"--gs not given: using {style(selection, 'cyan')} (glycan guesser)")
    return selection


def validate_arguments(cfg, fail, check_inputs=True, warn=True):
    """
    Validate and normalize run parameters.

    Sets ``cfg.structures``, normalizes ``cfg.frame_list`` and fills
    ``cfg.outdir`` if empty. ``cfg`` must carry every :func:`base_parser`
    destination.

    :param cfg: Parameters to validate (modified in place).
    :type cfg: argparse.Namespace or GlycoAnalysis
    :param callable fail: Called with a message on invalid input; must not
        return.
    :param bool check_inputs: Also validate input files / directories.
    :param bool warn: Warn about options without effect and non-PDB inputs
        in legacy modes.
    """
    cfg.structures = []
    if check_inputs:
        _validate_inputs(cfg, fail)

    blocking = _validate_mode(cfg, fail, warn)
    _validate_frames(cfg, fail)
    _validate_numbers(cfg, fail)
    _validate_device(cfg, fail)

    if warn:
        _warn_ignored_options(cfg, blocking)
    if not cfg.outdir:
        cfg.outdir = default_outdir(cfg)


# ============= Output directory handling =============


def _ask_yes_no(question):
    """Prompt until the answer is yes or no; EOF or empty means no."""
    while True:
        try:
            answer = input(question).strip().lower()
        except EOFError:
            return False
        if answer in ("y", "yes", "", "n", "no"):
            return answer in ("y", "yes")
        print("Please answer 'y' or 'n'.")


def default_outdir(cfg):
    """
    Output directory name from the inputs when -o isn't given.

    :rtype: str
    """
    if cfg.indir is not None:
        return f"glyco_{Path(cfg.indir).resolve().name}"
    if cfg.top is not None:
        return f"glyco_{Path(cfg.top).stem}"
    return DEFAULT_OUTDIR_NAME


def planned_outputs(outdir, cfg):
    """Paths of the files a run with parameters ``cfg`` writes into ``outdir``."""
    names = [
        name for name, flag in OUTPUT_FILES.items()
        if flag is None or getattr(cfg, flag)
    ]

    path = vs.resolve_structure(cfg, getattr(cfg, "universe", None))
    if getattr(cfg, "write_vmd", False) and (path is None
                                             or not vs.vmd_readable(path)):
        names.append(vs.vmd_structure_name(VMD_SCRIPT_NAME))
    return [os.path.join(outdir, name) for name in names]


def confirm_overwrite(outdir, cfg, names=None):
    """
    Prompt before overwriting existing output files unless ``cfg.force`` is set.

    A directory that does not exist yet is never prompted for. Without a TTY
    the run is refused (unless forced).

    :param str outdir: Output directory.
    :param cfg: Run parameters (``force`` and the ``write_*`` flags are read).
    :type cfg: argparse.Namespace or GlycoAnalysis
    :return: True if the run may proceed.
    :rtype: bool
    """
    if not os.path.isdir(outdir):
        return True
    paths = (
        planned_outputs(outdir, cfg)
        if names is None else [os.path.join(outdir, n) for n in names])
    existing = [os.path.basename(p) for p in paths if os.path.exists(p)]

    if not existing:
        return True

    listing = ", ".join(existing)
    if cfg.force:
        info(
            f"overwriting in {style(outdir, 'cyan')}: {listing} (--force given)"
        )
        return True
    if not sys.stdin.isatty():
        error(
            f"{outdir!r} already contains: {listing}; no TTY is available to "
            "prompt, pass --force to overwrite non-interactively")
        return False
    return _ask_yes_no(
        f"{outdir!r} already contains: {listing}. Overwrite? [y/N] ")


def load_universe(top, traj=None):
    """
    Load a Universe; several trajectories go through the chain reader.

    :rtype: MDAnalysis.Universe
    """
    if not traj:
        return mda.Universe(top)
    return mda.Universe(top, traj if len(traj) > 1 else traj[0])


def _validate_device(cfg, fail):
    """Validate --device (no CUDA import here)."""
    device = getattr(cfg, "device", "auto")
    if device not in _DEVICES:
        fail(f"--device must be one of {_DEVICES}, got {device!r}")
    if device == "gpu" and cfg.mode not in _GPU_MODES:
        fail(
            f"--device gpu is only supported with --mode default "
            f"(got --mode {cfg.mode})")


def gpu_status():
    """``(usable, reason)``; imports the optional GPU module lazily."""
    try:
        # pylint: disable-next=import-outside-toplevel
        from glycokit import _gpu
    except ImportError as exc:
        return False, str(exc)
    if not _gpu.is_available():
        return False, "no CUDA device found"
    return True, ""


def resolve_device(requested, mode, fail):
    """
    Backend for the blocking test: ``'cpu'`` or ``'gpu'``.

    :param str requested: ``'auto'``, ``'cpu'`` or ``'gpu'``.
    :param str mode: Resolved counting mode.
    :param callable fail: Called with a message if ``'gpu'`` cannot be used.
    """
    if requested == "cpu" or mode not in _GPU_MODES:
        if requested == "gpu":
            fail(
                f"--device gpu is only supported with --mode default (got {mode})"
            )
        return "cpu"
    ok, reason = gpu_status()
    if ok:
        return "gpu"
    if requested == "gpu":
        fail(f"--device gpu: {reason}")
    info(f"--device auto: no usable GPU ({reason}); using the CPU")
    return "cpu"


def resolve_workers(n):
    """-1 -> available CPUs (honours affinity), else n."""
    n = int(n)
    if n != -1:
        return n
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)
