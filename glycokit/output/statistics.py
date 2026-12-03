"""
Per-residue histograms, statistics and rankings.

StatisticsMixin is composed into ResidueOutputMixin
(residue_output.py); its host requirements are listed there.
"""


import warnings

import numpy as np

from glycokit.output.plots import _RANK_LABELS


class StatisticsMixin:
    """Per-residue histograms, statistics and rankings."""

    def _stats_matrix(self, values):
        self._require_run()
        m = np.asarray(self._residue_values() if values is None else values)
        if m.ndim != 2:
            raise ValueError(
                f"statistics need a 2-D (frames, columns) array, got {m.shape}")
        return m

    def _bin_index(self, m):
        """Bin of every value, a finite mask, and the value of each bin."""
        finite = np.isfinite(m)
        if (m[finite] < 0).any():
            raise ValueError("residue statistics need non-negative values")
        width = self._stats_bin_width()  # pylint: disable=assignment-from-none
        clean = np.where(finite, m, 0)
        if width is None:
            if not np.array_equal(m[finite], np.round(m[finite])):
                raise ValueError(
                    f"{type(self).__name__}: non-integer values need "
                    "a bin width (override _stats_bin_width)")
            idx = clean.astype(np.int64)
            n_bins = int(idx[finite].max(initial=0)) + 1
            centres = np.arange(n_bins)  # 0..max, as before
        else:
            width = float(width)
            idx = np.floor(clean / width).astype(np.int64)
            n_bins = int(idx[finite].max(initial=0)) + 1
            centres = (np.arange(n_bins) + 0.5) * width  # bin centres
        return idx, finite, centres

    def residue_histograms(self, values=None):
        """
        ``(values, hist)``: ``hist[i, b]`` is the number of analyzed frames in
        which column ``i`` falls into bin ``b`` (bin value ``values[b]``).
        Non-finite values are ignored. Both arrays are read-only.

        With the default ``values`` the result is computed once and kept in
        ``results.count_values`` / ``results.residue_histograms``; every
        later call returns those same arrays.
        """
        self._require_run()
        results = getattr(self, "results", None)  # hosts without run state
        stored = getattr(results, "residue_histograms", None)
        if values is None and stored is not None:
            return results.count_values, stored
        m = self._stats_matrix(values)
        idx, finite, centres = self._bin_index(m)
        n_cols, nb = m.shape[1], len(centres)
        cols = np.broadcast_to(np.arange(n_cols), m.shape)
        hist = np.bincount((cols * nb + idx)[finite],
                           minlength=n_cols * nb).reshape(n_cols,
                                                          nb).astype(np.int64)
        centres.flags.writeable = False
        hist.flags.writeable = False
        if values is None and results is not None:
            results.count_values = centres
            results.residue_histograms = hist
        return centres, hist

    def residue_statistics(self, values=None, level=0.95):
        """
        Per column: ``mode`` (bin value with the most frames), ``lower`` /
        ``upper`` (equal-tailed ``level`` interval of the bin values),
        ``width`` (upper - lower) and ``n_frames`` (finite frames).
        """
        centres, hist = self.residue_histograms(values)
        n = hist.sum(axis=1)
        cum = np.cumsum(hist, axis=1)
        tail = (1.0 - level) / 2.0
        eps = 1e-9  # avoid rounding just above an integer cumulative count
        lo = np.argmax(cum >= tail * n[:, None] - eps, axis=1)
        hi = np.argmax(cum >= (1.0 - tail) * n[:, None] - eps, axis=1)
        c = centres.astype(float)
        empty = n == 0

        def pick(ix):
            return np.where(empty, np.nan, c[ix])

        lower, upper = pick(lo), pick(hi)
        return {
            "mode": pick(np.argmax(hist, axis=1)),
            "lower": lower,
            "upper": upper,
            "width": upper - lower,
            "n_frames": n,
        }

    def top_residues(self, n=9, rank="mean", *, values=None, keep=None):
        """Column indices of the ``n`` residues with the highest ``rank``
        over the analysed frames (``keep``: frames to use)."""
        if rank not in _RANK_LABELS:
            raise ValueError(f"rank must be one of {sorted(_RANK_LABELS)}")
        m = np.asarray(
            self._residue_values() if values is None else values, dtype=float)
        if keep is not None:
            m = m[keep]
        if rank == "width":
            score = self.residue_statistics(values=m)["width"]
        else:
            with warnings.catch_warnings():  # all-NaN residues
                warnings.simplefilter("ignore", RuntimeWarning)
                score = {
                    "mean": np.nanmean,
                    "max": np.nanmax,
                    "std": np.nanstd
                }[rank](m, axis=0)
        score = np.where(np.isfinite(score), score, -np.inf)
        return np.argsort(-score, kind="stable")[:n]

    @staticmethod
    def _reduce_columns(m, reduce):
        """Per-frame sum or mean over columns; NaN where no value is finite."""
        finite = np.isfinite(m)
        total = np.where(finite, m, 0.0).sum(axis=1)
        n = finite.sum(axis=1)
        if reduce == "mean":
            total = total / np.maximum(n, 1)
        return np.where(n > 0, total, np.nan)
