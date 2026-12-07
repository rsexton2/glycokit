"""
Frame bookkeeping: which analysed frames are written, and how.

FrameMixin is composed into ResidueOutputMixin
(residue_output.py); its host requirements are listed there.
"""


import contextlib
import operator
import os

import numpy as np


class FrameMixin:
    """Frame bookkeeping: which analysed frames are written, and how."""

    def _analyzed_frames(self):
        """Trajectory frame index of each analyzed frame."""
        frames = getattr(self, "frames", None)
        if frames is not None and len(frames) == self.n_frames:
            return np.asarray(frames, dtype=int)
        return np.arange(self.n_frames)

    def _frame_runs(self):
        """
        ``(run_index, frame_in_run)`` of every analyzed frame.

        ChainReader maps a global frame to (file, local frame), so
        several -b/--traj files can be told apart without re-reading the
        trajectory.  Any other reader is one run.
        """
        frames = np.asarray(self._analyzed_frames(), dtype=np.int64)
        local = getattr(self.u.trajectory, "_get_local_frame", None)
        index, inside = np.zeros(len(frames), np.int64), frames.copy()
        if local is not None:
            for j, f in enumerate(frames):
                try:
                    i, lf = local(int(f))
                except (IndexError, ValueError, TypeError):
                    continue  # keep the single-run fallback
                index[j], inside[j] = int(i), int(lf)
        return index, inside

    def _trajectory_names(self):
        """Basename of every -b/--traj file, in reader order."""
        reader = self.u.trajectory
        names = getattr(reader, "filenames", None)  # ChainReader (ndarray)
        if names is not None and len(names) > 0:
            return [os.path.basename(str(n)) for n in names]
        name = getattr(reader, "filename", None)
        return [os.path.basename(str(name))] if name else [""]

    @contextlib.contextmanager
    def _at_analyzed_frame(self, k):
        """Temporarily move the trajectory to analyzed frame ``k``."""
        old = int(self.u.trajectory.frame)
        try:
            self.u.trajectory[int(self._analyzed_frames()[k])]  # pylint: disable=expression-not-assigned
            yield
        finally:
            self.u.trajectory[old]  # pylint: disable=pointless-statement

    def _resolve_frame_index(self, frame_index=None, n=None):
        """Normalize an index into the analyzed frames (None: the last)."""
        if n is None:
            n = getattr(self, "n_frames", None)
        if n is None:
            raise RuntimeError(
                "frame indices are only defined after run() started")
        n = int(n)
        if n <= 0:
            self._error(
                "no frames to analyze (check --frames/--start/--stop/--step)")
        if frame_index is None:
            return n - 1
        msg = "frame index (--bfactor-frame) must be an integer, got " \
            f"{frame_index!r}"
        if isinstance(frame_index, bool):
            self._error(msg)
        try:
            k = operator.index(frame_index)
        except TypeError:
            self._error(msg)
        if not -n <= k < n:
            self._error(
                f"frame index (--bfactor-frame) {k} is out of range for {n} "
                f"analyzed frame(s); valid values are -{n} to {n - 1}",
                exc=IndexError,
            )
        return k + n if k < 0 else k

    def _output_frame(self, frame_index):
        """``(k, trajectory_frame)`` an output is written for."""
        self._require_run()
        k = self._resolve_frame_index(frame_index)
        return k, int(self._analyzed_frames()[k])
