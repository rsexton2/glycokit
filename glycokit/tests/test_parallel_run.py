"""Frame-parallel GlycoAnalysis.run() gives the same results as a serial run.

Uses the CPU blocking test (the GPU test runs in-process by design) on a
non-contiguous frame selection, so the analyzed-frame rows must be written
to the right place by each worker.
"""
from pathlib import Path

import numpy as np
import pytest

from glycokit.glyco import GlycoAnalysis, load_universe

DATA = Path(__file__).resolve().parents[1] / "data"
FRAMES = [0, 3, 4, 7, 9]


def _run(n_workers):
    universe = load_universe(
        str(DATA / "gper_std.pdb"), [str(DATA / "gper.xtc")])
    analysis = GlycoAnalysis(
        universe, device="cpu", n_workers=n_workers, outdir="unused")
    analysis.run(frames=FRAMES, write=False)
    return analysis


@pytest.fixture(scope="module")
def serial():
    return _run(1)


@pytest.mark.parametrize("workers", [2, 4])
def test_parallel_run_matches_serial(serial, workers):
    parallel = _run(workers)
    for key in ("glycan_counts", "n_surface_residues", "n_blocked_pairs",
                "mean_blocked_distance", "frame_times", "trajectory_frames",
                "sasa"):
        np.testing.assert_array_equal(
            np.asarray(parallel.results[key]),
            np.asarray(serial.results[key]), err_msg=key)
    # pylint: disable-next=protected-access
    assert list(parallel._analyzed_frames()) == FRAMES
    assert parallel.n_frames == len(FRAMES)
