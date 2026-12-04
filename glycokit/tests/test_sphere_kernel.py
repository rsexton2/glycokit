"""The compiled sphere test (_sphere_blocked) matches the NumPy reference."""
import numpy as np
import pytest

from glycokit.utils import _sphere_blocked, _sphere_blocked_numpy


def _triples(rng, n_p, n_g, n_b, n_t, scale):
    P = rng.uniform(-scale, scale, (n_p, 3))
    G = rng.uniform(-scale, scale, (n_g, 3))
    B = rng.uniform(-scale, scale, (n_b, 3))
    i = rng.integers(0, n_p, n_t)
    g = rng.integers(0, n_g, n_t)
    j = rng.integers(0, n_b, n_t)
    R2 = rng.uniform(0.5, 9.0, n_t) ** 2
    return P, G, B, i, g, j, R2


@pytest.mark.parametrize("exclude", [True, False])
@pytest.mark.parametrize("scale", [3.0, 30.0])
def test_kernel_matches_numpy_random(exclude, scale):
    rng = np.random.default_rng(1234 + int(scale))
    P, G, B, i, g, j, R2 = _triples(rng, 200, 300, 400, 200_000, scale)
    fast = _sphere_blocked(P, G, B, i, g, j, R2, exclude)
    ref = _sphere_blocked_numpy(P, G, B, i, g, j, R2, exclude)
    assert fast.dtype == bool
    mismatches = np.count_nonzero(fast != ref)
    assert mismatches == 0, f"{mismatches} of {len(i)} triples differ"


def test_kernel_matches_numpy_on_boundary_and_degenerate_cases():
    # blocker exactly on the segment, start inside the sphere, zero-length
    # segment (glycan atom on the start atom), and a blocker on the endpoint
    P = np.array([[0.0, 0, 0], [5.0, 0, 0], [1.0, 1, 1]])
    G = np.array([[10.0, 0, 0], [1.0, 1, 1], [0.0, 0, 0]])
    B = np.array([[5.0, 0, 0], [0.0, 0, 0], [10.0, 0, 0], [5.0, 2.0, 0]])
    i = np.array([0, 0, 0, 1, 2, 2, 0, 0, 1, 2])
    g = np.array([0, 0, 0, 0, 1, 2, 2, 0, 2, 0])
    j = np.array([0, 1, 2, 3, 0, 1, 2, 3, 1, 3])
    R2 = np.full(len(i), 0.25)
    for excl in (True, False):
        np.testing.assert_array_equal(
            _sphere_blocked(P, G, B, i, g, j, R2, excl),
            _sphere_blocked_numpy(P, G, B, i, g, j, R2, excl))


def test_kernel_empty_input():
    P = np.zeros((2, 3))
    empty = np.empty(0, dtype=np.intp)
    out = _sphere_blocked(P, P, P, empty, empty, empty, np.empty(0), True)
    assert out.shape == (0,) and out.dtype == bool


@pytest.mark.parametrize("exclude", [True, False])
def test_grid_search_finds_exactly_the_brute_force_hits(exclude):
    from glycokit.utils import _build_blocker_grid, _grid_sphere_hits
    rng = np.random.default_rng(7)
    P = rng.uniform(0.0, 40.0, (60, 3))
    G = rng.uniform(0.0, 40.0, (80, 3))
    B = rng.uniform(0.0, 40.0, (700, 3))
    radius = rng.uniform(0.8, 2.5, len(B))
    R2 = radius * radius
    cell = 2.0 * radius.max()
    origin, dims, order, cell_start = _build_blocker_grid(B, cell)
    ip = rng.integers(0, len(P), 400)
    gp = rng.integers(0, len(G), 400)
    hit_k, hit_b = _grid_sphere_hits(P, G, B, R2, origin, cell, dims, order,
                                     cell_start, ip, gp, exclude)
    found = set(zip(hit_k.tolist(), hit_b.tolist()))
    # brute force: every pair against every blocker
    k_all = np.repeat(np.arange(len(ip)), len(B))
    b_all = np.tile(np.arange(len(B)), len(ip))
    ref = _sphere_blocked_numpy(P, G, B, ip[k_all], gp[k_all], b_all, R2[b_all],
                                exclude)
    expected = set(zip(k_all[ref].tolist(), b_all[ref].tolist()))
    assert found == expected
    assert len(hit_k) == len(expected)  # no duplicates
