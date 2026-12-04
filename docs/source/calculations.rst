Calculations
============

This page defines every number ``glyco run`` writes: what is counted, how each
per-residue value is formed, and how the per-frame statistics and the
histogram statistics are computed. It describes the default mode
(``--mode default``, vdW blocking). The legacy modes are noted where they
differ. The file layouts are in :doc:`outputs`.

Inputs and defaults
-------------------

The defaults below are the values written in ``run_config.json``.

=============================== ========================================== =======
option                          meaning                                    default
=============================== ========================================== =======
``--ps``                        protein residues (sight-line starts)       protein
``--gs``                        glycan atoms that can be seen              guessed
``--bs``                        atoms that can block a line of sight       protein
``--dc``, ``--distance-cutoff`` start-to-glycan distance cutoff (Å)        30.0
``--ac``, ``--area-cutoff``     SASA threshold for a surface residue (Å²)  30.0
``--probe``                     FreeSASA probe radius (Å)                  1.4
``--vdw-scale``                 multiplier on the vdW radii                1.0
``--vdw-probe``                 radius added to every vdW radius (Å)       0.0
``--cr``, ``--cylinder-radius`` cylinder radius (``--blocking cylinder``)  1.4
=============================== ========================================== =======

``--gs`` is guessed when it is not given: glyco uses the residue names
``AFU AMA ANE BGA BGL BMA`` (the glycan guesser's list, printed in the run
log).

Heavy atoms are used throughout. Hydrogens are dropped from the start,
glycan and blocker selections.

Step 1: surface residues
------------------------

For each analyzed frame, FreeSASA gives the solvent-accessible area of every
residue (the residue total). A protein residue is a **surface residue** when
its area is at least ``--area-cutoff``::

    surface(r, frame) = SASA(r, frame) >= area_cutoff

With ``--skip-sasa`` every start residue counts as a surface residue.

Step 2: start atoms and candidate pairs
---------------------------------------

The **start atoms** are the heavy atoms of the surface residues. Each one is a
starting point for a line of sight. A **candidate pair** is a start atom and a
glycan heavy atom within ``--distance-cutoff`` of each other (exact distance
below the cutoff).

Step 3: blocking
----------------

A pair is **blocked** when some blocker sits between the start atom and the
glycan atom. The blocker tests are:

``vdw`` (default), sphere test
    Each blocker has radius ``R = vdw_scale * r_vdW + vdw_probe``. The
    radius ``r_vdW`` comes from MDAnalysis' vdW table for the blocker's
    element, and 1.7 Å for unknown elements. The pair is blocked when the
    closed segment from the start atom to the glycan atom comes within ``R`` of
    the blocker centre. Blockers whose sphere already contains the start atom
    never block (start-overlap exclusion). The start atom itself never blocks,
    and blockers in the start atom's own residue are ignored (``vdw`` only).

``cylinder`` (``--blocking cylinder``)
    The blocker must lie between the two atoms along the segment, and within
    ``cylinder_radius`` of the segment axis. Formally, with ``v = G - P``,
    blocked when ``(B - G)·v > 0``, ``(B - P)·v < 0`` and
    ``|(B - G) × v| / |v| <= cylinder_radius``.

Blocking is decided per pair. A pair that is blocked by one blocker is blocked.

Step 4: visibility and the per-residue glycan count
---------------------------------------------------

A glycan atom is **visible** from a residue when at least one candidate pair
(start atom of that residue, glycan atom) is not blocked.

The **glycan count** of a residue (``glycan_count``, one value per protein CA
per frame) is the number of **distinct visible glycan atoms** for that residue.
Two start atoms of the same residue that see the same glycan atom count it
once.

So the per-residue value is a count of atoms, not an average. A residue that is
not a surface residue has a count of 0, because it has no start atoms.

Per-frame statistics (``frame_summary.csv``)
--------------------------------------------

Let ``c_r`` be the glycan count of residue ``r`` in one frame, over all
protein residues (one per CA), and ``S`` the set of surface residues of that
frame.

=================================== ==========================================
column                              definition
=================================== ==========================================
``analyzed_frame``                  index among the analyzed frames
``trajectory_frame``                frame index in the trajectory
``time``                            time of the frame (ps), ``nan`` if the file
                                    has no time
``run_index``, ``frame_in_run``     which ``-b`` file the frame is from, and its
                                    frame index in that file
``n_surface_residues``              ``|S|``, the number of surface residues
``n_counted_residues``              number of residues with ``c_r > 0``
``total_glycan_count``              ``sum_r c_r``
``mean_glycan_count``               ``mean_r c_r``: the mean over **all**
                                    protein residues, zeros included
``mean_surface_glycan_count``       ``sum_{r in S} c_r / |S|``: the mean over
                                    surface residues only (``nan`` if ``S`` is
                                    empty)
``max_glycan_count``                ``max_r c_r``
``n_blocked_pairs``                 number of distinct blocked (start atom,
                                    glycan atom) pairs in the frame. A pair
                                    blocked by several blockers counts once
``mean_blocked_distance``           mean start-to-glycan distance of those
                                    blocked pairs (``nan`` if there are none)
=================================== ==========================================

The first two statistics differ only in the residues they average over. With a
protein that has many non-surface residues, ``mean_glycan_count`` is much
smaller than ``mean_surface_glycan_count``.

Per-residue outputs
-------------------

``residue_summary.csv``
    The glycan count and SASA of every residue with a nonzero count, for the
    frame chosen by ``--bfactor-frame`` (default: the last analyzed frame).

``residue_frames.csv``
    The glycan count of every residue in every analyzed frame: one row per
    frame, one column per residue, labelled ``chain:RESNAMEresid``.

``b_factors.pdb`` and ``b_factors.npy``
    The same counts as B-factors (``b_factors.pdb``, for the chosen frame) and
    as an array of shape (frames, residues).

Histogram and statistics outputs
--------------------------------

These are computed over the analyzed frames for each residue column.

Histogram
    For each residue, the glycan count of every frame is binned. Integer
    counts use one bin per integer value. The bin value of each bin is its
    centre.

``mode``
    The bin value that the most frames fall in.

``lower``, ``upper``
    The equal-tailed 95 % interval of the bin values. ``lower`` is the first bin
    where the cumulative frame count reaches 2.5 % of the frames, and ``upper``
    the first bin where it reaches 97.5 %.

``width``
    ``upper - lower``.

``n_frames``
    The number of frames with a finite value for the residue.

Top residues (plots)
    ``mean``, ``max``, ``std`` and ``width`` over frames, using NaN-aware
    reductions. Residues are ranked by the chosen statistic, largest first.

Comparison with the legacy tools
--------------------------------

``glycokit/tests/compare.py`` maps the per-residue count of glycokit
(``glycan_count``) to the column named ``Glycan_density`` in GLYCO-2's
``final_df_*.csv`` files. So the legacy ``Glycan_density`` is the per-residue
count defined above, not an average over residues or frames.

Glycokit has no column named ``mean_glycan_density``. The nearest columns are
``mean_glycan_count`` and ``mean_surface_glycan_count``, both per frame, as
defined above.

Mode differences
----------------

``--mode v1`` (original GLYCO) uses a box test. ``--mode v2`` (GLYCO-2) uses
the cylinder test in float32 and does not exclude the start atom's own
residue. The allowed mode and blocking combinations are in
``glycokit/config.py`` (``_BLOCKING_TESTS``).
