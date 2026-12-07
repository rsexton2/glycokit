Output files
============

Every command writes its files to an output directory and records the run in
``run_config.json``. The formulas behind the numbers are on
:doc:`calculations`. The tables below list the files of each command.

``glyco run``
-------------

All files go to ``--outdir``. The files marked "always" are written on every
run.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - File
     - Contents
   * - ``frame_summary.csv`` (always)
     - One row per analyzed frame, with the per-frame statistics. The columns
       are ``analyzed_frame``, ``trajectory_frame``, ``time``, ``run_index``,
       ``frame_in_run``, ``n_surface_residues``, ``n_counted_residues``,
       ``total_glycan_count``, ``mean_glycan_count``,
       ``mean_surface_glycan_count``, ``max_glycan_count``,
       ``n_blocked_pairs`` and ``mean_blocked_distance``. ``time`` is ``nan``
       when the trajectory has no time. ``run_index`` is the ``-b`` file of the
       frame, counted from 0, and ``frame_in_run`` is its index in that file.
   * - ``residue_frames.csv`` (always)
     - The glycan count of every residue in every analyzed frame: one row per
       frame and one column per residue, labelled ``chain:RESNAMEresid``.
   * - ``residue_summary.csv`` (always)
     - ``analyzed_frame``, ``trajectory_frame``, ``chain``, ``resid``,
       ``resname``, ``glycan_count`` and ``sasa`` for each residue with a
       nonzero count, in the frame chosen by ``--bfactor-frame`` (default: the
       last analyzed frame).
   * - ``b_factors.pdb`` (always)
     - The structure of the ``--bfactor-frame`` frame, with each residue's
       glycan count as the B-factor of its atoms. All other atoms get 0.
   * - ``b_factors.npy`` (always)
     - The glycan counts of every analyzed frame, as an array of shape
       (frames, residues).
   * - ``run_config.json`` (always)
     - The mode, the blocking test, the parameters, the analyzed frames and
       the software versions. ``glyco plot`` reads the parameters from it.
   * - ``mdanalysis_warnings.log`` (always)
     - All warnings of the run. With ``--indir`` the log is in the base
       directory.
   * - ``excluded_glycan_atoms.csv``
     - With ``--write-excluded``: one row per glycan atom that is missing from
       a surface residue's visible set. The ``reason`` column is
       ``outside_distance_cutoff`` (no start atom of the residue is within the
       cutoff) or ``blocked_for_all_start_atoms``.
   * - ``blockers.csv``
     - With ``--write-blockers`` (not with ``--mode v1``): one row per
       (start atom, blocking atom, glycan atom) of the ``--bfactor-frame``
       frame.
   * - ``load_user_attributes.vmd``
     - With ``--write-vmd``: a VMD script that sets each residue's count as the
       ``user`` attribute of its atoms, for every analyzed frame, so VMD can
       colour by it.
   * - ``residue_histograms.csv``, ``residue_statistics.csv``, ``b_factors_stats.pdb``
     - With ``--write-stats`` (or ``--write-chimerax``): the histogram and the
       mode, 95 % interval and width of every residue, and the structure with
       those statistics as B-factors.
   * - ``glyco_stats.cxc``
     - With ``--write-chimerax``: a ChimeraX script for ``b_factors_stats.pdb``.
   * - ``glyco_timeseries.png``, ``residue_histograms.png``, ``glyco_top_residues.png``
     - With ``--write-plots``: the time series of the per-frame statistics, the
       histograms of the residues, and the residues with the largest values.
       These figures are PNG only.

With ``--indir`` each structure gets its own subfolder with the files above,
and the base directory keeps only the log.

``glyco sasa``
--------------

``glyco sasa`` writes the FreeSASA areas. Its per-residue files are named
``residue_sasa.csv`` and ``sasa_bfactors.pdb``, and its plots and statistics
carry the ``sasa_`` prefix.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - File
     - Contents
   * - ``frame_sasa.csv`` (always)
     - One row per analyzed frame. The columns are ``analyzed_frame``,
       ``trajectory_frame``, ``time``, ``run_index``, ``frame_in_run``,
       ``total_sasa``, ``mean_residue_sasa``, ``max_residue_sasa``,
       ``n_exposed_residues``, ``exposed_fraction``, ``n_buried_residues``,
       ``polar_sasa`` and ``apolar_sasa``. A residue is exposed when its area
       is at least ``--area-cutoff`` and buried when its area is 0. The polar
       and apolar split follows the residue names.
   * - ``residue_sasa.csv`` (always)
     - ``analyzed_frame``, ``trajectory_frame``, the residue identity columns
       and ``sasa``: the area of each residue in the ``--bfactor-frame`` frame.
   * - ``sasa_bfactors.pdb``, ``sasa_bfactors.npy`` (always)
     - The areas as B-factors of that frame, and the areas of every frame as an
       array of shape (frames, residues).
   * - ``run_config.json``, ``mdanalysis_warnings.log`` (always)
     - As for ``glyco run``.
   * - ``sasa_atom_areas.npy``
     - With ``--write-atom-areas``: the area of every atom in every frame.
   * - ``sasa_histograms.csv``, ``sasa_statistics.csv``, ``sasa_bfactors_stats.pdb``
     - With ``--write-stats`` (or ``--write-chimerax``): the same statistics as
       for ``glyco run``, computed on the areas.
   * - ``sasa_stats.cxc``
     - With ``--write-chimerax``: a ChimeraX script for the statistics.
   * - ``sasa_user.vmd``
     - With ``--write-vmd``: a VMD script for the areas.
   * - ``sasa_timeseries.png``, ``sasa_top_residues.png``
     - With ``--write-plots``: the time series of the frame statistics and the
       residues with the largest areas. These figures are PNG only.

``glyco plot``
--------------

``glyco plot`` reads the ``frame_summary.csv`` (or ``frame_sasa.csv``) of
several finished runs and draws them in one figure. Nothing is recomputed.

Each figure is written in three formats with the same name:

* the PNG you asked for (``-o``, default ``runs_comparison.png``),
* an SVG with its text kept as text and without matplotlib's artist groups,
  so every line, tick and label is a separate object in a vector editor
  (Inkscape, Illustrator),
* a PDF with embedded TrueType fonts.

``--write-script``
    Also writes ``redraw.py`` in the current directory. The script holds the
    plotted values, colours and histogram bins, so it runs without the run
    directories. Running ``python redraw.py`` draws the same figure again, in
    the same three formats, at the path given to ``-o`` when the script was
    written. Change the settings at the top of the script (``TITLE``,
    ``XLABEL``, ``YLABEL``, ``FIGSIZE``, ``DPI``, ``MARGINAL``, ``LINE_STYLE``)
    or edit the code to change the figure, for example to add a line. The
    script does not change if the runs change. Write it again to refresh it.

.. code-block:: bash

   glyco plot glyco_a glyco_b -o compare.png --write-script
   python redraw.py

The run comparison is ``runs_comparison.png``, ``runs_comparison.svg`` and
``runs_comparison.pdf``. The script redraws whatever ``-o`` named.
