"""
base_parser: the options of glyco run (GLYCO analysis), shared with the
Streamlit app, which builds its widgets from it.
"""


from glycokit._cli_common import (
    add_color, add_frame_output, add_frame_slicing, add_option,
    add_plot_trajectories, add_progress, add_shared_option, add_write_plots,
    glyco_parser, non_negative_float, positive_float,
)


def base_parser():
    """
    Command-line parser of glyco.

    Every option has a default, so ``parse_args([])`` gives the full set of
    GlycoAnalysis parameters. Frame-slicing options use the dests
    frame_start/frame_stop/frame_step/frame_list, because AnalysisBase uses
    start/stop/step/frames for its own state. Defaults are appended to the
    help text by :class:`_GlycoHelpFormatter`.

    :rtype: argparse.ArgumentParser
    """
    parser = glyco_parser(
        "glyco run", (
            "glyco (GlyCo, GLYcan COverage): glycan coverage of protein "
            "surface residues from a topology/trajectory (or a directory of "
            "independent structures). FreeSASA selects the surface residues; a "
            "line-of-sight test (van der Waals spheres by default, a cylinder "
            "with --blocking cylinder) counts the glycan atoms each residue "
            "can see."),
        (
            "examples:\n"
            "  glyco run -a top.pdb -b traj.xtc --gs 'resname NAG BMA'\n"
            "  glyco run -a top.pdb -b run1.xtc run2.xtc --gs glycan -j -1\n"
            "  glyco run --indir ./structures --gs glycan\n"
            "  glyco run -a top.pdb --gs glycan --vdw-scale 0.8 --write-blockers\n"
            "  glyco run -a top.pdb --gs glycan --blocking cylinder --cr 1.4\n"
            "  glyco run -a top.pdb --gs glycan --mode v1 --write-excluded\n"
            "  glyco run -a top.pdb --gs glycan --mode v2 --cr 1.4 "
            "--write-excluded\n"),
    )

    inputs = parser.add_argument_group(
        "input", "either -a/--top (with optional -b/--traj) or --indir must be "
        "given; they are mutually exclusive",
    )
    add_option(
        inputs, ("-a", "--top"), "path to topology file", dest="top", type=str,
        default=None, metavar="PATH",
    )
    add_option(
        inputs, ("-b", "--traj"),
        "path(s) to trajectory file(s); several files are loaded via the "
        "MDAnalysis chain reader and must all match the atom count of -a/--top",
        dest="traj", type=str, nargs="+", default=None, metavar="PATH",
    )
    add_option(
        inputs, ("--indir", ),
        "directory of independent structure files, each analyzed separately; "
        "mutually exclusive with -a/--top and -b/--traj", dest="indir",
        type=str, default=None, metavar="DIR",
    )
    add_option(
        inputs, ("--in-types", ),
        "comma-separated file extensions used with --indir. --mode v1/v2 need "
        "PDB record types (.pdb files)", dest="in_types", type=str,
        default="pdb,gro,cif,mmcif", metavar="EXTS",
    )

    selections = parser.add_argument_group("atom selections")
    add_shared_option(
        selections, "PROTEIN_SELECTION",
        "MDAnalysis selection of the protein residues used as line-of-sight "
        "STARTING points (and reported in the output). Every heavy atom of a "
        "surface residue is a start; a residue's count is the number of UNIQUE "
        "glycan atoms visible from any of them. Each residue needs exactly one "
        "CA atom. With --mode v1/v2, restricted to the residue names of the "
        "original scripts. Does not restrict which atoms can block; see --bs",
        default="protein",
    )
    add_option(
        selections, ("--bs", "--block-sel"),
        "MDAnalysis selection of the atoms that can BLOCK a line of sight "
        "(heavy atoms only, not limited to surface residues). With --mode "
        "v1/v2, restricted to the residue names of the original scripts; with "
        "--mode v1 additionally to ATOM records", dest="block_sel", type=str,
        default="protein", metavar="SELECTION",
    )
    add_shared_option(
        selections, "GLYCAN_SELECTION",
        "MDAnalysis selection of the glycan atoms. None: the residue names "
        "detected by the glyco standardize glycan guesser (name lists and "
        "sugar-ring test, as --glycan-guess auto)", default=None,
    )

    mode = parser.add_argument_group("counting mode")
    add_option(
        mode, ("--mode", ),
        "default: GlyCo. v1: reproduce the original GLYCO script (integer "
        "cutoff, legacy hydrogen filter, ATOM-record blockers, legacy FreeSASA "
        "set, int-truncated +-1 A box test; slower). v2: reproduce GLYCO-2 "
        "(legacy filters and FreeSASA set, float32 pair and cylinder "
        "arithmetic, the start residue can block)", dest="mode",
        choices=("default", "v1", "v2"), default="default",
    )
    add_option(
        mode, ("--blocking", ),
        "blocking test. None: vdw in --mode default; v1 always uses the box "
        "test, v2 the cylinder test. vdw: a blocker blocks if the line touches "
        "its sphere of radius vdw_scale * r_vdW + vdw_probe. cylinder: a "
        "blocker blocks if it lies within --cr of the line (inclusive)",
        dest="blocking", choices=("vdw", "cylinder"), default=None,
    )

    geometry = parser.add_argument_group("cutoffs and geometry")
    add_shared_option(
        geometry, "DISTANCE_CUTOFF",
        "distance cutoff for a start-atom/glycan-atom pair (in Angstrom); a "
        "pair is considered if its distance is strictly below the cutoff. "
        "--mode v1 truncates it to an integer", default=30.0,
    )
    add_shared_option(
        geometry, "CYLINDER_RADIUS",
        "radius of the cylinder blocking test (in Angstrom); only used with "
        "--blocking cylinder or --mode v2. Use GLYCO-2's -cyl_radius value "
        "with --mode v2", default=1.4,
    )
    add_option(
        geometry, ("--vdw-scale", ),
        "scale factor for the blocker van der Waals radii (looked up by "
        "element); only used by the vdw blocking test", dest="vdw_scale",
        type=positive_float, default=1.0, metavar="FACTOR",
    )
    add_option(
        geometry, ("--vdw-probe", ),
        "added to every scaled blocker vdW radius (in Angstrom); only used by "
        "the vdw blocking test. Not the FreeSASA probe (--pr)",
        dest="vdw_probe", type=non_negative_float, default=0.0,
        metavar="ANGSTROM",
    )

    sasa = parser.add_argument_group("FreeSASA (surface residues)")
    add_shared_option(
        sasa, "AREA_CUTOFF",
        "per-residue SASA threshold (in Angstrom^2); residues below it are not "
        "surface residues and are not used as starting points", default=30.0,
    )
    add_shared_option(
        sasa, "PROBE", "probe radius passed to FreeSASA (in Angstrom)",
        default=1.4,
    )
    add_option(
        sasa, ("--sasa-env", ),
        "MDAnalysis selection of extra atoms present as occluders in the "
        "FreeSASA calculation (areas are still reported for the protein only). "
        "With --mode v1/v2 this replaces the legacy atom set, which mirrors "
        "the freesasa executable on the whole PDB (heavy atoms of ATOM "
        "records, first alternate location only)", dest="sasa_env", type=str,
        default=None, metavar="SELECTION",
    )
    add_option(
        sasa, ("--skip-sasa", ),
        "skip the FreeSASA pass: every residue of the protein selection is "
        "treated as a surface residue (all heavy atoms are line-of-sight "
        "starts). --ac, --pr, --sasa-env and --sasa-hetatm have no effect; "
        "the sasa columns of the outputs are nan. --mode v1/v2 then no "
        "longer reproduce the legacy tools", dest="skip_sasa",
        action="store_true",
    )
    add_option(
        sasa, ("--sasa-hetatm", ),
        "with --mode v1/v2: also include HETATM records in the legacy FreeSASA "
        "atom set (freesasa --hetatm). No effect with --sasa-env",
        dest="sasa_hetatm", action="store_true",
    )

    add_frame_slicing(parser, "; not applicable with --indir")

    output = parser.add_argument_group("output")
    add_option(
        output, ("-o", "--outdir"),
        "output directory (created if missing). If omitted: glyco_<topology "
        "name>, or glyco_<directory name> with --indir (one subfolder per "
        "structure)", dest="outdir", type=str, default=None, metavar="DIR",
    )
    add_frame_output(
        output, "b_factors.pdb, residue_summary.csv and the per-atom CSVs")
    add_option(
        output, ("--write-vmd", ),
        "also write a VMD Tcl script that loads the per-residue counts into "
        'the "user" atom attribute', dest="write_vmd", action="store_true",
    )
    add_option(
        output, ("--write-excluded", ),
        "also write excluded_glycan_atoms.csv: one row per glycan atom missing "
        "from the visibility union of each surface residue with a nonzero "
        "count. Works in every mode", dest="write_excluded",
        action="store_true",
    )
    add_option(
        output, ("--write-blockers", ),
        "also write blockers.csv: one row per blocking atom (from --bs) of "
        "every blocked start-atom/glycan-atom pair. Can be very large. Not "
        "available with --mode v1 (the box test does not identify blocking "
        "atoms)", dest="write_blockers", action="store_true",
    )
    add_option(
        output, ("--write-stats", ),
        "also write trajectory statistics: residue_histograms.csv, "
        "residue_statistics.csv and b_factors_stats.pdb (B-factor = histogram "
        "maximum of the glycan count, occupancy = width of its 95%% interval)",
        dest="write_stats", action="store_true",
    )
    add_option(
        output, ("--write-chimerax", ),
        "also write glyco_stats.cxc, a ChimeraX script that colors by the "
        "histogram maximum and draws a worm by the interval width (implies "
        "--write-stats)", dest="write_chimerax", action="store_true",
    )
    add_write_plots(
        output, "glyco_timeseries.png (total glycan count per analyzed "
        "frame with a histogram in the margin) and residue_histograms.png "
        "(count histograms of the residues with the widest intervals)")
    add_plot_trajectories(output)

    misc = parser.add_argument_group("misc")
    add_option(
        misc, ("-v", "--verbose"),
        "show progress bars and print diagnostic output", dest="verbose",
        action="store_true",
    )
    add_shared_option(
        misc, "N_WORKERS",
        "parallel workers; -1 uses all processors. Threads for the KD-tree "
        "queries (vdw/cylinder), Numba threads for the --mode v1 box test, "
        "and processes for frame-parallel FreeSASA on trajectories", default=1,
    )
    add_option(
        misc, ("--device", ),
        "blocking-test backend. auto: CUDA GPU if available (--mode default "
        "only), else CPU; gpu: require a GPU; cpu: never use one. FreeSASA "
        "always runs on the CPU", dest="device", choices=("auto", "cpu", "gpu"),
        default="auto",
    )
    add_color(misc)
    add_progress(misc)
    return parser
