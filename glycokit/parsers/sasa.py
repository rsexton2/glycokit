"""
sasa_parser: options of glyco sasa.
"""


from glycokit._cli_common import (
    add_color, add_frame_output, add_frame_slicing, add_option,
    add_plot_trajectories, add_progress, add_shared_option, add_write_plots,
    glyco_parser, positive_float,
)


def sasa_parser():
    """Command-line parser of ``glyco sasa``."""
    parser = glyco_parser(
        "glyco sasa",
        "Per-residue solvent-accessible surface area (FreeSASA, radii as the "
        "freesasa executable assigns them) for a structure or every frame of a "
        "trajectory, written as PDB B-factors and CSV.", "examples:\n"
        "  glyco sasa -a top.pdb\n"
        "  glyco sasa -a top.pdb -b traj.xtc -j -1 --bfactor-frame 0\n"
        "  glyco sasa -a top.pdb --sel 'protein and chain A' --pr 1.2\n",
    )
    inputs = parser.add_argument_group("input")
    add_option(
        inputs, ("-a", "--top"), "path to topology / structure file",
        dest="top", type=str, required=True, metavar="PATH")
    add_option(
        inputs, ("-b", "--traj"),
        "path(s) to trajectory file(s); several files use the chain reader",
        dest="traj", type=str, nargs="+", default=None, metavar="PATH")
    add_option(
        inputs, ("--sel", "--selection"),
        "MDAnalysis selection of the atoms in the SASA calculation "
        "(hydrogens are removed)", dest="selection", type=str,
        default="protein", metavar="SELECTION")

    sasa = parser.add_argument_group("FreeSASA")
    add_shared_option(
        sasa, "PROBE", "probe radius passed to FreeSASA (in Angstrom)",
        default=1.4)
    add_shared_option(
        sasa, "AREA_CUTOFF", "residue SASA (A^2) at or above which a residue "
        "counts as exposed in frame_sasa.csv", default=30.0)
    add_option(
        sasa, ("--write-atom-areas", ),
        "also store per-atom areas (sasa_atom_areas.npy)",
        dest="write_atom_areas", action="store_true")

    add_frame_slicing(parser)

    output = parser.add_argument_group("output")
    add_option(
        output, ("-o", "--outdir"),
        "output directory (created if missing). If omitted: sasa_<topology name>",
        dest="outdir", type=str, default=None, metavar="DIR")
    add_frame_output(output, "sasa_bfactors.pdb and residue_sasa.csv")
    add_option(
        output, ("--write-stats", ),
        "also write sasa_histograms.csv, sasa_statistics.csv and "
        "sasa_bfactors_stats.pdb (B-factor = histogram maximum of the "
        "residue SASA, occupancy = width of its 95%% interval)",
        dest="write_stats", action="store_true")
    add_option(
        output, ("--stats-bin-width", ),
        "histogram bin width for --write-stats and --write-chimerax (in "
        "Angstrom^2)", dest="stats_bin_width", type=positive_float, default=5.0,
        metavar="ANGSTROM^2")
    add_option(
        output, ("--write-vmd", ),
        "also write sasa_user.vmd, a VMD Tcl script that loads the "
        'per-residue SASA of every analyzed frame into the "user" atom '
        "attribute", dest="write_vmd", action="store_true")
    add_option(
        output, ("--write-chimerax", ),
        "also write sasa_stats.cxc, a ChimeraX script that colors by the "
        "histogram maximum and draws a worm by the interval width (implies "
        "--write-stats)", dest="write_chimerax", action="store_true")
    add_write_plots(
        output, "sasa_timeseries.png (total SASA per analyzed frame with a "
        "histogram in the margin)")
    add_plot_trajectories(output)

    misc = parser.add_argument_group("misc")
    add_shared_option(
        misc, "N_WORKERS",
        "worker processes for frame-parallel FreeSASA; -1 uses all "
        "processors", default=1)

    add_color(misc)
    add_progress(misc)

    return parser
