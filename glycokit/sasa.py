"""
glyco sasa: per-residue FreeSASA areas as PDB B-factors and CSV.

Frames of a trajectory are computed in parallel with -j/--n-workers
(one single-threaded FreeSASA process per worker).
"""


from glycokit import viewer_scripts as vs
from glycokit.mdafreesasa import FreesasaAnalysis

OUTPUT_NAMES = (
    "sasa_bfactors.pdb", "sasa_bfactors.npy", "residue_sasa.csv",
    "frame_sasa.csv")
ATOM_AREAS_NAME = "sasa_atom_areas.npy"
STATS_NAMES = (
    "sasa_histograms.csv", "sasa_statistics.csv", "sasa_bfactors_stats.pdb")
# the script names come from FreesasaAnalysis (single source of truth)
VMD_NAME = FreesasaAnalysis._vmd_script_name  # pylint: disable=protected-access
CHIMERAX_NAME = FreesasaAnalysis._chimerax_script_name  # pylint: disable=protected-access
PLOT_NAME = FreesasaAnalysis._timeseries_plot_name  # pylint: disable=protected-access


def planned_outputs(args):
    """Files this run writes (overwrite check and tests)."""

    names = list(OUTPUT_NAMES)
    if args.write_atom_areas:
        names.append(ATOM_AREAS_NAME)
    if args.write_stats or args.write_chimerax:
        names.extend(STATS_NAMES)
    if args.write_vmd:
        names.append(VMD_NAME)
    if args.write_chimerax:
        names.append(CHIMERAX_NAME)
    if args.write_vmd:
        names.append(VMD_NAME)
        if not vs.vmd_readable(args.top):
            names.append(vs.vmd_structure_name(VMD_NAME))
    if args.write_plots:
        names.extend((PLOT_NAME, FreesasaAnalysis._top_residues_plot_name))
    return names
