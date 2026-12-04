"""FreeSASA analysis of glyco sasa: the analysis class and its output files.

analysis: FreesasaAnalysis (per-residue and per-frame FreeSASA areas).
outputs: names of the files a run writes, and planned_outputs().
"""

from glycokit.sasa.analysis import FreesasaAnalysis
from glycokit.sasa.outputs import (
    ATOM_AREAS_NAME, CHIMERAX_NAME, OUTPUT_NAMES, PLOT_NAME, STATS_NAMES, VMD_NAME,
    planned_outputs,
)

__all__ = [
    "ATOM_AREAS_NAME", "CHIMERAX_NAME", "FreesasaAnalysis", "OUTPUT_NAMES",
    "PLOT_NAME", "STATS_NAMES", "VMD_NAME", "planned_outputs",
]
