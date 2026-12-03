"""
sasa.analysis: FreeSASA solvent-accessible surface areas as an MDAnalysis analysis.

:class:`FreesasaAnalysis` computes per-residue (and optionally per-atom) SASA
for every frame of a trajectory, with radii assigned as the ``freesasa``
executable assigns them with its default options. Frames can be computed in
parallel (:meth:`FreesasaAnalysis.run_parallel`).
"""

import json
import warnings
from itertools import repeat

import freesasa
import MDAnalysis as mda
import numpy as np
from MDAnalysis.analysis.base import AnalysisBase, Results
from MDAnalysis.analysis.results import ResultsGroup
from MDAnalysis.guesser.default_guesser import DefaultGuesser
from MDAnalysis.guesser.tables import vdwradii

from glycokit.progress import (
    mda_progressbar_kwargs, parallel_map, progress_mode,
)
from glycokit.residue_output import ResidueOutputMixin
from glycokit.viewers.structure_io import pdb_chain_map
from glycokit.console import written
from glycokit.utils import _fmt_float, _package_versions, resolve_workers

freesasa.setVerbosity(1)

# Radii FreeSASA uses when it guesses an unknown atom from its element.
# Check them against your freesasa executable if v1/v2 must match it exactly.
_FREESASA_ELEMENT_RADII = {
    "H": 1.10,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "P": 1.80,
    "S": 1.80,
}

# Fallback for other elements (ions, metals); may differ from the executable.
_VDW_RADII = {str(k).strip().upper(): float(v) for k, v in vdwradii.items()}


def _progress_backend_class():
    """BackendBase subclass that moves a bar as computation groups finish."""
    from MDAnalysis.analysis.backends import (  # pylint: disable=import-outside-toplevel
        BackendBase,
    )

    class ProgressBackend(BackendBase):
        """multiprocessing backend with a bar over computation groups."""

        def __init__(
                self, n_workers, *, desc="", verbose=None, progress_file=None):
            super().__init__(n_workers=n_workers)
            self._desc = desc
            self._verbose = verbose
            self._progress_file = progress_file

        def _get_warnings(self):
            return {}

        def apply(self, func, computations):
            return parallel_map(
                func, computations, n_workers=self.n_workers, desc=self._desc,
                unit="part", verbose=self._verbose)

    return ProgressBackend


def _freesasa_resname(name):
    """
    Residue name as FreeSASA sees it: stripped, upper case, at most 3 characters.

    :param name: MDAnalysis residue name.
    :rtype: str
    """
    return str(name).strip().upper()[:3]


def _chain_labels(atoms):
    """
    FreeSASA chain label (one character) of every atom.

    Uses the same chain characters as the PDB outputs
    (:func:`glycokit.viewers.structure_io.pdb_chain_map`, built over the whole
    Universe); a blank chain is passed as ``' '`` (stripped to ``''`` in
    residue keys).
    """
    raw = [str(c).strip() for c in _optional_attr(atoms, "chainIDs", "")]
    universe_chains = _optional_attr(atoms.universe.atoms, "chainIDs", "")
    chain_map, _ = pdb_chain_map(
        universe_chains)  # warning comes from write_pdb
    return [chain_map.get(c, c[:1]) or " " for c in raw]


def _optional_attr(group, attribute, default):
    """
    Per-atom attribute as a list, or ``default`` for every atom if absent.

    :param group: Atoms to read.
    :type group: MDAnalysis.core.groups.AtomGroup
    :param str attribute: Attribute name (e.g. ``'icodes'``).
    :param default: Value used for every atom if the attribute is missing.
    :rtype: list
    """
    try:
        return list(getattr(group, attribute))
    except (AttributeError, mda.exceptions.NoDataError):
        return [default] * len(group)


#: residues counted as apolar in the polar / apolar SASA split of
#: frame_sasa.csv (all others count as polar)
APOLAR_RESIDUES = frozenset({
    "ALA", "GLY", "ILE", "LEU", "MET", "PHE", "PRO", "TRP", "VAL"})


class FreesasaAnalysis(ResidueOutputMixin, AnalysisBase):
    """
    FreeSASA solvent-accessible surface area for every frame of a trajectory.

    Residue order: ``results.residue_areas[:, i]`` is the area of the i-th
    residue of ``ag`` in ascending resindex order, i.e. of
    ``np.unique(ag.resindices)``. With a valid FreeSASA structure, areas are
    mapped by residue key (chain, resnum + insertion code, resname), never by
    FreeSASA's dictionary order.

    Radii follow the freesasa executable with default options: ProtOr
    (default classifier) radii for atoms it knows, FreeSASA's element radii
    for unknown H/C/N/O/P/S atoms, and MDAnalysis' vdW table for any other
    element (with a warning). If FreeSASA's residues do not match the
    MDAnalysis residues (``structure_valid`` is False), areas are computed
    from the coordinates with the same radii and summed per residue.

    Parallelism is per frame: :meth:`run_parallel` (or ``run(backend=
    'multiprocessing', ...)``) splits the frames over worker processes, each
    running single-threaded FreeSASA. Setup (atoms, radii, structure check)
    runs in ``__init__``, so the ``structure_*`` attributes are set on this
    object and shipped to the pickled workers.

    Results after :meth:`run`:

    * ``results.residue_areas``: shape (n_frames, n_residues)
    * ``results.total_area``: shape (n_frames,)
    * ``results.atom_areas``: shape (n_frames, n_atoms), only with
      ``keep_atom_areas=True``

    Attributes set during setup: ``structure_valid``, ``structure_message``,
    ``radii_source`` (``'classifier'`` or ``'executable'``),
    ``n_guessed_radii`` (FreeSASA element radii) and ``n_vdw_radii``
    (MDAnalysis vdW fallback).

    :param ag: Atoms to compute SASA for.
    :type ag: MDAnalysis.core.groups.AtomGroup
    :param float probe_radius: Probe radius in Angstrom.
    :param bool keep_atom_areas: Also store per-atom areas for every frame
        (can be large; most callers only need residue areas).
    :param int n_threads: FreeSASA threads per calculation (keyword only).
        Lee-Richards is single-threaded, so values above 1 are clamped to 1
        with a warning.
    :param outdir: Output directory of the writers (None: current directory).
    :param float stats_bin_width: Histogram bin width (A^2) of the
        statistics writers.
    """

    _analysis_algorithm_is_parallelizable = True
    _output_attribute = "sasa"
    _vmd_script_name = "sasa_user.vmd"
    _chimerax_script_name = "sasa_stats.cxc"
    _stats_pdb_name = "sasa_bfactors_stats.pdb"
    _vmd_header = ("Auto-generated by glyco sasa", "Per-residue SASA (A^2)")
    _vmd_error_label = "--write-vmd"
    _stats_generator = "glyco sasa"
    _stats_quantity = "residue SASA"
    _plot_label = "SASA (Å$^2$)"
    _timeseries_plot_name = "sasa_timeseries.png"
    _top_residues_plot_name = "sasa_top_residues.png"

    progress: str = "auto"  # --progress {auto,on,off}

    @classmethod
    def get_supported_backends(cls):
        """
        Backends usable with :meth:`run`.

        :rtype: tuple[str]
        """
        return ("serial", "multiprocessing", "dask")

    def __init__(
            self, ag, probe_radius, keep_atom_areas=False, *, n_threads=1,
            outdir=None, stats_bin_width=5.0, area_cutoff=30.0):
        super().__init__(ag.universe.trajectory)
        self.ag = ag
        self.outdir = outdir
        self.probe_radius = probe_radius
        self.keep_atom_areas = keep_atom_areas
        self.n_threads = max(1, int(n_threads))  # clamped in _make_params
        self.params = None

        if not stats_bin_width > 0:  # pylint: disable=unnecessary-negation
            raise ValueError(
                f"stats_bin_width must be positive, got {stats_bin_width}")
        self.stats_bin_width = float(stats_bin_width)

        if not area_cutoff > 0:  # pylint: disable=unnecessary-negation
            raise ValueError(f"area_cutoff must be positive, got {area_cutoff}")
        self.area_cutoff = float(area_cutoff)  # a residue is exposed at >= this

        # Populated by _setup_atoms below.
        self._atom_names = None
        self._atom_resnames = None
        self._atom_resnums = None
        self._atom_chains = None
        self._first_atom = None
        self._unique_resindices = None
        self._resindex_inverse = None
        self._residue_keys = None
        self.n_guessed_radii = 0
        self.n_vdw_radii = 0
        self._fixed_radii = None
        self._radii = None
        self._radii_list = None
        self.structure_valid = None
        self.structure_message = None
        self.radii_source = None

        # once, in the main process; the state is pickled to parallel workers
        self._setup_atoms()

    def __getstate__(self):
        """
        Pickle state without the FreeSASA parameters.

        ``freesasa.Parameters`` (and its C struct members) cannot be pickled;
        it is dropped before the instance crosses a process boundary and
        rebuilt by :meth:`__setstate__`.

        :rtype: dict
        """
        state = self.__dict__.copy()
        state.pop("params", None)
        return state

    def __setstate__(self, state):
        """Restore the pickled state and rebuild the FreeSASA parameters."""
        self.__dict__.update(state)
        if hasattr(self, "probe_radius"):
            self.params = self._make_params()

    @property
    def u(self):
        """Universe of ``ag`` (needed by ResidueOutputMixin)."""
        return self.ag.universe

    def _stats_bin_width(self):
        """SASA is continuous: fixed-width bins in A^2."""
        return self.stats_bin_width

    # -- hooks for ResidueOutputMixin --------------------------------------

    def _residue_column_atoms(self):
        """One atom per residue, in residue_areas column order."""
        return self.ag[self._first_atom]

    def _residue_values(self):
        return self.results.residue_areas

    # -- running -----------------------------------------------------------

    def run_parallel(
            self, n_workers=-1, *, n_parts=None, verbose=False,
            desc="Running FreeSASA Analysis", progress_file=None, start=None,
            stop=None, step=None, frames=None):
        """
        Frame-parallel run when more than one worker and frame are available.

        Uses the multiprocessing backend with ``min(n_workers, n_frames)``
        processes (one FreeSASA thread each); otherwise a serial run with a
        progress bar. Results are identical to a serial run.

        :param int n_workers: Worker processes; -1 uses all available CPUs.
        :param n_parts: Computation groups (at least the number of workers,
            at most the number of frames); None: one per worker.
        :type n_parts: int or None
        :param bool verbose: Progress bar (serial runs only).
        :param str desc: Progress bar description.
        :return: self
        :rtype: FreesasaAnalysis
        """
        sel = {"start": start, "stop": stop, "step": step, "frames": frames}
        n_sel = self.n_selected_frames(**sel)
        n = min(resolve_workers(n_workers), max(1, n_sel))
        if n > 1:
            # one part per worker would move the bar only n times
            parts = max(n, min(int(n_parts or 4 * n), n_sel))
            backend = _progress_backend_class()(
                n_workers=n, desc=desc, verbose=verbose,
                progress_file=progress_file)
            return self.run(
                backend=backend, n_parts=parts, unsupported_backend=True, **sel)
        return self.run(
            verbose=progress_mode(verbose) == "bar",
            progressbar_kwargs=mda_progressbar_kwargs(desc, verbose), **sel)

    def n_selected_frames(self, start=None, stop=None, step=None, frames=None):
        """
        Number of frames a run with this frame selection analyzes.

        :param frames: Frame indices or a boolean mask (as for :meth:`run`).
        :raises ValueError: If ``step`` is 0.
        :rtype: int
        """
        if frames is not None:
            f = np.asarray(frames)
            return int(np.count_nonzero(f)) if f.dtype == bool else len(f)
        if step == 0:
            raise ValueError("step cannot be 0")
        n_traj = self.ag.universe.trajectory.n_frames
        return len(range(n_traj)[slice(start, stop, step)])

    # -- CSV writers -------------------------------------------------------

    def write_residue_sasa_csv(self, frame_index=None, output=None):
        """residue_sasa.csv: SASA (A^2) of every residue in one analyzed frame."""
        k, tf = self._output_frame(frame_index)
        names, cols = self._identity_columns(
            self._residue_column_atoms(), atoms=False)
        rows = zip(
            repeat(k), repeat(tf), *(c.tolist() for c in cols),
            [_fmt_float(a) for a in self.results.residue_areas[k]])
        return self._write_csv(
            output, "residue_sasa.csv",
            ["analyzed_frame", "trajectory_frame", *names, "sasa"], [rows],
            "Residue SASA")

    def _residue_area_statistics(self):
        """
        Per-frame statistics of the residue areas, for frame_sasa.csv.

        A residue is exposed when its area is at least ``area_cutoff`` and
        buried when its area is 0. The polar / apolar split follows
        :data:`APOLAR_RESIDUES`.

        :rtype: dict[str, numpy.ndarray]
        """
        areas = np.asarray(self.results.residue_areas, dtype=float)
        n = areas.shape[0]
        n_res = areas.shape[1]
        apolar = np.isin(self.ag[self._first_atom].resnames, sorted(
            APOLAR_RESIDUES))
        if n_res:
            mean, biggest = areas.mean(axis=1), areas.max(axis=1)
        else:
            mean, biggest = np.full(n, np.nan), np.zeros(n)
        n_exposed = np.count_nonzero(areas >= self.area_cutoff, axis=1)
        return {
            "mean_residue_sasa": mean,
            "max_residue_sasa": biggest,
            "n_exposed_residues": n_exposed,
            "exposed_fraction": (n_exposed / n_res if n_res
                                 else np.full(n, np.nan)),
            "n_buried_residues": np.count_nonzero(areas <= 0, axis=1),
            "polar_sasa": areas[:, ~apolar].sum(axis=1),
            "apolar_sasa": areas[:, apolar].sum(axis=1),
        }

    def write_frame_sasa_csv(self, output=None):
        """
        frame_sasa.csv: one row per analyzed frame, all numeric so that
        ``numpy.loadtxt(path, delimiter=",", skiprows=1)`` reads it.

        Columns: frame indices, ``time``, the run of each frame
        (``run_index``, ``frame_in_run``; the file name is not written), the
        total SASA, the residue SASA statistics (mean, maximum, exposed and
        buried counts, exposed fraction), and the polar and apolar SASA.
        """
        self._require_run()
        stats = self._residue_area_statistics()
        run_index, frame_in_run = self._frame_runs()
        frames = self._analyzed_frames()
        names = [
            "analyzed_frame", "trajectory_frame", "time", "run_index",
            "frame_in_run", "total_sasa", "mean_residue_sasa",
            "max_residue_sasa", "n_exposed_residues", "exposed_fraction",
            "n_buried_residues", "polar_sasa", "apolar_sasa",
        ]

        def rows():
            for k in range(self.n_frames):
                yield [
                    k, int(frames[k]),
                    _fmt_float(self.results.frame_times[k]),
                    int(run_index[k]), int(frame_in_run[k]),
                    _fmt_float(self.results.total_area[k]),
                    _fmt_float(stats["mean_residue_sasa"][k]),
                    _fmt_float(stats["max_residue_sasa"][k]),
                    int(stats["n_exposed_residues"][k]),
                    _fmt_float(stats["exposed_fraction"][k]),
                    int(stats["n_buried_residues"][k]),
                    _fmt_float(stats["polar_sasa"][k]),
                    _fmt_float(stats["apolar_sasa"][k]),
                ]

        return self._write_csv(
            output, "frame_sasa.csv", names, [rows()], "Frame SASA")

    def write_run_config(self, selection=None, output=None):
        """
        run_config.json: the parameters, the analyzed frames and the
        -b/--traj file names, so ``glyco plot`` can label runs and the
        frame table needs no file-name column.

        :param str selection: The ``--sel`` text, if known.
        :param output: Default ``<outdir>/run_config.json``.
        :rtype: pathlib.Path
        """
        self._require_run()
        output = self._output_path(output, "run_config.json")
        config = {
            "program": "glyco sasa (FreeSASA)",
            "parameters": {
                "probe_radius": self.probe_radius,
                "area_cutoff": self.area_cutoff,
                "stats_bin_width": self.stats_bin_width,
                "selection": selection or "",
            },
            "trajectory_frames": self._analyzed_frames().tolist(),
            "trajectory_files": self._trajectory_names(),
            "versions": _package_versions(),
        }
        output.write_text(
            json.dumps(config, indent=2, default=str), encoding="utf-8")
        written("Run configuration", output, base=self.outdir or ".")
        return output

    # -- setup -------------------------------------------------------------

    def _make_params(self):
        """
        FreeSASA parameters: probe radius and thread count.

        Lee-Richards (the default algorithm) is single-threaded in the FreeSASA
        C library; requesting more threads makes ``freesasa.calc`` fail inside C
        and the Python wrapper segfaults, so the count is clamped to 1. The
        clamped value is stored, so pickled workers do not warn again.
        """
        params = freesasa.Parameters()
        params.setProbeRadius(self.probe_radius)
        n = self.n_threads
        if n > 1 and params.algorithm() == freesasa.LeeRichards:
            warnings.warn(
                f"n_threads={n} ignored: FreeSASA Lee-Richards is single-threaded",
                stacklevel=3,
            )
            n = 1
        self.n_threads = n
        params.setNThreads(n)
        return params

    def _atom_elements(self):
        """
        Upper-case element symbol of every atom.

        Missing or blank elements are guessed from the atom names with
        MDAnalysis' element guesser (atom types are not used: in force-field
        topologies they are types such as ``CT1``, not elements).

        :rtype: numpy.ndarray (dtype object)
        """
        atoms = self.ag.atoms
        try:
            elements = [str(e).strip().upper() for e in atoms.elements]
        except (AttributeError, mda.exceptions.NoDataError):
            elements = [""] * len(atoms)
        missing = [i for i, e in enumerate(elements) if not e]
        if missing:
            guess = DefaultGuesser(self.ag.universe).guess_atom_element
            names = atoms.names
            for i in missing:
                elements[i] = str(guess(names[i])).strip().upper()
        return np.asarray(elements, dtype=object)

    def _prepare(self):
        """Allocate results (AnalysisBase hook); setup ran in ``__init__``."""
        n_res = len(self._unique_resindices)
        self.results = Results()
        self.results.residue_areas = np.zeros([self.n_frames, n_res])
        self.results.total_area = np.zeros([self.n_frames])
        self.results.frame_times = np.full(self.n_frames, np.nan)
        if self.keep_atom_areas:
            self.results.atom_areas = np.zeros([self.n_frames, self.ag.n_atoms])

    def _setup_atoms(self):
        """
        Per-atom FreeSASA fields, residue keys, radii and the structure check.

        Needs no trajectory slicing, so it is called from ``__init__``.

        :raises RuntimeError: If an atom has no radius (unknown element).
        """
        self.params = self._make_params()
        atoms = self.ag.atoms

        self._atom_names = [str(n).strip() for n in atoms.names]
        self._atom_resnames = [_freesasa_resname(n) for n in atoms.resnames]
        icodes = _optional_attr(atoms, "icodes", "")
        self._atom_resnums = [
            f"{int(resid)}{str(icode).strip()}"
            for resid, icode in zip(atoms.resids, icodes)
        ]
        self._atom_chains = _chain_labels(atoms)

        (self._unique_resindices, self._first_atom,
         self._resindex_inverse) = np.unique(
             self.ag.resindices, return_index=True, return_inverse=True)
        self._residue_keys = [
            (
                self._atom_chains[i].strip(), self._atom_resnums[i],
                self._atom_resnames[i]) for i in self._first_atom
        ]

        # radii once; used by the FreeSASA structure and the coordinate path
        radii, self.n_guessed_radii, self.n_vdw_radii = self._executable_radii()
        self._fixed_radii = radii
        self._radii = radii
        self._radii_list = radii.tolist()
        if self.n_vdw_radii:
            warnings.warn(
                f"{self.n_vdw_radii} atom(s) have an element without a FreeSASA "
                "element radius and use MDAnalysis vdW radii; areas may differ "
                "from the freesasa executable", stacklevel=2,
            )

        self.structure_valid, self.structure_message = (
            self._check_residue_shapes())
        self.radii_source = "classifier" if self.structure_valid else "executable"

    # -- FreeSASA structure ------------------------------------------------

    def _build_structure(self):
        """
        FreeSASA structure of the current frame with the fixed radii.

        Radii are set only if FreeSASA added every atom; otherwise the
        mismatch is reported by :meth:`_check_residue_shapes`.

        :rtype: freesasa.Structure
        """
        structure = freesasa.Structure()
        positions = np.asarray(self.ag.positions, dtype=np.float64)
        positions.setflags(write=False)  # any in-place write now raises
        xs, ys, zs = (positions[:, k].tolist() for k in range(3))

        try:
            structure.addAtoms(
                self._atom_names, self._atom_resnames, self._atom_resnums,
                self._atom_chains, xs, ys, zs,
            )
        except AttributeError:
            # older FreeSASA Python modules without addAtoms()
            for i in range(self.ag.n_atoms):
                structure.addAtom(
                    self._atom_names[i], self._atom_resnames[i],
                    self._atom_resnums[i], self._atom_chains[i], xs[i], ys[i],
                    zs[i],
                )

        if structure.nAtoms() == len(self._radii_list):
            structure.setRadii(self._radii_list)  # one call
        return structure

    def _compute_freesasa_result(self):
        """
        FreeSASA calculation on a structure of the current frame.

        Radii were validated once in :meth:`_executable_radii`.

        :rtype: freesasa.Result
        """
        return freesasa.calc(self._build_structure(), self.params)

    def _calc_from_coords(self):
        """
        FreeSASA calculation from coordinates and radii only.

        Used when the structure check fails. Residue areas are not available
        from ``calcCoord`` results, so callers sum atom areas per residue.

        :rtype: freesasa.Result
        """
        coords = np.asarray(self.ag.positions,
                            dtype=np.float64).ravel().tolist()
        return freesasa.calcCoord(coords, self._radii_list, self.params)

    @staticmethod
    def _freesasa_residue_key(chain, residue_area):
        """
        (chain, resnum + icode, resname) key of a FreeSASA residue area.

        :rtype: tuple[str, str, str]
        """
        return (
            str(chain).strip(), str(residue_area.residueNumber).strip(),
            _freesasa_resname(residue_area.residueType),
        )

    def _check_residue_shapes(self):
        """
        Check that FreeSASA and MDAnalysis describe the same residues with
        unique keys, so that areas can be mapped by key.

        :return: ``(valid, message)``; the message explains a failed check.
        :rtype: tuple[bool, str]
        """
        if len(set(self._residue_keys)) != len(self._residue_keys):
            seen, dups = set(), []
            for key in self._residue_keys:
                if key in seen:
                    dups.append(key)
                seen.add(key)
            return False, (
                "several MDAnalysis residues share a FreeSASA key "
                f"(chain, resnum, resname): {dups[:5]}")

        result = self._compute_freesasa_result()
        if result.nAtoms() != self.ag.n_atoms:
            return False, (
                f"FreeSASA added {result.nAtoms()} of "
                f"{self.ag.n_atoms} atoms (unclassifiable atoms "
                "are not added by Structure.addAtom)")

        freesasa_keys = [
            self._freesasa_residue_key(chain, area)
            for chain, residue_dict in result.residueAreas().items()
            for area in residue_dict.values()
        ]
        if (len(freesasa_keys) != len(self._residue_keys)
                or set(freesasa_keys) != set(self._residue_keys)):
            missing = sorted(set(self._residue_keys) - set(freesasa_keys))
            extra = sorted(set(freesasa_keys) - set(self._residue_keys))
            return False, (
                "FreeSASA residues do not match MDAnalysis residues; "
                f"missing {missing[:5]}, unexpected {extra[:5]}")
        return True, ""

    def _ordered_residue_areas(self, result):
        """
        Residue areas in the order of the residue keys (ascending resindex),
        mapped by key.

        :param result: FreeSASA result of a valid structure.
        :type result: freesasa.Result
        :rtype: numpy.ndarray of float
        :raises ValueError: On duplicate or missing FreeSASA residue keys.
        """
        area_by_key = {}
        for chain, residue_dict in result.residueAreas().items():
            for residue_area in residue_dict.values():
                key = self._freesasa_residue_key(chain, residue_area)
                if key in area_by_key:
                    raise ValueError(f"Duplicate FreeSASA residue key: {key}")
                area_by_key[key] = float(residue_area.total)

        missing = [key for key in self._residue_keys if key not in area_by_key]
        if missing:
            raise ValueError(
                f"FreeSASA did not return areas for these residues: {missing[:10]}"
            )
        return np.asarray(
            [area_by_key[key] for key in self._residue_keys], dtype=float)

    def _executable_radii(self):
        """
        Radii as the freesasa executable assigns them with default options.

        ProtOr (default classifier) for atoms it knows; FreeSASA's element
        radius for unknown H/C/N/O/P/S atoms; MDAnalysis' vdW radius for any
        other element.

        :return: ``(radii, n_guessed, n_vdw)``: the radii, the number of
            FreeSASA element radii and the number of vdW fallback radii.
        :rtype: tuple[numpy.ndarray, int, int]
        :raises RuntimeError: If an atom has no radius (unknown element) or
            the classifier returns a non-positive radius.
        """
        classifier = freesasa.Classifier()  # default classifier (ProtOr)
        elements = self._atom_elements()
        radii = np.full(self.ag.n_atoms, np.nan)
        n_guessed = n_vdw = 0
        for i, (resname, name, element) in enumerate(zip(self._atom_resnames,
                                                         self._atom_names,
                                                         elements)):
            r = classifier.radius(resname, name)
            if r < 0:  # unknown to the classifier
                r = _FREESASA_ELEMENT_RADII.get(element)
                if r is not None:
                    n_guessed += 1
                else:
                    r = _VDW_RADII.get(element)
                    if r is None:
                        continue  # reported below
                    n_vdw += 1
            radii[i] = r

        bad = np.flatnonzero(~(radii > 0))  # also catches nan
        if bad.size:
            listed = ", ".join(
                f"{self.ag[i].resname}:{self.ag[i].name} "
                f"(element {elements[i] or '?'})" for i in bad[:10])
            raise RuntimeError(
                f"no valid radius for {bad.size} atom(s): {listed}")
        return radii, n_guessed, n_vdw

    # -- per frame ---------------------------------------------------------

    def _single_frame(self):
        """
        Residue (and optionally atom) areas of the current frame (AnalysisBase hook).

        Per-atom areas are read only when they are stored or needed for the
        residue sums of an invalid structure.

        :raises ValueError: On an unexpected number of residue or atom areas.
        """
        residue_areas = None
        if self.structure_valid:
            result = self._compute_freesasa_result()
            residue_areas = self._ordered_residue_areas(result)
        else:
            result = self._calc_from_coords()

        atom_areas = None
        if self.keep_atom_areas or not self.structure_valid:
            n_atoms = result.nAtoms()
            atom_areas = np.fromiter(
                (result.atomArea(i) for i in range(n_atoms)), dtype=float,
                count=n_atoms,
            )
            if not self.structure_valid:
                residue_areas = self.sum_areas_per_residue(atom_areas)

        if residue_areas is None:
            raise ValueError(
                "FreeSASA residue areas were not computed for this frame")
        if len(residue_areas) != len(self._unique_resindices):
            raise ValueError(
                "Unexpected number of residue areas: "
                f"{len(residue_areas)}; expected {len(self._unique_resindices)}"
            )

        self.results.residue_areas[self._frame_index, :] = residue_areas
        self.results.total_area[self._frame_index] = result.totalArea()
        try:  # some readers have no time; the column stays nan
            self.results.frame_times[self._frame_index] = float(
                self.u.trajectory.ts.time)
        except (AttributeError, TypeError, ValueError):
            pass

        if self.keep_atom_areas:
            if len(atom_areas) != self.ag.n_atoms:
                raise ValueError(
                    "FreeSASA returned an unexpected number of atom areas: "
                    f"{len(atom_areas)}; expected {self.ag.n_atoms}")
            self.results.atom_areas[self._frame_index, :] = atom_areas

    def sum_areas_per_residue(self, areas):
        """
        Sum per-atom areas per residue (ascending resindex order).

        :param numpy.ndarray areas: One area per atom of ``ag``.
        :rtype: numpy.ndarray of float
        :raises ValueError: If ``areas`` does not have one entry per atom.
        """
        if len(areas) != self.ag.n_atoms:
            raise ValueError(
                f"areas has {len(areas)} entries but atomgroup has "
                f"{self.ag.n_atoms} atoms")
        return np.bincount(
            self._resindex_inverse, weights=areas,
            minlength=len(self._unique_resindices),
        )

    # -- parallel backends -------------------------------------------------

    def _get_aggregator(self):
        """
        How results from parallel workers are combined.

        :rtype: MDAnalysis.analysis.results.ResultsGroup
        """
        lookup = {
            "residue_areas": ResultsGroup.ndarray_vstack,  # (frames, residues)
            "total_area": ResultsGroup.ndarray_hstack,  # (frames,)
            "frame_times": ResultsGroup.ndarray_hstack,  # (frames,)
        }
        if self.keep_atom_areas:
            lookup["atom_areas"] = ResultsGroup.ndarray_vstack
        return ResultsGroup(lookup=lookup)
