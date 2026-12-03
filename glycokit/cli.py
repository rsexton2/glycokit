"""
glyco command-line entry point (GlyCo, GLYcan COverage).

Subcommands::

    glyco run ...          glycan coverage analysis (glycokit.glyco)
    glyco standardize ...  normalise structure inputs (glycokit.standardize)
    glyco app ...          start the GlyCo web app (Streamlit)
    glyco sasa ...         per-residue FreeSASA analysis (glycokit.sasa)
    glyco plot ...         combine plots from separate glyco runs

Each subcommand handler lives in this module and passes everything after the
subcommand to the options of its own parser, so each keeps its own options
and ``--help``. The analysis modules hold only analysis code and are imported
inside the handlers, so ``glyco --help`` and ``glyco --version`` stay fast.
"""

import difflib
import os
import sys
import warnings
from importlib import metadata
from pathlib import Path

from glycokit.console import (
    error, heading, info, set_color_mode, style, warning, written,
)


def _version():
    """Installed glycokit version, or 'unknown'."""
    try:
        return metadata.version("glycokit")
    except metadata.PackageNotFoundError:
        return "unknown"


def _usage():
    """Top-level help text."""
    width = max(map(len, COMMANDS))
    lines = ["usage: glyco <command> [options]", "", "commands:"]
    lines += [
        f"  {style(f'{name:<{width}}', 'bold')}  {text}"
        for name, (_, text) in COMMANDS.items()
    ]
    lines += ["", "Run 'glyco <command> --help' for the options of a command."]
    return "\n".join(lines)


def _run_glyco(argv=None):
    """
    Command-line entry point.

    :param argv: Arguments (default: ``sys.argv[1:]``).
    :type argv: list[str] or None
    :return: Exit status (0 on success, 1 on failure or declined overwrite).
    :rtype: int
    """
    from glycokit.config import _JOB_ERRORS
    from glycokit.parsers import base_parser
    from glycokit.progress import Progress, progress_verbose
    from glycokit.utils import (
        confirm_overwrite, prepare_plotting, validate_arguments,
    )
    from glycokit.warnlog import warning_log

    parser = base_parser()
    args = parser.parse_args(argv)
    set_color_mode(args.color)
    validate_arguments(args, parser.error)  # before loading any files
    if args.write_plots:
        prepare_plotting(parser.error)

    is_streamlit = os.environ.get("GLYCO_STREAMLIT") == "1"
    verbose = False if is_streamlit else args.verbose
    log_path = os.path.join(args.outdir, "mdanalysis_warnings.log")

    if args.indir is None:
        if not confirm_overwrite(args.outdir, args):
            return 1
        os.makedirs(args.outdir, exist_ok=True)
        with warning_log(log_path):
            _run_job(
                args, args.top, args.traj, args.outdir, verbose, parser=parser)
        return 0

    # --indir: the base directory only holds subfolders and the log
    os.makedirs(args.outdir, exist_ok=True)
    failures = []
    with warning_log(log_path):
        outdirs = _structure_outdirs(args.structures, args.outdir)
        bar = Progress(
            len(args.structures), "structures", "structure",
            verbose=progress_verbose(args), leave=True, progress_file=None)
        with bar:
            for n, (path, outdir) in enumerate(zip(args.structures, outdirs),
                                               1):
                with bar.pause():
                    heading(f"[{n}/{len(args.structures)}] {path}")
                    if not confirm_overwrite(outdir, args):
                        failures.append(
                            (path, "output exists and overwrite declined"))
                        continue
                    try:
                        _run_job(args, path, None, outdir, verbose)
                    except _JOB_ERRORS as e:
                        error(f"{path}: {e}")
                        failures.append((path, str(e)))

                bar.update(1)

    if failures:
        error(f"{len(failures)} of {len(args.structures)} structure(s) failed:")
        for path, reason in failures:
            print(f"    {path}: {reason}", file=sys.stderr)
        return 1
    return 0


def _run_job(args, top, traj, outdir, verbose, parser=None):
    """Load one structure, run the analysis and write its outputs."""
    from glycokit.config import _LOAD_ERRORS
    from glycokit.glyco import GlycoAnalysis
    from glycokit.progress import mda_progressbar_kwargs, progress_verbose
    from glycokit.utils import load_universe

    try:
        u = load_universe(top, traj)
    except _LOAD_ERRORS as e:
        msg = (
            f"could not load {top}" + (
                " with -b/--traj (do all trajectory files "
                "match the topology's atom count?)" if traj else "") + f": {e}")
        if parser is not None:
            parser.error(msg)
        raise ValueError(msg) from e
    GlycoAnalysis.from_args(
        u, args, parser=parser, top=top, traj=traj, indir=None,
        outdir=outdir).run(
            verbose=verbose, progressbar_kwargs=mda_progressbar_kwargs(
                "Running GLYCO Analysis", progress_verbose(args)))


def _structure_outdirs(structures, base_outdir):
    """One output subfolder per structure, disambiguating clashing stems."""
    stems = [Path(p).stem for p in structures]
    return [
        os.path.join(
            base_outdir, stem
            if stems.count(stem) == 1 else Path(path).name.replace(".", "_"),
        ) for path, stem in zip(structures, stems)
    ]


def _run_sasa(argv=None):
    """Entry point of ``glyco sasa``; returns an exit status."""
    import numpy as np

    from glycokit.config import _LOAD_ERRORS, _SELECTION_ERRORS
    from glycokit.mdafreesasa import FreesasaAnalysis
    from glycokit.parsers import sasa_parser
    from glycokit.progress import progress_verbose
    from glycokit.sasa import ATOM_AREAS_NAME, planned_outputs
    from glycokit.utils import (
        confirm_overwrite, heavy_atoms, load_universe, prepare_plotting,
    )
    from glycokit.warnlog import warning_log

    parser = sasa_parser()
    args = parser.parse_args(argv)
    set_color_mode(args.color)
    if args.write_chimerax:
        args.write_stats = True  # as in glyco run

    _check_frame_options(parser, args)
    if args.write_plots:
        prepare_plotting(parser.error)

    for path in [args.top, *(args.traj or [])]:
        if not os.path.isfile(path):
            parser.error(f"no such file: {path!r}")

    outdir = args.outdir or f"sasa_{Path(args.top).stem}"
    if not confirm_overwrite(outdir, args, names=planned_outputs(args)):
        return 1
    os.makedirs(outdir, exist_ok=True)

    with warning_log(os.path.join(outdir, "mdanalysis_warnings.log")):
        try:
            u = load_universe(args.top, args.traj)
        except _LOAD_ERRORS as e:
            parser.error(f"could not load {args.top}: {e}")
        _check_frames_in_range(parser, args, u.trajectory.n_frames)

        try:
            ag = heavy_atoms(u.select_atoms(args.selection))
        except _SELECTION_ERRORS as e:
            parser.error(f"invalid --sel ({args.selection!r}): {e}")
        if len(ag) == 0:
            parser.error(f"--sel selected 0 heavy atoms ({args.selection!r})")

        try:
            fsa = FreesasaAnalysis(
                ag, args.sasa_probe, outdir=outdir,
                keep_atom_areas=args.write_atom_areas,
                stats_bin_width=args.stats_bin_width)
        except RuntimeError as e:  # e.g. an atom without a radius
            parser.error(str(e))

        run = {
            "start": args.frame_start,
            "stop": args.frame_stop,
            "step": args.frame_step,
            "frames": args.frame_list,
        }

        # validate --bfactor-frame before the (slow) FreeSASA pass
        n_sel = fsa.n_selected_frames(**run)
        try:
            fsa._resolve_frame_index(args.bfactor_frame, n=n_sel)  # pylint: disable=protected-access
        except (ValueError, IndexError) as e:
            parser.error(str(e))

        if not fsa.structure_valid:
            warnings.warn(
                f"FreeSASA structure check failed ({fsa.structure_message}); "
                "areas use coordinates and radii only", stacklevel=1)

        fsa.run_parallel(args.n_workers, verbose=progress_verbose(args), **run)

        heading(f"Writing results to {style(outdir + '/', 'cyan')}")
        fsa.write_bfactors(
            frame_index=args.bfactor_frame, default_name="sasa_bfactors.pdb",
            label="SASA B-factors")
        fsa.write_residue_sasa_csv(frame_index=args.bfactor_frame)
        fsa.write_frame_sasa_csv()

        stats_pdb = None
        if args.write_stats:
            if fsa.n_frames == 1:
                warnings.warn(
                    "--write-stats with one frame: every mode is that "
                    "frame's SASA bin and every width is 0", stacklevel=1)
            fsa.write_histograms_csv(
                default_name="sasa_histograms.csv", label="SASA histograms")
            fsa.write_statistics_csv(
                default_name="sasa_statistics.csv", label="SASA statistics")
            stats_pdb = fsa.write_statistics_pdb(  # name: _stats_pdb_name
                frame_index=args.bfactor_frame,
                label="SASA statistics B-factors")

        if args.write_plots:
            fsa.plot_timeseries()
            fsa.plot_top_residues(trajectories=args.plot_trajectories)

        try:
            if args.write_vmd:
                fsa.write_vmd_user_script()
            if args.write_chimerax:
                fsa.write_chimerax_script(structure=stats_pdb)
        except (ValueError, FileNotFoundError) as e:
            parser.error(str(e))  # usage message, exit status 2

        if args.write_atom_areas:
            np.save(
                os.path.join(outdir, ATOM_AREAS_NAME), fsa.results.atom_areas)
    return 0


def _check_frame_options(parser, args):
    """Frame-option errors that need no Universe (argparse exit 2)."""
    slice_given = any(
        v is not None
        for v in (args.frame_start, args.frame_stop, args.frame_step))
    if args.frame_list and slice_given:
        parser.error("--frames is not allowed with --start/--stop/--step")
    if args.frame_step == 0:
        parser.error("--step cannot be 0")
    if args.frame_list and any(f < 0 for f in args.frame_list):
        parser.error("--frames must be non-negative")


def _check_frames_in_range(parser, args, n_traj):
    """--frames entries must exist in the trajectory."""
    bad = [f for f in (args.frame_list or []) if f >= n_traj]
    if bad:
        parser.error(
            f"--frames {bad[:5]} out of range for {n_traj} trajectory "
            f"frame(s); valid values are 0 to {n_traj - 1}")


def _run_plot(argv=None):
    """
    Entry point of ``glyco plot-runs``.

    :param argv: Arguments (default: ``sys.argv[1:]``).
    :type argv: list[str] or None
    :return: Exit status (0 on success, 1 on failure or declined overwrite).
    :rtype: int
    """
    from glycokit.parsers import plot_runs_parser
    from glycokit.plotting.runs import (
        bin_width, load_runs, write_plot, x_label, y_label,
    )
    from glycokit.utils import confirm_overwrite, prepare_plotting

    parser = plot_runs_parser()
    cfg = parser.parse_args(argv)
    set_color_mode(cfg.color)
    prepare_plotting(parser.error)  # sets MPLBACKEND before matplotlib

    output = Path(cfg.output)
    try:
        series = load_runs(cfg.outdirs, cfg)
        column = series[0].column
        multi = max(s.parts for s in series) > 1
        factor, xlabel = x_label(cfg.x, cfg.plot_trajectories, series, multi)
        if factor != 1.0:
            for s in series:
                s.x = [v * factor for v in s.x]
        if not confirm_overwrite(str(output.parent or "."), cfg,
                                 names=[output.name]):
            return 1
        write_plot(
            series, output, width=bin_width(series, column), xlabel=xlabel,
            ylabel=y_label(column), title=cfg.title)
    except (OSError, ValueError) as exc:
        error(f"glyco plot-runs: {exc}")
        return 1

    info(f"{len(series)} line(s), {sum(len(s.x) for s in series)} point(s)")
    written("Run comparison", output, base=output.parent or ".")
    return 0


def _run_standardize(argv=None):
    """
    Command-line entry point: standardize, verify and print the report summary.

    :param argv: Arguments (default: ``sys.argv[1:]``).
    :type argv: list[str] or None
    """
    from glycokit.parsers import standardize_parser
    from glycokit.standardize.core import (
        default_output_prefix, normalise_output_prefix, standardize, verify,
    )
    from glycokit.standardize.model import StandardizeOptions

    p = standardize_parser()
    a = p.parse_args(argv)
    set_color_mode(a.color)

    if a.cryst1 and len(a.cryst1) not in (3, 6):
        p.error(
            f"--cryst1 takes 3 or 6 values (A B C [ALPHA BETA GAMMA]), "
            f"got {len(a.cryst1)}"
        )

    out = normalise_output_prefix(a.out) if a.out else default_output_prefix(a.topology)
    opt = StandardizeOptions(
        altloc=a.altloc,
        caps=a.caps,
        chain_overflow=a.chain_overflow,
        conect=a.conect,
        cryst1=tuple(a.cryst1) if a.cryst1 else None,
        frame=a.frame,
        gap_cutoff=a.gap_cutoff,
        glycan_chain_mode=a.glycan_chain_mode,
        glycan_chain=a.glycan_chain,
        glycan_guess=a.glycan_guess,
        glycan_placement=a.glycan_placement,
        glycan_record=a.glycan_record,
        glycan_resid_start=a.glycan_resid_start,
        glycan_resnames=tuple(a.glycan_resnames) if a.glycan_resnames else None,
        glycan_segid=a.glycan_segid,
        histidine=None if a.keep_his_names else "HIS",
        incomplete_sidechains="warn" if a.allow_incomplete else "error",
        keep_cryst1=not a.no_keep_cryst1,
        link_cutoff=a.link_cutoff,
        long_resnames=a.long_resnames,
        not_glycan=tuple(a.not_glycan) if a.not_glycan else None,
        protein_chain_default=a.protein_chain_default,
        renumber_blank_other=not a.no_renumber_solvent,
        resname_map=dict(a.resname_map),  # was (dict(...),): see below
        ter_before_glycans=a.ter_before_glycans,
        terminal_oxygens=not a.no_terminal_oxygens,
    )
    rep = standardize(a.topology, out, a.traj, opt, a.topology_format)

    verify(f"{out}.pdb", a.traj, rep)

    for w in rep["warnings"]:
        warning(w)
    for i in rep["info"]:
        info(i)
    heading(
        f"{rep['n_residues']} residues, {len(rep['glycans'])} glycans, "
        f"{len(rep['links'])} glycan links, {len(rep['gaps'])} gaps, "
        f"{len(rep.get('chain_copies', []))} chain copies relabelled -> "
        f"{style(out + '.pdb', 'cyan')}"
    )


USAGE = """\
usage: glyco app [STREAMLIT OPTIONS]

Start the GlyCo web app in a local Streamlit server and open it in the
browser. Options are passed to 'streamlit run', for example:

  glyco app --server.port 8502
  glyco app --server.maxUploadSize 2000
  glyco app --server.headless true      (do not open a browser)

Stop the server with Ctrl+C.
"""


def _run_app(argv=None):
    """
    Start the Streamlit app.

    :param argv: Streamlit options (default: ``sys.argv[1:]``).
    :type argv: list[str] or None
    :return: Exit status of the Streamlit server.
    :rtype: int
    """
    import importlib.util
    import subprocess
    from importlib import resources

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] in (["-h"], ["--help"]):
        print(USAGE)
        return 0
    if importlib.util.find_spec("streamlit") is None:
        print(
            "glyco app: error: Streamlit is not installed; install it with "
            "'pip install streamlit' or 'pip install \"glycokit[app]\"'",
            file=sys.stderr,
        )
        return 1

    script = resources.files("glycokit") / "app.py"
    with resources.as_file(script) as path:  # a real file for the server
        cmd = [sys.executable, "-m", "streamlit", "run", str(path), *argv]
        try:
            return subprocess.call(cmd)
        except KeyboardInterrupt:  # Ctrl+C stops the server
            return 130


# subcommand -> (handler(argv) -> exit status, one-line description)
COMMANDS = {
    "run": (_run_glyco, "glycan coverage of protein surface residues"),
    "standardize": (_run_standardize,
                    "normalise structure inputs for glyco / GLYCO"),
    "app": (_run_app, "start the GlyCo web app (Streamlit)"),
    "sasa": (_run_sasa, "per-residue FreeSASA areas as PDB B-factors"),
    "plot": (_run_plot, "combine plots from separate glyco runs"),
}


def main(argv=None):
    """
    Dispatch to a subcommand.

    :param argv: Arguments (default: ``sys.argv[1:]``).
    :type argv: list[str] or None
    :return: Exit status of the subcommand (0 on success).
    :rtype: int
    """
    argv = list(sys.argv[1:] if argv is None else argv)

    if not argv or argv[0] in ("-h", "--help"):
        print(_usage(), file=sys.stdout if argv else sys.stderr)
        return 0 if argv else 1
    if argv[0] in ("-V", "--version"):
        print(f"glyco (glycokit) {_version()}")
        return 0

    command, rest = argv[0], argv[1:]
    if command not in COMMANDS:
        close = difflib.get_close_matches(command, COMMANDS, n=1)
        hint = f" (did you mean {close[0]!r}?)" if close else ""
        error(f"unknown command {command!r}{hint}")
        print(f"\n{_usage()}", file=sys.stderr)
        return 2

    # 'glyco run' / 'glyco standardize' without options: show that command's help
    if not rest and command != "app":
        rest = ["--help"]

    handler = COMMANDS[command][0]

    # argparse parsers without an explicit prog name it after sys.argv[0]
    old_argv0 = sys.argv[0]
    sys.argv[0] = f"glyco {command}"
    try:
        status = handler(rest)
    except ValueError as e:
        if command != "standardize":
            raise
        # standardize reports invalid input as ValueError; show it without a traceback
        print(f"glyco standardize: error: {e}", file=sys.stderr)
        return 1
    finally:
        sys.argv[0] = old_argv0
    return 0 if status is None else int(status)


if __name__ == "__main__":
    sys.exit(main())
