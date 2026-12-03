"""
Handler of glyco run: one structure or --indir, with the job runner.
"""


import os
import sys
from pathlib import Path

from glycokit.console import error, heading, set_color_mode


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
