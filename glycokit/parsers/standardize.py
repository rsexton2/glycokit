"""
standardize_parser: options of glyco standardize.
"""


from glycokit._cli_common import (
    add_color, add_option, chain_id, glyco_parser, non_negative_int,
    positive_float, resname_pair, segid,
)


def standardize_parser():
    """
    Command-line parser of ``glyco standardize``.

    Defaults must match :class:`glycokit.standardize.StandardizeOptions`
    (checked by the test suite); they are written out here because
    standardize.py imports this module. Defaults are appended to the help
    text by :class:`_GlycoHelpFormatter`.

    :rtype: argparse.ArgumentParser
    """
    parser = glyco_parser(
        "glyco standardize", (
            "Normalise a structure (and optionally its trajectory) for glyco / "
            "GLYCO: unique residue labels, glycans in their own chains with "
            "sequential resids, split merged residues, fixed-column PDB output. "
            "Atom order and count are preserved unless glycans are moved "
            "(see --glycan-placement)."),
        (
            "outputs: <prefix>.pdb, <prefix>_residues.csv, <prefix>_report.json "
            "(+ <prefix>_atom_map.csv and a reordered trajectory when atoms are "
            "moved)\n\n"
            "examples:\n"
            "  glyco standardize protein.pdb\n"
            "  glyco standardize system.gro --traj md.xtc -o system_std\n"
            "  glyco standardize model.pdb --glycan-resnames 0GA 4YB --not-glycan NAD\n"
            "  glyco standardize model.pdb --glycan-chain-mode single --glycan-chain G\n"
            "  glyco standardize model.pdb --resname-map HSD=HIS CYX=CYS\n"),
    )

    # --- input and output ---------------------------------------------------
    io_group = parser.add_argument_group("input and output")
    add_option(
        io_group, ("topology", ),
        "input structure / topology file (any MDAnalysis format; PDB input "
        "keeps record types and CRYST1)", metavar="TOPOLOGY",
    )
    add_option(
        io_group, ("-o", "--out"),
        "output prefix; a trailing .pdb is removed. None: <input>_std next "
        "to the input file", dest="out", type=str, default=None,
        metavar="PREFIX",
    )
    add_option(
        io_group, ("--traj", ),
        "trajectory file loaded with the topology. Its --frame gives the "
        "output coordinates; if atoms are reordered, a reordered copy "
        "<prefix><suffix> is written", dest="traj", type=str, default=None,
        metavar="PATH",
    )
    add_option(
        io_group, ("--topology-format", ),
        "explicit MDAnalysis topology format (e.g. PDB, PSF, GRO) when the "
        "file extension does not identify it", dest="topology_format", type=str,
        default=None, metavar="FORMAT",
    )
    add_option(
        io_group, ("--frame", ),
        "trajectory frame whose coordinates are written to the output PDB",
        dest="frame", type=non_negative_int, default=0, metavar="N",
    )

    # --- glycan detection ---------------------------------------------------
    detect = parser.add_argument_group("glycan detection")
    add_option(
        detect, ("--glycan-guess", ),
        "off: built-in names and --glycan-resnames only; names: also CHARMM "
        "and PDB CCD carbohydrate names; auto: also detect sugar rings from "
        "the structure (decisions are listed in the report)",
        dest="glycan_guess", choices=("off", "names", "auto"), default="auto",
    )
    add_option(
        detect, ("--glycan-resnames", ),
        "extra residue names always treated as glycans (added to the built-in lists)",
        dest="glycan_resnames", nargs="+", default=None, metavar="NAME",
    )
    add_option(
        detect, ("--not-glycan", ),
        "residue names never treated as glycans; overrides every name list "
        "and the structure test", dest="not_glycan", nargs="+", default=None,
        metavar="NAME",
    )

    # --- glycan labels and placement ----------------------------------------
    glycans = parser.add_argument_group("glycan labels and placement")
    add_option(
        glycans, ("--glycan-chain-mode", ),
        "attached: glycans linked to a protein chain get its case-swapped "
        "letter (A -> a); single: all glycans in --glycan-chain (old "
        "behaviour)", dest="glycan_chain_mode", choices=("attached", "single"),
        default="attached",
    )
    add_option(
        glycans, ("--glycan-chain", ),
        "chain for unattached glycans, or for all glycans with "
        "--glycan-chain-mode single", dest="glycan_chain", type=chain_id,
        default="G", metavar="ID",
    )
    add_option(
        glycans, ("--glycan-segid", ),
        "segid of the --glycan-chain glycans. None: same as the chain",
        dest="glycan_segid", type=segid, default=None, metavar="SEGID",
    )
    add_option(
        glycans, ("--glycan-resid-start", ),
        "first resid of every glycan chain (glycans are numbered sequentially)",
        dest="glycan_resid_start", type=int, default=1, metavar="N",
    )
    add_option(
        glycans, ("--glycan-record", ),
        "record type written for glycan atoms; keep: as in the input (ATOM if unknown)",
        dest="glycan_record", choices=("keep", "ATOM", "HETATM"),
        default="keep",
    )
    add_option(
        glycans, ("--glycan-placement", ),
        "keep: input atom order; after-chain: attached glycans follow their "
        "chain (before its TER); end: all glycans after all polymer chains. "
        "auto: after-chain without --traj, keep with --traj",
        dest="glycan_placement", choices=("auto", "keep", "after-chain", "end"),
        default="auto",
    )
    add_option(
        glycans, ("--ter-before-glycans", ),
        "write TER between a protein chain and its attached glycans (old "
        "behaviour); by default TER follows the trailing glycans",
        dest="ter_before_glycans", action="store_true",
    )
    add_option(
        glycans, ("--link-cutoff", ),
        "maximum glycan C1 - acceptor distance (in Angstrom) for a covalent "
        "link when the input has no bonds", dest="link_cutoff",
        type=positive_float, default=2.0, metavar="ANGSTROM",
    )

    # --- chains, residues and atom names ------------------------------------
    names = parser.add_argument_group("chains, residues and atom names")
    add_option(
        names, ("--protein-chain-default", ),
        "first chain letter used when the input has no chain IDs (e.g. GRO); "
        "a new chain starts where the residue numbering restarts",
        dest="protein_chain_default", type=chain_id, default="A", metavar="ID",
    )
    add_option(
        names, ("--chain-overflow", ),
        "when repeated chain copies exceed the 62 PDB chain IDs: segid: reuse "
        "letters and distinguish copies by segid (cols 73-76); error: fail",
        dest="chain_overflow", choices=("segid", "error"), default="segid",
    )
    add_option(
        names, ("--no-renumber-solvent", ),
        "keep the input resids of solvent / ions / ligands without a chain ID "
        "(by default they are placed in their own chain and renumbered from 1)",
        dest="no_renumber_solvent", action="store_true",
    )
    add_option(
        names, ("--keep-his-names", ),
        "keep histidine protonation names (HSD, HSE, HSP, HID, HIE, HIP) "
        "instead of renaming them to HIS", dest="keep_his_names",
        action="store_true",
    )
    add_option(
        names, ("--no-terminal-oxygens", ),
        "keep CHARMM terminal oxygen names OT1/OT2 instead of renaming them to O/OXT",
        dest="no_terminal_oxygens", action="store_true",
    )
    add_option(
        names, ("--caps", ),
        "keep: CHARMM terminal cap atoms stay in their residue; split: move "
        "them into separate ACE / NME residues", dest="caps",
        choices=("keep", "split"), default="keep",
    )
    add_option(
        names, ("--resname-map", ),
        "residue renames applied after all other renames, as OLD=NEW pairs "
        "(NEW at most 4 characters)", dest="resname_map", nargs="*",
        type=resname_pair, default=[], metavar="OLD=NEW",
    )
    add_option(
        names, ("--long-resnames", ),
        "4-character residue names (nonstandard in PDB columns 18-21): allow "
        "silently, warn, or error", dest="long_resnames",
        choices=("allow", "warn", "error"), default="warn",
    )

    # --- structure checks ---------------------------------------------------
    checks = parser.add_argument_group("structure checks")
    add_option(
        checks, ("--allow-incomplete", ),
        "warn instead of failing when protein residues have missing backbone "
        "or side-chain heavy atoms", dest="allow_incomplete",
        action="store_true",
    )
    add_option(
        checks, ("--gap-cutoff", ),
        "C(i)-N(i+1) distance (in Angstrom) above which a chain gap is "
        "reported (gaps are allowed)", dest="gap_cutoff", type=positive_float,
        default=2.0, metavar="ANGSTROM",
    )
    add_option(
        checks, ("--altloc", ),
        "keep: write all alternate locations; first: keep only the first "
        "altloc per residue (drops atoms; not allowed with --traj)",
        dest="altloc", choices=("keep", "first"), default="keep",
    )

    # --- PDB records --------------------------------------------------------
    records = parser.add_argument_group("PDB records")
    add_option(
        records, ("--conect", ),
        "CONECT records: none; het: hetero groups, glycan links and "
        "non-peptide polymer links (e.g. disulfides); all: every topology bond",
        dest="conect", choices=("none", "het", "all"), default="het",
    )
    add_option(
        records, ("--no-keep-cryst1", ), "do not write the input box as CRYST1",
        dest="no_keep_cryst1", action="store_true",
    )
    add_option(
        records, ("--cryst1", ),
        "explicit box written as CRYST1 with space group P 1: A B C "
        "[ALPHA BETA GAMMA]; angles default to 90", dest="cryst1", nargs="+",
        type=positive_float, default=None, metavar="X",
    )

    # --- misc ---------------------------------------------------------------
    misc = parser.add_argument_group("misc")
    add_color(misc)
    return parser
