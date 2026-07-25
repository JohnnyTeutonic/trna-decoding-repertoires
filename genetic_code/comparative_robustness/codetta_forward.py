"""
GENOME-SCALE FORWARD TEST of the majorization-move law against the Codetta screen.

Papers A/B were built and verified on the ~16 NCBI translation tables. This script
tests the *generative* prediction of the majorization account (majorization_move_bias.py,
G-series) against a genome-scale, largely held-out catalogue: the genetic codes that
Codetta (Shulgina & Eddy 2021, eLife) inferred for >250,000 bacterial and archaeal
genomes (dereplicated to ~48,693 species). Each species carries a 64-codon inferred
code; every codon whose inferred meaning differs from the Standard Code is a
reassignment EVENT the majorization model never saw.

We score each reassignment as a single-codon MOVE on the Standard-code background
(engine-computed, exactly as in Papers A/B): dS3 = silent_edges(pos 2) change,
dDsw = superwobble decoding-set change. Classify:
    economy-nonworsening : dDsw <= 0            (move up/along the majorization order)
    pareto-up-order      : dS3 >= 0 AND dDsw <= 0 (at least one strict)

------------------------------------------------------------------------------
PRE-REGISTERED (stated here, in code, BEFORE the numbers are read):

F1  SOUNDNESS.  The Standard one-letter reference string maps EXACTLY to
    codes.STANDARD_CODE (0 mismatches) and reproduces baseline S3=64. Rules out
    codon-order / label bugs on the imported strings.

F2  MAIN (distinct moves).  The set of DISTINCT reassignments (codon->aa)
    discovered by Codetta is economy-nonworsening at a rate ABOVE the all-moves
    null (all 64 codons x every target label). One-sided binomial.

F3  GENOME-WEIGHTED.  Weighting each distinct move by the number of independent
    species that carry it, the economy-nonworsening fraction exceeds the null.

F4  HELD-OUT (novel only).  Restricting to reassignments NOT present in the NCBI
    variant tables used to build the model (codes.VARIANT_OVERRIDES), the
    enrichment persists -- a genuine out-of-sample confirmation.

F5  MECHANISM SPLIT (honesty).  Report stop-origin vs sense-origin reassignments
    separately against mechanism-matched nulls, so no single move type silently
    carries the signal and the two evolutionary regimes are kept distinct.
------------------------------------------------------------------------------

Usage:  python codetta_forward.py [--csv data/codetta/SupplFile1_all_assemblies.csv]
                                  [--all]   (use all assemblies, not just dereplicated)
                                  [--min-species N]  (confident cut: move seen in >=N species)
"""

from __future__ import annotations

import argparse
import csv
import sys
from math import comb
from typing import Dict, List, Tuple

import codes
from metric import silent_edges
from wobble_decoding import decoding_set_size

csv.field_size_limit(10_000_000)

STD = codes.STANDARD_CODE
BASE_S3 = silent_edges(STD, position=2)
BASE_DSW = decoding_set_size(STD, "superwobble")

# one-letter -> three-letter (codes.py vocabulary); '*' is Stop, '?' uninferred.
AA1TO3 = {
    "A": "Ala", "R": "Arg", "N": "Asn", "D": "Asp", "C": "Cys", "E": "Glu",
    "Q": "Gln", "G": "Gly", "H": "His", "I": "Ile", "L": "Leu", "K": "Lys",
    "M": "Met", "F": "Phe", "P": "Pro", "S": "Ser", "T": "Thr", "W": "Trp",
    "Y": "Tyr", "V": "Val", "*": "Stop",
}

# NCBI codon order for a 64-char code string: base1 slowest, base3 fastest, TCAG.
CODON_ORDER = [
    "TCAG"[i // 16] + "TCAG"[(i // 4) % 4] + "TCAG"[i % 4] for i in range(64)
]

# Standard Code as an NCBI one-letter string (table 1), for the F1 soundness check.
STD_STRING = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"

_MOVE_CACHE: Dict[Tuple[str, str], Tuple[int, int]] = {}


def move_effect(codon: str, new_aa3: str) -> Tuple[int, int]:
    """(dS3, dDsw) of reassigning `codon`->`new_aa3` on the Standard background."""
    key = (codon, new_aa3)
    if key not in _MOVE_CACHE:
        c = dict(STD)
        c[codon] = new_aa3
        _MOVE_CACHE[key] = (silent_edges(c, position=2) - BASE_S3,
                            decoding_set_size(c, "superwobble") - BASE_DSW)
    return _MOVE_CACHE[key]


def soundness_check() -> bool:
    """F1: the imported Standard string reproduces codes.STANDARD_CODE exactly."""
    rebuilt = {CODON_ORDER[i]: AA1TO3[STD_STRING[i]] for i in range(64)}
    mism = [c for c in STD if rebuilt.get(c) != STD[c]]
    return len(mism) == 0 and BASE_S3 == 64


def known_moves() -> set:
    """(codon, aa3) reassignments present in the NCBI variant tables the model used."""
    ks = set()
    for _tid, (_name, ov) in codes.VARIANT_OVERRIDES.items():
        for codon, aa3 in ov.items():
            if STD.get(codon) != aa3:
                ks.add((codon, aa3))
    return ks


def find_col(header: List[str], *needles: str) -> int:
    for i, h in enumerate(header):
        hl = h.lower()
        if all(n in hl for n in needles):
            return i
    raise SystemExit(f"column not found for {needles!r}; header={header}")


def parse_reassignments(path: str, dereplicated_only: bool):
    """Yield (codon, new_aa3, mech, domain) for each reassigned codon per species."""
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        i_derep = find_col(header, "dereplicated")
        i_inf = find_col(header, "inferred", "genetic")
        i_dom = find_col(header, "domain")
        n_species = 0
        for row in reader:
            if len(row) <= max(i_inf, i_derep, i_dom):
                continue
            if dereplicated_only and row[i_derep].strip().upper() not in ("TRUE", "1", "YES"):
                continue
            inferred = row[i_inf].strip()
            if len(inferred) != 64:
                continue
            n_species += 1
            dom = row[i_dom].strip()
            for pos in range(64):
                ic = inferred[pos]
                sc = STD_STRING[pos]
                if ic == sc or ic == "?" or ic not in AA1TO3:
                    continue
                codon = CODON_ORDER[pos]
                new_aa3 = AA1TO3[ic]
                mech = "stop-origin" if sc == "*" else (
                    "to-stop" if ic == "*" else "sense-origin")
                yield codon, new_aa3, mech, dom, n_species


def binom_tail_ge(k: int, n: int, p: float) -> float:
    if n == 0:
        return float("nan")
    return sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1))


def null_rate(codon_pool: List[str], targets: List[str]) -> float:
    n = nonworse = 0
    for codon in codon_pool:
        for aa3 in targets:
            if aa3 == STD[codon]:
                continue
            _dS, dD = move_effect(codon, aa3)
            n += 1
            nonworse += int(dD <= 0)
    return nonworse / n if n else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/codetta/SupplFile1_all_assemblies.csv")
    ap.add_argument("--all", action="store_true", help="use all assemblies, not just dereplicated")
    ap.add_argument("--min-species", type=int, default=1,
                    help="confident cut: only count moves seen in >= N species")
    args = ap.parse_args()

    print("=" * 84)
    print("GENOME-SCALE FORWARD TEST: majorization-move law vs the Codetta screen")
    print("=" * 84)
    print(f"Standard background: S3={BASE_S3}, D_sw={BASE_DSW}")
    print(f"F1 soundness (string == codes.STANDARD_CODE, S3==64): "
          f"{'CONFIRMED' if soundness_check() else 'FALSIFIED'}\n")
    if not soundness_check():
        sys.exit("F1 failed; aborting before reading any numbers.")

    # --- tally distinct moves and species counts ---
    move_species: Dict[Tuple[str, str, str], int] = {}
    total_species = 0
    for codon, aa3, mech, _dom, n_species in parse_reassignments(args.csv, not args.all):
        total_species = n_species
        move_species[(codon, aa3, mech)] = move_species.get((codon, aa3, mech), 0) + 1

    if not move_species:
        sys.exit("No reassignments parsed; check the CSV path/columns.")

    known = known_moves()
    # apply confident cut
    moves = {k: v for k, v in move_species.items() if v >= args.min_species}

    print(f"Species scanned: {total_species:,}  "
          f"({'all assemblies' if args.all else 'dereplicated set'})")
    print(f"Distinct reassignments (codon,aa,mech): {len(moves)} "
          f"(min-species>={args.min_species})\n")

    # --- score every distinct move ---
    rows = []
    for (codon, aa3, mech), nsp in sorted(moves.items(), key=lambda kv: -kv[1]):
        dS, dD = move_effect(codon, aa3)
        nonworse = dD <= 0
        pareto = (dS >= 0 and dD <= 0) and (dS > 0 or dD < 0)
        novel = (codon, aa3) not in known
        rows.append((codon, aa3, mech, nsp, dS, dD, nonworse, pareto, novel))

    print(f"{'move':<11}{'mech':<13}{'#species':>9}{'dS3':>5}{'dDsw':>6}"
          f"{'class':>14}{'novel?':>8}")
    for codon, aa3, mech, nsp, dS, dD, nonworse, pareto, novel in rows[:40]:
        cls = "pareto-up" if pareto else ("econ-nonworse" if nonworse else "econ-worse")
        print(f"{codon+'->'+aa3:<11}{mech:<13}{nsp:>9}{dS:>5}{dD:>6}{cls:>14}"
              f"{('NOVEL' if novel else 'known'):>8}")
    if len(rows) > 40:
        print(f"   ... ({len(rows) - 40} more distinct moves)")

    # --- nulls ---
    sense_codons = [c for c in STD if STD[c] != "Stop"]
    stop_codons = [c for c in STD if STD[c] == "Stop"]
    all_targets = sorted(set(STD.values()))
    aa_targets = [a for a in all_targets if a != "Stop"]
    p_all = null_rate(list(STD), all_targets)
    p_stop = null_rate(stop_codons, aa_targets)      # stop->sense mechanism-matched
    p_sense = null_rate(sense_codons, aa_targets)    # sense->sense mechanism-matched

    def rate(sub):
        n = len(sub)
        k = sum(1 for r in sub if r[6])
        return k, n, (k / n if n else float("nan"))

    print("\n--- F2  distinct-move economy-nonworsening rate vs all-moves null ---")
    k, n, r = rate(rows)
    p = binom_tail_ge(k, n, p_all)
    print(f"  observed {k}/{n} = {r:.2f}   all-moves null = {p_all:.2f}   "
          f"one-sided binomial p={p:.3g}")

    print("\n--- F3  genome-weighted economy-nonworsening fraction ---")
    wtot = sum(r[3] for r in rows)
    wnon = sum(r[3] for r in rows if r[6])
    print(f"  {wnon:,}/{wtot:,} species-events = {wnon/wtot:.3f}   "
          f"(all-moves null {p_all:.2f})")

    print("\n--- F4  HELD-OUT: novel moves only (not in NCBI tables the model used) ---")
    novel_rows = [r for r in rows if r[8]]
    k, n, r = rate(novel_rows)
    if n:
        p = binom_tail_ge(k, n, p_all)
        print(f"  observed {k}/{n} = {r:.2f}   all-moves null = {p_all:.2f}   "
              f"one-sided binomial p={p:.3g}")
        pareto_novel = sum(1 for x in novel_rows if x[7])
        print(f"  of which pareto-up-order (dS3>=0 AND dDsw<=0): {pareto_novel}/{n}")
    else:
        print("  (no novel moves passed the cut)")

    print("\n--- F5  mechanism split vs mechanism-matched nulls ---")
    for mech, pnull in (("stop-origin", p_stop), ("sense-origin", p_sense),
                        ("to-stop", p_sense)):
        sub = [r for r in rows if r[2] == mech]
        if not sub:
            continue
        k, n, r = rate(sub)
        p = binom_tail_ge(k, n, pnull)
        print(f"  {mech:<12}: {k}/{n} = {r:.2f} econ-nonworse   "
              f"matched null={pnull:.2f}   p={p:.3g}")


if __name__ == "__main__":
    main()
