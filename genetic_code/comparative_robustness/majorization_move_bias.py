"""
GENERATIVE PREDICTION: a directional bias in code EVOLUTION, read off the order.

The spandrel account (Papers A/B) is, so far, a statement about STATES: natural
codes sit at within-spectrum joint optima, and economy is the displaced axis.
This module turns it into a statement about MOVES, which is falsifiable against
future data:

    Reassignments observed in REDUCED (organellar) genomes should be
    enriched for moves that do NOT worsen decoding economy (Delta D_sw <= 0),
    i.e. moves up or along the majorization order, relative to
      (a) reassignments observed in NUCLEAR genomes, and
      (b) a null of ALL possible single-codon reassignments.

Each reassignment is scored as a single-codon MOVE applied to the standard-code
background, so Delta S3 and Delta D_sw are the marginal effect of that one edit
(engine-computed, not from a closed form). We classify each move:

    economy-nonworsening : Delta D_sw <= 0
    pareto-up-order      : Delta S3 >= 0 AND Delta D_sw <= 0 (at least one strict)

------------------------------------------------------------------------------
PRE-REGISTERED (before the numbers):

G1  Organellar reassignments are economy-nonworsening at a HIGHER rate than
    nuclear reassignments.
G2  Organellar reassignments are economy-nonworsening ABOVE the all-moves null
    rate; nuclear reassignments are NOT above it (are at or below).
G3  FORWARD: reassignments discovered in future reduced-genome lineages will
    show the same organellar economy-nonworsening bias (test as GenBank grows).
------------------------------------------------------------------------------

Usage:  python majorization_move_bias.py
"""

from __future__ import annotations

from math import comb
from typing import Dict, List, Tuple

import codes
from metric import silent_edges
from wobble_decoding import decoding_set_size

STD = codes.STANDARD_CODE


def s3(code: Dict[str, str]) -> int:
    return silent_edges(code, position=2)


def dsw(code: Dict[str, str]) -> int:
    return decoding_set_size(code, "superwobble")


BASE_S3, BASE_DSW = s3(STD), dsw(STD)
AA_TARGETS = sorted(set(STD.values()))  # 20 aa + "Stop"


def move_effect(codon: str, new_aa: str) -> Tuple[int, int]:
    c = dict(STD)
    c[codon] = new_aa
    return s3(c) - BASE_S3, dsw(c) - BASE_DSW


def compartment(name: str) -> str:
    if "Mito" in name:
        return "organellar"
    if "Nuclear" in name:
        return "nuclear"
    return "other"  # bacterial (Gracilibacteria)


def binom_tail_ge(k: int, n: int, p: float) -> float:
    return sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1))


def main() -> None:
    # --- observed reassignment moves (one per overridden codon per code) ---
    observed: List[Tuple[str, str, str, str, str, int, int]] = []
    for tid, (name, ov) in codes.VARIANT_OVERRIDES.items():
        comp = compartment(name)
        for codon, new_aa in ov.items():
            old_aa = STD[codon]
            if new_aa == old_aa:
                continue
            dS, dD = move_effect(codon, new_aa)
            observed.append((name, comp, codon, old_aa, new_aa, dS, dD))

    # de-duplicate identical moves (same codon->aa recurring across codes counts once)
    uniq = {}
    for name, comp, codon, old_aa, new_aa, dS, dD in observed:
        key = (codon, new_aa)
        uniq.setdefault(key, (comp, codon, old_aa, new_aa, dS, dD, set()))[6].add(comp)
    # keep every (codon,new_aa) once, tagging the set of compartments it appears in

    print("=" * 78)
    print("GENERATIVE PREDICTION: majorization-move bias in code evolution")
    print("=" * 78)
    print(f"Standard background: S3={BASE_S3}, D_sw={BASE_DSW}\n")

    print(f"{'move':<12}{'compartments':<22}{'dS3':>5}{'dDsw':>6}  class")
    counts = {c: {"n": 0, "nonworse": 0, "pareto": 0} for c in ("organellar", "nuclear", "other")}
    for (codon, new_aa), (_c, _cod, old_aa, _na, dS, dD, comps) in sorted(uniq.items()):
        nonworse = dD <= 0
        pareto = (dS >= 0 and dD <= 0) and (dS > 0 or dD < 0)
        cls = "pareto-up" if pareto else ("econ-nonworse" if nonworse else "econ-worse")
        print(f"{codon+'->'+new_aa:<12}{','.join(sorted(comps)):<22}{dS:>5}{dD:>6}  {cls}")
        for comp in comps:
            if comp not in counts:
                continue
            counts[comp]["n"] += 1
            counts[comp]["nonworse"] += int(nonworse)
            counts[comp]["pareto"] += int(pareto)

    # --- all-moves null ---
    null_n = null_nonworse = 0
    for codon in STD:
        for a in AA_TARGETS:
            if a == STD[codon]:
                continue
            _dS, dD = move_effect(codon, a)
            null_n += 1
            null_nonworse += int(dD <= 0)
    p_null = null_nonworse / null_n

    print("\n--- rates ---")
    print(f"{'group':<14}{'n':>4}{'econ-nonworse':>15}{'rate':>8}{'pareto-up':>11}")
    for comp in ("organellar", "nuclear", "other"):
        c = counts[comp]
        if c["n"] == 0:
            continue
        rate = c["nonworse"] / c["n"]
        print(f"{comp:<14}{c['n']:>4}{c['nonworse']:>15}{rate:>8.2f}{c['pareto']:>11}")
    print(f"{'ALL-MOVES null':<14}{null_n:>4}{null_nonworse:>15}{p_null:>8.2f}")

    # --- tests ---
    org, nuc = counts["organellar"], counts["nuclear"]
    print("\n--- pre-registered tests ---")
    if org["n"] and nuc["n"]:
        r_org, r_nuc = org["nonworse"] / org["n"], nuc["nonworse"] / nuc["n"]
        print(f"G1 organellar ({r_org:.2f}) vs nuclear ({r_nuc:.2f}) econ-nonworse rate: "
              f"{'ORGANELLAR HIGHER' if r_org > r_nuc else 'not higher'}")
    if org["n"]:
        p = binom_tail_ge(org["nonworse"], org["n"], p_null)
        print(f"G2 organellar above all-moves null ({p_null:.2f}): "
              f"{org['nonworse']}/{org['n']} econ-nonworse, one-sided binomial p={p:.3g}")
    if nuc["n"]:
        p = binom_tail_ge(nuc["nonworse"], nuc["n"], p_null)
        print(f"   nuclear vs null: {nuc['nonworse']}/{nuc['n']} econ-nonworse, "
              f"one-sided binomial p={p:.3g}  (expect NOT enriched)")

    print("\nG3 FORWARD: the organellar econ-nonworse bias is registered as a")
    print("   prediction for reassignments in not-yet-characterised reduced genomes.")


if __name__ == "__main__":
    main()
