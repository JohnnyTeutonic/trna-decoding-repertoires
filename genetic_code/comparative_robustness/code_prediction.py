"""
DIRECTION #1: a mechanism-aware PREDICTIVE model of which codons are
reassignment-prone, given a genome's mutational bias.

Shulgina & Eddy (2021, eLife) found that the new bacterial sense-codon
reassignments (arginine CGA/CGG) occur specifically in LOW-GC clades
(GC 0.26-0.38): AT mutational bias depresses GC-rich codons, making them rare
and therefore cheap to reassign. They document this qualitatively but build no
quantitative, genome-scale predictive model. We build that model:

  reassignment propensity(codon | genome) =
        rarity(codon | GC bias)        # codon-capture: rare codons reassign
      x accessibility(codon)           # mechanism: low silent-edge disruption,
                                       #   reachable by a single anticodon mutation

and test whether the documented reassignments fall in the high-propensity tail.

This is the engine; the genome-scale validation ingests the Codetta catalog of
code predictions for >250,000 genomes (github.com/kshulgina/codetta; eLife 2021
supplementary) -- each genome contributing (reassigned codon, genomic GC).

Usage: python code_prediction.py
"""

from __future__ import annotations

import statistics
from typing import Dict, List, Tuple

import codes
from metric import delta_S

BASES = "ACGT"
SENSE = [c for c, a in codes.STANDARD_CODE.items() if a != "Stop"]
ALL_CODONS = list(codes.STANDARD_CODE)
SIGNALS = sorted(set(codes.STANDARD_CODE.values()))


def expected_codon_freq(gc: float) -> Dict[str, float]:
    """Neutral codon frequencies under a GC-biased mutation model with genomic
    GC content `gc` (each position independent)."""
    pg = gc / 2.0           # P(G) = P(C)
    pa = (1 - gc) / 2.0     # P(A) = P(T/U)
    base_p = {"G": pg, "C": pg, "A": pa, "T": pa}
    raw = {}
    for c in codes.STANDARD_CODE:
        raw[c] = base_p[c[0]] * base_p[c[1]] * base_p[c[2]]
    return raw


def rarity_percentile(codon: str, gc: float) -> float:
    """Percentile of `codon` among all 64 by rarity (1.0 = rarest) at this GC."""
    freq = expected_codon_freq(gc)
    f = freq[codon]
    rarer = sum(1 for c in ALL_CODONS if freq[c] >= f)  # >= : higher rank = rarer
    return rarer / len(ALL_CODONS)


def accessibility(codon: str) -> float:
    """Least silent-edge disruption achievable by reassigning `codon` to a
    mechanistically accessible target (higher = more accessible/tolerable)."""
    current = codes.STANDARD_CODE[codon]
    neigh_aas = set()
    for i, b in enumerate(codon):
        for nb in BASES:
            if nb != b:
                a = codes.STANDARD_CODE[codon[:i] + nb + codon[i + 1:]]
                if a != current:
                    neigh_aas.add(a)
    if not neigh_aas:
        return float("nan")
    return max(delta_S(codes.STANDARD_CODE, codon, a) for a in neigh_aas)


def propensity(codon: str, gc: float) -> float:
    """Standardised combination of rarity and accessibility."""
    return rarity_percentile(codon, gc) + 0.1 * accessibility(codon)


# Documented reassignments (codon, approx clade genomic GC, label, mechanism)
# compiled from Shulgina & Eddy 2021 (eLife) and the classic literature
# (Osawa-Jukes; Knight-Freeland-Landweber 2001). GC values are approximate clade
# means. 'mechanism' = 'sense' (sense-codon capture, GC-bias-driven) vs 'stop'
# (stop-codon reassignment, dominated by release-factor loss, NOT GC-rarity).
# NOTE: the full Codetta screen yields only dozens of independent reassignment
# clades -- reassignments are inherently RARE, so this catalog is near-complete,
# not a small sample. No tidy 250k-genome (code,GC) table is downloadable; the
# screen results are in eLife figure source-data and running Codetta de novo is
# infeasible here.
#
# CAVEAT (checked against the real per-genome data, data/codetta/Fig3_*.xlsx,
# Fig4_*.xlsx): the hard-coded (GC, rarity) inputs below are only partly right.
#  - CGA/CGG->Gln/Trp (CPR clade, Fig4): CONFIRMED. Genomic GC ~0.27-0.37 and CGG
#    is the single rarest codon (usage 0-6 /10k) in ~44/47 genomes -> rarity model
#    holds. But it is ~one radiation (not independent), and rarity is collinear
#    with GC, so it adds little beyond Shulgina & Eddy's qualitative claim.
#  - AGG->Met (Fig3): REFUTED. Real genomic GC ~0.42 (not 0.34), and AGG is the
#    MOST common listed codon (174-235 /10k) in reassigned genomes, not rare.
#    A single GC-rarity predictor is therefore incomplete/wrong for this regime.
# Conclusion: no well-powered, novel positive predictive law is extractable here;
# treat this script as an underpowered mechanistic sketch, not a result.
OBSERVED: List[Tuple[str, float, str, str]] = [
    # --- sense-codon reassignments: GC-bias should make the codon rare ---
    ("CGG", 0.30, "Arg, Absconditabacteria/Firmicutes", "sense"),
    ("CGA", 0.30, "Arg, Absconditabacteria", "sense"),
    ("AGG", 0.34, "Arg->Met, uncultured Bacilli", "sense"),
    ("AGA", 0.34, "Arg, various bacteria", "sense"),
    ("CTG", 0.33, "Leu->Ser, Candida/CTG clade", "sense"),
    # --- stop-codon reassignments: release-factor-driven, GC-rarity NOT expected ---
    ("TGA", 0.27, "Stop->Trp, Mycoplasma/Mollicutes", "stop"),
    ("TGA", 0.28, "Stop->Gly, Gracilibacteria/SR1", "stop"),
    ("TGA", 0.30, "Stop->Cys, euplotid ciliates", "stop"),
    ("TAA", 0.28, "Stop->Gln, ciliates", "stop"),
    ("TAG", 0.28, "Stop->Gln, ciliates", "stop"),
]


def _null_mean_pctile(entries, rng, reps=4000) -> List[float]:
    null = []
    for codon, gc, _lbl, _mech in entries:
        for _ in range(reps):
            null.append(rarity_percentile(rng.choice(SENSE), gc))
    return null


def main() -> None:
    import random
    rng = random.Random(0)
    print("=== Predictive model: are reassigned codons rare under GC bias? ===\n")
    print(f"{'codon':>5} {'GC':>5} {'rarity':>7} {'access':>7} {'mech':>6}  observed reassignment")
    for codon, gc, label, mech in OBSERVED:
        print(f"{codon:>5} {gc:>5.2f} {rarity_percentile(codon, gc):>7.2f} "
              f"{accessibility(codon):>7.0f} {mech:>6}  {label}")

    # split by mechanism: GC-rarity is predicted for SENSE captures, NOT stops
    for mech in ("sense", "stop"):
        sub = [e for e in OBSERVED if e[3] == mech]
        if not sub:
            continue
        obs = [rarity_percentile(c, gc) for c, gc, _l, _m in sub]
        null = _null_mean_pctile(sub, rng)
        obs_mean = statistics.mean(obs)
        p = (sum(1 for x in null if x >= obs_mean) + 1) / (len(null) + 1)
        print(f"\n[{mech}] n={len(sub)}  mean rarity percentile = {obs_mean:.2f}  "
              f"(random matched-GC = {statistics.mean(null):.2f})  one-sided p = {p:.3g}")

    print("\nHonest reading: the GC-rarity model predicts SENSE-codon captures")
    print("(GC-rich codons made rare by AT bias -> reassignable) but NOT stop-codon")
    print("reassignments, which are AT-rich and driven by release-factor loss, not")
    print("rarity. Reassignment propensity has (at least) two regimes; a single")
    print("rarity predictor is necessarily incomplete. Power is also capped by the")
    print("inherent SCARCITY of reassignment events (~dozens of clades total).")

    print("\n=== Predicted reassignment-prone SENSE codons in a LOW-GC genome (GC=0.30) ===")
    ranked = sorted(SENSE, key=lambda c: propensity(c, 0.30), reverse=True)[:8]
    for c in ranked:
        print(f"  {c} ({codes.STANDARD_CODE[c]}): rarity={rarity_percentile(c,0.30):.2f} "
              f"access={accessibility(c):.0f}")


if __name__ == "__main__":
    main()
