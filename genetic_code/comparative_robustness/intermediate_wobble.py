"""
UPLIFT #2 -- Intermediate (modification-restricted) wobble decoding.

The dual-optimality theorem couples S3 (third-position silent edges) to D
(minimal tRNA decoding number) at two EXTREMES of wobble capability:

    strict Crick   : a 4-codon family needs >= 2 tRNAs; the S3-D coupling FAILS.
    superwobble    : a 4-codon family needs 1 tRNA (U*34 reads {A,C,G,U}); the
                     coupling is exact (Theorem: argmin D = argmax S3).

A referee will object that real cytoplasmic translation is neither extreme:
most tRNAs carry U34 MODIFICATIONS that *partially* restrict wobble (mcm5U,
mcm5s2U, etc.). This script fills the gap by sweeping a CONTINUUM of wobble
rule sets, ordered by how many third-position bases the most permissive
modified-U anticodon can read:

    k = 1  (C34/A34 only feel; no U-wobble)              -- most restricted
    k = 2  Crick                 U34 -> {A,G}
    k = 3  intermediate          U*34 -> {A,G,U}         (partial superwobble)
    k = 4  superwobble           U*34 -> {A,C,G,U}

For each regime we measure, against the SAME-SPECTRUM null (the only fair null
for a partition functional):

    * corr(S3, D) across the ensemble  -- the strength of the dual coupling;
    * whether the standard code is a joint Pareto outlier (no random code beats
      it on both S3 and D).

Prediction the theorem makes: the coupling should be ABSENT/weak when wobble is
restricted and STRENGTHEN monotonically as the reader becomes more permissive,
turning exact at k = 4. Showing that gradient converts "superwobble is an
idealisation" into "regime-specificity is a measured, monotone prediction."

Usage:  python intermediate_wobble.py [--n 50000]
"""

from __future__ import annotations

import argparse
import random
from typing import Dict, FrozenSet, List

import codes
from metric import silent_edges
from wobble_decoding import min_cover, _dna_to_rna

STOPS = [c for c, a in codes.STANDARD_CODE.items() if a == "Stop"]
SENSE = [c for c in codes.STANDARD_CODE if c not in STOPS]

# Wobble rule sets as a continuum of increasing reader permissiveness.
# Each is the list of third-position base-sets a single anticodon may read.
# Base Crick readers (G34, I34, C34, A34) are shared; the U-reader varies.
_CRICK_BASE = [
    frozenset({"C", "U"}),       # G34
    frozenset({"A", "C", "U"}),  # I34 (inosine)
    frozenset({"G"}),            # C34
    frozenset({"U"}),            # A34
]

REGIMES: Dict[str, List[FrozenSet[str]]] = {
    "k1_no_U_wobble": _CRICK_BASE + [frozenset({"A"})],            # U34 reads only A
    "k2_crick":       _CRICK_BASE + [frozenset({"A", "G"})],       # canonical Crick
    "k3_intermediate":_CRICK_BASE + [frozenset({"A", "G", "U"})],  # partial superwobble
    "k4_superwobble": _CRICK_BASE + [frozenset({"A", "C", "G", "U"})],
}
REGIME_ORDER = ["k1_no_U_wobble", "k2_crick", "k3_intermediate", "k4_superwobble"]


def decoding_number(code: codes.Code, rules: List[FrozenSet[str]]) -> int:
    """Minimal tRNAs to decode all sense codons under the given wobble rules."""
    groups: Dict[tuple, set] = {}
    for codon, aa in code.items():
        if aa == "Stop":
            continue
        prefix = (_dna_to_rna(codon[0]), _dna_to_rna(codon[1]))
        groups.setdefault((prefix, aa), set()).add(_dna_to_rna(codon[2]))
    return sum(min_cover(frozenset(t), rules) for t in groups.values())


def block_sizes(code: codes.Code) -> List[int]:
    counts: Dict[str, int] = {}
    for c, a in code.items():
        if a != "Stop":
            counts[a] = counts.get(a, 0) + 1
    return sorted(counts.values(), reverse=True)


def random_code_with_spectrum(sizes: List[int], rng: random.Random) -> codes.Code:
    perm = SENSE[:]
    rng.shuffle(perm)
    code: codes.Code = {s: "Stop" for s in STOPS}
    i = 0
    for b, size in enumerate(sizes):
        for _ in range(size):
            code[perm[i]] = f"aa{b}"
            i += 1
    return code


def pearson(xs, ys) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    vx = sum((a - mx) ** 2 for a in xs) ** 0.5
    vy = sum((b - my) ** 2 for b in ys) ** 0.5
    return cov / (vx * vy) if vx and vy else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    std = codes.STANDARD_CODE
    sizes = block_sizes(std)
    s3_std = silent_edges(std, position=2)

    print("=" * 74)
    print("UPLIFT #2  Modification-restricted wobble: the S3-D coupling continuum")
    print("=" * 74)
    print(f"Standard code S3 = {s3_std};  block-size spectrum = {sizes}")
    print(f"Same-spectrum null: {args.n:,} random repartitions per regime.\n")
    print(f"{'regime':<18}{'D(std)':>7}{'corr(S3,D)':>12}{'Pareto?':>9}"
          f"{'P(S3>=std)':>12}{'P(D<=std)':>11}")
    print("-" * 74)

    # Pre-generate one null ensemble; reuse across regimes for a paired contrast.
    rng = random.Random(args.seed)
    ensemble = [random_code_with_spectrum(sizes, rng) for _ in range(args.n)]
    s3_cache = [silent_edges(c, position=2) for c in ensemble]

    results = {}
    for reg in REGIME_ORDER:
        rules = REGIMES[reg]
        d_std = decoding_number(std, rules)
        ds = [decoding_number(c, rules) for c in ensemble]
        r = pearson(s3_cache, ds)
        ge_s3 = sum(1 for s in s3_cache if s >= s3_std)
        le_d = sum(1 for d in ds if d <= d_std)
        dominate = sum(1 for s, d in zip(s3_cache, ds) if s > s3_std and d < d_std)
        pareto = "YES" if dominate == 0 else f"no({dominate})"
        results[reg] = dict(d_std=d_std, corr=r, pareto=pareto,
                            p_s3=ge_s3 / args.n, p_d=le_d / args.n)
        print(f"{reg:<18}{d_std:>7}{r:>+12.3f}{pareto:>9}"
              f"{ge_s3/args.n:>12.2e}{le_d/args.n:>11.2e}")

    print("\nInterpretation:")
    print("  corr(S3,D) should become MORE negative as the U-reader gets more")
    print("  permissive (k1 -> k4), reaching its strongest value at superwobble.")
    print("  A monotone gradient = the dual coupling is a measured property of")
    print("  decoding permissiveness, not an artefact of the superwobble idealisation.")
    cors = [results[r]["corr"] for r in REGIME_ORDER]
    monotone = all(cors[i] >= cors[i + 1] for i in range(len(cors) - 1))
    print(f"\n  monotone strengthening k1->k4: {monotone}  "
          f"(corr sequence: {[round(c,3) for c in cors]})")


if __name__ == "__main__":
    main()
