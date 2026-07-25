"""
UPLIFT #7 -- Does the standard code's joint (robustness, decoding) optimality
survive a BIOCHEMICALLY WEIGHTED error measure?

Objection answered: "S3 is an unweighted silent-edge COUNT; a weighted error
measure that credits conservative substitutions might tell a different story."

Two points:
  (1) Silent edges are weight-1 by definition (both codons -> same amino acid),
      so weighting S3 itself is vacuous -- already noted in the paper.
  (2) The substantive test: replace the silent COUNT with a graded robustness
      reward W that credits NON-silent substitutions by how biochemically
      CONSERVATIVE they are (hydrophobicity / side-chain volume), and ask whether
      the standard code is still a joint Pareto outlier (high W AND low decoding
      cost) against the fair partition-level null.

Because a weighted measure needs REAL amino acids, the null here carries the
standard code's actual amino acids (each with its true block size) onto a
randomised codon partition. So W and D_sw both vary across the ensemble and the
test is meaningful (unlike the amino-acid-permutation null, under which every
partition functional has zero variance).
"""

from __future__ import annotations

import argparse
import random
import statistics
from typing import Dict, List, Tuple

import codes
from metric import silent_edges, neighbours_at_position, BASES
from wobble_decoding import decoding_set_size

STOPS = [c for c, a in codes.STANDARD_CODE.items() if a == "Stop"]
SENSE = [c for c in codes.STANDARD_CODE if c not in STOPS]

# Kyte-Doolittle hydrophobicity scale (1982)
HYDROPHOBICITY = {
    "Ala": 1.8, "Arg": -4.5, "Asn": -3.5, "Asp": -3.5,
    "Cys": 2.5, "Gln": -3.5, "Glu": -3.5, "Gly": -0.4,
    "His": -3.2, "Ile": 4.5, "Leu": 3.8, "Lys": -3.9,
    "Met": 1.9, "Phe": 2.8, "Pro": -1.6, "Ser": -0.8,
    "Thr": -0.7, "Trp": -0.9, "Tyr": -1.3, "Val": 4.2,
    "Stop": 0.0,  # neutral
}

# Approximate molecular weight / volume proxy (normalized to [0,1])
VOLUME = {
    "Ala": 89, "Arg": 174, "Asn": 132, "Asp": 133,
    "Cys": 121, "Gln": 146, "Glu": 147, "Gly": 75,
    "His": 155, "Ile": 131, "Leu": 131, "Lys": 146,
    "Met": 149, "Phe": 165, "Pro": 115, "Ser": 105,
    "Thr": 119, "Trp": 204, "Tyr": 181, "Val": 117,
    "Stop": 0,
}

# Normalize volumes to [0, 1]
MAX_VOL = max(VOLUME.values())
VOLUME = {aa: v / MAX_VOL for aa, v in VOLUME.items()}


# Normalised property scales in [0,1]; |prop(a)-prop(b)| is the substitution
# radicalness, so conservation weight = 1 - that distance.
_HYD_MIN, _HYD_MAX = min(v for k, v in HYDROPHOBICITY.items() if k != "Stop"), \
                     max(v for k, v in HYDROPHOBICITY.items() if k != "Stop")
HYD_NORM = {aa: (v - _HYD_MIN) / (_HYD_MAX - _HYD_MIN)
            for aa, v in HYDROPHOBICITY.items() if aa != "Stop"}
VOL_NORM = {aa: v for aa, v in VOLUME.items() if aa != "Stop"}  # already [0,1]

WEIGHTS = {"hydrophobicity": HYD_NORM, "volume": VOL_NORM}


def weighted_robustness(code: codes.Code, prop: Dict[str, float]) -> float:
    """Graded robustness reward over ALL single-substitution edges.

    Each undirected sense-sense edge (c < c') contributes:
        1.0                          if silent (same amino acid)
        1 - |prop(a) - prop(a')|     otherwise (conservative subs ~1, radical ~0)
    Stop codons are skipped (no biochemical property). Higher W = more robust.
    """
    total = 0.0
    for c in code:
        a = code[c]
        if a == "Stop":
            continue
        for pos in range(3):
            for nb in neighbours_at_position(c, pos, BASES):
                if nb in code and nb > c:
                    b = code[nb]
                    if b == "Stop":
                        continue
                    if a == b:
                        total += 1.0
                    else:
                        total += 1.0 - abs(prop[a] - prop[b])
    return total


def std_block_assignment() -> List[Tuple[str, int]]:
    """(amino acid, block size) pairs from the standard code, sense only."""
    counts: Dict[str, int] = {}
    for c, a in codes.STANDARD_CODE.items():
        if a != "Stop":
            counts[a] = counts.get(a, 0) + 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


def random_code_real_aa(blocks: List[Tuple[str, int]],
                        rng: random.Random) -> codes.Code:
    """Random partition of sense codons into blocks of the standard sizes, with
    the REAL amino acids attached (so weighting is meaningful). Stops fixed."""
    perm = SENSE[:]
    rng.shuffle(perm)
    code: codes.Code = {s: "Stop" for s in STOPS}
    i = 0
    for aa, size in blocks:
        for _ in range(size):
            code[perm[i]] = aa
            i += 1
    return code


def pearson(xs, ys) -> float:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    vx = sum((a - mx) ** 2 for a in xs) ** 0.5
    vy = sum((b - my) ** 2 for b in ys) ** 0.5
    return cov / (vx * vy) if vx and vy else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    std = codes.STANDARD_CODE
    blocks = std_block_assignment()
    dsw_std = decoding_set_size(std, "superwobble")

    print("=" * 74)
    print("UPLIFT #7  Weighted robustness vs decoding economy (same-spectrum null,")
    print("           REAL amino acids carried through the null)")
    print("=" * 74)
    print(f"Null: {args.n:,} repartitions; D_sw(standard) = {dsw_std}\n")

    ensemble = [random_code_real_aa(blocks, rng) for _ in range(args.n)]
    dsw = [decoding_set_size(c, "superwobble") for c in ensemble]

    print(f"{'weighting':<16}{'W(std)':>9}{'null_mean':>11}{'z(std)':>9}"
          f"{'corr(W,Dsw)':>13}{'jointPareto':>13}")
    print("-" * 74)
    for name, prop in WEIGHTS.items():
        ws = [weighted_robustness(c, prop) for c in ensemble]
        w_std = weighted_robustness(std, prop)
        m = statistics.mean(ws)
        sd = statistics.pstdev(ws)
        z = (w_std - m) / sd if sd else float("nan")
        r = pearson(ws, dsw)
        dominate = sum(1 for w, d in zip(ws, dsw) if w > w_std and d < dsw_std)
        pareto = "YES" if dominate == 0 else f"no({dominate})"
        print(f"{name:<16}{w_std:>9.1f}{m:>11.1f}{z:>+9.2f}{r:>+13.3f}{pareto:>13}")

    print("\nInterpretation:")
    print("  A high positive z on W means the standard code is more robust than")
    print("  almost all same-spectrum repartitions even under a graded biochemical")
    print("  reward -- not just on raw silent-edge counts. jointPareto=YES means no")
    print("  repartition beats it on weighted robustness AND decoding cost together:")
    print("  the joint optimality is not an artefact of unweighted counting.")


if __name__ == "__main__":
    main()
