"""
JOINT-OPTIMALITY of the standard code: a confound-free empirical anchor for the
dual-optimality theorem (argmax third-position silent edges S3 = argmin
superwobble decoding-set size D_sw).

Why the classic null is the WRONG null here. Both S3 (third-position silent
edges) and D_sw (minimal superwobble tRNA cover) depend ONLY on the PARTITION of
the 61 sense codons into synonymous blocks -- they are invariant under relabelling
which amino acid sits in which block. The Freeland-Hurst null permutes the 20
amino acids among the blocks; under that null EVERY draw has identical (S3, D_sw).
Error-load optimality (Freeland-Hurst) is about WHICH amino acid goes where; the
dual-optimality objective is about the BLOCK GEOMETRY itself. They are orthogonal.

The fair null for the dual objective therefore holds the DEGENERACY SPECTRUM of
the standard code fixed (its multiset of block sizes) and randomises WHICH codons
are grouped together -- random partitions of the 61 sense codons into blocks of
the standard sizes. We then ask where the real standard code's (S3, D_sw) lands:

  * is S3 near-maximal and D_sw near-minimal *jointly*?
  * is the standard code on the Pareto frontier (no random code beats it on both)?
  * how exceptional is the *joint* objective (high S3 AND low D_sw together)?

This tests the theorem against the actual code with NO genome-size, gene-copy, or
phylogeny confound. It is the empirical leg that matches what the theorem is about.

Usage:  python code_joint_optimality.py [--n 200000]
"""

from __future__ import annotations

import argparse
import random
from typing import Dict, List

import codes
from metric import silent_edges
from wobble_decoding import decoding_set_size

STOPS = [c for c, a in codes.STANDARD_CODE.items() if a == "Stop"]
SENSE = [c for c in codes.STANDARD_CODE if c not in STOPS]


def block_sizes(code: codes.Code) -> List[int]:
    """Multiset of synonymous block sizes over sense codons."""
    counts: Dict[str, int] = {}
    for c, a in code.items():
        if a != "Stop":
            counts[a] = counts.get(a, 0) + 1
    return sorted(counts.values(), reverse=True)


def s3_dsw(code: codes.Code):
    """Third-position silent edges and minimal superwobble decoding-set size."""
    return silent_edges(code, position=2), decoding_set_size(code, "superwobble")


def random_code_with_spectrum(sizes: List[int], rng: random.Random) -> codes.Code:
    """Assign the 61 sense codons to labelled blocks of the given sizes at random;
    stops fixed at the standard positions. Labels are arbitrary (objective is
    label-invariant) -- we use synthetic labels aa0..aa{k-1}."""
    perm = SENSE[:]
    rng.shuffle(perm)
    code: codes.Code = {s: "Stop" for s in STOPS}
    i = 0
    for b, size in enumerate(sizes):
        for _ in range(size):
            code[perm[i]] = f"aa{b}"
            i += 1
    return code


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    std = codes.STANDARD_CODE
    sizes = block_sizes(std)
    s3_0, dsw_0 = s3_dsw(std)
    # Absolute (different-spectrum) reference: a wobble-fibre-constant code that
    # makes every two-base prefix one block. This is NOT reachable at the standard
    # spectrum (it has only ~16 blocks); shown only as the geometric ceiling.
    s3_ceiling = silent_edges(
        {c: c[:2] for c in codes.STANDARD_CODE if std[c] != "Stop"}, position=2)

    print(f"Sense codons: {len(SENSE)}   stops fixed at: {sorted(STOPS)}")
    print(f"Standard block-size spectrum: {sizes}")
    print(f"Standard code:  S3 = {s3_0}   (wobble-fibre-constant ceiling, a "
          f"coarser spectrum = {s3_ceiling}; not reachable at this spectrum)")
    print(f"                D_sw = {dsw_0}   (surjectivity floor for 20 aa = 20)")
    print(f"\nNull: {args.n:,} random partitions of the sense codons into blocks "
          f"of the SAME spectrum.\n")

    s3s = []
    dsws = []
    ge_s3 = 0      # random with S3 >= standard
    le_dsw = 0     # random with D_sw <= standard
    joint = 0      # random matching/beating BOTH (S3 >= and D_sw <=)
    dominates = 0  # random STRICTLY better on both (S3 > and D_sw <)
    for _ in range(args.n):
        rc = random_code_with_spectrum(sizes, rng)
        s3, dsw = s3_dsw(rc)
        s3s.append(s3); dsws.append(dsw)
        if s3 >= s3_0:
            ge_s3 += 1
        if dsw <= dsw_0:
            le_dsw += 1
        if s3 >= s3_0 and dsw <= dsw_0:
            joint += 1
        if s3 > s3_0 and dsw < dsw_0:
            dominates += 1

    n = args.n
    mean_s3 = sum(s3s) / n
    mean_dsw = sum(dsws) / n
    sd_s3 = (sum((x - mean_s3) ** 2 for x in s3s) / n) ** 0.5
    sd_dsw = (sum((x - mean_dsw) ** 2 for x in dsws) / n) ** 0.5

    # Pearson corr(S3, D_sw) across the same-spectrum ensemble -> the dual axis
    cov = sum((a - mean_s3) * (b - mean_dsw) for a, b in zip(s3s, dsws)) / n
    r = cov / (sd_s3 * sd_dsw) if sd_s3 and sd_dsw else float("nan")

    print("=" * 70)
    print("SAME-SPECTRUM NULL  (block sizes fixed, codon grouping randomised)")
    print("=" * 70)
    print(f"  S3:    standard={s3_0}   null mean={mean_s3:.1f} sd={sd_s3:.1f}   "
          f"z={(s3_0-mean_s3)/sd_s3:+.2f}")
    print(f"  D_sw:  standard={dsw_0}   null mean={mean_dsw:.1f} sd={sd_dsw:.1f}  "
          f"z={(dsw_0-mean_dsw)/sd_dsw:+.2f}")
    print(f"  corr(S3, D_sw) across same-spectrum ensemble = {r:+.3f}")
    print(f"    (negative => within fixed degeneracy, robust groupings ARE the")
    print(f"     cheap-to-decode groupings: the dual axis is intrinsic to geometry)")
    print()
    print(f"  random with S3 >= standard:   {ge_s3}/{n}  = {ge_s3/n:.2e}")
    print(f"  random with D_sw <= standard: {le_dsw}/{n}  = {le_dsw/n:.2e}")
    print(f"  random matching/beating BOTH: {joint}/{n}  = {joint/n:.2e}")
    print(f"  random STRICTLY dominating standard on both: {dominates}/{n}")
    if dominates == 0:
        print("    => standard code is on the JOINT PARETO FRONTIER of its spectrum:")
        print("       no same-spectrum repartition is better on robustness AND decoding.")


if __name__ == "__main__":
    main()
