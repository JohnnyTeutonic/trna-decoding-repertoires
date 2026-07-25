"""
UPLIFT #3 -- Is variant-code clustering near the joint optimum CONVERGENT
(independent origins) rather than shared ancestry?

The paper notes that natural variant codes cluster near the standard code's
joint (S3, D_sw) Pareto frontier. A referee will ask whether that is convergence
or simply inheritance: most variants are minor reassignments of one ancestral
code, so a single ancestral optimum could masquerade as many.

We control for this with the LINEAGE_GROUP map in codes.py (coarse, conservative
independent-origin grouping). For each variant code we compute, against ITS OWN
same-spectrum null:

    s3_pct   = fraction of same-spectrum random codes with S3 <= variant S3
    dsw_pct  = fraction of same-spectrum random codes with D_sw >= variant D_sw
               (i.e. variant is cheaper to decode)

High values on BOTH = the variant is jointly optimal within its own degeneracy
class. We then collapse to INDEPENDENT lineage groups (mean percentile per group,
so shared-ancestry variants count once) and run a one-sided sign / Wilcoxon test:
are independent lineages systematically above the 0.5 random-median on the joint
objective? If yes, the joint optimality is reached convergently, not inherited.

Usage:  python variant_phylo.py [--n 20000]
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from typing import Dict, List

from scipy import stats

import codes
from metric import silent_edges
from wobble_decoding import decoding_set_size

STOPS_STD = [c for c, a in codes.STANDARD_CODE.items() if a == "Stop"]


def block_sizes(code: codes.Code) -> List[int]:
    counts: Dict[str, int] = {}
    for c, a in code.items():
        if a != "Stop":
            counts[a] = counts.get(a, 0) + 1
    return sorted(counts.values(), reverse=True)


def random_same_spectrum(code: codes.Code, rng: random.Random) -> codes.Code:
    """Random repartition matching this code's block sizes AND its stop set."""
    stops = [c for c, a in code.items() if a == "Stop"]
    sense = [c for c in code if c not in stops]
    sizes = block_sizes(code)
    perm = sense[:]
    rng.shuffle(perm)
    rc: codes.Code = {s: "Stop" for s in stops}
    i = 0
    for b, size in enumerate(sizes):
        for _ in range(size):
            rc[perm[i]] = f"aa{b}"
            i += 1
    return rc


def percentiles(code: codes.Code, n: int, rng: random.Random):
    s3 = silent_edges(code, position=2)
    dsw = decoding_set_size(code, "superwobble")
    ge_s3 = le_dsw = 0
    for _ in range(n):
        rc = random_same_spectrum(code, rng)
        if silent_edges(rc, position=2) <= s3:
            ge_s3 += 1
        if decoding_set_size(rc, "superwobble") >= dsw:
            le_dsw += 1
    return s3, dsw, ge_s3 / n, le_dsw / n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    print("=" * 80)
    print("UPLIFT #3  Convergence vs ancestry: independent-origins test on the")
    print("           joint (S3, D_sw) optimum across natural variant codes")
    print("=" * 80)
    print(f"Per-code same-spectrum null: {args.n:,} repartitions.\n")
    print(f"{'variant code':<36}{'S3':>4}{'D_sw':>6}{'s3_pct':>9}{'dsw_pct':>9}"
          f"  lineage")
    print("-" * 80)

    per_group_s3 = defaultdict(list)
    per_group_dsw = defaultdict(list)
    for tid, (name, code) in sorted(codes.all_variant_codes().items()):
        s3, dsw, s3p, dswp = percentiles(code, args.n, rng)
        grp = codes.LINEAGE_GROUP[tid]
        per_group_s3[grp].append(s3p)
        per_group_dsw[grp].append(dswp)
        print(f"{name[:34]:<36}{s3:>4}{dsw:>6}{s3p:>9.3f}{dswp:>9.3f}  {grp}")

    # collapse to independent lineage groups (mean percentile per group)
    groups = sorted(per_group_s3)
    g_s3 = [sum(v) / len(v) for v in (per_group_s3[g] for g in groups)]
    g_dsw = [sum(v) / len(v) for v in (per_group_dsw[g] for g in groups)]

    print(f"\nIndependent lineage groups: {len(groups)}")
    print(f"  {'group':<32}{'mean s3_pct':>12}{'mean dsw_pct':>13}")
    for g, a, b in zip(groups, g_s3, g_dsw):
        print(f"  {g:<32}{a:>12.3f}{b:>13.3f}")

    # one-sided sign tests: are independent groups above the 0.5 random median?
    def sign_test(vals, mu=0.5):
        pos = sum(1 for v in vals if v > mu)
        n = sum(1 for v in vals if v != mu)
        # binomial one-sided P(>= pos) under p=0.5
        p = stats.binomtest(pos, n, 0.5, alternative="greater").pvalue
        return pos, n, p

    ps3 = sign_test(g_s3)
    pdsw = sign_test(g_dsw)
    try:
        w_s3 = stats.wilcoxon([v - 0.5 for v in g_s3], alternative="greater").pvalue
        w_dsw = stats.wilcoxon([v - 0.5 for v in g_dsw], alternative="greater").pvalue
    except ValueError:
        w_s3 = w_dsw = float("nan")

    print("\nAcross INDEPENDENT lineage groups (shared ancestry collapsed):")
    print(f"  S3 above random median:  {ps3[0]}/{ps3[1]} groups  "
          f"sign p={ps3[2]:.3g}  Wilcoxon p={w_s3:.3g}")
    print(f"  D_sw above random median:{pdsw[0]}/{pdsw[1]} groups  "
          f"sign p={pdsw[2]:.3g}  Wilcoxon p={w_dsw:.3g}")
    print("\nInterpretation:")
    print("  Significantly-above-median percentiles in a MAJORITY of INDEPENDENT")
    print("  lineage groups => the joint (robustness, economy) optimality recurs")
    print("  convergently across origins, not by descent from one ancestral code.")


if __name__ == "__main__":
    main()
