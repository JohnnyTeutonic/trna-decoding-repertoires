"""
UPLIFT #5 -- Generalising the dual-optimality coupling beyond third-position
silent edges.

The theorem proves D_sw (superwobble decoding number) is exactly anti-coupled to
S3 (THIRD-position silent edges). A stronger result would couple decoding cost to
a BROADER measure of error-resistance. This script probes, against the
same-spectrum null (the fair null for partition functionals), how strongly D_sw
couples to a family of robustness functionals:

    S3        third-position silent edges            (theorem target)
    S_all     silent edges at ALL three positions    (full single-sub robustness)
    S1, S2    first- / second-position silent edges  (the non-wobble components)
    S_ti      silent TRANSITIONS (all positions)      (mutation-spectrum weighted)

All of these are PARTITION functionals (invariant to amino-acid relabelling), so
the same-spectrum null is the correct test for each. We report, per functional:

    * corr(X, D_sw) across the ensemble;
    * the standard code's z-score on X and its joint-Pareto status with D_sw.

Findings feed a generalised statement: which components of error-resistance are
locked to decoding economy, and which are free. (Wobble S3 is locked by the
theorem; the question is how much of FULL robustness inherits the coupling.)

Usage:  python generalized_coupling.py [--n 50000]
"""

from __future__ import annotations

import argparse
import random
from typing import Callable, Dict, List

import codes
from metric import silent_edges, silent_transitions
from wobble_decoding import decoding_set_size

STOPS = [c for c, a in codes.STANDARD_CODE.items() if a == "Stop"]
SENSE = [c for c in codes.STANDARD_CODE if c not in STOPS]

FUNCTIONALS: Dict[str, Callable[[codes.Code], int]] = {
    "S3_third":   lambda c: silent_edges(c, position=2),
    "S2_second":  lambda c: silent_edges(c, position=1),
    "S1_first":   lambda c: silent_edges(c, position=0),
    "S_all":      lambda c: silent_edges(c, position=None),
    "S_ti_all":   lambda c: silent_transitions(c, position=None),
}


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


def stats(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = (sum((x - m) ** 2 for x in xs) / n) ** 0.5
    return m, sd


def pearson(xs, ys) -> float:
    mx, sx = stats(xs)
    my, sy = stats(ys)
    cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / len(xs)
    return cov / (sx * sy) if sx and sy else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    std = codes.STANDARD_CODE
    sizes = block_sizes(std)
    rng = random.Random(args.seed)

    print("=" * 78)
    print("UPLIFT #5  How far does the decoding-economy coupling generalise?")
    print("=" * 78)
    print(f"Same-spectrum null: {args.n:,} repartitions; spectrum={sizes}\n")

    ensemble = [random_code_with_spectrum(sizes, rng) for _ in range(args.n)]
    dsw = [decoding_set_size(c, "superwobble") for c in ensemble]
    dsw_std = decoding_set_size(std, "superwobble")

    print(f"{'functional':<12}{'std':>5}{'null_mean':>11}{'z(std)':>9}"
          f"{'corr(X,Dsw)':>13}{'jointPareto':>13}")
    print("-" * 78)
    for name, fn in FUNCTIONALS.items():
        xs = [fn(c) for c in ensemble]
        x_std = fn(std)
        mx, sx = stats(xs)
        z = (x_std - mx) / sx if sx else float("nan")
        r = pearson(xs, dsw)
        # joint Pareto: does any random code beat std on BOTH (higher X, lower Dsw)?
        dominate = sum(1 for x, d in zip(xs, dsw) if x > x_std and d < dsw_std)
        pareto = "YES" if dominate == 0 else f"no({dominate})"
        print(f"{name:<12}{x_std:>5}{mx:>11.1f}{z:>+9.2f}{r:>+13.3f}{pareto:>13}")

    print(f"\nD_sw: standard={dsw_std}")
    print("\nReading:")
    print("  * S3_third is the theorem target (corr -> -1 expected, exact coupling).")
    print("  * S_all / S_ti measure FULL single-substitution robustness; a strong")
    print("    negative corr shows decoding economy inherits the coupling beyond the")
    print("    wobble position -- generalising the dual optimality.")
    print("  * Any functional on which the standard code keeps jointPareto=YES is one")
    print("    for which the code is jointly optimal in robustness AND decoding cost.")


if __name__ == "__main__":
    main()
