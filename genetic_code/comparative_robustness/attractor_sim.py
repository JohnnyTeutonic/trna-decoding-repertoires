"""
UPLIFT #6 -- Is the dual optimum a DYNAMICAL ATTRACTOR?

The theorem is STATIC: it says the wobble-fibre-constant geometry simultaneously
maximises S3 and minimises D_sw. It does NOT say evolution is drawn there. This
script asks the dynamical question with a minimal codon-reassignment model:

    State   : a code (map of 61 sense codons -> amino-acid labels).
    Move    : pick a random sense codon, reassign it to a random existing label
              (a codon-capture / reassignment event), subject to surjectivity
              (>= 20 labels retained) so it stays a genuine 20-amino-acid code.
    Dynamics: Metropolis acceptance on a fitness f with inverse-temperature beta.

We run three selection regimes from the SAME random starts and track BOTH metrics
(S3 robustness, D_sw decoding cost) along the trajectory:

    neutral          f = const           (drift only)
    select_economy   f = -D_sw            (selection for cheap decoding only)
    select_robust    f = +S3              (selection for wobble robustness only)

The dynamical prediction of structural pleiotropy: selecting on EITHER objective
should drag the OTHER toward the optimum (economy selection raises S3; robustness
selection lowers D_sw), while neutral drift does neither. If so, the dual optimum
is an attractor reached by selection on either currency -- the time-domain version
of the paper's "two faces of one optimum."

Usage:  python attractor_sim.py [--steps 40000] [--replicates 12]
"""

from __future__ import annotations

import argparse
import math
import random
from typing import Callable, Dict, List, Tuple

import codes
from metric import silent_edges
from wobble_decoding import decoding_set_size

STOPS = [c for c, a in codes.STANDARD_CODE.items() if a == "Stop"]
SENSE = [c for c in codes.STANDARD_CODE if c not in STOPS]
AA_LABELS = sorted({a for a in codes.STANDARD_CODE.values() if a != "Stop"})  # 20


def random_start(rng: random.Random) -> Dict[str, str]:
    """A random surjective 20-amino-acid code (3 stops fixed)."""
    while True:
        code = {s: "Stop" for s in STOPS}
        for c in SENSE:
            code[c] = rng.choice(AA_LABELS)
        if len({code[c] for c in SENSE}) == len(AA_LABELS):
            return code


def label_counts(code: Dict[str, str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for c in SENSE:
        counts[code[c]] = counts.get(code[c], 0) + 1
    return counts


def run(fitness: Callable[[Dict[str, str]], float], beta: float,
        steps: int, rng: random.Random,
        start: Dict[str, str]) -> Tuple[List[int], List[int]]:
    """Metropolis walk; returns (S3 trace, D_sw trace) sampled along the run."""
    code = dict(start)
    counts = label_counts(code)
    f = fitness(code)
    s3_trace, dsw_trace = [], []
    sample_every = max(1, steps // 200)
    for t in range(steps):
        c = rng.choice(SENSE)
        old = code[c]
        new = rng.choice(AA_LABELS)
        if new == old:
            continue
        if counts[old] == 1:           # keep surjectivity (>=20 labels)
            continue
        code[c] = new
        f_new = fitness(code)
        if f_new >= f or rng.random() < math.exp(beta * (f_new - f)):
            counts[old] -= 1
            counts[new] = counts.get(new, 0) + 1
            f = f_new
        else:
            code[c] = old              # reject
        if t % sample_every == 0:
            s3_trace.append(silent_edges(code, position=2))
            dsw_trace.append(decoding_set_size(code, "superwobble"))
    s3_trace.append(silent_edges(code, position=2))
    dsw_trace.append(decoding_set_size(code, "superwobble"))
    return s3_trace, dsw_trace


REGIMES: Dict[str, Tuple[Callable[[Dict[str, str]], float], float]] = {
    "neutral":        (lambda c: 0.0, 1.0),
    "select_economy": (lambda c: -float(decoding_set_size(c, "superwobble")), 1.0),
    "select_robust":  (lambda c: float(silent_edges(c, position=2)), 1.0),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40_000)
    ap.add_argument("--replicates", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    print("=" * 76)
    print("UPLIFT #6  Dynamical attractor: does selection on ONE objective drag")
    print("           the OTHER toward the dual optimum?")
    print("=" * 76)
    s3_0 = silent_edges(codes.STANDARD_CODE, position=2)
    dsw_0 = decoding_set_size(codes.STANDARD_CODE, "superwobble")
    print(f"Reference: random start S3~5, D_sw~57; standard code S3={s3_0}, "
          f"D_sw={dsw_0}; superwobble floor D_sw=20.")
    print(f"{args.replicates} replicates x {args.steps:,} steps each.\n")

    # common random starts so regimes are compared on equal footing
    starts = [random_start(rng) for _ in range(args.replicates)]
    start_s3 = sum(silent_edges(s, position=2) for s in starts) / len(starts)
    start_dsw = sum(decoding_set_size(s, "superwobble") for s in starts) / len(starts)
    print(f"mean start:                    S3={start_s3:5.1f}   D_sw={start_dsw:5.1f}")

    for name, (fit, beta) in REGIMES.items():
        end_s3, end_dsw = [], []
        for st in starts:
            s3t, dswt = run(fit, beta, args.steps, rng, st)
            end_s3.append(s3t[-1])
            end_dsw.append(dswt[-1])
        m_s3 = sum(end_s3) / len(end_s3)
        m_dsw = sum(end_dsw) / len(end_dsw)
        d_s3 = m_s3 - start_s3
        d_dsw = m_dsw - start_dsw
        print(f"{name:<22} end:  S3={m_s3:5.1f} ({d_s3:+5.1f})   "
              f"D_sw={m_dsw:5.1f} ({d_dsw:+5.1f})")

    print("\nInterpretation:")
    print("  PLEIOTROPY (dynamical): if select_economy RAISES S3 and select_robust")
    print("  LOWERS D_sw -- i.e. each regime improves the OTHER metric, while")
    print("  neutral drift moves neither far -- the dual optimum is an attractor")
    print("  reached by selection on either currency alone.")


if __name__ == "__main__":
    main()
