"""
MECHANISM vs SELECTION decomposition for codon reassignment (the correct test).

The matched test showed realised reassignment TARGETS preserve silent edges.
But codon capture proceeds by a single anticodon mutation, which makes amino
acids coding MORE codon-space neighbours mechanistically more accessible -- and
those are exactly the targets that preserve more silent edges. So robustness
preservation may be an automatic consequence of the mechanism, not selection.

We separate the two with a nested null on TARGET choice, per realised event:
  Null A  -- target uniform over all amino-acid signals (codon-identity control)
  Null B  -- target uniform over MECHANISTICALLY ACCESSIBLE signals
             (amino acids coding >=1 single-nucleotide neighbour of the codon)
  Null C  -- target weighted by number of single-anticodon-mutation PATHS to it
             (= # neighbours coding that signal); the strict mechanistic null

Pre-registered interpretation:
  * realised beats Null C            -> selection for error-resistance BEYOND
                                        the capture mechanism (positive result)
  * realised ~ Null C, both beat A   -> robustness is an automatic consequence
                                        of the mechanism, not selection
                                        (deflationary but novel)

Test statistic: mean realised delta_S vs the mean under each null; one-sided
permutation p (fraction of null draws whose mean delta_S >= observed).

Usage: python model_b_mechanism.py [--unit origins|types] [--n-perm 20000]
"""

from __future__ import annotations

import argparse
import random
import sys
from typing import Dict, List, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover
    print("Requires numpy: pip install -r requirements.txt")
    sys.exit(1)

import codes
from metric import delta_S
from model_b_reassign import collect_events, dedup_by_origin, dedup_by_type

BASES = "ACGT"
SIGNALS = sorted(set(codes.STANDARD_CODE.values()))


def neighbours(codon: str) -> List[str]:
    out = []
    for i, b in enumerate(codon):
        for nb in BASES:
            if nb != b:
                out.append(codon[:i] + nb + codon[i + 1:])
    return out


def accessible_targets(codon: str) -> Dict[str, int]:
    """signal -> number of single-mutation PATHS (neighbour codons) coding it,
    excluding the codon's own current standard signal."""
    current = codes.STANDARD_CODE[codon]
    paths: Dict[str, int] = {}
    for nb in neighbours(codon):
        s = codes.STANDARD_CODE[nb]
        if s == current:
            continue
        paths[s] = paths.get(s, 0) + 1
    return paths


def null_means(codon: str, rng: random.Random, kind: str) -> float:
    """Draw one target under a null and return its delta_S."""
    current = codes.STANDARD_CODE[codon]
    if kind == "A":
        choices = [s for s in SIGNALS if s != current]
        tgt = rng.choice(choices)
    elif kind == "B":
        acc = accessible_targets(codon)
        if not acc:
            choices = [s for s in SIGNALS if s != current]
            tgt = rng.choice(choices)
        else:
            tgt = rng.choice(list(acc.keys()))
    elif kind == "C":
        acc = accessible_targets(codon)
        if not acc:
            choices = [s for s in SIGNALS if s != current]
            tgt = rng.choice(choices)
        else:
            sigs = list(acc.keys())
            weights = [acc[s] for s in sigs]
            tgt = rng.choices(sigs, weights=weights, k=1)[0]
    else:
        raise ValueError(kind)
    return delta_S(codes.STANDARD_CODE, codon, tgt)


def run(events: List[Dict], n_perm: int, seed: int) -> None:
    obs = float(np.mean([e["delta_S"] for e in events]))
    # sanity: are realised targets mechanistically accessible?
    in_acc = sum(1 for e in events
                 if e["to_aa"] in accessible_targets(e["codon"]))
    print(f"  events: {len(events)}   realised mean delta_S: {obs:.3f}")
    print(f"  realised targets that are mechanistically accessible: "
          f"{in_acc}/{len(events)}")

    for kind, name in (("A", "uniform over ALL signals"),
                       ("B", "uniform over ACCESSIBLE signals"),
                       ("C", "mutation-path-weighted (strict mechanism)")):
        rng = random.Random(seed)
        means = np.empty(n_perm)
        for k in range(n_perm):
            means[k] = np.mean([null_means(e["codon"], rng, kind) for e in events])
        p = (np.sum(means >= obs) + 1) / (n_perm + 1)
        print(f"  Null {kind} [{name:<42}] "
              f"mean={means.mean():.3f} sd={means.std():.3f}  "
              f"p(realised>=null)={p:.4g}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", choices=["origins", "types"], default="types")
    ap.add_argument("--n-perm", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    raw = collect_events()
    events = dedup_by_origin(raw) if args.unit == "origins" else dedup_by_type(raw)
    sense = [e for e in events if not e["is_stop_capture"]]
    stop = [e for e in events if e["is_stop_capture"]]

    print(f"=== Mechanism vs selection (unit={args.unit}) ===")
    print("\n[ALL reassignments]")
    run(events, args.n_perm, args.seed)
    print("\n[sense->sense only]")
    run(sense, args.n_perm, args.seed)
    print("\n[stop-capture only]")
    run(stop, args.n_perm, args.seed)

    print("\nReading: if p is small under Null C, realised targets preserve")
    print("robustness BEYOND the capture mechanism (selection). If p is large")
    print("under C but small under A, robustness is a mechanistic by-product.")


if __name__ == "__main__":
    main()
