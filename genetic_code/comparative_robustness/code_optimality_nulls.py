"""
DIRECTION #3: does the genetic code's famous error-minimisation survive
CONSTRAINT-AWARE nulls?

Freeland & Hurst (1998) showed the standard code beats ~999,999 of 10^6 random
codes on an error-load measure: mutations tend to swap amino acids of similar
polar requirement. Their null permutes the 20 amino acids freely among the 20
synonymous blocks. We reproduce this, then ask the question our reassignment
work raises: is the apparent optimality an artefact of the null's freedom? We
re-score the standard code against nulls that respect plausible constraints on
how the code could actually have been assembled.

Error load (Freeland-Hurst MS0). With block structure fixed, assign polar
requirement p_i to block i. Each single-nucleotide edge between a codon of block
i and a codon of block j contributes (p_i - p_j)^2. Summing over all sense-sense
edges gives load = sum_{i<j} M_ij (p_i - p_j)^2 = (1/2) p^T L p, where M is the
block-adjacency multigraph and L = diag(M 1) - M its Laplacian. This makes a
million permutations a sequence of cheap quadratic forms.

Nulls:
  uniform   -- permute all 20 amino acids among blocks (Freeland-Hurst)
  size-class-- only permute amino acids among blocks of EQUAL degeneracy
               (was the code constrained to put which aa in which size box?)
  conservative single-swaps from the standard assignment (local null)

Usage: python code_optimality_nulls.py [--n-perm 1000000]
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from itertools import product
from typing import Dict, List

try:
    import numpy as np
except ImportError:  # pragma: no cover
    print("Requires numpy: pip install -r requirements.txt")
    sys.exit(1)

import codes

# Woese polar requirement scale (commonly used Freeland-Hurst values)
POLAR_REQUIREMENT = {
    "Ala": 7.0, "Arg": 9.1, "Asn": 10.0, "Asp": 13.0, "Cys": 4.8,
    "Gln": 8.6, "Glu": 12.5, "Gly": 7.9, "His": 8.4, "Ile": 4.9,
    "Leu": 4.9, "Lys": 10.1, "Met": 5.3, "Phe": 5.0, "Pro": 6.6,
    "Ser": 7.5, "Thr": 6.6, "Trp": 5.2, "Tyr": 5.4, "Val": 5.6,
}
BASES = "ACGT"


def neighbours(codon: str) -> List[str]:
    out = []
    for i, b in enumerate(codon):
        for nb in BASES:
            if nb != b:
                out.append(codon[:i] + nb + codon[i + 1:])
    return out


def block_adjacency(code: codes.Code):
    """Return (amino acid order, MxM block-adjacency multigraph of sense-sense
    single-mutation edges, degeneracy per block)."""
    aas = sorted(POLAR_REQUIREMENT)
    idx = {a: i for i, a in enumerate(aas)}
    M = np.zeros((len(aas), len(aas)))
    degen = defaultdict(int)
    for c, a in code.items():
        if a != "Stop":
            degen[a] += 1
    seen = set()
    for c, a in code.items():
        if a == "Stop":
            continue
        for nb in neighbours(c):
            b = code.get(nb)
            if b is None or b == "Stop" or b == a:
                continue
            key = tuple(sorted((c, nb)))
            if key in seen:
                continue
            seen.add(key)
            M[idx[a], idx[b]] += 1
            M[idx[b], idx[a]] += 1
    deg_vec = np.array([degen[a] for a in aas])
    return aas, M, deg_vec


def load_from_p(p: np.ndarray, L: np.ndarray) -> float:
    return 0.5 * float(p @ L @ p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=20)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    aas, M, degen = block_adjacency(codes.STANDARD_CODE)
    L = np.diag(M.sum(1)) - M
    p0 = np.array([POLAR_REQUIREMENT[a] for a in aas])
    load0 = load_from_p(p0, L)
    print(f"Standard code error load (MS0): {load0:.1f}")
    print(f"Blocks: {len(aas)}  sense-sense edges: {int(M.sum()/2)}\n")

    # --- uniform null (Freeland-Hurst) ---
    n = args.n_perm
    better = 0
    loads = np.empty(n)
    for k in range(n):
        p = rng.permutation(p0)
        loads[k] = load_from_p(p, L)
    better = int((loads <= load0).sum())
    frac = better / n
    print(f"[uniform null, Freeland-Hurst]  fraction of random codes with load "
          f"<= standard: {frac:.2e}  (~1 in {1/frac:,.0f})" if frac else
          f"[uniform null]  0 of {n:,} random codes beat the standard code "
          f"(< 1 in {n:,})")
    print(f"   null load mean={loads.mean():.1f} sd={loads.std():.1f}; "
          f"standard z={(load0-loads.mean())/loads.std():+.2f}")

    # --- size-class-constrained null: permute only within equal-degeneracy blocks ---
    classes = defaultdict(list)
    for i, a in enumerate(aas):
        classes[degen[i]].append(i)
    sizes = {k: len(v) for k, v in classes.items()}
    better_sc = 0
    loads_sc = np.empty(n)
    idx_groups = [np.array(v) for v in classes.values()]
    for k in range(n):
        p = p0.copy()
        for g in idx_groups:
            if len(g) > 1:
                p[g] = p0[rng.permutation(g)]
        loads_sc[k] = load_from_p(p, L)
    better_sc = int((loads_sc <= load0).sum())
    frac_sc = better_sc / n
    print(f"\n[size-class null] degeneracy classes (size:count): "
          f"{ {k:sizes[k] for k in sorted(sizes)} }")
    if frac_sc:
        print(f"[size-class null] fraction with load <= standard: {frac_sc:.2e} "
              f"(~1 in {1/frac_sc:,.0f})")
    else:
        print(f"[size-class null] 0 of {n:,} beat standard (< 1 in {n:,})")
    print(f"   null load mean={loads_sc.mean():.1f} sd={loads_sc.std():.1f}; "
          f"standard z={(load0-loads_sc.mean())/loads_sc.std():+.2f}")

    print("\nReading: if the standard code stays exceptional under the uniform")
    print("null but becomes UN-exceptional under the size-class null, its")
    print("error-minimisation is largely about which amino acid sits in which")
    print("size box -- a constraint-shaped, not freely-selected, optimum.")


if __name__ == "__main__":
    main()
