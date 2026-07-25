"""
Static-optimality audit for the genetic code under constraint-aware nulls.

This is the STATIC half of the "mechanism-aware nulls" study (the dynamic half
is model_b_mechanism.py). Freeland & Hurst (1998) showed the standard code's
amino-acid assignment minimises a mistranslation-weighted error load better than
all but ~1 in 10^4-10^6 random codes, where the null permutes the 20 amino acids
freely among the 20 synonymous blocks. We ask the question our reassignment work
raises: is that exceptionalism an artefact of the null's FREEDOM? We re-score the
standard code against nulls that respect plausible constraints on how the code
could have been assembled, and across a sweep of mistranslation weightings.

Error load (weighted Freeland-Hurst). With block structure fixed, assign polar
requirement p_i to amino-acid block i. Each single-nucleotide sense-sense edge
between a codon of block i and a codon of block j contributes
    w(edge) * (p_i - p_j)^2 ,
where w(edge) reflects the relative frequency of that mistranslation/mutation
type (codon position and transition/transversion). Summing gives
    load = sum_edges w (p_i - p_j)^2 = (1/2) p^T L_w p ,
with L_w the weighted block-adjacency Laplacian. A permutation of amino acids
among blocks is then just a permutation of the vector p, so a million draws is a
million cheap quadratic forms.

Weighting schemes (codon position 1/2/3 mistranslation weights; transition vs
transversion weight). Transitions A<->G, C<->T are more frequent than
transversions; position-2 mistranslation is rarest, positions 1 and 3 higher.

Nulls on the amino-acid assignment (block structure and stops held fixed):
  uniform     -- permute all 20 amino acids among the 20 blocks (Freeland-Hurst)
  size-class  -- permute only among blocks of EQUAL degeneracy (the size box
                 is treated as a fixed constraint; which aa fills it is free)
  single-swap -- exhaustive: every pairwise swap from the standard assignment
                 (is the standard code a LOCAL optimum?)

Reading: if the standard code stays exceptional under the uniform null AND under
the constraint-aware nulls, its error-minimisation is a genuine property of the
amino-acid arrangement, not an artefact of null freedom -- the optimality
SURVIVES mechanism/constraint-aware nulls. (Contrast: the apparent optimality of
codon REASSIGNMENT does not; see model_b_mechanism.py.)

Usage: python optimality_audit.py [--n-perm 1000000] [--scheme fh|unweighted|all]
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from statistics import NormalDist
from itertools import combinations
from typing import Dict, List, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover
    print("Requires numpy: pip install -r requirements.txt")
    sys.exit(1)

import codes

# Woese polar requirement scale (the property Freeland-Hurst minimise over).
POLAR_REQUIREMENT = {
    "Ala": 7.0, "Arg": 9.1, "Asn": 10.0, "Asp": 13.0, "Cys": 4.8,
    "Gln": 8.6, "Glu": 12.5, "Gly": 7.9, "His": 8.4, "Ile": 4.9,
    "Leu": 4.9, "Lys": 10.1, "Met": 5.3, "Phe": 5.0, "Pro": 6.6,
    "Ser": 7.5, "Thr": 6.6, "Trp": 5.2, "Tyr": 5.4, "Val": 5.6,
}
BASES = "ACGT"
TRANSITIONS = {frozenset("AG"), frozenset("CT")}

# Mistranslation weighting schemes: (pos1, pos2, pos3) position weights and the
# transition:transversion weight ratio (ts, tv). "fh" approximates the
# Freeland-Hurst mistranslation bias (position 2 rare; transitions favoured).
SCHEMES: Dict[str, Dict[str, Tuple]] = {
    "unweighted": {"pos": (1.0, 1.0, 1.0), "tstv": (1.0, 1.0)},
    "tstv":       {"pos": (1.0, 1.0, 1.0), "tstv": (2.0, 1.0)},
    "position":   {"pos": (1.0, 0.5, 1.0), "tstv": (1.0, 1.0)},
    "fh":         {"pos": (1.0, 0.5, 1.0), "tstv": (2.0, 1.0)},
}


def neighbours_with_meta(codon: str):
    """Yield (neighbour_codon, position, is_transition) for single substitutions."""
    for i, b in enumerate(codon):
        for nb in BASES:
            if nb == b:
                continue
            yield codon[:i] + nb + codon[i + 1:], i, (frozenset((b, nb)) in TRANSITIONS)


def edge_weight(position: int, is_transition: bool, scheme: Dict) -> float:
    return scheme["pos"][position] * (scheme["tstv"][0] if is_transition else scheme["tstv"][1])


def weighted_laplacian(code: codes.Code, scheme: Dict):
    """Return (amino-acid order, weighted block Laplacian L_w, degeneracy vector).

    Off-diagonal M_w[a,b] = total weight of sense-sense single-substitution edges
    between block a and block b; L_w = diag(rowsum) - M_w.
    """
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
        for nb, pos, is_ts in neighbours_with_meta(c):
            b = code.get(nb)
            if b is None or b == "Stop" or b == a:
                continue
            key = tuple(sorted((c, nb)))
            if key in seen:
                continue
            seen.add(key)
            w = edge_weight(pos, is_ts, scheme)
            M[idx[a], idx[b]] += w
            M[idx[b], idx[a]] += w
    L = np.diag(M.sum(1)) - M
    deg_vec = np.array([degen[a] for a in aas])
    return aas, L, deg_vec


def load_from_p(p: np.ndarray, L: np.ndarray) -> float:
    return 0.5 * float(p @ L @ p)


def wilson_interval(successes: int, trials: int, confidence: float = 0.95) -> Tuple[float, float]:
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    p = successes / trials
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    half_width = z * ((p * (1 - p) / trials + z * z / (4 * trials * trials)) ** 0.5) / denominator
    return center - half_width, center + half_width


def run_scheme(name: str, scheme: Dict, n_perm: int, rng: np.random.Generator) -> None:
    aas, L, degen = weighted_laplacian(codes.STANDARD_CODE, scheme)
    p0 = np.array([POLAR_REQUIREMENT[a] for a in aas])
    load0 = load_from_p(p0, L)

    print(f"\n=== scheme '{name}'  pos={scheme['pos']} ts:tv={scheme['tstv']} ===")
    print(f"  standard-code error load: {load0:.2f}")

    # uniform null (Freeland-Hurst: free permutation of 20 aa among 20 blocks)
    loads = np.array([load_from_p(rng.permutation(p0), L) for _ in range(n_perm)])
    le = int((loads <= load0).sum())
    frac = le / n_perm
    ci_low, ci_high = wilson_interval(le, n_perm)
    z = (load0 - loads.mean()) / loads.std()
    rarity = f"~1 in {1/frac:,.0f}" if frac else f"<1 in {n_perm:,}"
    print(f"  [uniform]    <= standard: {le}/{n_perm} = {frac:.2e} ({rarity})  95% CI [{ci_low:.2e}, {ci_high:.2e}]  z={z:+.2f}")

    # size-class null: permute only within equal-degeneracy classes
    classes = defaultdict(list)
    for i, a in enumerate(aas):
        classes[int(degen[i])].append(i)
    groups = [np.array(v) for v in classes.values() if len(v) > 1]
    loads_sc = np.empty(n_perm)
    for k in range(n_perm):
        p = p0.copy()
        for g in groups:
            p[g] = p0[rng.permutation(g)]
        loads_sc[k] = load_from_p(p, L)
    le_sc = int((loads_sc <= load0).sum())
    frac_sc = le_sc / n_perm
    ci_low_sc, ci_high_sc = wilson_interval(le_sc, n_perm)
    z_sc = (load0 - loads_sc.mean()) / loads_sc.std()
    rarity_sc = f"~1 in {1/frac_sc:,.0f}" if frac_sc else f"<1 in {n_perm:,}"
    print(f"  [size-class] <= standard: {le_sc}/{n_perm} = {frac_sc:.2e} ({rarity_sc})  95% CI [{ci_low_sc:.2e}, {ci_high_sc:.2e}]  z={z_sc:+.2f}")

    # single-swap null: exhaustive pairwise swaps -- is the code a local optimum?
    better = 0
    total = 0
    for i, j in combinations(range(len(aas)), 2):
        p = p0.copy()
        p[i], p[j] = p0[j], p0[i]
        total += 1
        if load_from_p(p, L) < load0:
            better += 1
    print(f"  [single-swap] improving swaps: {better}/{total} "
          f"({100*better/total:.1f}% of single transpositions reduce load)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=1_000_000)
    ap.add_argument("--scheme", choices=list(SCHEMES) + ["all"], default="all")
    ap.add_argument("--seed", type=int, default=20)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    aas, L, degen = weighted_laplacian(codes.STANDARD_CODE, SCHEMES["unweighted"])
    n_edges = int((np.diag(L) @ np.ones(len(aas))) / 2)  # sum of weighted degrees / 2
    print(f"Blocks: {len(aas)}   sense-sense edges (unweighted): {n_edges}")
    print(f"Permutations per null: {args.n_perm:,}")

    names = list(SCHEMES) if args.scheme == "all" else [args.scheme]
    for name in names:
        run_scheme(name, SCHEMES[name], args.n_perm, rng)

    print("\nReading: exceptionalism that PERSISTS from the uniform null to the")
    print("constraint-aware (size-class) null is a genuine property of the")
    print("amino-acid arrangement, not an artefact of null freedom. Contrast the")
    print("dynamic case (model_b_mechanism.py), where conditioning the null on the")
    print("capture mechanism erases the apparent optimality entirely.")


if __name__ == "__main__":
    main()
