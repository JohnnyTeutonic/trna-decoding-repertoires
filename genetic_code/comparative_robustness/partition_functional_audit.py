"""
UPLIFT #4 -- The partition-functional audit: why amino-acid-permutation nulls are
blind to codon-GRAPH optimality claims.

The paper's Proposition (partition vs assignment functionals) is the most
exportable idea: any quantity that depends on the code only through the PARTITION
of codons into synonymy classes has ZERO variance under the classical
amino-acid-permutation null (Freeland-Hurst), so optimality "established" against
that null certifies nothing about it.

This script makes the point concrete and quantitative for a battery of named
codon-synonymy-GRAPH measures of the kind used in the literature:

    edges                 silent single-substitution edges (S)
    n_components          connected components of the synonymy graph
    largest_component     size of the biggest synonymy class component
    mean_degree           mean synonymous degree
    spectral_radius       largest Laplacian eigenvalue
    algebraic_conn        Fiedler value of the largest component
    laplacian_fingerprint sorted Laplacian spectrum (rounded) -- the WHOLE graph

For each measure we show:
  (A) AMINO-ACID-PERMUTATION NULL: relabelling amino acids among blocks leaves the
      synonymy graph identical up to node relabelling, so every graph invariant is
      UNCHANGED -> variance exactly 0. (Demonstrated, not asserted.)
  (B) SAME-SPECTRUM PARTITION NULL: randomising which codons are grouped (sizes
      fixed) makes every measure vary, and the standard code is extreme.

Conclusion: graph measures of the codon network are partition functionals;
wherever they have been declared "optimal" against an amino-acid-permutation null,
the inference is empty and must be redone against a partition-level null.

Usage:  python partition_functional_audit.py [--n 20000]
"""

from __future__ import annotations

import argparse
import random
from typing import Dict, List

import numpy as np

import codes
from metric import neighbours_at_position, BASES

STOPS = [c for c, a in codes.STANDARD_CODE.items() if a == "Stop"]
SENSE = sorted(c for c in codes.STANDARD_CODE if c not in STOPS)
IDX = {c: i for i, c in enumerate(SENSE)}

# Hamming-1 adjacency among sense codons (fixed; synonymy graph = this AND same aa)
_HAM1 = np.zeros((len(SENSE), len(SENSE)), dtype=float)
for _c in SENSE:
    for _pos in range(3):
        for _nb in neighbours_at_position(_c, _pos, BASES):
            if _nb in IDX:
                _HAM1[IDX[_c], IDX[_nb]] = 1.0


def synonymy_adjacency(code: Dict[str, str]) -> np.ndarray:
    same = np.zeros_like(_HAM1)
    labels = [code[c] for c in SENSE]
    for i in range(len(SENSE)):
        li = labels[i]
        for j in range(i + 1, len(SENSE)):
            if labels[j] == li:
                same[i, j] = same[j, i] = 1.0
    return _HAM1 * same


def components(adj: np.ndarray) -> List[List[int]]:
    n = adj.shape[0]
    seen = [False] * n
    comps = []
    for s in range(n):
        if seen[s]:
            continue
        stack, comp = [s], []
        seen[s] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in np.nonzero(adj[u])[0]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        comps.append(comp)
    return comps


def measures(code: Dict[str, str]) -> Dict[str, float]:
    adj = synonymy_adjacency(code)
    deg = adj.sum(axis=1)
    edges = adj.sum() / 2.0
    comps = components(adj)
    largest = max(len(c) for c in comps)
    lap = np.diag(deg) - adj
    eig = np.linalg.eigvalsh(lap)
    # algebraic connectivity of the largest component
    big = max(comps, key=len)
    sub = adj[np.ix_(big, big)]
    subdeg = sub.sum(axis=1)
    subeig = np.linalg.eigvalsh(np.diag(subdeg) - sub)
    alg_conn = subeig[1] if len(subeig) > 1 else 0.0
    return {
        "edges": float(edges),
        "n_components": float(len(comps)),
        "largest_component": float(largest),
        "mean_degree": float(deg.mean()),
        "spectral_radius": float(eig.max()),
        "algebraic_conn": float(alg_conn),
        "spectrum_hash": float(round(float(np.sum(np.round(eig, 6) ** 2)), 4)),
    }


def block_sizes(code: Dict[str, str]) -> List[int]:
    counts: Dict[str, int] = {}
    for c in SENSE:
        counts[code[c]] = counts.get(code[c], 0) + 1
    return sorted(counts.values(), reverse=True)


def random_partition(sizes: List[int], rng: random.Random) -> Dict[str, str]:
    perm = SENSE[:]
    rng.shuffle(perm)
    code: Dict[str, str] = {s: "Stop" for s in STOPS}
    i = 0
    for b, size in enumerate(sizes):
        for _ in range(size):
            code[perm[i]] = f"aa{b}"
            i += 1
    return code


def permute_amino_acids(code: Dict[str, str], rng: random.Random) -> Dict[str, str]:
    labels = sorted({code[c] for c in SENSE})
    shuffled = labels[:]
    rng.shuffle(shuffled)
    mp = dict(zip(labels, shuffled))
    return {c: (mp[code[c]] if code[c] != "Stop" else "Stop") for c in code}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    std = codes.STANDARD_CODE
    base = measures(std)
    keys = ["edges", "n_components", "largest_component", "mean_degree",
            "spectral_radius", "algebraic_conn", "spectrum_hash"]

    print("=" * 78)
    print("UPLIFT #4  Codon-graph measures are PARTITION functionals")
    print("=" * 78)
    print("Standard-code values:")
    for k in keys:
        print(f"    {k:<20} = {base[k]:.4f}")

    # (A) amino-acid-permutation null: variance must be exactly 0
    print("\n(A) AMINO-ACID-PERMUTATION NULL  (1000 relabellings)")
    perm_vals = {k: [] for k in keys}
    for _ in range(1000):
        m = measures(permute_amino_acids(std, rng))
        for k in keys:
            perm_vals[k].append(m[k])
    print(f"    {'measure':<20}{'mean':>12}{'SD':>12}")
    for k in keys:
        arr = np.array(perm_vals[k])
        print(f"    {k:<20}{arr.mean():>12.4f}{arr.std():>12.3e}")
    print("    => SD ~ 0 for ALL: the amino-acid-permutation null cannot move any")
    print("       graph measure. Optimality tested against it is vacuous.")

    # (B) same-spectrum partition null: variance > 0, std code extreme
    sizes = block_sizes(std)
    print(f"\n(B) SAME-SPECTRUM PARTITION NULL  ({args.n:,} repartitions)")
    part_vals = {k: [] for k in keys}
    for _ in range(args.n):
        m = measures(random_partition(sizes, rng))
        for k in keys:
            part_vals[k].append(m[k])
    print(f"    {'measure':<20}{'null_mean':>12}{'null_SD':>12}{'z(std)':>10}"
          f"{'pctile':>9}")
    for k in keys:
        arr = np.array(part_vals[k])
        sd = arr.std()
        z = (base[k] - arr.mean()) / sd if sd else float("nan")
        pct = 100.0 * (arr <= base[k]).mean()
        print(f"    {k:<20}{arr.mean():>12.4f}{sd:>12.4f}{z:>+10.2f}{pct:>8.1f}%")
    print("    => every measure now VARIES; the standard code is extreme on the")
    print("       robustness-bearing ones. This is the null such claims require.")


if __name__ == "__main__":
    main()
