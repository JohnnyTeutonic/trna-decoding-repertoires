"""The codon-anticodon decoding network as a bipartite ecological network.

Import from community ecology: a genome's decoding apparatus is a bipartite
network in which anticodons (like pollinators) service codons (like plants)
through wobble reading. Two structural quantities developed for mutualistic
networks then apply directly:

  R (attack-tolerance robustness)
      Remove anticodon 'species' one at a time; a codon goes 'extinct' when no
      remaining anticodon reads it. R = area under the curve of fraction of
      codons still decodable vs fraction of anticodons removed (Memmott et al.
      2004; Burgos et al. 2007). R in [0,1]; R->1 = highly buffered decoding,
      R->0.5 = no redundancy (every loss costs a codon immediately).

  NODF (nestedness)
      Are the anticodons a genome keeps a nested subset (generalists retained,
      specialists optional) or anti-nested? (Almeida-Neto et al. 2008.)

The point of the exercise is to test whether these reveal decoding ARCHITECTURE
that the standard size metrics (repertoire, box excess) do not.

Wobble model (anticodon position 34 = anticodon[0], pairs codon position 3):
  C34 -> {G};  G34 -> {C,T};  T34 -> {A,C,G,T} (superwobble candidate);
  A34 -> {A,C,T} (inosine candidate).  Faithfulness then trims each anticodon's
  reads to sense codons of its own amino acid (no stop, no cross-aa misreading),
  which automatically yields 4 reads in family boxes and 2 in split boxes.
"""

import os
import numpy as np
import pandas as pd
from itertools import product

from growth_floor import species_key, DATA

# Standard code (DNA, '*'=stop)
_aa = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
_codons = ["".join(c) for c in product("TCAG", repeat=3)]
CODON_TABLE = dict(zip(_codons, _aa))
SENSE = [c for c in _codons if CODON_TABLE[c] != "*"]
WC = {"A": "T", "T": "A", "C": "G", "G": "C"}
READ34 = {"C": {"G"}, "G": {"C", "T"}, "T": {"A", "C", "G", "T"}, "A": {"A", "C", "T"}}


def codons_read(anticodon):
    """Faithful sense codons read by an anticodon (DNA, 5'->3')."""
    w = anticodon[0]
    c1, c2 = WC[anticodon[2]], WC[anticodon[1]]
    aa_set = {}
    # cognate amino acid: the WC codon (third = WC[w])
    cognate = c1 + c2 + WC[w]
    aa = CODON_TABLE.get(cognate)
    reads = set()
    for c3 in READ34.get(w, set()):
        codon = c1 + c2 + c3
        if CODON_TABLE.get(codon) == aa and aa != "*":
            reads.add(codon)
    return reads


def robustness(adj, n_trials=80, seed=0):
    """Area under codon-survival curve under random anticodon removal."""
    anticodons = list(adj.keys())
    A = len(anticodons)
    if A == 0:
        return np.nan
    covered = set().union(*adj.values()) if adj else set()
    C = len(covered)
    if C == 0:
        return np.nan
    rng = np.random.default_rng(seed)
    areas = []
    for _ in range(n_trials):
        order = rng.permutation(anticodons)
        # reading multiplicity per codon
        mult = {}
        for ac in anticodons:
            for cod in adj[ac]:
                mult[cod] = mult.get(cod, 0) + 1
        alive = C
        surv = [alive / C]
        for ac in order:
            for cod in adj[ac]:
                mult[cod] -= 1
                if mult[cod] == 0:
                    alive -= 1
            surv.append(alive / C)
        # x runs 0..1 over A removals; trapezoid area
        x = np.linspace(0, 1, A + 1)
        areas.append(np.trapz(surv, x))
    return float(np.mean(areas))


def nodf(adj, covered):
    """Nestedness (NODF) of the present codon x anticodon incidence matrix."""
    anticodons = list(adj.keys())
    cod_list = sorted(covered)
    if len(anticodons) < 2 or len(cod_list) < 2:
        return np.nan
    cod_idx = {c: i for i, c in enumerate(cod_list)}
    M = np.zeros((len(cod_list), len(anticodons)), dtype=int)
    for j, ac in enumerate(anticodons):
        for cod in adj[ac]:
            M[cod_idx[cod], j] = 1

    def paired(mat):
        n = mat.shape[1]
        deg = mat.sum(0)
        tot = 0.0
        cnt = 0
        for i in range(n):
            for j in range(n):
                if deg[i] > deg[j] and deg[j] > 0:
                    overlap = np.sum(mat[:, i] & mat[:, j])
                    tot += 100.0 * overlap / deg[j]
                    cnt += 1
        return tot, cnt
    t1, c1 = paired(M)        # columns (anticodons)
    t2, c2 = paired(M.T)      # rows (codons)
    denom = (c1 + c2)
    return (t1 + t2) / denom if denom else np.nan


def build():
    a = pd.read_csv(os.path.join(DATA, "trna_scale_anticodons.tsv"), sep="\t")
    a = a[a["anticodon"].str.fullmatch(r"[ACGT]{3}", na=False)].copy()
    rows = []
    for (org, dom), g in a.groupby(["organism", "domain"]):
        adj = {}
        for ac in g["anticodon"].unique():
            reads = codons_read(ac)
            if reads:
                adj[ac] = reads
        if not adj:
            continue
        covered = set().union(*adj.values())
        mult = {}
        for ac in adj:
            for cod in adj[ac]:
                mult[cod] = mult.get(cod, 0) + 1
        rows.append(dict(
            organism=org, domain=dom,
            n_anticodon=len(adj),
            coverage=len(covered) / len(SENSE),
            mean_mult=float(np.mean(list(mult.values()))),
            R=robustness(adj),
            NODF=nodf(adj, covered),
            species=species_key(org),
        ))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from scipy import stats
    df = build()
    print(f"genomes: {len(df)}")
    print("\nby domain (mean):")
    print(df.groupby("domain")[["n_anticodon", "coverage", "mean_mult", "R", "NODF"]]
            .mean().round(3).to_string())

    print("\nIs R just repertoire size in disguise?")
    d = df.dropna(subset=["R", "n_anticodon"])
    r, p = stats.pearsonr(d["n_anticodon"], d["R"])
    print(f"  corr(n_anticodon, R) = {r:+.3f} (p={p:.1e})  R2={r**2:.2f}")
    rho, _ = stats.spearmanr(d["n_anticodon"], d["R"])
    print(f"  Spearman = {rho:+.3f}")
    # residual R after regressing out n_anticodon: does it still vary / by domain?
    b1, b0 = np.polyfit(d["n_anticodon"], d["R"], 1)
    d = d.assign(R_resid=d["R"] - (b0 + b1 * d["n_anticodon"]))
    print(f"  residual R sd = {d['R_resid'].std():.4f} (raw R sd={d['R'].std():.4f})")
    print("  residual R by domain (mean):")
    print(d.groupby("domain")["R_resid"].mean().round(4).to_string())
