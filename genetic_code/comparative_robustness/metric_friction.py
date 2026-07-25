"""Decoding friction: an optimal-transport metric on the codon-anticodon system.

Import from optimal transport (Monge-Kantorovich): a genome must move its tRNA
'supply' (gene copies per anticodon) to meet its codon 'demand' (codon usage),
paying a wobble cost for every non-Watson-Crick match. The minimum total cost is
the genome's DECODING FRICTION:

  cost(anticodon a, codon c) = 0   if a reads c by Watson-Crick (cognate)
                             = 1   if a reads c only by wobble (faithful)
                             = inf if a cannot read c
  friction = min over transport plans of  sum_{a,c} cost(a,c) * x(a,c)
             s.t. row sums = supply(a), col sums = demand(c).

friction in [0,1]: 0 = every codon's demand met by a cognate WC tRNA (precise,
'fast' decoding); ->1 = abundant codons served by wobble (lean apparatus, slower).
Unlike repertoire/evenness it is a normalised, demand-aware quantity, so it should
not be a restatement of genome size.

Prototype on the 10 genomes for which we have both codon usage and tRNA supply.
"""

import os
import re
import numpy as np
import pandas as pd
from scipy.optimize import linprog

from growth_floor import DATA
from decoding_network import codons_read, SENSE, WC, CODON_TABLE


def key(s):
    t = re.sub(r"[^a-z0-9 ]", " ", str(s).lower().replace("_", " ")).split()
    return " ".join(t[:2])


def load_demand():
    u = pd.read_csv(os.path.join(DATA, "usage.tsv"), sep="\t")
    u["k"] = u["species"].map(key)
    u = u[u["codon"].isin(SENSE)]
    out = {}
    for k, g in u.groupby("k"):
        d = g.groupby("codon")["count"].sum().reindex(SENSE, fill_value=0).astype(float)
        if d.sum() > 0:
            out[k] = (d / d.sum()).to_dict()
    return out


def load_supply():
    a = pd.read_csv(os.path.join(DATA, "trna_scale_anticodons.tsv"), sep="\t")
    a = a[a["anticodon"].str.fullmatch(r"[ACGT]{3}", na=False)].copy()
    a["k"] = a["organism"].map(key)
    out = {}
    for k, g in a.groupby("k"):
        # pick the assembly with the most total copies for this species
        best = g.groupby("organism")["copies"].sum().idxmax()
        gg = g[g["organism"] == best].groupby("anticodon")["copies"].sum()
        out[k] = gg[gg > 0].to_dict()
    return out


def friction(demand, supply, wobble_cost=1.0, miss_cost=1.0):
    """Demand-weighted minimum wobble cost: for each codon, the cheapest way the
    genome's present anticodons can read it (0 if a cognate Watson-Crick tRNA
    exists, wobble_cost if only a wobble reader exists, miss_cost if none).
    Returns (friction in [0,1], codon coverage over demanded codons)."""
    antis = [a for a in supply if codons_read(a)]
    # best (minimum) cost available to read each codon
    best = {}
    for a in antis:
        cog = WC[a[2]] + WC[a[1]] + WC[a[0]]
        for c in codons_read(a):
            cst = 0.0 if c == cog else wobble_cost
            if cst < best.get(c, np.inf):
                best[c] = cst
    dvec = np.array([demand.get(c, 0.0) for c in SENSE], float)
    dvec = dvec / dvec.sum()
    fr = 0.0
    covered_demand = 0.0
    for c, p in zip(SENSE, dvec):
        fr += p * best.get(c, miss_cost)
        if c in best:
            covered_demand += p
    return float(fr), float(covered_demand)


def congestion(demand, supply, K=1.5, wobble_cost=1.0, big=1e3):
    """Capacitated optimal transport: each codon's demand must be served, but each
    anticodon can supply at most K * (its tRNA copy share). When a cheap (cognate)
    tRNA is too scarce to meet the demand routed through it, the overflow spills to
    costlier wobble routes -- this competition is the CONGESTION that an
    independent per-codon index (e.g. tAI) cannot see.

    Returns capacitated cost minus the uncapacitated friction (>=0); the excess is
    the cost imposed purely by capacity competition. tRNA copies enter ONLY as
    capacity, never as cost weights.
    """
    antis = [a for a in supply if codons_read(a)]
    if not antis:
        return np.nan
    cap = np.array([supply[a] for a in antis], float)
    cap = K * cap / cap.sum()                       # total capacity = K (>= 1)
    cidx = {c: j for j, c in enumerate(SENSE)}
    A, C = len(antis), len(SENSE)
    cost = np.full((A, C), big)
    for i, a in enumerate(antis):
        cog = WC[a[2]] + WC[a[1]] + WC[a[0]]
        for c in codons_read(a):
            cost[i, cidx[c]] = 0.0 if c == cog else wobble_cost
    dvec = np.array([demand.get(c, 0.0) for c in SENSE], float)
    dvec = dvec / dvec.sum()
    # demand equality (cols), capacity inequality (rows)
    Aeq = np.zeros((C, A * C))
    for j in range(C):
        Aeq[j, j::C] = 1
    Aub = np.zeros((A, A * C))
    for i in range(A):
        Aub[i, i * C:(i + 1) * C] = 1
    res = linprog(cost.reshape(-1), A_ub=Aub, b_ub=cap, A_eq=Aeq, b_eq=dvec,
                  bounds=(0, None), method="highs")
    if not res.success:
        return np.nan
    fr_uncap, _ = friction(demand, supply, wobble_cost=wobble_cost)
    return float(res.fun) - fr_uncap


def main():
    demand = load_demand()
    supply = load_supply()
    rep = pd.read_csv(os.path.join(DATA, "trna_scale.tsv"), sep="\t")
    rep["k"] = rep["organism"].map(key)
    repinfo = {}
    for k, g in rep.groupby("k"):
        repinfo[k] = (pd.to_numeric(g["repertoire"], errors="coerce").max(),
                      pd.to_numeric(g["genome_size_bp"], errors="coerce").max())

    rows = []
    for k in sorted(set(demand) & set(supply)):
        fr_w, cov = friction(demand[k], supply[k])
        cong = congestion(demand[k], supply[k], K=1.5)
        rows.append(dict(species=k, friction=fr_w, congestion=cong,
                         coverage=cov,
                         repertoire=repinfo.get(k, (np.nan, np.nan))[0]))
    df = pd.DataFrame(rows).sort_values("congestion", ascending=False)
    pd.set_option("display.width", 120)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\ncongestion = capacitated OT cost - uncapacitated friction (cost of "
          "codons competing\nfor scarce shared tRNA capacity; tAI cannot see this)")
    print(f"  congestion range [{df.congestion.min():.3f}, {df.congestion.max():.3f}]")
    print("\nSize-independence check:")
    print(f"  corr(friction,   repertoire) = {df.friction.corr(df.repertoire):+.3f}")
    print(f"  corr(congestion, repertoire) = {df.congestion.corr(df.repertoire):+.3f}  <== want near 0")


if __name__ == "__main__":
    main()
