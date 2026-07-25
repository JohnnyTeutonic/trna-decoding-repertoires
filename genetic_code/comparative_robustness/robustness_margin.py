"""Realized mutational robustness of codon usage -- a size-free metric.

Disparate-domain synthesis: coding theory (the genetic code is a near-optimal
error-minimising block code; Freeland & Hurst 1998) x comparative genomics
(every genome uses codons non-uniformly).

The genetic code's error-minimisation is an AVERAGE over codons with uniform
weight. But each genome places its mass on the code's error landscape
differently. We ask, per genome:

    Does this genome's codon usage sit in the SAFE region of the code's
    point-mutation landscape, beyond what its base composition forces?

For each sense codon we average the physicochemical cost (Grantham distance) of
its 9 single-nucleotide neighbours (synonymous = 0, missense = Grantham,
nonsense = max penalty), transition/transversion-weighted. The genome's
mutational LOAD is the usage-weighted mean fragility:

    L = sum_c freq(c) * fragility(c)

This is a normalised average, so it is independent of genome / repertoire size
by construction. To isolate codon CHOICE from mutation pressure we compare L to
a null that preserves (i) amino-acid composition and (ii) position-specific base
composition, redistributing each amino acid's usage across its synonymous codons
in proportion to the genome's own base frequencies:

    margin = (L_null - L_actual) / L_null

margin > 0  : the genome uses synonymously safer codons than its base
              composition predicts (selection for mutational robustness).
margin ~ 0  : codon choice is what mutation pressure alone would give.

Prototype on the 22-genome Kazusa usage table (all three domains).
"""

import os
import numpy as np
import pandas as pd

from decoding_network import CODON_TABLE, SENSE, WC
from growth_floor import DATA

# Grantham (1974) amino-acid properties: composition c, polarity p, volume v
GRANTHAM = {
    "S": (1.42, 9.2, 32),  "R": (0.65, 10.5, 124), "L": (0.0, 4.9, 111),
    "P": (0.39, 8.0, 32.5), "T": (0.71, 8.6, 61),  "A": (0.0, 8.1, 31),
    "V": (0.0, 5.9, 84),   "G": (0.74, 9.0, 3),    "I": (0.0, 5.2, 111),
    "F": (0.0, 5.2, 132),  "Y": (0.20, 6.2, 136),  "C": (2.75, 5.5, 55),
    "H": (0.58, 10.4, 96), "Q": (0.89, 10.5, 85),  "N": (1.33, 11.6, 56),
    "K": (0.33, 11.3, 119), "D": (1.38, 13.0, 54), "E": (0.92, 12.3, 83),
    "M": (0.0, 5.7, 105),  "W": (0.13, 5.4, 170),
}
_A, _B, _G = 1.833, 0.1018, 0.000399


def grantham(a, b):
    ca, pa, va = GRANTHAM[a]
    cb, pb, vb = GRANTHAM[b]
    return float(np.sqrt(_A * (ca - cb) ** 2 + _B * (pa - pb) ** 2
                         + _G * (va - vb) ** 2))


STOP_COST = max(grantham(a, b) for a in GRANTHAM for b in GRANTHAM)  # ~ Cys/Trp
BASES = "ACGT"
PURINES = set("AG")


def is_transition(x, y):
    return (x in PURINES) == (y in PURINES)


def fragility(kappa=2.0):
    """Per-codon mean physicochemical cost of a random point mutation,
    transition/transversion-weighted (kappa = ts/tv rate ratio)."""
    frag = {}
    for c in SENSE:
        aa = CODON_TABLE[c]
        tot_w, tot_cost = 0.0, 0.0
        for pos in range(3):
            for b in BASES:
                if b == c[pos]:
                    continue
                nb = c[:pos] + b + c[pos + 1:]
                aa2 = CODON_TABLE[nb]
                if aa2 == "*":
                    cost = STOP_COST
                elif aa2 == aa:
                    cost = 0.0
                else:
                    cost = grantham(aa, aa2)
                w = kappa if is_transition(c[pos], b) else 1.0
                tot_w += w
                tot_cost += w * cost
        frag[c] = tot_cost / tot_w
    return frag


def load(kappa=2.0):
    usage = pd.read_csv(os.path.join(DATA, "usage.tsv"), sep="\t")
    usage = usage[usage.codon.isin(SENSE)]
    frag = fragility(kappa)
    fvec = np.array([frag[c] for c in SENSE])

    # codons grouped by amino acid (for the AA-composition-preserving null)
    by_aa = {}
    for c in SENSE:
        by_aa.setdefault(CODON_TABLE[c], []).append(c)

    rows = []
    for sp, g in usage.groupby("species"):
        cnt = {c: 0.0 for c in SENSE}
        for c, n in zip(g.codon, g["count"]):
            cnt[c] = float(n)
        tot = sum(cnt.values())
        if tot == 0:
            continue
        f = {c: cnt[c] / tot for c in SENSE}
        fa = np.array([f[c] for c in SENSE])
        L = float(fa @ fvec)

        # position-specific base frequencies (usage-weighted)
        pf = [{b: 0.0 for b in BASES} for _ in range(3)]
        for c in SENSE:
            for pos in range(3):
                pf[pos][c[pos]] += f[c]
        for pos in range(3):
            s = sum(pf[pos].values())
            for b in BASES:
                pf[pos][b] /= s

        def base_expect(c):
            return pf[0][c[0]] * pf[1][c[1]] * pf[2][c[2]]

        # null: keep each AA's total usage, redistribute over its codons by
        # base-composition expectation
        fnull = {}
        for aa, cs in by_aa.items():
            aa_mass = sum(f[c] for c in cs)
            w = np.array([base_expect(c) for c in cs])
            w = w / w.sum() if w.sum() > 0 else np.ones(len(cs)) / len(cs)
            for c, wi in zip(cs, w):
                fnull[c] = aa_mass * wi
        fnvec = np.array([fnull[c] for c in SENSE])
        Lnull = float(fnvec @ fvec)

        gc = sum(f[c] * (c.count("G") + c.count("C")) for c in SENSE) / 3.0
        gc3 = sum(f[c] for c in SENSE if c[2] in "GC")
        rows.append(dict(species=sp, L=L, Lnull=Lnull,
                         margin=(Lnull - L) / Lnull, gc=gc, gc3=gc3))
    return pd.DataFrame(rows)


def main():
    df = load().sort_values("margin", ascending=False)
    pd.set_option("display.width", 130)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSTOP penalty (max Grantham) = {STOP_COST:.1f}")
    print(f"\nmargin = (L_null - L_actual)/L_null  (>0: codon choice is safer "
          "than base composition predicts)")
    print(f"  margin range  [{df.margin.min():+.4f}, {df.margin.max():+.4f}]   "
          f"mean {df.margin.mean():+.4f}")
    n_pos = (df.margin > 0).sum()
    print(f"  genomes with margin > 0 : {n_pos}/{len(df)}")
    print("\nConfound / illumination checks:")
    print(f"  corr(margin, GC)   = {df.margin.corr(df.gc):+.3f}")
    print(f"  corr(margin, GC3)  = {df.margin.corr(df.gc3):+.3f}")
    print(f"  corr(L,      GC)   = {df.L.corr(df.gc):+.3f}  (raw load tracks GC?)")


if __name__ == "__main__":
    main()
