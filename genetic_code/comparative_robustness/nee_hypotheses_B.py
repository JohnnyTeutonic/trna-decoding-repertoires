"""Second hypothesis batch (step B), driven by the step-A finding that the
GC->superwobble economy mechanism is prokaryote-specific and that eukaryotes
have switched to I34 (inosine) wobble.

  B1  Inosine I34 wobble as a discrete decoding innovation: distribution across
      the tree, its effect on decoding economy, and whether it is a single
      eukaryotic origin (high phylogenetic signal) or convergent.
  B2  Decoding-strategy typology: do genomes fall into a few discrete wobble
      strategies, and do those cut across or follow the domain split?
  B3  Thermal tuning of U34 wobble, and a variance decomposition of repertoire
      diversity over the candidate axes (GC, translational investment, genome
      size, domain).
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

import phylo
from growth_floor import load_repertoires, load_box_channels, DATA
from gc_pressure import wobble_composition, taxid_map
from nee_hypotheses import load_madin_rich


def assemble():
    rep = load_repertoires()
    boxes = load_box_channels()
    wob = wobble_composition()
    df = rep.merge(boxes[["organism", "box_excess"]], on="organism", how="left")
    df = df.merge(wob, on="organism", how="left")
    return df.dropna(subset=["frac_A34", "frac_GC34", "frac_U34", "box_excess"])


def b1_inosine(df):
    print("\n### B1  Inosine (I34) wobble as a discrete decoding innovation")
    for dom, g in df.groupby("domain"):
        hi = (g["frac_A34"] > 0.08).mean()
        print(f"   {dom:9s} n={len(g):3d}  mean frac_A34={g['frac_A34'].mean():.3f} "
              f"median={g['frac_A34'].median():.3f}  frac with A34>0.08: {hi:.2f}")
    # Economy effect within eukaryotes: does more I34 mean fewer total channels?
    euk = df[df["domain"] == "eukaryota"]
    if len(euk) > 10:
        r, p = stats.pearsonr(euk["frac_A34"], euk["repertoire"])
        print(f"   eukaryotes: corr(frac_A34, repertoire) r={r:+.3f} p={p:.2e}  "
              f"(neg => I34 buys economy)")
    # Phylogenetic signal of frac_A34: single origin (high lambda) vs convergent?
    tmap = taxid_map()
    tree = phylo.parse_newick(open(os.path.join(DATA, "scale_tree_molecular.nwk")).read())
    tips = set(phylo._tip_depths(tree).keys())
    dd = df.copy()
    dd["tip"] = dd["organism"].map(lambda o: f"t{tmap.get(o)}")
    dd = dd[dd["tip"].isin(tips)].drop_duplicates("tip")
    taxa = dd["tip"].tolist()
    if len(taxa) >= 15:
        C = phylo.vcv_matrix(tree, taxa)
        y = dd["frac_A34"].to_numpy(float)
        X = np.ones((len(taxa), 1))
        lam = phylo.pgls_lambda(y, X, C)
        print(f"   Pagel lambda(frac_A34)={lam['lambda']:.2f}  "
              f"(high => inherited single origin; low => labile/convergent)")


def b2_typology(df):
    print("\n### B2  Decoding-strategy typology (k-means on wobble profile)")
    feats = ["frac_A34", "frac_GC34", "frac_U34", "box_excess"]
    X = df[feats].to_numpy(float)
    X = (X - X.mean(0)) / X.std(0)
    try:
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
        best = None
        for k in (2, 3, 4):
            km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
            s = silhouette_score(X, km.labels_)
            if best is None or s > best[1]:
                best = (k, s, km.labels_)
        k, s, labels = best
        print(f"   best k={k} (silhouette={s:.2f})")
        df = df.copy(); df["cluster"] = labels
        ct = pd.crosstab(df["cluster"], df["domain"])
        print(ct.to_string())
        # How cleanly do clusters map to domains?
        purity = ct.max(axis=1).sum() / ct.values.sum()
        print(f"   cluster->domain purity: {purity:.2f}  "
              f"(high => strategies track domains, not convergent across)")
    except ImportError:
        # Fallback: simple thresholded typing without sklearn.
        a = df["frac_A34"] > 0.08
        u = df["frac_U34"] > 0.33
        print(f"   I34-rich (euk-like): {a.mean():.2f}; U34-rich (superwobble): {u.mean():.2f}")


def b3_thermal_and_decomp(df):
    print("\n### B3  Thermal tuning of U34 + variance decomposition")
    mad = load_madin_rich()
    m = df.merge(mad, left_on="species", right_on="species_key", how="left") \
        if "species" in df.columns else df.assign(species=df["organism"]).merge(
            mad, left_on="species", right_on="species_key", how="left")
    pro = m[m["domain"].isin(["bacteria", "archaea"])]
    t = pro.dropna(subset=["optimum_tmp", "frac_U34"])
    if len(t) > 10:
        r, p = stats.pearsonr(t["optimum_tmp"], t["frac_U34"])
        print(f"   corr(optimum_tmp, frac_U34) r={r:+.3f} p={p:.2e}")
        r2, p2 = stats.pearsonr(t["optimum_tmp"], t["frac_GC34"])
        print(f"   corr(optimum_tmp, frac_GC34) r={r2:+.3f} p={p2:.2e}")
    dd = pro.dropna(subset=["box_excess", "gc_content", "rRNA16S_genes", "genome_size"]).copy()
    dd["log_rrna"] = np.log10(dd["rRNA16S_genes"]); dd["log_gsize"] = np.log10(dd["genome_size"])
    full = smf.ols("box_excess ~ gc_content + log_rrna + log_gsize + C(domain)", data=dd).fit()
    print(f"   full model R2={full.rsquared:.3f} (n={len(dd)}); drop-one Delta-R2:")
    for term in ["gc_content", "log_rrna", "log_gsize", "C(domain)"]:
        red = [t for t in ["gc_content", "log_rrna", "log_gsize", "C(domain)"] if t != term]
        rm = smf.ols("box_excess ~ " + " + ".join(red), data=dd).fit()
        print(f"      remove {term:12s}: Delta-R2={full.rsquared - rm.rsquared:+.3f}")


def main():
    df = assemble()
    print("=" * 74)
    print("STEP B: second hypothesis batch (inosine, typology, thermal/decomp)")
    print("=" * 74)
    print(f"genomes with wobble profile: {len(df)}")
    b1_inosine(df)
    b2_typology(df)
    b3_thermal_and_decomp(df)


if __name__ == "__main__":
    main()
