"""Hypothesis sweep for an NEE-worthy elevating angle.

The growth-rate hypothesis (growth_floor.py) folded: maximal growth rate predicts
distance above the decoding floor only weakly and mostly between domains, and does
not dissolve the categorical domain effect. Here we test five further candidate
"currencies" that might cut across domains and turn the descriptive domain story
into a general mechanism:

  H2  rRNA operon copy number   (translational investment, better-measured than dt)
  H3  optimum growth temperature (thermal wobble hypothesis)
  H4  genomic GC content         (genome-wide mutational/selective pressure)
  H5  categorical ecology        (metabolism, motility, sporulation, salinity)
  H6  multivariate decoding-strategy typology (discrete convergent solutions?)

For each continuous currency the NEE bar is: significant WITHIN domains AND a large
reduction of the domain effect when the currency is added (one continuous axis, not
two categories). Anything weaker is an honest secondary correlate, not a headline.
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

from growth_floor import (load_repertoires, load_box_channels, species_key,
                          DATA, DSW_MIN)

MADIN_NUM = ["doubling_h", "growth_tmp", "optimum_tmp", "optimum_ph",
             "gc_content", "genome_size", "coding_genes", "rRNA16S_genes",
             "tRNA_genes"]
MADIN_CAT = ["metabolism", "motility", "sporulation", "gram_stain", "cell_shape"]


def load_madin_rich() -> pd.DataFrame:
    m = pd.read_csv(os.path.join(DATA, "madin_traits.csv"), low_memory=False)
    m["species_key"] = m["species"].map(species_key)
    for c in MADIN_NUM:
        m[c] = pd.to_numeric(m[c], errors="coerce")
    num = m.groupby("species_key")[MADIN_NUM].median().reset_index()
    # mode for categoricals
    def mode_or_nan(s):
        s = s.dropna()
        return s.mode().iloc[0] if len(s) else np.nan
    cat = m.groupby("species_key")[MADIN_CAT].agg(mode_or_nan).reset_index()
    return num.merge(cat, on="species_key", how="outer")


def build():
    rep = load_repertoires()
    boxes = load_box_channels()
    pro = rep[rep["domain"].isin(["bacteria", "archaea"])].copy()
    pro = pro.merge(boxes[["organism", "box_channels", "box_excess"]],
                    on="organism", how="left")
    mad = load_madin_rich()
    df = pro.merge(mad, left_on="species", right_on="species_key", how="left")
    return df


def continuous_test(df, currency, response="box_excess", logx=False):
    d = df.dropna(subset=[currency, response]).copy()
    x = np.log10(d[currency]) if logx else d[currency]
    xlab = f"log10({currency})" if logx else currency
    print(f"\n--- {response} ~ {xlab}  (n={len(d)}) ---")
    if len(d) < 10:
        print("   too few matched genomes")
        return
    r, p = stats.pearsonr(x, d[response])
    rho, ps = stats.spearmanr(x, d[response])
    print(f"   pooled   Pearson r={r:+.3f} p={p:.2e} | Spearman rho={rho:+.3f} p={ps:.2e}")
    for dom, g in d.groupby("domain"):
        if len(g) < 10:
            print(f"   {dom:9s} n={len(g):3d} (too few)")
            continue
        gx = np.log10(g[currency]) if logx else g[currency]
        rr, pp = stats.pearsonr(gx, g[response])
        sr, sp = stats.spearmanr(gx, g[response])
        print(f"   {dom:9s} n={len(g):3d}  r={rr:+.3f} p={pp:.2e} | rho={sr:+.3f} p={sp:.2e}")
    d["_x"] = x
    r2_dom = smf.ols(f"{response} ~ C(domain)", data=d).fit().rsquared
    r2_x = smf.ols(f"{response} ~ _x", data=d).fit().rsquared
    both = smf.ols(f"{response} ~ _x + C(domain)", data=d).fit()
    px = both.pvalues.get("_x", float("nan"))
    print(f"   R2: domain={r2_dom:.3f}  currency={r2_x:.3f}  both={both.rsquared:.3f}"
          f"  | currency p|domain={px:.2e}")
    dissolves = (both.rsquared - r2_x) < 0.05 and px < 0.05
    print(f"   -> dissolves domain? {'YES' if dissolves else 'no'}")


def categorical_test(df, cat, response="box_excess"):
    d = df.dropna(subset=[cat, response]).copy()
    grps = [g[response].values for _, g in d.groupby(cat) if len(g) >= 8]
    levels = [k for k, g in d.groupby(cat) if len(g) >= 8]
    print(f"\n--- {response} ~ {cat}  (n={len(d)}, levels>=8: {len(levels)}) ---")
    if len(grps) < 2:
        print("   <2 usable levels")
        return
    H, p = stats.kruskal(*grps)
    for lv, g in zip(levels, grps):
        print(f"   {str(lv)[:24]:24s} n={len(g):3d}  median box_excess={np.median(g):.1f}")
    print(f"   Kruskal-Wallis H={H:.2f} p={p:.2e}")


def main():
    df = build()
    print("=" * 74)
    print("NEE HYPOTHESIS SWEEP  (prokaryotes; response = family-box excess channels)")
    print("=" * 74)
    print(f"Total prokaryote genomes: {len(df)}")

    print("\n### H2  rRNA operon copy number (translational investment)")
    continuous_test(df, "rRNA16S_genes")

    print("\n### H3  optimum growth temperature (thermal wobble hypothesis)")
    continuous_test(df, "optimum_tmp")
    continuous_test(df, "growth_tmp")

    print("\n### H4  genomic GC content")
    continuous_test(df, "gc_content")
    continuous_test(df, "gc_content", response="repertoire")

    print("\n### H5  categorical ecology / physiology")
    for c in ["metabolism", "motility", "sporulation", "cell_shape"]:
        categorical_test(df, c)

    print("\n### H6  diversify-vs-amplify: real conserved-budget trade-off, or arithmetic?")
    d = df.dropna(subset=["repertoire", "total_genes"]).copy()
    # copies/anticodon = total_genes / repertoire, so box_excess (~repertoire) vs
    # copies/anticodon is partly arithmetic. The real question: is total tRNA
    # investment a conserved budget that genomes spend on EITHER diversity OR copies?
    rho_rt = stats.spearmanr(d["repertoire"], d["total_genes"])[0]
    print(f"   total_genes range: {d['total_genes'].min():.0f}-{d['total_genes'].max():.0f} "
          f"(median {d['total_genes'].median():.0f}); CV={d['total_genes'].std()/d['total_genes'].mean():.2f}")
    print(f"   corr(repertoire, total_genes) rho={rho_rt:+.3f}  "
          f"(strong +ve => no conserved budget; trade-off is arithmetic)")
    # Partial: does diversity predict copies AFTER removing the shared total_genes?
    d["log_total"] = np.log10(d["total_genes"])
    res_rep = smf.ols("repertoire ~ log_total", data=d).fit().resid
    res_cpa = smf.ols("copies_per_anticodon ~ log_total", data=d).fit().resid
    print(f"   partial corr(repertoire, copies/anticodon | total_genes): "
          f"rho={stats.spearmanr(res_rep, res_cpa)[0]:+.3f}")

    print("\n" + "=" * 74)
    print("Read each H: a YES on 'dissolves domain' with significant within-domain")
    print("trend would be NEE-grade. Otherwise it is a secondary correlate for the")
    print("specialist paper.")


if __name__ == "__main__":
    main()
