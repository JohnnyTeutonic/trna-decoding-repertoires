"""Single source of truth for every number reported in the comparative paper.

Recomputes the full result set on one consistently filtered dataset so the
manuscript and figures cannot drift out of sync. Run:  python paper_stats.py

Sections mirror the paper:
  S0  dataset / domain summary
  S1  variation above the floor by domain
  S2  GC content tunes prokaryotic decoding diversity (within-domain + multivariate)
  S3  wobble-base mechanism (U34 superwobble -> G34/C34)
  S4  temperature as a secondary axis
  S5  the prokaryote/eukaryote inosine (I34) dichotomy
  S6  diversity is orthogonal to gene-copy abundance
  S7  growth-rate null
  S8  phylogenetic control (PGLS) + signal sensitivity to branch lengths
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

import phylo
from growth_floor import (load_repertoires, load_box_channels, load_growth,
                          species_key, DATA, DSW_MIN)
from gc_pressure import wobble_composition, taxid_map
from nee_hypotheses import load_madin_rich


def hr(t):
    print("\n" + "=" * 72 + f"\n{t}\n" + "=" * 72)


def corr(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    return stats.pearsonr(x[m], y[m])


def assemble(min_repertoire=20):
    rep = load_repertoires(min_repertoire=min_repertoire)
    boxes = load_box_channels()
    wob = wobble_composition()
    df = rep.merge(boxes[["organism", "box_channels", "box_excess"]], on="organism", how="left")
    df = df.merge(wob, on="organism", how="left")
    mad = load_madin_rich()
    df = df.merge(mad, left_on="species", right_on="species_key", how="left")
    euk_gc = pd.read_csv(os.path.join(DATA, "euk_gc.tsv"), sep="\t")
    euk_gc["euk_gc_content"] = pd.to_numeric(euk_gc["gc_content"], errors="coerce")
    df = df.merge(euk_gc[["organism", "euk_gc_content"]], on="organism", how="left")
    return df


def main():
    df = assemble()

    hr("S0  Dataset")
    print(f"genomes (repertoire>=20): {len(df)}")
    print(df.groupby("domain").size().to_string())

    hr("S1  Variation above the decoding floor (D_sw=23) by domain")
    for dom, g in df.groupby("domain"):
        print(f"  {dom:9s} n={len(g):3d}  repertoire mean={g['repertoire'].mean():5.1f} "
              f"sd={g['repertoire'].std():4.1f}  box_excess mean={g['box_excess'].mean():4.1f} "
              f"(x floor = {g['repertoire'].mean()/DSW_MIN:.2f})")
    aov = smf.ols("repertoire ~ C(domain)", data=df).fit()
    print(f"  ANOVA repertoire~domain: R2={aov.rsquared:.3f}  F p={aov.f_pvalue:.2e}")

    hr("S2  GC content tunes prokaryotic decoding diversity")
    pro = df[df["domain"].isin(["bacteria", "archaea"])]
    for dom, g in pro.groupby("domain"):
        gg = g.dropna(subset=["gc_content", "box_excess"])
        r, p = corr(gg["gc_content"].values, gg["box_excess"].values)
        print(f"  {dom:9s} n={len(gg):3d}  corr(GC, box_excess) r={r:+.3f} p={p:.2e}")
    d = pro.dropna(subset=["box_excess", "gc_content", "rRNA16S_genes", "genome_size"]).copy()
    d["log_rrna"] = np.log10(d["rRNA16S_genes"]); d["log_gsize"] = np.log10(d["genome_size"])
    full = smf.ols("box_excess ~ gc_content + log_rrna + log_gsize + C(domain)", data=d).fit()
    full_hc3 = full.get_robustcov_results(cov_type="HC3")
    full_cluster = full.get_robustcov_results(cov_type="cluster", groups=d["species"])
    hc3_p = dict(zip(full.model.exog_names, full_hc3.pvalues))
    cluster_p = dict(zip(full.model.exog_names, full_cluster.pvalues))
    print(f"\n  multivariate (n={len(d)}, species clusters={d['species'].nunique()}) R2={full.rsquared:.3f}")
    for t in ["gc_content", "log_rrna", "log_gsize", "C(domain)[T.bacteria]"]:
        if t in full.params:
            print(f"     {t:22s} beta={full.params[t]:+8.3f} p={full.pvalues[t]:.2e} HC3_p={hc3_p[t]:.2e} cluster_p={cluster_p[t]:.2e}")
    cooks = full.get_influence().cooks_distance[0]
    influential = cooks > 4 / len(d)
    trimmed = smf.ols("box_excess ~ gc_content + log_rrna + log_gsize + C(domain)", data=d.loc[~influential]).fit().get_robustcov_results(cov_type="HC3")
    trimmed_beta = dict(zip(trimmed.model.exog_names, trimmed.params))
    trimmed_p = dict(zip(trimmed.model.exog_names, trimmed.pvalues))
    print(f"  influence: max Cook's D={cooks.max():.3f}; observations above 4/n={influential.sum()}")
    print(f"  refit excluding those observations: GC beta={trimmed_beta['gc_content']:+.3f} HC3_p={trimmed_p['gc_content']:.2e}")

    def partial(y, x, ctrl):
        ry = smf.ols(f"{y} ~ {ctrl}", data=d).fit().resid
        rx = smf.ols(f"{x} ~ {ctrl}", data=d).fit().resid
        return stats.spearmanr(ry, rx)
    pg = partial("box_excess", "gc_content", "log_rrna + log_gsize + C(domain)")
    pr = partial("box_excess", "log_rrna", "gc_content + log_gsize + C(domain)")
    print(f"  partial(box_excess, GC | rRNA,gsize,domain):   rho={pg[0]:+.3f} p={pg[1]:.2e}")
    print(f"  partial(box_excess, rRNA | GC,gsize,domain):   rho={pr[0]:+.3f} p={pr[1]:.2e}")
    print("  drop-one Delta-R2:")
    terms = ["gc_content", "log_rrna", "log_gsize", "C(domain)"]
    for t in terms:
        red = " + ".join(x for x in terms if x != t)
        rm = smf.ols(f"box_excess ~ {red}", data=d).fit()
        print(f"     remove {t:12s}: {full.rsquared - rm.rsquared:+.3f}")

    hr("S3  Wobble-base mechanism (prokaryotes)")
    w = pro.dropna(subset=["gc_content", "frac_GC34", "frac_U34"])
    for resp in ["frac_GC34", "frac_U34"]:
        r, p = corr(w["gc_content"].values, w[resp].values)
        print(f"  corr(GC, {resp:9s}) r={r:+.3f} p={p:.2e}")
    wb = pro.dropna(subset=["frac_GC34", "box_excess"])
    r, p = corr(wb["frac_GC34"].values, wb["box_excess"].values)
    print(f"  corr(frac_GC34, box_excess) r={r:+.3f} p={p:.2e}")

    hr("S4  Temperature as a secondary axis (prokaryotes)")
    t = pro.dropna(subset=["optimum_tmp", "frac_U34", "frac_GC34"])
    for resp in ["frac_U34", "frac_GC34", "box_excess"]:
        tt = pro.dropna(subset=["optimum_tmp", resp])
        r, p = corr(tt["optimum_tmp"].values, tt[resp].values)
        print(f"  corr(optimum_tmp, {resp:9s}) n={len(tt):3d} r={r:+.3f} p={p:.2e}")

    hr("S5  The prokaryote/eukaryote inosine (I34) dichotomy")
    for dom, g in df.groupby("domain"):
        gg = g.dropna(subset=["frac_A34"])
        print(f"  {dom:9s} n={len(gg):3d}  mean frac_A34={gg['frac_A34'].mean():.3f}  "
              f"frac with A34>0.08: {(gg['frac_A34']>0.08).mean():.2f}")
    euk = df[df["domain"] == "eukaryota"].dropna(subset=["frac_GC34", "box_excess"])
    r, p = corr(euk["frac_GC34"].values, euk["box_excess"].values)
    print(f"  eukaryota: corr(frac_GC34, box_excess) r={r:+.3f} p={p:.2e}  "
          f"(vs r~0.9 in prokaryotes => GC/superwobble mechanism is prokaryote-specific)")
    eg = df[df["domain"] == "eukaryota"].dropna(subset=["euk_gc_content", "box_excess"])
    r, p = corr(eg["euk_gc_content"].values, eg["box_excess"].values)
    print(f"  direct eukaryote GC test: corr(GC, box_excess) n={len(eg)} r={r:+.3f} p={p:.2e}")
    r, p = corr(eg["euk_gc_content"].values, eg["repertoire"].values)
    print(f"  direct eukaryote GC test: corr(GC, repertoire) n={len(eg)} r={r:+.3f} p={p:.2e}")

    hr("S6  Diversity vs gene-copy abundance")
    dd = df.dropna(subset=["repertoire", "total_genes"])
    r, p = corr(dd["repertoire"].values, dd["total_genes"].values)
    print(f"  corr(repertoire, total tRNA genes) all domains r={r:+.3f} p={p:.2e}")
    for dom, g in df.groupby("domain"):
        gg = g.dropna(subset=["repertoire", "total_genes"])
        r, p = corr(gg["repertoire"].values, gg["total_genes"].values)
        print(f"     {dom:9s} r={r:+.3f} p={p:.2e}")

    hr("S7  Growth-rate null (prokaryotes with Madin doubling time)")
    g = pro.dropna(subset=["doubling_h", "box_excess"]).copy()
    g["log_dt"] = np.log10(g["doubling_h"])
    r, p = corr(g["log_dt"].values, g["box_excess"].values)
    print(f"  pooled corr(log doubling time, box_excess) n={len(g)} r={r:+.3f} p={p:.2e}")
    for dom, gg in g.groupby("domain"):
        r, p = corr(gg["log_dt"].values, gg["box_excess"].values)
        print(f"     {dom:9s} n={len(gg):3d} r={r:+.3f} p={p:.2e}")

    hr("S8  Phylogenetic control and signal sensitivity")
    tmap = taxid_map()
    for name, fn in [("molecular (raw branch lengths)", "scale_tree_molecular.nwk"),
                     ("topology + Grafen lengths", "scale_tree.nwk")]:
        tree = phylo.parse_newick(open(os.path.join(DATA, fn)).read())
        if "scale_tree.nwk" == fn:
            phylo.assign_grafen_lengths(tree)
        tips = set(phylo._tip_depths(tree).keys())
        sub = pro.dropna(subset=["box_excess", "gc_content"]).copy()
        sub["tip"] = sub["organism"].map(lambda o: f"t{tmap.get(o)}")
        sub = sub[sub["tip"].isin(tips)].drop_duplicates("tip")
        taxa = sub["tip"].tolist()
        C = phylo.vcv_matrix(tree, taxa)
        y = sub["box_excess"].to_numpy(float)
        X = np.column_stack([np.ones(len(taxa)), sub["gc_content"].to_numpy(float)])
        res = phylo.pgls(y, X, C)
        lam = phylo.pgls_lambda(y, np.ones((len(taxa), 1)), C)
        print(f"  {name:32s} n={len(taxa):3d}  PGLS GC slope={res['beta'][1]:+.3f} "
              f"p={res['p'][1]:.2e}   lambda(box_excess)={lam['lambda']:.2f}")
    print("  => GC slope robust under both trees; absolute lambda is NOT (branch-length artefact).")

    hr("S9  Annotation-completeness threshold sensitivity")
    boxes = load_box_channels()
    mad = load_madin_rich()
    for threshold in [16, 20, 23, 25]:
        td = load_repertoires(min_repertoire=threshold)
        td = td.merge(boxes[["organism", "box_excess"]], on="organism", how="left")
        td = td.merge(mad, left_on="species", right_on="species_key", how="left")
        tb = td[td["domain"] == "bacteria"].dropna(subset=["gc_content", "box_excess"])
        ta = td[td["domain"] == "archaea"].dropna(subset=["gc_content", "box_excess"])
        rb, pb = corr(tb["gc_content"].values, tb["box_excess"].values)
        ra, pa = corr(ta["gc_content"].values, ta["box_excess"].values)
        print(f"  minimum repertoire {threshold:2d}: genomes={len(td):3d}; bacteria n={len(tb):3d} r={rb:+.3f} p={pb:.2e}; archaea n={len(ta):3d} r={ra:+.3f} p={pa:.2e}")


if __name__ == "__main__":
    main()
