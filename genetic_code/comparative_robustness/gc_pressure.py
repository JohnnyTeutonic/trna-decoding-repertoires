"""Pressure-test the GC -> decoding-diversity lead (step A).

The hypothesis sweep found genomic GC content strongly predicts family-box
channel diversity WITHIN both prokaryote domains (bacteria r=+0.80). Before
treating this as a real, general axis we must rule out three deflators:

  A1  Is it more than codon-usage tautology / does it survive a multivariate
      baseline, and does a second axis (translational investment) contribute
      independently?
  A1b Mechanism: does GC predict the WOBBLE-BASE composition of the anticodon
      set (the decoding-rule shift that would produce the diversity change)?
  A2  Does the GC effect survive phylogenetic control (PGLS / Pagel's lambda)
      on the molecular tree?

Prokaryotes only (Madin GC coverage); eukaryotes handled separately (step A3).
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

import phylo
from growth_floor import load_repertoires, load_box_channels, species_key, DATA
from nee_hypotheses import load_madin_rich

WOBBLE_BASES = ["A", "C", "G", "T"]  # anticodon position 34 = anticodon[0]
FAMILY_BOX_PREFIXES = {"CT", "GT", "TC", "CC", "AC", "GC", "CG", "GG"}
EUKARYOTIC_ADAT_FAMILY_ANTICODONS = {"AAG", "AAC", "AGA", "AGT", "AGC", "AGG", "ACG"}
BACTERIAL_TADA_ANTICODONS = {"ACG"}


def wobble_composition() -> pd.DataFrame:
    """Per-genome fraction of DISTINCT anticodons carrying each wobble base
    (position 34). G34/C34 read C3/G3 codons -- the channels a GC-rich genome
    must add rather than cover by U34 superwobble."""
    a = pd.read_csv(os.path.join(DATA, "trna_scale_anticodons.tsv"), sep="\t")
    a = a[a["prefix"].isin(FAMILY_BOX_PREFIXES)].drop_duplicates(["organism", "anticodon"]).copy()
    a["w34"] = a["anticodon"].str[0].str.upper()
    tab = (a.groupby(["organism", "w34"]).size()
             .unstack(fill_value=0))
    for b in WOBBLE_BASES:
        if b not in tab.columns:
            tab[b] = 0
    tot = tab[WOBBLE_BASES].sum(axis=1)
    out = pd.DataFrame({"organism": tab.index})
    out["frac_GC34"] = ((tab["G"] + tab["C"]) / tot).values
    out["frac_A34"] = (tab["A"] / tot).values
    out["frac_U34"] = (tab["T"] / tot).values
    domain = a.groupby("organism")["domain"].first()
    anticodons = a.groupby("organism")["anticodon"].agg(set)
    substrate_count = []
    substrate_possible = []
    for organism in tab.index:
        dom = domain.get(organism)
        allowed = EUKARYOTIC_ADAT_FAMILY_ANTICODONS if dom == "eukaryota" else BACTERIAL_TADA_ANTICODONS if dom == "bacteria" else set()
        substrate_count.append(len(anticodons.get(organism, set()) & allowed))
        substrate_possible.append(len(allowed))
    out["adat_a34_count"] = substrate_count
    out["adat_a34_possible"] = substrate_possible
    out["adat_a34_any"] = out["adat_a34_count"] > 0
    out["adat_a34_fraction"] = np.where(out["adat_a34_possible"] > 0, out["adat_a34_count"] / out["adat_a34_possible"], np.nan)
    return out


def taxid_map() -> dict:
    t = pd.read_csv(os.path.join(DATA, "scale_taxids.tsv"), sep="\t")
    return dict(zip(t["organism"], t["taxid"]))


def build():
    rep = load_repertoires()
    boxes = load_box_channels()
    wob = wobble_composition()
    mad = load_madin_rich()
    df = rep[rep["domain"].isin(["bacteria", "archaea"])].copy()
    df = df.merge(boxes[["organism", "box_excess"]], on="organism", how="left")
    df = df.merge(wob, on="organism", how="left")
    df = df.merge(mad, left_on="species", right_on="species_key", how="left")
    return df


def main():
    df = build()
    print("=" * 74)
    print("STEP A: pressure-testing GC -> decoding-diversity")
    print("=" * 74)

    # ---- A1: multivariate baseline -------------------------------------
    d = df.dropna(subset=["box_excess", "gc_content", "rRNA16S_genes",
                          "genome_size"]).copy()
    d["log_rrna"] = np.log10(d["rRNA16S_genes"])
    d["log_gsize"] = np.log10(d["genome_size"])
    print(f"\n[A1] Multivariate model (n={len(d)}):")
    m = smf.ols("box_excess ~ gc_content + log_rrna + log_gsize + C(domain)",
                data=d).fit()
    for term in ["gc_content", "log_rrna", "log_gsize",
                 "C(domain)[T.bacteria]"]:
        if term in m.params:
            print(f"   {term:24s} beta={m.params[term]:+8.3f}  p={m.pvalues[term]:.2e}")
    print(f"   model R2={m.rsquared:.3f}")
    # partial correlations
    def partial(y, x, ctrl):
        ry = smf.ols(f"{y} ~ {ctrl}", data=d).fit().resid
        rx = smf.ols(f"{x} ~ {ctrl}", data=d).fit().resid
        return stats.spearmanr(ry, rx)
    pr_gc = partial("box_excess", "gc_content", "log_rrna + log_gsize + C(domain)")
    pr_rr = partial("box_excess", "log_rrna", "gc_content + log_gsize + C(domain)")
    print(f"   partial(box_excess, GC | rRNA,gsize,domain):   rho={pr_gc[0]:+.3f} p={pr_gc[1]:.2e}")
    print(f"   partial(box_excess, rRNA | GC,gsize,domain):   rho={pr_rr[0]:+.3f} p={pr_rr[1]:.2e}")

    # ---- A1b: mechanism -- GC drives wobble-base composition -----------
    w = df.dropna(subset=["gc_content", "frac_GC34"])
    print(f"\n[A1b] Mechanism -- GC vs wobble-base composition (n={len(w)}):")
    for resp in ["frac_GC34", "frac_U34", "frac_A34"]:
        r, p = stats.pearsonr(w["gc_content"], w[resp])
        print(f"   corr(GC, {resp:9s}) r={r:+.3f} p={p:.2e}")
    # Is box_excess explained by wobble composition (the realised decoding rule)?
    wb = df.dropna(subset=["box_excess", "frac_GC34"])
    r, p = stats.pearsonr(wb["frac_GC34"], wb["box_excess"])
    print(f"   corr(frac_GC34, box_excess) r={r:+.3f} p={p:.2e}")

    # ---- A2: phylogenetic control --------------------------------------
    print("\n[A2] Phylogenetic control (PGLS on molecular tree):")
    tmap = taxid_map()
    tree = phylo.parse_newick(open(os.path.join(DATA, "scale_tree_molecular.nwk")).read())
    tips = set(phylo._tip_depths(tree).keys())
    dd = df.dropna(subset=["box_excess", "gc_content"]).copy()
    dd["tip"] = dd["organism"].map(lambda o: f"t{tmap.get(o)}")
    dd = dd[dd["tip"].isin(tips)].drop_duplicates("tip")
    taxa = dd["tip"].tolist()
    print(f"   genomes on tree with GC: {len(taxa)}")
    if len(taxa) >= 15:
        C = phylo.vcv_matrix(tree, taxa)
        y = dd["box_excess"].to_numpy(float)
        X = np.column_stack([np.ones(len(taxa)), dd["gc_content"].to_numpy(float)])
        res = phylo.pgls(y, X, C)
        print(f"   PGLS box_excess ~ GC : slope={res['beta'][1]:+.3f} "
              f"p={res['p'][1]:.2e} (dof={res['dof']})")
        lam = phylo.pgls_lambda(y, X, C)
        print(f"   Pagel lambda={lam['lambda']:.2f}  (LRT vs 0: p={lam['lrt_p']:.2e})")
        # OLS slope for comparison
        ro = smf.ols("box_excess ~ gc_content", data=dd).fit()
        print(f"   (OLS slope for comparison: {ro.params['gc_content']:+.3f} "
              f"p={ro.pvalues['gc_content']:.2e})")
    else:
        print("   too few tree-matched genomes")

    # ---- A3: does the wobble mechanism generalise across all 3 domains? -
    print("\n[A3] Decoding-strategy axis across all three domains (no external data):")
    rep = load_repertoires()
    boxes = load_box_channels()
    wob = wobble_composition()
    alld = rep.merge(boxes[["organism", "box_excess"]], on="organism", how="left")
    alld = alld.merge(wob, on="organism", how="left")
    alld = alld.dropna(subset=["box_excess", "frac_GC34", "frac_U34"])
    for dom, g in alld.groupby("domain"):
        if len(g) < 8:
            continue
        r, p = stats.pearsonr(g["frac_GC34"], g["box_excess"])
        print(f"   {dom:9s} n={len(g):3d}  mean frac_GC34={g['frac_GC34'].mean():.2f} "
              f"frac_U34={g['frac_U34'].mean():.2f}  box_excess={g['box_excess'].mean():.1f}  "
              f"| corr(GC34,box_excess) r={r:+.3f} p={p:.1e}")
    print("   (mechanism = frac_GC34 -> box_excess; tests if euks use the same")
    print("    diversify-off-superwobble rule. External euk GC still needed to")
    print("    confirm GC drives it in eukaryotes.)")

    print("\n" + "=" * 74)
    print("Verdict: GC is a robust independent axis if its partial correlation")
    print("survives the multivariate baseline AND the PGLS slope stays significant.")


if __name__ == "__main__":
    main()
