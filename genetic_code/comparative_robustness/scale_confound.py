"""
Referee rebuttal: is the redundancy-vs-genome-size effect just GENERIC tRNA-GENE
SCALING (larger genomes carry more tRNA *gene copies*, and hence sample more
distinct anticodons), rather than a specific signal of moving away from the
minimal superwobble decoding cover?

The redundancy factor R = repertoire / 23 counts DISTINCT ANTICODONS (decoding
channels), not tRNA gene copies. The generic-expansion null says: anticodon
diversity rises with genome size only as a sampling by-product of carrying more
tRNA genes. The decoding-economy thesis says: diversity rises because expanded
genomes add NEW anticodon types that split family boxes a single superwobble
tRNA could read.

DISCRIMINATOR: partial out total tRNA gene count.
  - If R ~ log_size SURVIVES conditioning on log(total_genes), the diversity
    growth is NOT a sampling artefact of gene count => thesis stands.
  - If conditioning on log(total_genes) kills the size effect, the referee is
    right and we must say so.

Also reported:
  - copies-per-anticodon (= total_genes / repertoire) vs size: the *generic*
    copy-number redundancy. If this scales but diversity does not, the size
    effect is gene-copy allometry, not decoding-channel expansion.
  - elasticities of diversity vs gene count w.r.t. size (diversity should be
    far shallower / saturating if it is bounded decoding-channel count).

Usage:  python scale_confound.py
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

DATA = os.path.join("data", "trna_scale.tsv")
MIN_SUPER = 23


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA, sep="\t")
    df = df[df["genome_size_bp"].notna()]
    df = df[df["genome_size_bp"].astype(str).str.strip() != ""]
    df["genome_size_bp"] = pd.to_numeric(df["genome_size_bp"], errors="coerce")
    df = df[(df["genome_size_bp"] > 0) & (df["total_genes"] > 0)
            & (df["repertoire"] > 0)].copy()
    df["R"] = df["repertoire"] / MIN_SUPER
    df["log_size"] = np.log10(df["genome_size_bp"])
    df["log_genes"] = np.log10(df["total_genes"])
    df["copies_per_ac"] = df["total_genes"] / df["repertoire"]
    df["log_rep"] = np.log10(df["repertoire"])
    return df


def partial_spearman(df, x, y, z):
    """Spearman partial correlation of x,y controlling for z, via rank residuals."""
    rx = stats.rankdata(df[x]); ry = stats.rankdata(df[y]); rz = stats.rankdata(df[z])
    def resid(a, b):
        b1 = np.c_[np.ones_like(b), b]
        beta, *_ = np.linalg.lstsq(b1, a, rcond=None)
        return a - b1 @ beta
    ex = resid(rx, rz); ey = resid(ry, rz)
    r, p = stats.pearsonr(ex, ey)
    return r, p


def line(label, m, key="log_size"):
    print(f"  {label:<46} slope={m.params[key]:+.3f}  p={m.pvalues[key]:.3g}  "
          f"n={int(m.nobs)}  R2={m.rsquared:.3f}")


def run_block(df):
    print("=" * 72)
    print("TEST 1  Baseline (reproduces paper): R ~ log_size")
    print("=" * 72)
    line("R ~ log_size", smf.ols("R ~ log_size", df).fit())

    print("\n" + "=" * 72)
    print("TEST 2  DECISIVE: does size survive controlling for tRNA gene count?")
    print("        R ~ log_size + log_genes")
    print("=" * 72)
    m2 = smf.ols("R ~ log_size + log_genes", df).fit()
    line("  size effect | genes", m2, "log_size")
    line("  genes effect | size", m2, "log_genes")
    pr, pp = partial_spearman(df, "R", "log_size", "log_genes")
    print(f"  partial Spearman(R, size | genes) = {pr:+.3f}  p={pp:.3g}")

    print("\n" + "=" * 72)
    print("TEST 4  copies/anticodon ~ log_size  (generic copy redundancy)")
    print("=" * 72)
    line("copies_per_ac ~ log_size", smf.ols("copies_per_ac ~ log_size", df).fit())

    print("\n" + "=" * 72)
    print("TEST 5  Elasticities: log_rep ~ log_size  vs  log_genes ~ log_size")
    print("=" * 72)
    md = smf.ols("log_rep ~ log_size", df).fit()
    mg = smf.ols("log_genes ~ log_size", df).fit()
    print(f"  d log(diversity)/d log(size)  = {md.params['log_size']:+.3f}  (p={md.pvalues['log_size']:.3g})")
    print(f"  d log(gene count)/d log(size) = {mg.params['log_size']:+.3f}  (p={mg.pvalues['log_size']:.3g})")

    print("\n" + "=" * 72)
    print("TEST 6  Within-domain decisive test: R ~ log_size + log_genes")
    print("=" * 72)
    for dom, sub in df.groupby("domain"):
        if len(sub) >= 12 and sub["log_size"].std() > 0:
            mm = smf.ols("R ~ log_size + log_genes", sub).fit()
            pr_d, pp_d = partial_spearman(sub, "R", "log_size", "log_genes")
            print(f"  {dom:<10} n={len(sub):>3}  size|genes={mm.params['log_size']:+.3f} "
                  f"p={mm.pvalues['log_size']:.3g}   genes|size={mm.params['log_genes']:+.3f} "
                  f"p={mm.pvalues['log_genes']:.3g}   pSpearman(R,size|genes)={pr_d:+.3f} p={pp_d:.3g}")
        else:
            print(f"  {dom:<10} n={len(sub):>3}  (insufficient spread)")


def main():
    df = load()
    print(f"N genomes with size + gene counts: {len(df)}")
    print(f"theoretical superwobble minimum decoding set = {MIN_SUPER}\n")

    print("Ranges (ALL rows):")
    print(f"  repertoire: {df.repertoire.min()}-{df.repertoire.max()};  "
          f"genes: {df.total_genes.min()}-{df.total_genes.max()};  "
          f"copies/ac: {df.copies_per_ac.min():.1f}-{df.copies_per_ac.max():.1f}")
    nlow = (df.repertoire < 28).sum()
    print(f"  rows with repertoire < 28 (incomplete tRNA scans): {nlow}\n")

    print("#" * 72)
    print("# PASS A: ALL rows (n={})".format(len(df)))
    print("#" * 72)
    run_block(df)

    dfq = df[df.repertoire.between(28, 52)].copy()
    print("\n\n" + "#" * 72)
    print("# PASS B: QUALITY-FILTERED, repertoire in [28,52] (n={})".format(len(dfq)))
    print("#   (drops incomplete scans and implausible >52 outliers)")
    print("#" * 72)
    run_block(dfq)
    return


def _unused_main():
    df = load()

    print("Ranges:")
    print(f"  repertoire (distinct anticodons): {df.repertoire.min()}-{df.repertoire.max()}"
          f"  (bounded; theoretical ceiling ~46)")
    print(f"  total tRNA genes:                 {df.total_genes.min()}-{df.total_genes.max()}"
          f"  (unbounded copy number)")
    print(f"  copies per anticodon:             {df.copies_per_ac.min():.1f}-{df.copies_per_ac.max():.1f}\n")

    print("=" * 72)
    print("TEST 1  Baseline (reproduces paper): R ~ log_size")
    print("=" * 72)
    line("R ~ log_size", smf.ols("R ~ log_size", df).fit())

    print("\n" + "=" * 72)
    print("TEST 2  DECISIVE: does size survive controlling for tRNA gene count?")
    print("        R ~ log_size + log_genes")
    print("=" * 72)
    m2 = smf.ols("R ~ log_size + log_genes", df).fit()
    line("  size effect | genes", m2, "log_size")
    line("  genes effect | size", m2, "log_genes")
    pr, pp = partial_spearman(df, "R", "log_size", "log_genes")
    print(f"  partial Spearman(R, size | genes) = {pr:+.3f}  p={pp:.3g}")
    print("  -> if size slope stays >0 and significant, diversity growth is NOT")
    print("     a sampling by-product of carrying more tRNA genes.")

    print("\n" + "=" * 72)
    print("TEST 3  How much does gene count alone explain? R ~ log_genes")
    print("=" * 72)
    line("R ~ log_genes", smf.ols("R ~ log_genes", df).fit(), "log_genes")

    print("\n" + "=" * 72)
    print("TEST 4  Is GENERIC copy redundancy what scales? copies/anticodon ~ log_size")
    print("        (if this is flat/weak while R rises, the signal is decoding")
    print("         CHANNELS, not gene-copy allometry)")
    print("=" * 72)
    line("copies_per_ac ~ log_size", smf.ols("copies_per_ac ~ log_size", df).fit())

    print("\n" + "=" * 72)
    print("TEST 5  Elasticities w.r.t. size: diversity vs gene count")
    print("        log_rep ~ log_size   vs   log_genes ~ log_size")
    print("=" * 72)
    md = smf.ols("log_rep ~ log_size", df).fit()
    mg = smf.ols("log_genes ~ log_size", df).fit()
    print(f"  d log(diversity)/d log(size) = {md.params['log_size']:+.3f}  (p={md.pvalues['log_size']:.3g})")
    print(f"  d log(gene count)/d log(size) = {mg.params['log_size']:+.3f}  (p={mg.pvalues['log_size']:.3g})")
    print("  -> diversity elasticity << gene-count elasticity means diversity is")
    print("     saturating: gene copies scale generically, channels barely do.")

    print("\n" + "=" * 72)
    print("TEST 6  Within-domain decisive test: R ~ log_size + log_genes")
    print("=" * 72)
    for dom, sub in df.groupby("domain"):
        if len(sub) >= 12 and sub["log_size"].std() > 0:
            mm = smf.ols("R ~ log_size + log_genes", sub).fit()
            pr_d, pp_d = partial_spearman(sub, "R", "log_size", "log_genes")
            print(f"  {dom:<10} n={len(sub):>3}  size|genes slope={mm.params['log_size']:+.3f} "
                  f"p={mm.pvalues['log_size']:.3g}   genes|size slope={mm.params['log_genes']:+.3f} "
                  f"p={mm.pvalues['log_genes']:.3g}   partial-Spearman(R,size|genes)={pr_d:+.3f} p={pp_d:.3g}")
        else:
            print(f"  {dom:<10} n={len(sub):>3}  (insufficient spread)")


if __name__ == "__main__":
    main()
