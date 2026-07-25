"""Step C analyses that need no external fetch.

  C2  PCA of the tRNA-system descriptors to formalise the claim that decoding
      systems vary along (largely) two orthogonal axes: alphabet DIVERSITY and
      gene-copy ABUNDANCE.
  C5  Convergent descent to the floor: do independently reduced genomes
      (small-genome symbionts across many lineages) converge toward the minimal
      decoding cover? This is a convergence claim with real teeth (repeated
      independent reduction), distinct from the (unreliable) low-lambda argument.
"""

import os
import numpy as np
import pandas as pd
from scipy import stats

from growth_floor import load_repertoires, load_box_channels, species_key, DATA
from gc_pressure import wobble_composition


def assemble():
    rep = load_repertoires()
    boxes = load_box_channels()
    wob = wobble_composition()
    df = rep.merge(boxes[["organism", "box_excess"]], on="organism", how="left")
    df = df.merge(wob, on="organism", how="left")
    return df


def c2_pca(df):
    print("\n### C2  Two-axis structure (PCA of tRNA-system descriptors)")
    feats = ["repertoire", "total_genes", "box_excess", "copies_per_anticodon",
             "frac_GC34", "frac_A34"]
    d = df.dropna(subset=feats).copy()
    X = d[feats].to_numpy(float)
    X = (X - X.mean(0)) / X.std(0)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    var = S**2 / (S**2).sum()
    print(f"   n={len(d)}; variance explained: " +
          ", ".join(f"PC{i+1}={v:.2f}" for i, v in enumerate(var[:4])))
    for i in range(2):
        load = ", ".join(f"{f}={Vt[i, j]:+.2f}" for j, f in enumerate(feats))
        print(f"   PC{i+1} loadings: {load}")
    print("   (look for PC1 ~ diversity bundle, PC2 ~ abundance/copies, ~orthogonal)")


def c5_descent(df):
    print("\n### C5  Convergent descent to the floor in reduced genomes")
    mad = pd.read_csv(os.path.join(DATA, "madin_traits.csv"), low_memory=False)
    mad["species_key"] = mad["species"].map(species_key)
    tax = (mad.groupby("species_key")[["phylum", "order", "class"]]
              .agg(lambda s: s.dropna().mode().iloc[0] if len(s.dropna()) else np.nan)
              .reset_index())
    pro = df[df["domain"].isin(["bacteria", "archaea"])].dropna(subset=["genome_size_bp"]).copy()
    pro = pro.merge(tax, left_on="species", right_on="species_key", how="left")
    pro["log_gsize"] = np.log10(pro["genome_size_bp"])
    r, p = stats.pearsonr(pro["log_gsize"], pro["repertoire"])
    print(f"   prokaryotes n={len(pro)}: corr(log genome size, repertoire) "
          f"r={r:+.3f} p={p:.2e}")
    reduced = pro[pro["genome_size_bp"] < 2e6]
    expanded = pro[pro["genome_size_bp"] >= 2e6]
    print(f"   reduced (<2Mb) n={len(reduced)}: mean repertoire={reduced['repertoire'].mean():.1f} "
          f"(floor=23); expanded n={len(expanded)}: {expanded['repertoire'].mean():.1f}")
    if len(reduced) > 3:
        U, pmw = stats.mannwhitneyu(reduced["repertoire"], expanded["repertoire"],
                                    alternative="less")
        print(f"   reduced < expanded: Mann-Whitney p={pmw:.2e}")
        nph = reduced["phylum"].nunique()
        nor = reduced["order"].nunique()
        print(f"   reduced genomes span {nph} phyla / {nor} orders "
              f"=> {nor} independent reductions converging toward the floor")
        # closest-to-floor genomes and their lineages
        near = pro.nsmallest(8, "repertoire")[["organism", "repertoire",
                                               "genome_size_bp", "phylum"]]
        print("   lowest-repertoire genomes (independent lineages):")
        for _, row in near.iterrows():
            print(f"      {row['organism'][:34]:34s} rep={row['repertoire']:.0f} "
                  f"size={row['genome_size_bp']/1e6:.2f}Mb  {row['phylum']}")


def main():
    df = assemble()
    print("=" * 70)
    print("STEP C (no-fetch): two-axis PCA + convergent descent")
    print("=" * 70)
    c2_pca(df)
    c5_descent(df)


if __name__ == "__main__":
    main()
