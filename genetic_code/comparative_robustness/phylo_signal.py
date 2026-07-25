"""De-risk the phylogenetic-signal claims.

The molecular tree (scale_tree_molecular.nwk) has many zero-length branches, which
makes the Pagel-lambda likelihood/log-determinant numerically unstable (LRT p=nan).
We therefore estimate phylogenetic signal on the NCBI topology (scale_tree.nwk)
with Grafen (1989) branch lengths -- an ultrametric tree whose VCV reflects nested
clade structure and is well-conditioned.

Questions:
  - How much phylogenetic signal does decoding diversity (box_excess) carry?
  - Is the eukaryotic inosine switch (frac_A34) a single deep origin (high lambda,
    inherited synapomorphy) or convergent (low lambda)?
  - Does the GC->diversity slope survive PGLS on the clean tree, and what signal
    remains in the residuals?
"""

import os
import numpy as np
import pandas as pd

import phylo
from growth_floor import load_repertoires, load_box_channels, DATA
from gc_pressure import wobble_composition, taxid_map
from nee_hypotheses import load_madin_rich


def build_on_tree(traits):
    rep = load_repertoires()
    boxes = load_box_channels()
    wob = wobble_composition()
    df = rep.merge(boxes[["organism", "box_excess"]], on="organism", how="left")
    df = df.merge(wob, on="organism", how="left")
    mad = load_madin_rich()
    df = df.merge(mad[["species_key", "gc_content"]], left_on="species",
                  right_on="species_key", how="left")
    tmap = taxid_map()
    tree = phylo.parse_newick(open(os.path.join(DATA, "scale_tree.nwk")).read())
    phylo.assign_grafen_lengths(tree)
    tips = set(phylo._tip_depths(tree).keys())
    df["tip"] = df["organism"].map(lambda o: f"t{tmap.get(o)}")
    df = df[df["tip"].isin(tips)].drop_duplicates("tip")
    return df, tree


def signal(tree, df, trait):
    d = df.dropna(subset=[trait])
    taxa = d["tip"].tolist()
    C = phylo.vcv_matrix(tree, taxa)
    y = d[trait].to_numpy(float)
    X = np.ones((len(taxa), 1))
    res = phylo.pgls_lambda(y, X, C)
    return len(taxa), res["lambda"], res["lrt_p"]


def main():
    df, tree = build_on_tree(["box_excess", "frac_A34", "gc_content"])
    print("=" * 70)
    print("PHYLOGENETIC SIGNAL on Grafen-transformed NCBI topology")
    print("=" * 70)
    print(f"genomes on tree: {len(df)}  by domain: {df['domain'].value_counts().to_dict()}")

    for trait in ["box_excess", "repertoire", "frac_A34", "frac_GC34", "frac_U34"]:
        n, lam, p = signal(tree, df, trait)
        print(f"   lambda({trait:11s}) = {lam:.2f}   (n={n}, LRT vs 0: p={p:.2e})")

    print("\nPGLS box_excess ~ GC on clean tree (prokaryotes, where GC is defined):")
    pro = df[df["domain"].isin(["bacteria", "archaea"])].dropna(
        subset=["box_excess", "gc_content"])
    taxa = pro["tip"].tolist()
    C = phylo.vcv_matrix(tree, taxa)
    y = pro["box_excess"].to_numpy(float)
    X = np.column_stack([np.ones(len(taxa)), pro["gc_content"].to_numpy(float)])
    res = phylo.pgls(y, X, C)
    print(f"   n={len(taxa)}  GC slope={res['beta'][1]:+.3f}  p={res['p'][1]:.2e}")
    # residual signal after GC
    resid = y - X @ res["beta"]
    rr = phylo.pgls_lambda(resid, np.ones((len(taxa), 1)), C)
    print(f"   residual lambda after GC = {rr['lambda']:.2f}")

    print("\nInterpretation guide:")
    print("  frac_A34 high lambda  => inosine switch is an inherited eukaryotic")
    print("                           synapomorphy (single deep origin), not convergent.")
    print("  box_excess modest lambda + significant GC slope => diversity is")
    print("                           ecologically/compositionally tuned, not just inherited.")


if __name__ == "__main__":
    main()
