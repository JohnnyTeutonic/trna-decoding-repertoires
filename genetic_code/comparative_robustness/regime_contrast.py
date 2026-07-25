"""
UPLIFT #1 -- Regime contrast: do superwobble-regime genomes sit closer to the
minimal decoding cover than modified-wobble genomes?

The genome-SIZE regression (scale_confound.py) washed out because anticodon
diversity growth is dominated by tRNA gene-copy allometry, not channel splitting.
But size is the WRONG axis. The theorem's corollary is about the DECODING REGIME:
reduced / organelle-like genomes are documented to translate with minimal tRNA
sets via unmodified-U34 SUPERWOBBLE (Rogalski-Karcher-Bock 2008), whereas large
cytoplasmic systems decode through MODIFIED wobble with expanded repertoires.

So we test the prediction as a TWO-REGIME CONTRAST, not a continuous slope:

    reduced regime  : genome < 2 Mb  (superwobble-reliant, reduced/symbiont)
    standard regime : genome >= 2 Mb (modified-wobble, expanded)

within each prokaryotic domain (where reduced genomes exist), comparing:

    repertoire           distinct anticodons (decoding channels)
    excess = rep - 23    channels above the superwobble minimal cover
    split_boxes          family boxes carrying >1 distinct anticodon
                         (the bounded, copy-number-orthogonal channel-splitting
                          observable; from the anticodon-identity cache)

Prediction: reduced-regime genomes have SMALLER repertoire / excess / split_boxes
-- they sit closer to the minimal superwobble cover. Mann-Whitney one-sided.

We also print the CODE-LEVEL organelle anchor: the minimal superwobble decoding
number D_sw of the mitochondrial variant codes, which cluster at ~22-23 (the
documented animal-mito tRNA minimum) -- the regime endpoint the theorem predicts.

Usage:  python regime_contrast.py
"""

from __future__ import annotations

import os
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

import codes
from wobble_decoding import decoding_set_size
from scale_boxes import FAMILY_BOXES

SIZE_TSV = os.path.join("data", "trna_scale.tsv")
AC_TSV = os.path.join("data", "trna_scale_anticodons.tsv")
MIN_SUPER = 23
REDUCED_BP = 2_000_000


def load_repertoire() -> pd.DataFrame:
    df = pd.read_csv(SIZE_TSV, sep="\t")
    df["genome_size_bp"] = pd.to_numeric(df["genome_size_bp"], errors="coerce")
    df = df[(df["genome_size_bp"] > 0) & (df["repertoire"] > 0)].copy()
    df["excess"] = df["repertoire"] - MIN_SUPER
    df["regime"] = np.where(df["genome_size_bp"] < REDUCED_BP, "reduced", "standard")
    return df


def load_split_boxes() -> pd.DataFrame:
    if not os.path.exists(AC_TSV):
        return pd.DataFrame(columns=["organism", "split_boxes"])
    ac = pd.read_csv(AC_TSV, sep="\t")
    ac["is_box"] = ac["prefix"].isin(FAMILY_BOXES)
    rows = []
    for org, g in ac.groupby("organism"):
        box = g[g["is_box"]]
        per_box = box.groupby("prefix")["anticodon"].nunique()
        per_box = per_box.reindex(FAMILY_BOXES.keys(), fill_value=0)
        rows.append(dict(organism=org,
                         split_boxes=int((per_box >= 2).sum()),
                         box_channels=int(per_box.sum())))
    return pd.DataFrame(rows)


def contrast(df: pd.DataFrame, col: str, label: str) -> None:
    print(f"\n{label}  ({col})")
    print(f"  {'domain':<10}{'n_red':>6}{'n_std':>6}{'mean_red':>10}"
          f"{'mean_std':>10}{'MWU p(1s)':>12}")
    for dom, sub in df.groupby("domain"):
        red = sub[sub.regime == "reduced"][col].dropna()
        std = sub[sub.regime == "standard"][col].dropna()
        if len(red) >= 5 and len(std) >= 5:
            # one-sided: reduced < standard
            u, p = stats.mannwhitneyu(red, std, alternative="less")
            print(f"  {dom:<10}{len(red):>6}{len(std):>6}{red.mean():>10.2f}"
                  f"{std.mean():>10.2f}{p:>12.3g}")
        else:
            print(f"  {dom:<10}{len(red):>6}{len(std):>6}  (insufficient n)")


def main() -> None:
    print("=" * 76)
    print("UPLIFT #1  Regime contrast: superwobble-reduced vs modified-wobble")
    print("=" * 76)

    # Code-level organelle anchor (computable now, no external data)
    print("CODE-LEVEL ANCHOR -- minimal superwobble decoding number D_sw:")
    print(f"  standard code           D_sw = {decoding_set_size(codes.STANDARD_CODE,'superwobble')}")
    for tid in (2, 5, 9, 13, 21):
        name, code = codes.all_variant_codes()[tid]
        print(f"  {name[:34]:<34} D_sw = {decoding_set_size(code,'superwobble')}")
    print("  (mitochondrial codes cluster at the ~22-23 floor: the reduced/super-")
    print("   wobble regime endpoint the corollary predicts.)\n")

    df = load_repertoire()
    boxes = load_split_boxes()
    print(f"Genomes with repertoire+size: {len(df)}  "
          f"(reduced <{REDUCED_BP/1e6:.0f}Mb: {int((df.regime=='reduced').sum())})")
    print("Regime sizes by domain:")
    print(df.groupby(["domain", "regime"]).size().unstack(fill_value=0))

    contrast(df, "repertoire", "TEST 1  decoding channels")
    contrast(df, "excess", "TEST 2  channels above superwobble minimum (rep-23)")

    if not boxes.empty:
        merged = df.merge(boxes, on="organism", how="inner")
        print(f"\n[anticodon-identity cache merged: {len(merged)} genomes]")
        contrast(merged, "split_boxes", "TEST 3  family-box splitting (decisive)")
        contrast(merged, "box_channels", "TEST 4  total channels inside family boxes")

    print("\nInterpretation:")
    print("  Significant 'reduced < standard' (small p, one-sided) means reduced/")
    print("  superwobble-regime genomes decode closer to the minimal cover and split")
    print("  fewer family boxes -- the corollary's regime prediction, tested as a")
    print("  contrast rather than a gene-copy-confounded continuous slope.")


if __name__ == "__main__":
    main()
