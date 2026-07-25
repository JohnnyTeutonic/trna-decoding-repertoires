r"""
Direct test of the eukaryote GC->decoding-diversity relationship, closing the tRNA
paper's stated gap. The prokaryote result is GC -> family-box channel diversity
r=+0.80 (bacteria). The paper argued the mechanism is prokaryote-specific (inosine
wobble decouples eukaryotic decoding from GC) but could only show it via the ABSENCE
of a wobble-composition coupling, lacking eukaryote genomic GC. With per-genome
eukaryote GC now fetched (data/euk_gc.tsv) we test GC->box_excess directly.

Run:  python euk_gc_test.py
"""

from __future__ import annotations

import os
import pandas as pd
from scipy import stats

from growth_floor import load_repertoires, load_box_channels, DATA
from gc_pressure import wobble_composition


def main():
    gc = pd.read_csv(os.path.join(DATA, "euk_gc.tsv"), sep="\t")
    gc = gc.dropna(subset=["gc_content"])
    rep = load_repertoires()
    boxes = load_box_channels()
    wob = wobble_composition()

    euk = rep[rep["domain"] == "eukaryota"].copy()
    euk = euk.merge(boxes[["organism", "box_excess"]], on="organism", how="left")
    euk = euk.merge(wob, on="organism", how="left")
    euk = euk.merge(gc[["organism", "gc_content"]], on="organism", how="left")
    d = euk.dropna(subset=["gc_content", "box_excess"])

    print("=" * 70)
    print("EUKARYOTE GC -> decoding-diversity (direct test; closes paper gap)")
    print("=" * 70)
    print(f"eukaryote genomes with GC and box_excess: {len(d)}")
    print(f"  GC range {d['gc_content'].min():.2f}-{d['gc_content'].max():.2f} "
          f"(mean {d['gc_content'].mean():.2f})")

    def corr(label, x, y):
        r, p = stats.pearsonr(x, y)
        rho, ps = stats.spearmanr(x, y)
        print(f"  {label:32s} n={len(x):3d}  Pearson r={r:+.3f} p={p:.2e} | "
              f"Spearman={rho:+.3f} p={ps:.2e}")

    corr("GC -> box_excess", d["gc_content"], d["box_excess"])
    corr("GC -> repertoire", d["gc_content"], d["repertoire"])
    dd = d.dropna(subset=["frac_GC34"])
    if len(dd) >= 8:
        corr("GC -> frac_GC34 (wobble)", dd["gc_content"], dd["frac_GC34"])
        corr("frac_GC34 -> box_excess", dd["frac_GC34"], dd["box_excess"])

    print("\nContrast (from the paper): in PROKARYOTES GC->box_excess r=+0.80")
    print("(bacteria). A near-zero eukaryote GC->box_excess coefficient confirms the")
    print("GC->superwobble mechanism is prokaryote-specific by DIRECT test, not only")
    print("by the absence of a wobble-composition coupling.")


if __name__ == "__main__":
    main()
