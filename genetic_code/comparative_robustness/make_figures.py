"""Figure 1 for the comparative paper.

Panel A: genomic GC content vs family-box channel diversity (box excess) in
         prokaryotes, by domain, with OLS fit lines -> the main result.
Panel B: inosine (A34) usage by domain -> the prokaryote/eukaryote dichotomy.

Writes figure1.pdf and figure1.png next to the manuscript.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from paper_stats import assemble

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "nee_convergence_paper", "manuscript")
COL = {"bacteria": "#2c7fb8", "archaea": "#d95f0e", "eukaryota": "#31a354"}


def main():
    df = assemble()
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(10, 4.2))

    # Panel A: GC vs box_excess (prokaryotes)
    for dom in ["bacteria", "archaea"]:
        g = df[(df["domain"] == dom)].dropna(subset=["gc_content", "box_excess"])
        x, y = g["gc_content"].values, g["box_excess"].values
        axA.scatter(x, y, s=14, alpha=0.6, color=COL[dom], label=None)
        b1, b0 = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 50)
        r, _ = stats.pearsonr(x, y)
        axA.plot(xs, b0 + b1 * xs, color=COL[dom], lw=2,
                 label=f"{dom} (r={r:+.2f}, n={len(g)})")
    axA.set_xlabel("Genomic GC content (%)")
    axA.set_ylabel("Family-box channel diversity (box excess)")
    axA.set_title("A  GC content tunes decoding diversity")
    axA.legend(frameon=False, fontsize=9, loc="upper left")
    axA.spines[["top", "right"]].set_visible(False)

    # Panel B: A34 (inosine) usage by domain
    order = ["bacteria", "eukaryota"]
    rng = np.random.default_rng(20260719)
    for i, dom in enumerate(order):
        g = df[df["domain"] == dom].dropna(subset=["adat_a34_fraction"])
        y = g["adat_a34_fraction"].values
        x = rng.normal(i, 0.07, size=len(y))
        axB.scatter(x, y, s=12, alpha=0.5, color=COL[dom])
        axB.hlines(y.mean(), i - 0.25, i + 0.25, color="black", lw=2, zorder=5)
    axB.set_xticks(range(len(order)))
    axB.set_xticklabels([d.capitalize() for d in order])
    axB.set_ylabel("Fraction of domain-relevant A34 substrates encoded")
    axB.set_title("B  A34 substrate repertoires differ by domain")
    axB.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    for ext in ["pdf", "png"]:
        path = os.path.join(OUT, f"figure1.{ext}")
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print("wrote", os.path.normpath(path))


if __name__ == "__main__":
    main()
