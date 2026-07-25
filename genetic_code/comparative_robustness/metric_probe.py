"""Stress-test the decoding-evenness -> growth signal before believing it.

Questions:
  [A] In bacteria, does evenness predict growth rate BEYOND genome size and rRNA
      operon number (the known translational-investment confounds)?
  [B] Is the archaeal sign-reversal real, or an artefact of a compressed evenness
      range / a few outliers?
  [C] What exactly is low evenness -- a few amplified tRNAs? Show the top genomes.
"""

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

from metric_evenness import per_genome
from growth_floor import load_repertoires
from nee_hypotheses import load_madin_rich


def main():
    df = per_genome()
    rep = load_repertoires()[["organism", "repertoire", "genome_size_bp"]]
    df = df.merge(rep, on="organism", how="left")
    mad = load_madin_rich()
    df = df.merge(mad, left_on="species", right_on="species_key", how="left")

    print("=" * 66)
    print("[A] Bacteria: evenness vs growth, controlling for size & rRNA")
    b = df[df["domain"] == "bacteria"].dropna(
        subset=["evenness", "doubling_h", "genome_size", "rRNA16S_genes"]).copy()
    b["log_dt"] = np.log10(b["doubling_h"])
    b["log_gs"] = np.log10(b["genome_size"])
    b["log_rrna"] = np.log10(b["rRNA16S_genes"])
    print(f"  n={len(b)}")
    m0 = smf.ols("log_dt ~ log_gs + log_rrna", data=b).fit()
    m1 = smf.ols("log_dt ~ log_gs + log_rrna + evenness", data=b).fit()
    print(f"  R2 size+rRNA only        = {m0.rsquared:.3f}")
    print(f"  R2 + evenness            = {m1.rsquared:.3f}  (Delta={m1.rsquared-m0.rsquared:+.3f})")
    print(f"  evenness beta={m1.params['evenness']:+.3f}  p={m1.pvalues['evenness']:.2e}")
    ry = smf.ols("log_dt ~ log_gs + log_rrna", data=b).fit().resid
    rx = smf.ols("evenness ~ log_gs + log_rrna", data=b).fit().resid
    rho, p = stats.spearmanr(ry, rx)
    print(f"  partial Spearman(evenness, log_dt | size,rRNA) = {rho:+.3f} p={p:.2e}")

    print("\n[B] Archaea: is the reversal robust?")
    a = df[df["domain"] == "archaea"].dropna(subset=["evenness", "doubling_h"]).copy()
    a["log_dt"] = np.log10(a["doubling_h"])
    print(f"  n={len(a)}  evenness mean={a['evenness'].mean():.3f} sd={a['evenness'].std():.3f} "
          f"range=[{a['evenness'].min():.3f},{a['evenness'].max():.3f}]")
    print(f"  bacteria evenness sd for comparison: "
          f"{df[df['domain']=='bacteria']['evenness'].std():.3f}")
    rp, pp = stats.pearsonr(a["evenness"], a["log_dt"])
    rs, ps = stats.spearmanr(a["evenness"], a["log_dt"])
    print(f"  Pearson r={rp:+.3f} p={pp:.2e} | Spearman rho={rs:+.3f} p={ps:.2e}")
    # winsorise / drop top-bottom 5% of evenness
    lo, hi = a["evenness"].quantile([0.05, 0.95])
    a2 = a[(a["evenness"] > lo) & (a["evenness"] < hi)]
    rs2, ps2 = stats.spearmanr(a2["evenness"], a2["log_dt"])
    print(f"  after trimming 5% tails (n={len(a2)}): Spearman rho={rs2:+.3f} p={ps2:.2e}")

    print("\n[C] What is low evenness? Most-concentrated genomes:")
    show = df.dropna(subset=["evenness"]).nsmallest(8, "evenness")
    for _, r in show.iterrows():
        print(f"  {r['organism'][:36]:36s} {r['domain'][:4]} "
              f"even={r['evenness']:.3f} eff={r['eff_anticodon']:.1f}/{r['n_anticodon']} "
              f"copies={r['total_copies']}")


if __name__ == "__main__":
    main()
