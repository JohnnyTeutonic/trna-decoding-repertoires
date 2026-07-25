"""Gating analysis for the NEE moonshot.

Question: is the distance a genome's realised tRNA repertoire sits ABOVE the
combinatorial decoding floor (D_sw^min = 23 anticodons) predicted by a continuous
ecological/growth currency -- and does that currency dissolve the categorical
"domain" effect that the current convergence draft leans on?

Hypothesis (from the dual-optimality regime corollary): lineages under strong
selection for translational economy / fast growth decode closer to the floor.
If so, maximal growth rate (proxied by Madin et al. doubling time) should predict
channels-above-floor ACROSS bacteria and archaea, on top of -- and partly instead
of -- domain identity.

Data already on disk:
  data/trna_scale.tsv            organism, domain, repertoire, total_genes, genome_size_bp
  data/madin_traits.csv          Madin et al. 2020 prokaryote trait synthesis

Growth source covers bacteria+archaea only; eukaryotes are handled separately.
"""

import os
import re
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
DSW_MIN = 23  # standard-code superwobble decoding floor (distinct anticodons)


def species_key(name: str) -> str:
    """Reduce an organism string to a 'genus species' key for joining."""
    toks = re.sub(r"[^a-z0-9 ]", " ", str(name).lower()).split()
    return " ".join(toks[:2]) if len(toks) >= 2 else (toks[0] if toks else "")


def load_repertoires(min_repertoire: int = 20) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(DATA, "trna_scale.tsv"), sep="\t")
    df["repertoire"] = pd.to_numeric(df["repertoire"], errors="coerce")
    df["total_genes"] = pd.to_numeric(df["total_genes"], errors="coerce")
    df["genome_size_bp"] = pd.to_numeric(df["genome_size_bp"], errors="coerce")
    df = df.dropna(subset=["repertoire"])
    # Require at least one distinct anticodon identity per canonical amino acid.
    df = df[df["repertoire"] >= min_repertoire].copy()
    df["channels_above"] = df["repertoire"] - DSW_MIN
    df["copies_per_anticodon"] = df["total_genes"] / df["repertoire"]
    df["species"] = df["organism"].map(species_key)
    return df


# The eight standard-code four-codon family boxes, keyed by codon prefix (T=U).
FAMILY_BOX_PREFIXES = {"CT", "GT", "TC", "CC", "AC", "GC", "CG", "GG"}


def load_box_channels() -> pd.DataFrame:
    """Per-genome family-box channel count: distinct anticodons decoding the
    eight four-codon family boxes. Superwobble minimum is 1 per box (=8); the
    excess is a bounded, gene-copy-orthogonal economy signal (counts distinct
    channels, not gene copies)."""
    a = pd.read_csv(os.path.join(DATA, "trna_scale_anticodons.tsv"), sep="\t")
    a = a[a["prefix"].isin(FAMILY_BOX_PREFIXES)].copy()
    chan = (a.groupby(["organism", "prefix"])["anticodon"].nunique()
              .groupby("organism").sum().reset_index(name="box_channels"))
    chan["box_excess"] = chan["box_channels"] - len(FAMILY_BOX_PREFIXES)
    chan["species"] = chan["organism"].map(species_key)
    return chan


def load_growth() -> pd.DataFrame:
    m = pd.read_csv(os.path.join(DATA, "madin_traits.csv"), low_memory=False)
    m["species_key"] = m["species"].map(species_key)
    for col in ["doubling_h", "growth_tmp", "genome_size", "coding_genes"]:
        m[col] = pd.to_numeric(m[col], errors="coerce")
    # Collapse to species level: median trait over all strain records.
    agg = (m.groupby("species_key")
             .agg(doubling_h=("doubling_h", "median"),
                  growth_tmp=("growth_tmp", "median"))
             .reset_index())
    return agg


def report_corr(label, x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 8:
        print(f"  {label:38s} n={len(x):3d}  (too few)")
        return
    r, p = stats.pearsonr(x, y)
    rho, ps = stats.spearmanr(x, y)
    print(f"  {label:38s} n={len(x):3d}  Pearson r={r:+.3f} p={p:.2e} | "
          f"Spearman rho={rho:+.3f} p={ps:.2e}")


def main():
    rep = load_repertoires()
    growth = load_growth()

    boxes = load_box_channels()

    pro = rep[rep["domain"].isin(["bacteria", "archaea"])].copy()
    pro = pro.merge(boxes[["organism", "box_channels", "box_excess"]],
                    on="organism", how="left")
    merged = pro.merge(growth, left_on="species", right_on="species_key", how="left")
    have_dt = merged.dropna(subset=["doubling_h"]).copy()
    have_dt["log_doubling"] = np.log10(have_dt["doubling_h"])

    print("=" * 74)
    print("GATING ANALYSIS: growth rate vs distance above the decoding floor")
    print("=" * 74)
    print(f"Prokaryote genomes with a repertoire: {len(pro)}")
    print(f"  matched to Madin doubling time:     {len(have_dt)} "
          f"({len(have_dt)/len(pro)*100:.0f}%)")
    by_dom = have_dt.groupby("domain").size().to_dict()
    print(f"  by domain: {by_dom}")
    print()

    print("Channels above floor (repertoire - 23) by domain, matched subset:")
    for dom, g in have_dt.groupby("domain"):
        print(f"  {dom:9s} n={len(g):3d}  mean channels={g['channels_above'].mean():.2f}  "
              f"median doubling_h={g['doubling_h'].median():.2f}")
    print()

    print("[1] Does growth rate predict distance above the floor?")
    print("    (positive r: slower growth -> more channels above the floor)")
    report_corr("pooled bacteria+archaea: chan~log(dt)",
                have_dt["log_doubling"].values, have_dt["channels_above"].values)
    for dom, g in have_dt.groupby("domain"):
        report_corr(f"{dom}: chan~log(dt)",
                    g["log_doubling"].values, g["channels_above"].values)
    print()

    print("[2] Is the relationship the SAME across domains, and does growth")
    print("    rate dissolve the categorical domain effect?")
    # Nested model comparison.
    m_dom = smf.ols("channels_above ~ C(domain)", data=have_dt).fit()
    m_dt = smf.ols("channels_above ~ log_doubling", data=have_dt).fit()
    m_both = smf.ols("channels_above ~ log_doubling + C(domain)", data=have_dt).fit()
    print(f"    domain only          : R2={m_dom.rsquared:.3f}")
    print(f"    log(doubling) only   : R2={m_dt.rsquared:.3f}")
    print(f"    log(doubling)+domain : R2={m_both.rsquared:.3f}")
    # How much of the domain-only R2 does growth rate alone recover?
    print(f"    domain coef p-values when growth is included:")
    for name, p in m_both.pvalues.items():
        if "domain" in name:
            print(f"      {name:28s} p={p:.3f}")
    print(f"    log(doubling) p in joint model: {m_both.pvalues.get('log_doubling', float('nan')):.2e}")
    print()

    print("[3] Control for the known gene-copy allometry confound:")
    hc = have_dt.dropna(subset=["copies_per_anticodon"]).copy()
    m_ctrl = smf.ols("channels_above ~ log_doubling + copies_per_anticodon",
                     data=hc).fit()
    print(f"    chan ~ log(dt) + copies/anticodon : R2={m_ctrl.rsquared:.3f}")
    print(f"      log(doubling) coef={m_ctrl.params.get('log_doubling', float('nan')):+.2f} "
          f"p={m_ctrl.pvalues.get('log_doubling', float('nan')):.2e}")
    print()

    print("[4] Secondary ecological axis (growth temperature):")
    report_corr("pooled: channels ~ growth_tmp",
                have_dt["growth_tmp"].values, have_dt["channels_above"].values)
    print()

    print("[5] FAIR TEST: growth rate vs the copy-orthogonal economy signal")
    print("    (family-box excess channels = distinct anticodons in the 8 four-")
    print("     codon boxes minus the superwobble minimum of 8)")
    hb = have_dt.dropna(subset=["box_excess"]).copy()
    report_corr("pooled: box_excess ~ log(dt)",
                hb["log_doubling"].values, hb["box_excess"].values)
    for dom, g in hb.groupby("domain"):
        report_corr(f"{dom}: box_excess ~ log(dt)",
                    g["log_doubling"].values, g["box_excess"].values)
    mb_dom = smf.ols("box_excess ~ C(domain)", data=hb).fit()
    mb_dt = smf.ols("box_excess ~ log_doubling", data=hb).fit()
    mb_both = smf.ols("box_excess ~ log_doubling + C(domain)", data=hb).fit()
    print(f"    domain only          : R2={mb_dom.rsquared:.3f}")
    print(f"    log(doubling) only   : R2={mb_dt.rsquared:.3f}")
    print(f"    log(doubling)+domain : R2={mb_both.rsquared:.3f}")
    print(f"    log(doubling) p in joint model: "
          f"{mb_both.pvalues.get('log_doubling', float('nan')):.2e}")
    print()

    print("VERDICT GUIDE:")
    print("  NEE-viable if [1] pooled is significant with consistent sign across")
    print("  domains AND [2] shows log(doubling) stays significant with domain")
    print("  added while the domain effect shrinks -- i.e. one continuous currency,")
    print("  not two categories. If growth rate is null, fold back to a specialist")
    print("  paper.")


if __name__ == "__main__":
    main()
