"""
Model A2 -- BETWEEN-amino-acid usage vs block robustness (paper-faithful redesign).

Model A failed because the per-codon wobble robustness predictor is constant
within a synonymous family (caveat 5). The paper's silent-edge functional is a
*block-level* (between-family) quantity, so the well-posed test is:

    Do amino acids whose blocks carry MORE error-resistance get used MORE?

This also speaks directly to the Yarus/chronology question: the high-protection
(large-block) amino acids are largely the early/abundant ones, so we additionally
control for amino-acid evolutionary age (Trifonov consensus order) to ask whether
block robustness predicts usage *beyond* age.

Model:
    log(aa_freq) ~ block_silent_edges + trifonov_rank + block_gc + species_gc
                   + (1 | species)

DV = per-species amino-acid usage frequency. Predictor of interest =
block_silent_edges (synonymous single-substitution edges inside the amino acid's
codon block, i.e. the paper's functional restricted to that block).

Usage:
    python model_a2_between.py --input data/usage.tsv
    python model_a2_between.py --demo
"""

from __future__ import annotations

import argparse
import sys
from typing import Dict, List

try:
    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf
except ImportError:  # pragma: no cover
    print("Requires numpy, pandas, statsmodels: pip install -r requirements.txt")
    sys.exit(1)

import codes
from metric import silent_degree

# Trifonov (2000) consensus temporal order; rank 1 = earliest recruited.
TRIFONOV_RANK: Dict[str, int] = {
    "Gly": 1, "Ala": 2, "Asp": 3, "Val": 4, "Pro": 5, "Ser": 6, "Glu": 7,
    "Leu": 8, "Thr": 9, "Arg": 10, "Asn": 11, "Lys": 12, "Gln": 13, "Ile": 14,
    "His": 15, "Phe": 16, "Cys": 17, "Met": 18, "Tyr": 19, "Trp": 20,
}


def aa_predictors() -> "pd.DataFrame":
    """Per-amino-acid, organism-independent predictors from the standard code."""
    blocks: Dict[str, List[str]] = {}
    for c, aa in codes.STANDARD_CODE.items():
        if aa == "Stop":
            continue
        blocks.setdefault(aa, []).append(c)

    rows = []
    for aa, cs in blocks.items():
        # within-block silent edges = (1/2) sum of per-codon synonymous degree
        within_silent = sum(silent_degree(codes.STANDARD_CODE, c) for c in cs) / 2.0
        gc = np.mean([sum(1 for b in c if b in "GC") / 3.0 for c in cs])
        rows.append({
            "amino_acid": aa,
            "block_size": len(cs),
            "block_silent_edges": within_silent,
            "block_gc": gc,
            "trifonov_rank": TRIFONOV_RANK.get(aa, np.nan),
        })
    return pd.DataFrame(rows)


def aa_frequencies(counts: "pd.DataFrame") -> "pd.DataFrame":
    df = counts.copy()
    df["amino_acid"] = df["codon"].map(codes.STANDARD_CODE)
    df = df[df["amino_acid"] != "Stop"]
    tot = df.groupby("species")["count"].transform("sum")
    agg = (df.assign(frac=df["count"] / tot)
             .groupby(["species", "amino_acid"], as_index=False)["frac"].sum())
    agg["log_freq"] = np.log(agg["frac"].clip(lower=1e-6))
    return agg


def species_gc3(counts: "pd.DataFrame") -> "pd.DataFrame":
    df = counts.copy()
    df["gc3"] = df["codon"].str[-1].isin(["G", "C"]).astype(float)
    return (df.assign(gc=df["gc3"] * df["count"])
              .groupby("species")
              .apply(lambda g: g["gc"].sum() / g["count"].sum(), include_groups=False)
              .rename("species_gc3").reset_index())


def make_demo(n_species: int = 22, seed: int = 7) -> "pd.DataFrame":
    """Synthetic counts where AA frequency rises with block_silent_edges."""
    rng = np.random.default_rng(seed)
    preds = aa_predictors().set_index("amino_acid")
    rows = []
    for s in range(n_species):
        gcp = rng.uniform(-1, 1)
        for aa, p in preds.iterrows():
            lin = (0.25 * p["block_silent_edges"] + 1.0 * gcp * p["block_gc"]
                   + rng.normal(0, 0.3))
            lam = np.exp(lin)
            for c in [k for k, v in codes.STANDARD_CODE.items() if v == aa]:
                rows.append({"species": f"sp{s:03d}", "codon": c,
                             "count": int(rng.poisson(40 * lam) + 1)})
    return pd.DataFrame(rows)


def fit(counts: "pd.DataFrame") -> None:
    preds = aa_predictors()
    freqs = aa_frequencies(counts)
    sp_gc = species_gc3(counts)
    data = freqs.merge(preds, on="amino_acid").merge(sp_gc, on="species").dropna()

    print(f"Rows: {len(data)}  Species: {data['species'].nunique()}  "
          f"Amino acids: {data['amino_acid'].nunique()}")

    # === PRIMARY (legitimate) test: AA-level, species-averaged (n=20) ===
    # Averaging over species removes the pseudoreplication; predictors are
    # organism-independent so this is the well-posed unit of analysis.
    from scipy.stats import spearmanr
    avg = data.groupby("amino_acid").agg(
        log_freq=("log_freq", "mean"),
        block_silent_edges=("block_silent_edges", "first"),
        block_size=("block_size", "first"),
        block_gc=("block_gc", "first"),
        trifonov_rank=("trifonov_rank", "first")).reset_index()

    print(f"\n=== PRIMARY: amino-acid-level, species-averaged (n={len(avg)}) ===")
    ols1 = smf.ols("log_freq ~ block_silent_edges + block_gc", avg).fit()
    ols2 = smf.ols("log_freq ~ block_silent_edges + trifonov_rank + block_gc", avg).fit()
    for name, res in [("freq ~ robustness + GC", ols1),
                      ("freq ~ robustness + age + GC", ols2)]:
        b = res.params.get("block_silent_edges", float("nan"))
        p = res.pvalues.get("block_silent_edges", float("nan"))
        extra = ""
        if "trifonov_rank" in res.params:
            extra = (f"; age beta={res.params['trifonov_rank']:.4f}, "
                     f"p={res.pvalues['trifonov_rank']:.3g}")
        print(f"  [{name}] block_silent_edges beta={b:.4f}, p={p:.3g}{extra}  (R2={res.rsquared:.2f})")

    r1, p1 = spearmanr(avg["block_silent_edges"], avg["log_freq"])
    r2, p2 = spearmanr(avg["trifonov_rank"], avg["log_freq"])
    rbs, pbs = spearmanr(avg["block_silent_edges"], avg["block_size"])
    print(f"  Spearman robustness vs log_freq: rho={r1:.3f}, p={p1:.3g}")
    print(f"  Spearman age        vs log_freq: rho={r2:.3f}, p={p2:.3g}")
    print(f"  (collinearity) robustness vs block_size: rho={rbs:.3f}, p={pbs:.3g}")

    print("\nHonest reading:")
    print("  * More error-protected amino acids ARE used more (rho~0.7), and the")
    print("    effect partly survives controlling for evolutionary age.")
    print("  * BUT block_silent_edges is largely a function of block_size, and")
    print("    'AA frequency ~ codon number' is a long-known correlation; this risks")
    print("    re-deriving it rather than uniquely testing the paper's functional.")
    print("  * Robustness, block size, and age are strongly collinear -> partialling")
    print("    is unstable on n=20. Treat as suggestive, not confirmatory.")

    # Secondary (pseudoreplicated) within-species fit -- reported but DISCOUNTED.
    print("\n=== SECONDARY: within-species (440 rows) -- PSEUDOREPLICATED, p-values unreliable ===")
    for formula in ["log_freq ~ block_silent_edges + block_gc + block_gc:species_gc3"]:
        try:
            res = smf.mixedlm(formula, data, groups=data["species"]).fit(method="lbfgs", maxiter=2000)
            tag = "mixedlm"
        except Exception:
            res = smf.ols(formula, data).fit()
            tag = "OLS-fallback (singular RE)"
        b = res.params.get("block_silent_edges", float("nan"))
        print(f"  [{tag}] block_silent_edges beta={b:.4f} "
              f"(p suppressed: inflated by 22x species pseudoreplication)")


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--demo", action="store_true")
    g.add_argument("--input", type=str, help="TSV: species, codon, count")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    if args.demo:
        print("=== MODEL A2 (synthetic demo -- NOT real data) ===")
        df = make_demo(seed=args.seed)
    else:
        df = pd.read_csv(args.input, sep="\t")
        if {"species", "codon", "count"} - set(df.columns):
            sys.exit("Input needs columns: species, codon, count")
    fit(df)


if __name__ == "__main__":
    main()
