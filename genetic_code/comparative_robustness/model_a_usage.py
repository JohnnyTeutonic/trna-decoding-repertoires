"""
Model A -- within-block synonymous codon usage vs per-codon robustness.

Question: across organisms, after removing the known drivers of codon usage bias
(genome GC content, translational selection via tRNA abundance), do organisms
preferentially use the MORE error-robust codon within each synonymous family?
The per-codon robustness predictor is the silent-edge degree from metric.py --
the marginal contribution of that codon to the paper's functional.

Statistical model (first pass): a linear mixed-effects model

    RSCU ~ silent_degree_wobble + codon_gc3 + species_gc3 + tRNA_copy
           + (1 | species) + (variance component | amino_acid)

DV is relative synonymous codon usage (RSCU). `silent_degree_wobble` is constant
across organisms (the code is universal), so its fixed-effect coefficient asks
whether that universal robustness gradient predicts the cross-organism usage
*tilt* once GC and tRNA effects are absorbed.

NOTE (reviewer-critical, see README): species are phylogenetically
non-independent. The species random intercept is a first-pass control only; a
proper analysis needs PGLS / a phylogenetic mixed model with a species tree.
This is flagged as a TODO with a data hook in fetch_data.py.

Usage:
    python model_a_usage.py --demo                 # synthetic data, runs out of the box
    python model_a_usage.py --input usage.tsv      # real CoCoPUTs-style table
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
    print("Model A requires numpy, pandas, statsmodels: pip install -r requirements.txt")
    sys.exit(1)

import codes
from metric import silent_degree, silent_degree_by_position
from phylo import parse_newick, vcv_matrix, pgls

SYN_OF: Dict[str, List[str]] = {}
for _c, _aa in codes.STANDARD_CODE.items():
    SYN_OF.setdefault(_aa, []).append(_c)


def codon_predictors() -> "pd.DataFrame":
    """Per-codon, organism-independent predictors from the standard code."""
    rows = []
    for codon, aa in codes.STANDARD_CODE.items():
        if aa == "Stop":
            continue
        rows.append({
            "codon": codon,
            "amino_acid": aa,
            "block_size": len(SYN_OF[aa]),
            "silent_degree": silent_degree(codes.STANDARD_CODE, codon),
            "silent_degree_wobble": silent_degree_by_position(codes.STANDARD_CODE, codon, 2),
            "codon_gc3": 1.0 if codon[-1] in ("G", "C") else 0.0,
        })
    return pd.DataFrame(rows)


def compute_rscu(counts: "pd.DataFrame") -> "pd.DataFrame":
    """Add an RSCU column. `counts` needs columns: species, codon, count."""
    df = counts.copy()
    df["amino_acid"] = df["codon"].map(codes.STANDARD_CODE)
    df = df[df["amino_acid"] != "Stop"]
    # RSCU = count / mean(count over synonymous codons within species & amino acid)
    grp = df.groupby(["species", "amino_acid"])["count"].transform("mean")
    df["rscu"] = df["count"] / grp.replace(0, np.nan)
    return df


def species_gc3(counts: "pd.DataFrame") -> "pd.DataFrame":
    """Per-species third-position GC content (a neutral mutational-bias proxy)."""
    df = counts.copy()
    df["gc3"] = df["codon"].str[-1].isin(["G", "C"]).astype(float)
    out = (df.assign(gc=df["gc3"] * df["count"])
             .groupby("species")
             .apply(lambda g: g["gc"].sum() / g["count"].sum(), include_groups=False)
             .rename("species_gc3").reset_index())
    return out


def make_demo(n_species: int = 40, seed: int = 7):
    """Synthetic data where usage depends on robustness (signal) + GC + tRNA.

    Returns (counts_df, trna_df, newick_str). Lets us confirm the pipeline
    recovers a positive silent_degree effect after controlling for GC and tRNA,
    and that the PGLS path runs. NOT real data.
    """
    rng = np.random.default_rng(seed)
    preds = codon_predictors().set_index("codon")
    counts, trna = [], []
    for s in range(n_species):
        sp = f"sp{s:03d}"
        sp_gc_pref = rng.uniform(-1.0, 1.0)        # species GC bias (confound)
        for codon, p in preds.iterrows():
            # tRNA copy number: a separate translational-selection driver.
            trna_copy = int(rng.poisson(3 + 4 * p["codon_gc3"]) )
            trna.append({"species": sp, "codon": codon, "trna_copy": trna_copy})
            lin = (0.45 * p["silent_degree_wobble"]    # true robustness effect
                   + 1.3 * sp_gc_pref * p["codon_gc3"]   # GC confound
                   + 0.20 * np.log1p(trna_copy)          # translational selection
                   + rng.normal(0, 0.4))
            counts.append({"species": sp, "codon": codon,
                           "count": int(rng.poisson(50 * np.exp(lin)) + 1)})
    newick = _caterpillar_newick([f"sp{s:03d}" for s in range(n_species)], rng)
    return pd.DataFrame(counts), pd.DataFrame(trna), newick


def _caterpillar_newick(taxa: List[str], rng) -> str:
    """A simple ultrametric-ish random tree over `taxa` for the PGLS demo."""
    nodes = list(taxa)
    rng.shuffle(nodes)
    expr = nodes[0] + ":1.0"
    depth = 1.0
    for t in nodes[1:]:
        depth += 1.0
        expr = f"({expr},{t}:{depth:.1f}):1.0"
    return expr + ";"


def fit(df_counts: "pd.DataFrame",
        df_trna: "pd.DataFrame" = None,
        tree_newick: str = None) -> None:
    preds = codon_predictors()
    usage = compute_rscu(df_counts)
    sp_gc = species_gc3(df_counts)
    data = (usage.merge(preds.drop(columns=["amino_acid"]), on="codon")
                 .merge(sp_gc, on="species"))

    formula = "rscu ~ silent_degree_wobble + codon_gc3 + species_gc3"
    if df_trna is not None:
        t = df_trna.copy()
        t["trna_log"] = np.log1p(t["trna_copy"].astype(float))
        data = data.merge(t[["species", "codon", "trna_log"]], on=["species", "codon"], how="left")
        data["trna_log"] = data["trna_log"].fillna(0.0)
        formula += " + trna_log"

    data = data.dropna(subset=["rscu"])
    print(f"Rows: {len(data)}  Species: {data['species'].nunique()}  "
          f"Codons: {data['codon'].nunique()}  Formula: {formula}")

    # Mixed model: random intercept per species, variance component per amino acid.
    md = smf.mixedlm(formula, data, groups=data["species"],
                     vc_formula={"amino_acid": "0 + C(amino_acid)"})
    res = md.fit(method="lbfgs", maxiter=2000)
    print(res.summary())

    coef = res.params.get("silent_degree_wobble", float("nan"))
    pval = res.pvalues.get("silent_degree_wobble", float("nan"))
    print(f"\nKey result -> silent_degree_wobble: beta={coef:.4f}, p={pval:.3g}")
    if pval < 0.05 and coef > 0:
        verdict = ("positive & significant: organisms tilt usage toward the more\n"
                   "  error-robust synonymous codons (consistent with selection).")
    elif pval < 0.05 and coef < 0:
        verdict = ("NEGATIVE & significant: usage does NOT favour the more wobble-robust\n"
                   "  codons -- the within-block selection hypothesis is not supported.")
    else:
        verdict = "not significant: no detectable within-block robustness preference."
    print("  " + verdict)
    print("  CAVEAT: silent_degree_wobble is constant within a synonymous family for")
    print("  17/20 amino acids (see diagnostics), so this predictor barely varies")
    print("  within blocks -- interpret Model A with care (README caveat 5).")

    if tree_newick is not None:
        _pgls_species_level(data, tree_newick)


def _pgls_species_level(data: "pd.DataFrame", tree_newick: str) -> None:
    """Species-level phylogenetic test (independence-robust complement).

    Reduce to one scalar per species -- the within-species OLS slope of RSCU on
    the per-codon wobble silent-degree ("robustness tilt") -- then test whether
    the mean tilt is positive under PGLS (Brownian motion on the supplied tree).
    """
    tilts = {}
    for sp, g in data.groupby("species"):
        x = g["silent_degree_wobble"].to_numpy(dtype=float)
        y = g["rscu"].to_numpy(dtype=float)
        if np.ptp(x) == 0:
            continue
        slope = np.polyfit(x, y, 1)[0]
        tilts[sp] = slope

    tree = parse_newick(tree_newick)
    taxa = [sp for sp in tilts if sp in _tip_names(tree)]
    if len(taxa) < 3:
        print("\n[PGLS] Too few species overlap the tree; skipping.")
        return
    y = np.array([tilts[t] for t in taxa])
    X = np.ones((len(taxa), 1))
    C = vcv_matrix(tree, taxa)
    res = pgls(y, X, C)

    naive_mean = float(np.mean(y))
    print(f"\n=== PGLS (phylogeny-corrected) species-level test ===")
    print(f"  Species with a defined tilt on the tree: {len(taxa)}")
    print(f"  Naive mean tilt: {naive_mean:.4f}")
    print(f"  PGLS mean tilt:  beta={res['beta'][0]:.4f}, "
          f"SE={res['se'][0]:.4f}, t={res['t'][0]:.3f}, p={res['p'][0]:.3g} (dof={res['dof']})")
    b, p = float(res['beta'][0]), float(res['p'][0])
    if p < 0.05 and b > 0:
        print("  => positive after phylogenetic correction: tilt is not an artefact")
        print("     of shared ancestry.")
    elif p < 0.05 and b < 0:
        print("  => significantly NEGATIVE: no support for the robustness-tilt hypothesis.")
    else:
        print("  => not significant under PGLS: no phylogeny-robust within-block tilt.")


def _tip_names(tree) -> set:
    if not tree["children"]:
        return {tree["name"]}
    out = set()
    for ch in tree["children"]:
        out |= _tip_names(ch)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--demo", action="store_true", help="run on synthetic data")
    g.add_argument("--input", type=str, help="TSV with columns: species, codon, count")
    ap.add_argument("--trna", type=str, help="TSV: species, codon, trna_copy (from fetch_data.py --gtrnadb)")
    ap.add_argument("--tree", type=str, help="Newick file for the PGLS phylogenetic test")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    df_trna = None
    tree_newick = None
    if args.demo:
        print("=== MODEL A (synthetic demo -- NOT real data) ===")
        df, df_trna, tree_newick = make_demo(seed=args.seed)
    else:
        df = pd.read_csv(args.input, sep="\t")
        missing = {"species", "codon", "count"} - set(df.columns)
        if missing:
            sys.exit(f"Input missing columns: {missing}")
        if args.trna:
            df_trna = pd.read_csv(args.trna, sep="\t")
            if {"species", "codon", "trna_copy"} - set(df_trna.columns):
                sys.exit("--trna file needs columns: species, codon, trna_copy")
        if args.tree:
            with open(args.tree, "r", encoding="utf-8") as fh:
                tree_newick = fh.read()
    fit(df, df_trna=df_trna, tree_newick=tree_newick)


if __name__ == "__main__":
    main()
