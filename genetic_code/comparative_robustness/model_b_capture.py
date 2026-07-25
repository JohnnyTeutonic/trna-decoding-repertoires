"""
GATE TEST (#2): does error-resistance predict codon reassignment BEYOND codon
capture (usage)?

Codon-capture theory says a codon is reassigned when it becomes rare, so loss is
tolerated. Our hypothesis adds: codons whose reassignment is LEAST damaging to
the silent-edge functional are preferentially reassigned. If the robustness
predictor survives controlling for usage (and codon-intrinsic structure), the
result is not "just codon capture" and the high-tier framing is viable.

Design (codon-level case-control over all 64 codons; the never-reassigned codons
are the controls):
  outcome  : reassigned in >=1 independent lineage origin (binary), and
             n_origins (count)
  predictors:
    best_dS    -- the LEAST damaging achievable reassignment of this codon
                  (max over target signals of delta_S); higher = more tolerable
    realised_dS-- mean delta_S of this codon's realised reassignments (NaN if none)
    usage      -- mean relative codon frequency across pilot genomes (capture proxy;
                  NUCLEAR -- see caveat, mitochondrial usage is the proper control)
    gc3, degeneracy -- codon-intrinsic structure controls

Tests: logistic regression (regularised) with/without best_dS; a likelihood
proxy via pseudo-R2; and a nonparametric Mann-Whitney of best_dS (reassigned vs
not), plus a usage-stratified check. Honest about power (few reassigned codons).

Usage: python model_b_capture.py --usage data/usage.tsv
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from typing import Dict, List

try:
    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf
    from scipy.stats import mannwhitneyu
except ImportError:  # pragma: no cover
    print("Requires numpy/pandas/statsmodels/scipy: pip install -r requirements.txt")
    sys.exit(1)

import codes
from metric import delta_S
from model_b_reassign import collect_events, dedup_by_origin

SIGNALS = sorted(set(codes.STANDARD_CODE.values()))


def codon_table(usage_path: str) -> "pd.DataFrame":
    # independent-origin reassignment counts per codon
    origins = dedup_by_origin(collect_events())
    n_origins: Dict[str, int] = defaultdict(int)
    realised: Dict[str, List[float]] = defaultdict(list)
    for ev in origins:
        n_origins[ev["codon"]] += 1
        realised[ev["codon"]].append(ev["delta_S"])

    # mean relative codon usage across genomes (nuclear proxy)
    usage_mean: Dict[str, float] = {}
    if os.path.exists(usage_path):
        u = pd.read_csv(usage_path, sep="\t")
        tot = u.groupby("species")["count"].transform("sum")
        u["freq"] = u["count"] / tot
        usage_mean = u.groupby("codon")["freq"].mean().to_dict()

    rows = []
    for codon, aa in codes.STANDARD_CODE.items():
        alts = [delta_S(codes.STANDARD_CODE, codon, s) for s in SIGNALS if s != aa]
        rows.append({
            "codon": codon,
            "amino_acid": aa,
            "n_origins": n_origins.get(codon, 0),
            "reassigned": int(n_origins.get(codon, 0) > 0),
            "best_dS": max(alts),
            "mean_alt_dS": float(np.mean(alts)),
            "realised_dS": float(np.mean(realised[codon])) if realised.get(codon) else np.nan,
            "usage": usage_mean.get(codon, np.nan),
            "gc3": 1.0 if codon[-1] in ("G", "C") else 0.0,
            "degeneracy": sum(1 for v in codes.STANDARD_CODE.values() if v == aa),
        })
    return pd.DataFrame(rows)


def fit(df: "pd.DataFrame") -> None:
    n_re = int(df["reassigned"].sum())
    print(f"Codons: {len(df)}  reassigned (>=1 origin): {n_re}  "
          f"never: {len(df) - n_re}")
    has_usage = df["usage"].notna().all()
    df = df.copy()
    # standardise continuous predictors for comparable coefficients / stability
    for col in ["best_dS", "usage", "degeneracy"]:
        if df[col].notna().any():
            s = df[col].std(ddof=0)
            df[col + "_z"] = (df[col] - df[col].mean()) / (s if s else 1.0)

    print("\n--- Nonparametric: best_dS, reassigned vs not (Mann-Whitney, one-sided greater) ---")
    a = df.loc[df.reassigned == 1, "best_dS"]
    b = df.loc[df.reassigned == 0, "best_dS"]
    try:
        u, p = mannwhitneyu(a, b, alternative="greater")
        print(f"  reassigned median best_dS={a.median():.2f}  vs not={b.median():.2f}  "
              f"U={u:.0f}, p={p:.4g}")
    except ValueError as e:
        print(f"  (test failed: {e})")

    # Logistic regressions (regularised to handle separation / small N)
    base = "reassigned ~ gc3 + degeneracy_z"
    if has_usage:
        base += " + usage_z"
    full = base + " + best_dS_z"

    print("\n--- Logistic: capture baseline vs +error-resistance (L2-regularised) ---")
    try:
        m_base = smf.logit(base, df).fit_regularized(disp=0, alpha=1.0)
        m_full = smf.logit(full, df).fit_regularized(disp=0, alpha=1.0)
        print(f"  [{base}]")
        print(f"     coefs: {dict(m_base.params.round(3))}")
        print(f"  [{full}]")
        print(f"     coefs: {dict(m_full.params.round(3))}")
        print(f"  best_dS_z coefficient (controlled): {m_full.params.get('best_dS_z', float('nan')):.3f}")
    except Exception as e:
        print(f"  logistic failed ({type(e).__name__}: {e}); rely on nonparametric")

    print("\n--- Usage-stratified check (does best_dS separate within usage tertiles?) ---")
    if has_usage:
        df["usage_tertile"] = pd.qcut(df["usage"], 3, labels=["low", "mid", "high"])
        for t in ["low", "mid", "high"]:
            sub = df[df.usage_tertile == t]
            ar = sub.loc[sub.reassigned == 1, "best_dS"]
            nr = sub.loc[sub.reassigned == 0, "best_dS"]
            if len(ar) and len(nr):
                print(f"  usage={t:<4} n_re={len(ar):2d}: median best_dS "
                      f"reassigned={ar.median():.2f} vs not={nr.median():.2f}")
            else:
                print(f"  usage={t:<4}: too few reassigned ({len(ar)}) to compare")
    else:
        print("  (no usage data)")

    print("\nGATE VERDICT: if best_dS is positive/significant after usage+structure")
    print("controls (and separates within usage strata), error-resistance predicts")
    print("reassignment BEYOND codon capture -> high-tier framing viable.")
    print("CAVEAT: usage here is NUCLEAR; the proper control is lineage (mostly")
    print("mitochondrial) usage -- harden with mito usage if the gate passes.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--usage", type=str, default=os.path.join("data", "usage.tsv"))
    args = ap.parse_args()
    fit(codon_table(args.usage))


if __name__ == "__main__":
    main()
