"""
Expression-weighted decoding demand  (Direction 1; INTEGRATION_MANIFEST sec.5, item 1).

Purpose
-------
Replace the codon-usage-ONLY *proxy* for decoding demand with a *direct*
population measure that also uses tRNA gene-copy abundance:

    demand(codon)  = population codon usage        (from data/usage.tsv)
    supply(codon)  = summed tRNA gene copies        (from data/trna_scale_anticodons.tsv)

and quantify their co-adaptation per species, then aggregate by domain.
Strong positive usage<->supply co-adaptation is the classical signature of
translational selection (dos Reis 2004; Sharp tAI); its DOMAIN pattern is the
population-level readout the manifest asks for to strengthen Paper B's
economy axis.

What this script does / does NOT claim
--------------------------------------
* It is the ABUNDANCE-weighted step (usage x tRNA copies), computable entirely
  from data already in the repo.
* The full RNA-seq TPM weighting is a further, EXTERNAL-data step: see
  `load_expression_weights()`. With no TPM table present it uses uniform gene
  weights, i.e. plain codon usage; drop data/expression/<key>.tsv files to
  upgrade demand to transcriptome-weighted codon usage.
* No result is asserted here; the script prints the measured numbers and the
  matched-species count so the (small) n is explicit.

Engine reused: codes.STANDARD_CODE.
"""

from __future__ import annotations

import csv
import math
import os
from collections import defaultdict
from typing import Dict, List, Tuple

import codes

USAGE_PATH = os.path.join("data", "usage.tsv")
TRNA_PATH = os.path.join("data", "trna_scale_anticodons.tsv")
EXPR_DIR = os.path.join("data", "expression")

SENSE = [c for c, a in codes.STANDARD_CODE.items() if a != "Stop"]


def genus_species(name: str) -> str:
    """Normalise an organism string to a 'genus species' match key."""
    return " ".join(name.lower().replace("_", " ").split()[:2])


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
def load_usage() -> Dict[str, Dict[str, float]]:
    """species_key -> {codon(DNA): count}."""
    out: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    with open(USAGE_PATH, encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            out[genus_species(r["species"])][r["codon"].upper()] += float(r["count"])
    return {k: dict(v) for k, v in out.items()}


def load_trna_supply() -> Tuple[Dict[str, Dict[str, float]], Dict[str, str]]:
    """species_key -> {codon(DNA): summed tRNA copies}, and species_key -> domain."""
    supply: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    domain: Dict[str, str] = {}
    with open(TRNA_PATH, encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            key = genus_species(r["organism"])
            codon = r["codon"].upper().replace("U", "T")
            try:
                copies = float(r["copies"])
            except (KeyError, ValueError):
                copies = 1.0
            supply[key][codon] += copies
            domain.setdefault(key, r.get("domain", "").strip().lower())
    return {k: dict(v) for k, v in supply.items()}, domain


def load_expression_weights(species_key: str) -> Dict[str, float]:
    """RNA-seq TPM slot (EXTERNAL data). If data/expression/<key>.tsv exists with
    columns (codon, tpm_weight), return per-codon multiplicative weights; else {}
    (uniform => plain codon usage). This is the documented next upgrade."""
    path = os.path.join(EXPR_DIR, species_key.replace(" ", "_") + ".tsv")
    if not os.path.exists(path):
        return {}
    w: Dict[str, float] = {}
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            w[r["codon"].upper().replace("U", "T")] = float(r["tpm_weight"])
    return w


# --------------------------------------------------------------------------
# Statistics (stdlib only)
# --------------------------------------------------------------------------
def _ranks(xs: List[float]) -> List[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(xs: List[float], ys: List[float]) -> float:
    if len(xs) < 3:
        return float("nan")
    rx, ry = _ranks(xs), _ranks(ys)
    n = len(rx)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    vy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return cov / (vx * vy) if vx and vy else float("nan")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    usage = load_usage()
    supply, domain = load_trna_supply()
    matched = sorted(set(usage) & set(supply))

    print("=" * 78)
    print("Expression-weighted decoding demand: codon usage x tRNA gene-copy supply")
    print("=" * 78)
    print(f"species with BOTH codon usage and tRNA abundance: {len(matched)}")
    tpm_present = [k for k in matched if load_expression_weights(k)]
    print(f"RNA-seq TPM tables present: {len(tpm_present)} "
          f"({'none - using plain codon usage' if not tpm_present else ', '.join(tpm_present)})")
    print()
    print(f"{'species':<26}{'domain':<11}{'rho(usage,supply)':>18}{'n_codons':>10}")
    print("-" * 78)

    by_domain: Dict[str, List[float]] = defaultdict(list)
    rows = []
    for key in matched:
        w = load_expression_weights(key)
        dem, sup = [], []
        for c in SENSE:
            u = usage[key].get(c, 0.0) * w.get(c, 1.0)
            dem.append(u)
            sup.append(supply[key].get(c, 0.0))
        rho = spearman(dem, sup)
        dom = domain.get(key, "?")
        nz = sum(1 for c in SENSE if supply[key].get(c, 0.0) > 0)
        rows.append((key, dom, rho, nz))
        if not math.isnan(rho):
            by_domain[dom].append(rho)
        print(f"{key:<26}{dom:<11}{rho:>+18.3f}{nz:>10}")

    print("-" * 78)
    print("mean co-adaptation rho by domain (population-level economy readout):")
    for dom in sorted(by_domain):
        vals = by_domain[dom]
        m = sum(vals) / len(vals)
        print(f"  {dom:<12} n={len(vals):<3} mean rho = {m:+.3f}")
    allv = [r[2] for r in rows if not math.isnan(r[2])]
    if allv:
        print(f"  {'ALL':<12} n={len(allv):<3} mean rho = {sum(allv)/len(allv):+.3f}")

    print()
    print("Reading: positive rho => highly-used codons are backed by more tRNA gene")
    print("copies (translational co-adaptation). The DIRECT measure replaces the")
    print("usage-only proxy; TPM weighting (data/expression/) is the external upgrade.")


if __name__ == "__main__":
    main()
