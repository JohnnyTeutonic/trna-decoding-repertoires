r"""
EMPIRICAL TEST (assignment layer, genome scale): when a codon is reassigned in
nature, is the new amino acid physicochemically conservative BEYOND what the
mistranslation mechanism forces?

Motivation. The two-layer account says the genetic code's genuine, selectable
optimum lives on the ASSIGNMENT coordinate (which amino acid labels each block),
not the partition coordinate (robustness/economy, a spandrel). A direct empirical
prediction: real code CHANGE should preserve assignment-layer error-minimisation.
When a lineage reassigns codon c (std amino acid s) to a new amino acid t, the
polar-requirement jump |p(t) - p(s)| should be SMALL.

The confound that would make this weak. Reassignment is mechanistically
constrained: a codon is captured by a near-cognate tRNA, so t is almost always the
amino acid of a Hamming-1 NEIGHBOUR codon. Neighbours are already similar because
the code itself is conservative -- so "reassignments are conservative" could be a
restatement of the code's structure, not extra selection.

The fix (mechanism-matched null). For each reassignment we compare the observed
jump |p(t)-p(s)| against the set of jumps to all MECHANISTICALLY ACCESSIBLE amino
acids A(c) = { std amino acid of a Hamming-1 neighbour of c } \ {s, Stop}. If the
observed t sits at the CONSERVATIVE end of A(c) (low within-set rank), reassignment
picks conservative options among those available -- assignment-layer selection,
over and above the mechanism. Under the mechanism-only null the within-set rank is
uniform on [0,1] with mean 1/2; we test mean rank < 1/2 (one-sided).

Units & independence. The independent unit is a DISTINCT reassignment (codon->t) in
an independent lineage, NOT a genome (genomes within a clade are correlated). We
pool two independent sources of natural reassignments:
  (1) NCBI variant translation tables (codes.VARIANT_OVERRIDES) -- curated,
      lineage-diverse (mito, ciliate, mycoplasma, ...);
  (2) the Codetta screen of >250k prokaryote genomes (Shulgina & Eddy 2021),
      collapsed to distinct (codon->t) sense reassignments.
Only SENSE-origin reassignments enter the polar test (stop->sense has no ancestral
amino acid). Stop reassignments are reported separately for context.

Usage:  python assignment_conservation.py [--csv data/codetta/SupplFile1_all_assemblies.csv]
"""

from __future__ import annotations

import argparse
from statistics import NormalDist
from typing import Dict, List, Tuple

import codes
from optimality_audit import POLAR_REQUIREMENT

BASES = "ACGT"
STD = codes.STANDARD_CODE


def neighbours(codon: str) -> List[str]:
    out = []
    for i, b in enumerate(codon):
        for nb in BASES:
            if nb != b:
                out.append(codon[:i] + nb + codon[i + 1:])
    return out


def accessible_aas(codon: str) -> List[str]:
    """Amino acids of Hamming-1 neighbours (excluding the codon's own aa and Stop):
    the mechanistically reachable reassignment targets under near-cognate capture."""
    s = STD[codon]
    acc = set()
    for nb in neighbours(codon):
        a = STD[nb]
        if a != s and a != "Stop":
            acc.add(a)
    return sorted(acc)


def within_set_rank(codon: str, target: str) -> Tuple[float, float, int, bool]:
    """(rank in [0,1], observed jump, |A|, target_in_accessible) for a reassignment
    codon(std s) -> target, ranked by |p(a)-p(s)| among accessible a. Lower rank =
    more conservative than the accessible alternatives."""
    s = STD[codon]
    ps = POLAR_REQUIREMENT[s]
    obs = abs(POLAR_REQUIREMENT[target] - ps)
    acc = accessible_aas(codon)
    in_acc = target in acc
    pool = acc if in_acc else acc + [target]
    jumps = sorted(abs(POLAR_REQUIREMENT[a] - ps) for a in pool)
    # fraction of the pool strictly more conservative than (or equal to) observed;
    # use midrank for ties, normalised to (0,1)
    less = sum(1 for j in jumps if j < obs)
    equal = sum(1 for j in jumps if j == obs)
    rank = (less + 0.5 * equal) / len(jumps)
    return rank, obs, len(acc), in_acc


def ncbi_sense_reassignments() -> List[Tuple[str, str, str]]:
    """(codon, target_aa, source_label) sense-origin reassignments from NCBI tables."""
    out = []
    for tid, (name, ov) in codes.VARIANT_OVERRIDES.items():
        grp = codes.LINEAGE_GROUP.get(tid, f"tbl{tid}")
        for codon, t in ov.items():
            s = STD.get(codon)
            if s != "Stop" and t != "Stop" and t != s:
                out.append((codon, t, f"ncbi:{grp}"))
    return out


def codetta_sense_reassignments(csv_path: str) -> Dict[Tuple[str, str], int]:
    """Distinct sense-origin (codon->t) reassignments -> #species, from Codetta."""
    try:
        import codetta_forward as cf
    except Exception as e:  # pragma: no cover
        print(f"  (could not import codetta_forward: {e})")
        return {}
    counts: Dict[Tuple[str, str], int] = {}
    try:
        for codon, aa3, mech, _dom, _n in cf.parse_reassignments(csv_path, True):
            if mech == "sense-origin" and aa3 != "Stop" and aa3 in POLAR_REQUIREMENT:
                counts[(codon, aa3)] = counts.get((codon, aa3), 0) + 1
    except FileNotFoundError:
        print(f"  (Codetta CSV not found at {csv_path}; NCBI-only run)")
    return counts


def sign_and_wilcoxon(ranks: List[float]) -> Tuple[float, float, float]:
    """Return (mean rank, one-sided sign-test p for mean<0.5, one-sided z-test p)."""
    n = len(ranks)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    mean = sum(ranks) / n
    # sign test: #below 0.5
    below = sum(1 for r in ranks if r < 0.5)
    # exact binomial tail P(X >= below | p=0.5)
    from math import comb
    p_sign = sum(comb(n, k) for k in range(below, n + 1)) / 2 ** n
    # one-sample z-test of mean vs 0.5 (rank var of U(0,1) = 1/12)
    se = (1 / 12 / n) ** 0.5
    z = (mean - 0.5) / se
    p_z = NormalDist().cdf(z)  # one-sided: mean < 0.5
    return mean, p_sign, p_z


def report(title: str, items: List[Tuple[str, str, str]]) -> List[float]:
    print(f"\n=== {title}  (n={len(items)} distinct reassignments) ===")
    print(f"{'codon':>5} {'s->t':>9} {'|A|':>4} {'jump':>6} {'rank':>6}  source")
    ranks = []
    for codon, t, src in items:
        rank, obs, na, in_acc = within_set_rank(codon, t)
        ranks.append(rank)
        flag = "" if in_acc else " (non-accessible!)"
        print(f"{codon:>5} {STD[codon]+'->'+t:>9} {na:>4} {obs:>6.1f} {rank:>6.2f}  {src}{flag}")
    mean, p_sign, p_z = sign_and_wilcoxon(ranks)
    print(f"  mean within-accessible rank = {mean:.3f}  (mechanism-only null = 0.500)")
    print(f"  one-sided sign test p = {p_sign:.3g}   one-sided z-test p = {p_z:.3g}")
    return ranks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/codetta/SupplFile1_all_assemblies.csv")
    args = ap.parse_args()

    print("=" * 78)
    print("ASSIGNMENT-LAYER CONSERVATION OF NATURAL CODON REASSIGNMENTS")
    print("Test: is the reassigned amino acid conservative BEYOND the mechanism?")
    print("(within-accessible rank < 0.5 => selection for conservative targets)")
    print("=" * 78)

    ncbi = ncbi_sense_reassignments()
    ranks_ncbi = report("NCBI variant tables (independent lineages)", ncbi)

    cod = codetta_sense_reassignments(args.csv)
    cod_items = [(c, t, f"codetta:n={n}") for (c, t), n in sorted(cod.items(), key=lambda kv: -kv[1])]
    ranks_cod = report("Codetta screen (distinct sense reassignments)", cod_items)

    # pooled over the UNION of distinct (codon->t) types (independence-respecting)
    union: Dict[Tuple[str, str], str] = {}
    for codon, t, src in ncbi:
        union[(codon, t)] = src
    for codon, t, _ in cod_items:
        union.setdefault((codon, t), "codetta")
    pooled = [(c, t, s) for (c, t), s in union.items()]
    report("POOLED distinct sense reassignments (union)", pooled)


if __name__ == "__main__":
    main()
