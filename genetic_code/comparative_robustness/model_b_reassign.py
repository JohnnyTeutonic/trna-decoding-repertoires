"""
Model B -- codon reassignment events as natural experiments.

Question: when a natural variant code reassigns a codon, is the move biased
toward LOW robustness cost under the paper's silent-edge functional? If observed
reassignments preserve robustness better than random reassignments of the same
codons, that is evidence block structure is under error-resistance selection
(rather than frozen) -- the inference stereochemistry (Yarus) cannot reach.

Design:
  * Collect every codon-level reassignment across the NCBI variant tables.
  * Observed statistic: mean realised delta_S of those reassignments.
  * Null: for each reassigned codon, draw a random alternative target amino acid
    (uniform over amino acids actually used in some variant), recompute delta_S.
    Repeat to build a permutation null. One-sided p = P(null mean >= observed).
  * Stratify sense->sense vs stop-capture (to/from Stop), which behave differently.

Pure standard library; deterministic with --seed.
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from statistics import mean, pstdev
from typing import Dict, List

import codes
from metric import delta_S, reassignment_events


def collect_events() -> List[Dict]:
    events: List[Dict] = []
    for tid, (name, code) in codes.all_variant_codes().items():
        for ev in reassignment_events(codes.STANDARD_CODE, code):
            ev = dict(ev)
            ev["table_id"] = tid
            ev["table_name"] = name
            ev["lineage_group"] = codes.LINEAGE_GROUP.get(tid, name)
            ev["is_stop_capture"] = (ev["from_aa"] == "Stop" or ev["to_aa"] == "Stop")
            events.append(ev)
    return events


def dedup_by_origin(events: List[Dict]) -> List[Dict]:
    """Collapse to INDEPENDENT ORIGINS: unique (codon, from, to, lineage_group).

    A reassignment shared across distinct lineage groups (e.g. TGA->Trp in
    vertebrate, fungal and invertebrate mitochondria) is counted once PER group,
    each group being independent phylogenetic evidence. This is stricter than
    raw events (no within-group double-counting) but, unlike unique-type dedup,
    credits genuine convergent origins. A lower bound on independent origins.
    """
    seen = {}
    for ev in events:
        key = (ev["codon"], ev["from_aa"], ev["to_aa"], ev["lineage_group"])
        if key not in seen:
            seen[key] = dict(ev)
    return list(seen.values())


def dedup_by_type(events: List[Dict]) -> List[Dict]:
    """Collapse events to UNIQUE reassignment types (codon, from_aa, to_aa).

    The raw event list double-counts reassignments shared by related codes
    (e.g. TGA->Trp recurs across most mitochondrial tables), which inflates
    significance. Each unique type is counted once; we record how many tables
    exhibit it for reference.
    """
    by_type: Dict[tuple, Dict] = {}
    for ev in events:
        key = (ev["codon"], ev["from_aa"], ev["to_aa"])
        if key not in by_type:
            rep = dict(ev)
            rep["n_tables"] = 0
            rep["tables"] = []
            by_type[key] = rep
        by_type[key]["n_tables"] += 1
        by_type[key]["tables"].append(ev["table_name"])
    return list(by_type.values())


def target_amino_acid_pool() -> List[str]:
    """Amino acids that appear as a reassignment target in some variant code."""
    pool = set()
    for _tid, (_name, overrides) in codes.VARIANT_OVERRIDES.items():
        pool.update(overrides.values())
    return sorted(pool)


def all_signals() -> List[str]:
    """All signals (20 amino acids + Stop) available as reassignment targets."""
    return sorted(set(codes.STANDARD_CODE.values()))


def matched_percentile_test(events: List[Dict]) -> Dict:
    """Per-codon matched test (controls for codon identity).

    For each reassignment type, rank its realised delta_S against the delta_S of
    EVERY other possible target signal *for that same codon*. The percentile is
    the fraction of alternatives no better than the observed move (1.0 = observed
    is the least-damaging possible reassignment of that codon). Under a random
    target the expected percentile is 0.5; we test the observed percentiles
    against 0.5 with a Wilcoxon signed-rank test.
    """
    if not events:
        return {}
    from scipy.stats import wilcoxon

    signals = all_signals()
    percentiles = []
    for ev in events:
        codon = ev["codon"]
        orig = codes.STANDARD_CODE[codon]
        obs = ev["delta_S"]
        alts = [delta_S(codes.STANDARD_CODE, codon, s) for s in signals if s != orig]
        if not alts:
            continue
        # fraction of alternatives that are <= observed (observed at least as good)
        pct = sum(1 for d in alts if d <= obs) / len(alts)
        percentiles.append(pct)

    mean_pct = sum(percentiles) / len(percentiles)
    centered = [p - 0.5 for p in percentiles]
    try:
        stat, pval = wilcoxon(centered, alternative="greater")
    except ValueError:  # all-zero differences
        stat, pval = float("nan"), 1.0
    return {
        "n": len(percentiles),
        "mean_percentile": round(mean_pct, 4),
        "wilcoxon_stat": round(float(stat), 3) if stat == stat else None,
        "p_value_one_sided": round(float(pval), 5),
    }


def permutation_test(events: List[Dict], n_perm: int, rng: random.Random) -> Dict:
    if not events:
        return {}
    pool = target_amino_acid_pool()
    observed = mean(ev["delta_S"] for ev in events)

    null_means = []
    for _ in range(n_perm):
        acc = []
        for ev in events:
            codon = ev["codon"]
            orig = codes.STANDARD_CODE[codon]
            choices = [aa for aa in pool if aa != orig]
            new_aa = rng.choice(choices)
            acc.append(delta_S(codes.STANDARD_CODE, codon, new_aa))
        null_means.append(mean(acc))

    # One-sided: are observed reassignments LESS costly (higher delta_S) than random?
    ge = sum(1 for m in null_means if m >= observed)
    p_value = (ge + 1) / (n_perm + 1)
    return {
        "n_events": len(events),
        "observed_mean_delta_S": round(observed, 4),
        "null_mean_delta_S": round(mean(null_means), 4),
        "null_sd": round(pstdev(null_means), 4) if len(null_means) > 1 else 0.0,
        "p_value_one_sided_preserving": round(p_value, 5),
    }


def summarise(events: List[Dict]) -> None:
    print(f"\nTotal reassignment events across {len(codes.VARIANT_OVERRIDES)} variant codes: {len(events)}")
    by_table = defaultdict(list)
    for ev in events:
        by_table[ev["table_name"]].append(ev)
    print("\nPer-event detail:")
    print(f"  {'codon':<6}{'from':<6}{'to':<6}{'dS':>5}  {'stopcap':>7}  table")
    for ev in sorted(events, key=lambda e: (e["table_id"], e["codon"])):
        print(f"  {ev['codon']:<6}{ev['from_aa']:<6}{ev['to_aa']:<6}"
              f"{ev['delta_S']:>5}  {str(ev['is_stop_capture']):>7}  {ev['table_name']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--detail", action="store_true", help="print every event")
    ap.add_argument("--no-dedup", action="store_true",
                    help="use raw (pseudoreplicated) events instead of unique types")
    ap.add_argument("--origins", action="store_true",
                    help="analysis unit = independent origins (unique type x lineage group)")
    args = ap.parse_args()

    raw_events = collect_events()
    if args.detail:
        summarise(raw_events)

    if args.origins:
        primary = dedup_by_origin(raw_events)
        label_kind = "independent origins (type x lineage group)"
    elif args.no_dedup:
        primary = raw_events
        label_kind = "raw events (pseudoreplicated)"
    else:
        primary = dedup_by_type(raw_events)
        label_kind = "unique reassignment types"
    print(f"\nAnalysis unit: {label_kind} "
          f"(raw={len(raw_events)}, unique types={len(dedup_by_type(raw_events))}, "
          f"independent origins={len(dedup_by_origin(raw_events))})")

    sense = [e for e in primary if not e["is_stop_capture"]]
    stop = [e for e in primary if e["is_stop_capture"]]

    print("\n=== Permutation test: do reassignments preserve robustness? ===")
    for label, subset in (("ALL", primary),
                          ("sense->sense only", sense),
                          ("stop-capture only", stop)):
        res = permutation_test(subset, args.n_perm, random.Random(args.seed))
        print(f"\n[{label}]")
        if not res:
            print("  (no events)")
            continue
        for k, v in res.items():
            print(f"  {k}: {v}")
    print("\nInterpretation: p_value_one_sided_preserving small (<0.05) => observed")
    print("reassignments are significantly LESS robustness-damaging than random,")
    print("i.e. evidence that block structure is constrained by error-resistance.")

    print("\n=== Per-codon matched test (controls for codon identity) ===")
    for label, subset in (("ALL", primary),
                          ("sense->sense only", sense),
                          ("stop-capture only", stop)):
        res = matched_percentile_test(subset)
        print(f"\n[{label}]")
        if not res:
            print("  (no events)")
            continue
        for k, v in res.items():
            print(f"  {k}: {v}")
    print("\nInterpretation: mean_percentile > 0.5 with small Wilcoxon p => for the")
    print("SAME codon, the realised reassignment is among the least robustness-")
    print("damaging of all possible target signals (codon-identity-controlled).")


if __name__ == "__main__":
    main()
