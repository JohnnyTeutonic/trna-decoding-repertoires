r"""
BIG-SWING EXPLORATION: join the Codetta 48k-genome inferred-code screen to REAL
per-genome GC content (Madin trait DB), to test the reassignment-propensity
predictor that code_prediction.py could not power (it lacked per-genome GC and had
only the two figure clades).

Hypothesis (mechanistic, predictive): a codon is reassignment-prone when genome
composition (GC) has made it RARE. With real per-genome GC for MANY independent
reassigning clades (not just AGG/CGA-CGG), we can test whether the codon a lineage
actually reassigned is among the rarest expected codons given that genome's GC.

Everything here is diagnostic-first: it prints join coverage and the landscape
before any test, so we can see honestly whether there is power.

Usage: python codetta_gc_join.py
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

import codes
import code_prediction as cp  # expected_codon_freq, rarity_percentile, SENSE, accessibility
from codetta_forward import CODON_ORDER, STD_STRING, AA1TO3, STD
from optimality_audit import POLAR_REQUIREMENT

CODETTA = os.path.join("data", "codetta", "SupplFile1_all_assemblies.csv")
MADIN = os.path.join("data", "madin_traits.csv")


def norm_species(name: str) -> str:
    toks = str(name).strip().lower().replace("[", "").replace("]", "").split()
    toks = [t for t in toks if t not in ("candidatus",)]
    return " ".join(toks[:2]) if len(toks) >= 2 else (toks[0] if toks else "")


def load_madin_gc():
    """Return (species_norm -> gc_fraction, taxid -> gc_fraction). GC as 0-1."""
    df = pd.read_csv(MADIN, low_memory=False)
    cols = {c.lower(): c for c in df.columns}
    print(f"[madin] {len(df):,} rows, {len(df.columns)} cols")
    gc_col = next((cols[c] for c in cols if c in
                   ("gc_content", "genomic_gc", "gc", "gc_percentage")), None)
    if gc_col is None:
        gc_col = next((cols[c] for c in cols if "gc" in c), None)
    sp_col = next((cols[c] for c in cols if c in ("species", "organism_name", "name")), None)
    tid_col = next((cols[c] for c in cols if "species" in c and "tax" in c), None) \
        or next((cols[c] for c in cols if c in ("tax_id", "taxid", "ncbi_taxid")), None)
    print(f"[madin] gc column = {gc_col!r}  species col = {sp_col!r}  taxid col = {tid_col!r}")
    by_sp: dict = defaultdict(list)
    by_tid: dict = defaultdict(list)
    for _, r in df.iterrows():
        g = pd.to_numeric(r[gc_col], errors="coerce")
        if pd.isna(g):
            continue
        g = float(g)
        if g > 1.5:      # stored as percentage
            g /= 100.0
        if sp_col is not None:
            by_sp[norm_species(r[sp_col])].append(g)
        if tid_col is not None:
            t = pd.to_numeric(r[tid_col], errors="coerce")
            if not pd.isna(t):
                by_tid[int(t)].append(g)
    sp_gc = {k: float(np.median(v)) for k, v in by_sp.items() if k}
    tid_gc = {k: float(np.median(v)) for k, v in by_tid.items()}
    print(f"[madin] GC for {len(sp_gc):,} species names, {len(tid_gc):,} taxids")
    return sp_gc, tid_gc


def parse_codetta(dereplicated_only=True):
    """Yield (taxid, species, domain, reassignments) per genome.
    reassignments = list of (codon, from_aa3, to_aa3, mech)."""
    import csv
    csv.field_size_limit(10_000_000)
    with open(CODETTA, newline="", encoding="utf-8", errors="replace") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        low = [h.lower() for h in header]
        i_tid = 0
        i_dom = next(i for i, h in enumerate(low) if "domain" in h)
        i_sp = next(i for i, h in enumerate(low) if "species name" in h)
        i_der = next(i for i, h in enumerate(low) if "dereplicated" in h)
        i_inf = next(i for i, h in enumerate(low) if "inferred" in h and "genetic" in h)
        for row in reader:
            if len(row) <= max(i_inf, i_sp, i_der, i_dom):
                continue
            if dereplicated_only and row[i_der].strip().upper() not in ("TRUE", "1", "YES"):
                continue
            inf = row[i_inf].strip()
            if len(inf) != 64:
                continue
            reassign = []
            for pos in range(64):
                ic, sc = inf[pos], STD_STRING[pos]
                if ic == sc or ic == "?" or ic not in AA1TO3:
                    continue
                codon = CODON_ORDER[pos]
                to3 = AA1TO3[ic]
                mech = "stop-origin" if sc == "*" else ("to-stop" if ic == "*" else "sense")
                reassign.append((codon, AA1TO3.get(sc, sc), to3, mech))
            tid = pd.to_numeric(row[i_tid], errors="coerce")
            yield (None if pd.isna(tid) else int(tid),
                   row[i_sp].strip(), row[i_dom].strip(), reassign)


def main():
    sp_gc, tid_gc = load_madin_gc()

    genomes = list(parse_codetta(True))
    print(f"\n[codetta] {len(genomes):,} dereplicated genomes parsed")

    # join GC
    def gc_of(tid, sp):
        if tid is not None and tid in tid_gc:
            return tid_gc[tid]
        return sp_gc.get(norm_species(sp))

    with_gc = 0
    reassigning = 0
    reassigning_with_gc = 0
    gc_reassign, gc_std = [], []
    events = []  # (codon, from3, to3, mech, gc, species, domain)
    for tid, sp, dom, reassign in genomes:
        gc = gc_of(tid, sp)
        if gc is not None:
            with_gc += 1
        sense = [r for r in reassign if r[3] == "sense"]
        if sense:
            reassigning += 1
            if gc is not None:
                reassigning_with_gc += 1
                gc_reassign.append(gc)
                for codon, f3, t3, mech in sense:
                    events.append((codon, f3, t3, mech, gc, sp, dom))
        elif gc is not None:
            gc_std.append(gc)

    print(f"[join] genomes with Madin GC:            {with_gc:,} / {len(genomes):,}")
    print(f"[join] genomes with >=1 SENSE reassignment: {reassigning:,}")
    print(f"[join]   ...of those, with GC:            {reassigning_with_gc:,}")
    print(f"[join] distinct sense-reassignment EVENTS with GC: {len(events):,}")

    if gc_reassign and gc_std:
        from scipy import stats
        u, p = stats.mannwhitneyu(gc_reassign, gc_std, alternative="two-sided")
        print(f"\n[GC contrast] reassigning genomes GC median={np.median(gc_reassign):.3f} "
              f"(n={len(gc_reassign)}) vs standard GC median={np.median(gc_std):.3f} "
              f"(n={len(gc_std)})  Mann-Whitney p={p:.3g}")

    # landscape of distinct sense reassignments (with GC available)
    by_type = defaultdict(lambda: {"n": 0, "gcs": []})
    for codon, f3, t3, mech, gc, sp, dom in events:
        d = by_type[(codon, f3, t3)]
        d["n"] += 1
        d["gcs"].append(gc)
    print(f"\n[landscape] distinct (codon: from->to) sense reassignments with GC: {len(by_type)}")
    print(f"{'codon':>5} {'from->to':>10} {'#gen':>5} {'GCmed':>6} {'rarity@GC':>9} {'dPolar':>7}")
    type_rows = []
    for (codon, f3, t3), d in sorted(by_type.items(), key=lambda kv: -kv[1]["n"]):
        gcmed = float(np.median(d["gcs"]))
        rar = cp.rarity_percentile(codon, gcmed)
        dp = abs(POLAR_REQUIREMENT.get(t3, np.nan) - POLAR_REQUIREMENT.get(f3, np.nan)) \
            if f3 in POLAR_REQUIREMENT and t3 in POLAR_REQUIREMENT else float("nan")
        type_rows.append((codon, f3, t3, d["n"], gcmed, rar, dp))
        print(f"{codon:>5} {f3+'->'+t3:>10} {d['n']:>5} {gcmed:>6.3f} {rar:>9.2f} {dp:>7.1f}")

    # --- TEST: are reassigned codons rarer-than-expected given REAL genome GC? ---
    print("\n" + "=" * 70)
    print("TEST: reassigned codon rarity percentile at the genome's REAL GC")
    print("(1.0 = rarest possible; null = a random sense codon at the same GC)")
    print("=" * 70)
    rng = np.random.default_rng(7)

    def rarity_test(rows_or_events, label, gc_index, codon_index):
        obs = [cp.rarity_percentile(r[codon_index], r[gc_index]) for r in rows_or_events]
        if not obs:
            print(f"  [{label}] no data")
            return
        # matched null: random sense codon at each item's GC
        null_means = []
        for _ in range(2000):
            draw = [cp.rarity_percentile(rng.choice(cp.SENSE), r[gc_index])
                    for r in rows_or_events]
            null_means.append(np.mean(draw))
        obs_mean = float(np.mean(obs))
        null_means = np.array(null_means)
        p = (np.sum(null_means >= obs_mean) + 1) / (len(null_means) + 1)
        print(f"  [{label}] n={len(obs)}  mean rarity = {obs_mean:.3f}  "
              f"null = {null_means.mean():.3f}  one-sided p = {p:.3g}")

    # genome-weighted (all events; pseudoreplicated but reported)
    rarity_test(events, "genome-weighted events", gc_index=4, codon_index=0)
    # distinct-type (independence-respecting): one row per (codon->to), GC=median
    rarity_test(type_rows, "distinct reassignment types", gc_index=4, codon_index=0)


if __name__ == "__main__":
    main()
