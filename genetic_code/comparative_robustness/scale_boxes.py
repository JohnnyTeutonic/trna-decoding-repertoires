"""
BOX-LEVEL HARDENING of the genome-scale empirical leg.

Referee worry (sharpest form): the redundancy factor R = (distinct anticodons)/23
might rise with genome size merely because larger genomes carry more tRNA *genes*
and so SAMPLE more anticodon types -- a generic tRNA-gene allometry that has
nothing to do with the dual-optimality corollary.

The decisive discriminator the aggregate count cannot give is the IDENTITY of the
extra anticodons. The corollary makes a SPECIFIC structural prediction: the growth
is FAMILY-BOX SPLITTING. A family box (a two-base prefix whose four codons all
encode one amino acid, e.g. GCN=Ala) is decodable by a SINGLE superwobble tRNA.
Carrying 2-3 DISTINCT anticodons inside one such box is, by construction, paying
for extra decoding channels that superwobble makes optional -- moving away from
the minimal cover. This quantity is:

  * BOUNDED (<= ~3 distinct wobble channels per 4-codon box), so it CANNOT be
    manufactured by simply piling on more gene copies;
  * orthogonal to copy number (a genome can have 50 copies of one box anticodon
    and still not split the box).

So if mean distinct-anticodons-per-family-box rises with genome size WITHIN a
domain, the gradient is decoding-channel expansion, exactly as the corollary
predicts, and NOT gene-copy scaling. If instead only gene COPIES per box rise
while distinct channels stay flat, the referee is right.

This script re-fetches anticodon IDENTITIES (the aggregate trna_scale.tsv threw
them away), caches them resumably in data/trna_scale_anticodons.tsv, and runs the
box-level tests, reporting archaea separately to probe the reported reversal.

Usage:
    python scale_boxes.py --fetch      # (re)build the anticodon-identity cache
    python scale_boxes.py              # analyse the cache
"""

from __future__ import annotations

import argparse
import os
import re
import time
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import fetch_trna
from fetch_data import anticodon_to_codon
import codes

SIZE_TSV = os.path.join("data", "trna_scale.tsv")
AC_TSV = os.path.join("data", "trna_scale_anticodons.tsv")


# ---------------------------------------------------------------------------
# Family-box structure of the standard code
# ---------------------------------------------------------------------------
def family_box_prefixes(code: codes.Code) -> Dict[str, str]:
    """Two-base prefixes whose four codons all encode ONE amino acid (no stop).
    These are the 8 four-codon family boxes a single superwobble tRNA can read."""
    by_prefix: Dict[str, set] = defaultdict(set)
    for codon, aa in code.items():
        by_prefix[codon[:2]].add(aa)
    return {p: next(iter(aas)) for p, aas in by_prefix.items()
            if len(aas) == 1 and "Stop" not in aas}


FAMILY_BOXES = family_box_prefixes(codes.STANDARD_CODE)  # 8 prefixes -> aa


# ---------------------------------------------------------------------------
# Fetch: re-pull anticodon identities for the genomes already in trna_scale.tsv
# ---------------------------------------------------------------------------
def _clean(raw: str) -> str:
    return re.sub(r"\s*\(.*?\)\s*", "", raw).strip()


def load_size_table() -> List[Tuple[str, str]]:
    """[(organism, domain), ...] from the existing aggregate table."""
    out = []
    with open(SIZE_TSV, encoding="utf-8") as fh:
        next(fh, None)
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                out.append((parts[0], parts[1]))
    return out


def build_index_map() -> Dict[str, str]:
    """clean-lowercased organism name -> summary URL, from GtRNAdb browse.html."""
    index = fetch_trna.scrape_index()
    m: Dict[str, str] = {}
    for name, url in index:
        key = _clean(name).lower()
        m.setdefault(key, url)
    return m, index


def match_url(org: str, index_map: Dict[str, str], index) -> Optional[str]:
    if org in index_map:
        return index_map[org]
    # genus+species token containment fallback (matches scale_trna sampling)
    toks = org.split()
    if len(toks) >= 2:
        genus, species = toks[0], toks[1]
        cands = [url for name, url in index
                 if genus in name.lower() and species in name.lower()]
        if not cands:
            cands = [url for name, url in index if genus in name.lower()]
        if cands:
            return min(cands, key=len)
    return None


def already_done() -> set:
    if not os.path.exists(AC_TSV):
        return set()
    done = set()
    with open(AC_TSV, encoding="utf-8") as fh:
        next(fh, None)
        for line in fh:
            done.add(line.split("\t", 1)[0])
    return done


def fetch() -> None:
    targets = load_size_table()
    print(f"Genomes in {SIZE_TSV}: {len(targets)}")
    print("Scraping GtRNAdb index ...")
    index_map, index = build_index_map()
    print(f"  index entries: {len(index)}")

    done = already_done()
    if done:
        print(f"  resuming: {len(done)} genomes already cached")

    new_file = not os.path.exists(AC_TSV)
    os.makedirs("data", exist_ok=True)
    fh = open(AC_TSV, "a", encoding="utf-8")
    if new_file:
        fh.write("organism\tdomain\tanticodon\tcodon\tprefix\tcopies\n")

    kept, skipped = 0, []
    for org, dom in targets:
        if org in done:
            continue
        url = match_url(org, index_map, index)
        if not url:
            skipped.append((org, "no index match"))
            continue
        try:
            tar = fetch_trna.tarball_url_from_summary(url)
            if not tar:
                skipped.append((org, "no tarball"))
                continue
            counts: Counter = fetch_trna.anticodon_counts_from_tarball(tar)
            if not counts:
                skipped.append((org, "no anticodons"))
                continue
        except Exception as e:  # noqa: BLE001
            skipped.append((org, repr(e)[:50]))
            continue
        for ac, n in sorted(counts.items()):
            codon = anticodon_to_codon(ac)
            fh.write(f"{org}\t{dom}\t{ac}\t{codon}\t{codon[:2]}\t{n}\n")
        fh.flush()
        kept += 1
        print(f"  ok {org[:38]:<38} {dom:<9} anticodons={len(counts):>3}")
        time.sleep(0.4)

    fh.close()
    print(f"\nCached {kept} new genomes -> {AC_TSV}")
    if skipped:
        print(f"Skipped {len(skipped)}:")
        for org, why in skipped[:40]:
            print(f"  - {org}: {why}")


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def analyse() -> None:
    if not os.path.exists(AC_TSV):
        print(f"No {AC_TSV}; run `python scale_boxes.py --fetch` first.")
        return
    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf
    from scipy import stats

    ac = pd.read_csv(AC_TSV, sep="\t")
    ac["is_box"] = ac["prefix"].isin(FAMILY_BOXES)

    # per-genome box-level metrics
    rows = []
    for org, g in ac.groupby("organism"):
        dom = g["domain"].iloc[0]
        box = g[g["is_box"]]
        # distinct anticodons per family box
        per_box = box.groupby("prefix")["anticodon"].nunique()
        per_box = per_box.reindex(FAMILY_BOXES.keys(), fill_value=0)
        box_distinct = int(per_box.sum())
        boxes_present = int((per_box > 0).sum())
        split_boxes = int((per_box >= 2).sum())          # boxes with >1 channel
        # gene copies inside family boxes (the GENERIC-scaling quantity)
        box_copies = int(box["copies"].sum())
        rows.append(dict(
            organism=org, domain=dom,
            total_distinct=int(g["anticodon"].nunique()),
            total_copies=int(g["copies"].sum()),
            box_distinct=box_distinct,
            boxes_present=boxes_present,
            split_boxes=split_boxes,
            box_copies=box_copies,
            mean_ac_per_present_box=(box_distinct / boxes_present
                                     if boxes_present else np.nan),
        ))
    bx = pd.DataFrame(rows)

    # merge genome size from the aggregate table
    sz = pd.read_csv(SIZE_TSV, sep="\t")
    sz["genome_size_bp"] = pd.to_numeric(sz["genome_size_bp"], errors="coerce")
    bx = bx.merge(sz[["organism", "genome_size_bp"]], on="organism", how="left")
    bx = bx[bx["genome_size_bp"] > 0].copy()
    bx["log_size"] = np.log10(bx["genome_size_bp"])
    bx["copies_per_split"] = bx["box_copies"] / bx["box_distinct"].clip(lower=1)

    print(f"Family boxes (standard code, 1 superwobble tRNA each): "
          f"{sorted(FAMILY_BOXES.items())}\n")
    print(f"Genomes with anticodon identities + size: {len(bx)}")
    print("By domain (mean):")
    print(bx.groupby("domain")[["split_boxes", "box_distinct",
                                "mean_ac_per_present_box", "box_copies"]]
          .agg(["count", "mean"]).round(2))

    def partial_spearman(df, x, y, z):
        rx = stats.rankdata(df[x]); ry = stats.rankdata(df[y]); rz = stats.rankdata(df[z])
        def resid(a, b):
            b1 = np.c_[np.ones_like(b), b]
            beta, *_ = np.linalg.lstsq(b1, a, rcond=None)
            return a - b1 @ beta
        r, p = stats.pearsonr(resid(rx, rz), resid(ry, rz))
        return r, p

    print("\n" + "=" * 74)
    print("TEST B1  Does FAMILY-BOX SPLITTING rise with genome size? (the corollary)")
    print("         split_boxes ~ log_size, within domain")
    print("=" * 74)
    for dom, sub in bx.groupby("domain"):
        if len(sub) >= 10 and sub["log_size"].std() > 0:
            m = smf.ols("split_boxes ~ log_size", sub).fit()
            rho = sub[["log_size", "split_boxes"]].corr(method="spearman").iloc[0, 1]
            print(f"  {dom:<10} n={len(sub):>3}  slope={m.params['log_size']:+.3f} "
                  f"p={m.pvalues['log_size']:.3g}  Spearman={rho:+.3f}")
        else:
            print(f"  {dom:<10} n={len(sub):>3}  (insufficient spread)")

    print("\n" + "=" * 74)
    print("TEST B2  DECISIVE: split boxes vs size, controlling for total gene copies")
    print("         split_boxes ~ log_size + log(box_copies); partial Spearman")
    print("=" * 74)
    bx["log_box_copies"] = np.log10(bx["box_copies"].clip(lower=1))
    for dom, sub in bx.groupby("domain"):
        if len(sub) >= 10 and sub["log_size"].std() > 0:
            m = smf.ols("split_boxes ~ log_size + log_box_copies", sub).fit()
            pr, pp = partial_spearman(sub, "split_boxes", "log_size", "log_box_copies")
            print(f"  {dom:<10} n={len(sub):>3}  size|copies={m.params['log_size']:+.3f} "
                  f"p={m.pvalues['log_size']:.3g}   pSpearman(split,size|copies)="
                  f"{pr:+.3f} p={pp:.3g}")
        else:
            print(f"  {dom:<10} n={len(sub):>3}  (insufficient spread)")

    print("\n" + "=" * 74)
    print("TEST B3  CONTRAST: do generic gene COPIES per box scale faster than")
    print("         distinct CHANNELS? (copy allometry vs channel splitting)")
    print("         elasticities w.r.t. log_size, pooled")
    print("=" * 74)
    for y, lab in [("box_distinct", "distinct box channels"),
                   ("box_copies", "gene copies in boxes")]:
        bx[f"log_{y}"] = np.log10(bx[y].clip(lower=1))
        m = smf.ols(f"log_{y} ~ log_size", bx).fit()
        print(f"  d log({lab:<22})/d log(size) = {m.params['log_size']:+.3f} "
              f"(p={m.pvalues['log_size']:.3g})")
    print("  -> channel elasticity >> 0 with copy elasticity comparable or larger")
    print("     means splitting is real; channel ~ 0 would vindicate the referee.")

    print("\n" + "=" * 74)
    print("TEST B4  ARCHAEA PROBE: per-domain box splitting vs size, ranges")
    print("=" * 74)
    for dom, sub in bx.groupby("domain"):
        rng = (f"[{sub.genome_size_bp.min()/1e6:.1f},"
               f"{sub.genome_size_bp.max()/1e6:.0f}]Mb")
        print(f"  {dom:<10} n={len(sub):>3}  mean split_boxes={sub.split_boxes.mean():.2f} "
              f"mean box_distinct={sub.box_distinct.mean():.2f}  size_range={rng}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true",
                    help="re-fetch anticodon identities into the cache")
    args = ap.parse_args()
    if args.fetch:
        fetch()
    analyse()


if __name__ == "__main__":
    main()
