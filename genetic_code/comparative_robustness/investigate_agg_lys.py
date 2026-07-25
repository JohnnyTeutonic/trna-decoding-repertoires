r"""
Adjudicate the high-GC AGG/AGA->Lys signal: undescribed reassignment vs systematic
Codetta artifact. Decision inputs:
  (i)  header/support columns available in SupplFile1;
  (ii) taxonomic spread -- one clade (candidate real reassignment) vs scattered
       across unrelated high-GC genera (signature of a composition-driven artifact);
  (iii) per-genome inference messiness -- do AGG->Lys genomes also carry many other
       spurious reassignments (low-quality inference) or is AGG->Lys isolated/clean;
  (iv) GC of AGG->Lys genomes vs the rest.
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict

from codetta_forward import CODON_ORDER, STD_STRING, AA1TO3

CODETTA = "data/codetta/SupplFile1_all_assemblies.csv"
csv.field_size_limit(10_000_000)


def main():
    with open(CODETTA, newline="", encoding="utf-8", errors="replace") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        low = [h.lower() for h in header]
        print("COLUMNS:")
        for i, h in enumerate(header):
            print(f"  [{i}] {h}")

        i_dom = next(i for i, h in enumerate(low) if "domain" in h)
        i_sp = next(i for i, h in enumerate(low) if "species name" in h)
        i_der = next(i for i, h in enumerate(low) if "dereplicated" in h)
        i_inf = next(i for i, h in enumerate(low) if "inferred" in h and "genetic" in h)

        agg_genera = Counter()
        agg_domains = Counter()
        n_agglys = 0
        total_reassign_dist = Counter()
        other_moves_in_agglys = Counter()
        sample = []
        n_der = 0

        for row in reader:
            if len(row) <= max(i_inf, i_sp, i_der, i_dom):
                continue
            if row[i_der].strip().upper() not in ("TRUE", "1", "YES"):
                continue
            n_der += 1
            inf = row[i_inf].strip()
            if len(inf) != 64:
                continue
            sense_moves = []
            for pos in range(64):
                ic, sc = inf[pos], STD_STRING[pos]
                if ic == sc or ic == "?" or ic not in AA1TO3:
                    continue
                if sc == "*" or ic == "*":
                    continue
                sense_moves.append((CODON_ORDER[pos], sc, ic))
            has_agglys = any(c in ("AGG", "AGA") and AA1TO3.get(ic_from) is None and False
                             for c, ic_from, ic in sense_moves)  # placeholder
            agglys = [(c, s, t) for (c, s, t) in sense_moves
                      if c in ("AGG", "AGA") and t == "K"]
            if agglys:
                n_agglys += 1
                genus = row[i_sp].strip().split()[0] if row[i_sp].strip() else "?"
                agg_genera[genus] += 1
                agg_domains[row[i_dom].strip()] += 1
                total_reassign_dist[len(sense_moves)] += 1
                for (c, s, t) in sense_moves:
                    if not (c in ("AGG", "AGA") and t == "K"):
                        other_moves_in_agglys[f"{c}:{s}->{t}"] += 1
                if len(sample) < 12:
                    sample.append((row[i_dom].strip(), row[i_sp].strip(),
                                   [f"{c}:{s}->{t}" for c, s, t in sense_moves]))

    print(f"\nDereplicated genomes scanned: {n_der:,}")
    print(f"Genomes with AGG/AGA->Lys: {n_agglys}")
    print(f"\nDomain breakdown: {dict(agg_domains)}")
    print(f"\nDistinct genera among AGG/AGA->Lys genomes: {len(agg_genera)}")
    print("Top genera:")
    for g, n in agg_genera.most_common(15):
        print(f"   {g:24s} {n}")
    print(f"\nHow many TOTAL sense reassignments do these genomes carry?")
    for k in sorted(total_reassign_dist):
        print(f"   {k} sense move(s): {total_reassign_dist[k]} genomes")
    print(f"\nOTHER sense moves co-occurring in AGG->Lys genomes (artifact tell):")
    for m, n in other_moves_in_agglys.most_common(15):
        print(f"   {m:16s} {n}")
    print("\nSample genomes (domain | species | all sense moves):")
    for dom, sp, moves in sample:
        print(f"   {dom:9s} {sp:38s} {moves}")


if __name__ == "__main__":
    main()
