r"""
Fetch per-genome GC content for the eukaryote genomes in the tRNA dataset, to close
the stated gap in the tRNA-repertoire-drivers paper (Madin traits cover prokaryotes
only, so the eukaryote GC->diversity relationship could previously only be inferred
from the ABSENCE of a wobble-composition coupling, not tested directly).

Source: NCBI Datasets API v2 genome dataset_report by taxon; we take the GC percent
of a representative RefSeq (else GenBank) assembly per taxid. Results cache to
data/euk_gc.tsv so reruns are offline.

Run:  python fetch_euk_gc.py
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from typing import Dict, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
TAXIDS = os.path.join(DATA, "scale_taxids.tsv")
TRNA_SCALE = os.path.join(DATA, "trna_scale.tsv")
OUT = os.path.join(DATA, "euk_gc.tsv")
API = "https://api.ncbi.nlm.nih.gov/datasets/v2alpha/genome/taxon/{}/dataset_report"


def _get(url: str, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "comparative-robustness/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def euk_organisms() -> set:
    orgs = set()
    with open(TRNA_SCALE, encoding="utf-8") as fh:
        next(fh, None)
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2 and p[1].strip().lower() == "eukaryota":
                orgs.add(p[0].strip())
    return orgs


def load_taxids(orgs: set) -> Dict[str, int]:
    out = {}
    with open(TAXIDS, encoding="utf-8") as fh:
        next(fh, None)
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2 and p[0].strip() in orgs:
                try:
                    out[p[0].strip()] = int(p[1])
                except ValueError:
                    pass
    return out


def gc_for_taxid(taxid: int) -> Optional[float]:
    url = API.format(taxid) + "?page_size=20"
    try:
        data = json.loads(_get(url).decode("utf-8", "replace"))
    except Exception as e:
        print(f"    taxid {taxid}: request failed ({e!r})")
        return None
    reports = data.get("reports", []) or []
    # prefer RefSeq, then reference/representative, then anything with gc_percent
    def gc_of(rep):
        st = rep.get("assembly_stats", {}) or {}
        v = st.get("gc_percent")
        try:
            return float(v)
        except (TypeError, ValueError):
            return None
    ranked = sorted(
        reports,
        key=lambda r: (
            0 if (r.get("assembly_info", {}) or {}).get("refseq_category") else 1,
            0 if str((r.get("source_database") or "")).upper().find("REFSEQ") >= 0 else 1,
        ),
    )
    for rep in ranked:
        g = gc_of(rep)
        if g is not None:
            return g / 100.0 if g > 1.5 else g
    return None


def load_cache() -> Dict[str, float]:
    cache = {}
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as fh:
            next(fh, None)
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) >= 3 and p[2]:
                    try:
                        cache[p[0]] = float(p[2])
                    except ValueError:
                        pass
    return cache


def main():
    orgs = euk_organisms()
    taxids = load_taxids(orgs)
    cache = load_cache()
    print(f"eukaryote organisms: {len(orgs)}   with taxid: {len(taxids)}   "
          f"cached GC: {len(cache)}")
    rows = {}
    with open(TAXIDS, encoding="utf-8") as fh:  # noqa: keep order stable
        pass
    for org, tid in taxids.items():
        if org in cache:
            rows[org] = (tid, cache[org])
            continue
        gc = gc_for_taxid(tid)
        rows[org] = (tid, gc)
        print(f"  {org:45s} taxid={tid:<8} GC={gc}")
        time.sleep(0.34)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("organism\ttaxid\tgc_content\n")
        for org, (tid, gc) in sorted(rows.items()):
            fh.write(f"{org}\t{tid}\t{'' if gc is None else f'{gc:.4f}'}\n")
    got = sum(1 for _, (_, g) in rows.items() if g is not None)
    print(f"\nWrote {OUT}: {got}/{len(rows)} eukaryote genomes with GC.")


if __name__ == "__main__":
    main()
