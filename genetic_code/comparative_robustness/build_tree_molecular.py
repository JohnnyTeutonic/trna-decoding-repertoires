"""
Build a MOLECULAR phylogeny for the redundancy ~ genome-size PGLS, as a
topology-robustness check on the NCBI-taxonomy tree (see README, "Molecular-
tree robustness check"). Tips are labelled t<taxid> to match scale_pgls.py.

Marker: SSU rRNA -- 16S for Bacteria/Archaea, 18S for Eukaryota. SSU rRNA is
the canonical universal cross-domain phylogenetic marker (the molecule that
defined the three-domain tree), so a reviewer at a phylogenetics-literate venue
accepts it for a ~390-genome, all-three-domains panel.

Pipeline (each step cached / resumable):
  fetch : NCBI E-utilities (esearch+efetch, db=nuccore) -> one SSU rRNA per
          taxid, cached in data/ssu/<taxid>.fasta. Pure standard library,
          mirroring build_tree.py (no Biopython, no Selenium).
  align : prefer SINA against the SILVA seed (best, rRNA-structure-aware) if a
          pre-aligned FASTA is supplied via --aligned; otherwise MAFFT --auto
          if `mafft` is on PATH. Writes data/ssu/ssu_aligned.fasta.
  tree  : phylo_nj neighbour joining (JC69) on the alignment ->
          data/scale_tree_molecular.nwk (Newick parseable by phylo.py).

Then:
  python scale_pgls.py --molecular-tree data/scale_tree_molecular.nwk

Usage:
  python build_tree_molecular.py --all [--email you@x.org] [--api-key KEY]
  python build_tree_molecular.py --fetch        # just download SSU FASTA
  python build_tree_molecular.py --tree --aligned my_silva_alignment.fasta
  python build_tree_molecular.py --selftest     # offline, no network

NEE-grade note: MAFFT --auto on mixed 16S/18S is serviceable but not ideal;
the recommended route is SINA alignment against the SILVA SSU seed (curated,
secondary-structure-aware), fed back here with --aligned. Either way the tree
build and PGLS consumption are identical.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import phylo
import phylo_nj

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(THIS_DIR, "data")
SSU_DIR = os.path.join(DATA, "ssu")
TAXIDS_TSV = os.path.join(DATA, "scale_taxids.tsv")
UNALIGNED = os.path.join(SSU_DIR, "ssu_unaligned.fasta")
ALIGNED = os.path.join(SSU_DIR, "ssu_aligned.fasta")
TREE_OUT = os.path.join(DATA, "scale_tree_molecular.nwk")

ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

# SSU rRNA length window (bp). 16S ~1500, 18S ~1800; allow margin, exclude
# partial fragments and whole-genome/operon records.
MIN_LEN = 1000
MAX_LEN = 2500
N_CANDIDATES = 5  # efetch this many hits per taxid, keep the longest in-window


# ---------------------------------------------------------------------------
# FASTA I/O
# ---------------------------------------------------------------------------

def read_fasta(path: str) -> Dict[str, str]:
    """Read FASTA -> {header_first_token: sequence}. Uppercased."""
    seqs: Dict[str, str] = {}
    name: Optional[str] = None
    buf: List[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if name is not None:
                    seqs[name] = "".join(buf).upper()
                name = line[1:].split()[0] if len(line) > 1 else ""
                buf = []
            elif name is not None:
                buf.append(line.strip())
    if name is not None:
        seqs[name] = "".join(buf).upper()
    return seqs


def write_fasta(seqs: Dict[str, str], path: str, width: int = 70) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for name, seq in seqs.items():
            fh.write(f">{name}\n")
            for i in range(0, len(seq), width):
                fh.write(seq[i:i + width] + "\n")


# ---------------------------------------------------------------------------
# Taxid input
# ---------------------------------------------------------------------------

def load_taxids(path: str = TAXIDS_TSV) -> List[int]:
    """Read data/scale_taxids.tsv (organism<TAB>taxid). Returns unique taxids."""
    out: List[int] = []
    seen = set()
    with open(path, "r", encoding="utf-8") as fh:
        header = next(fh, "")
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            try:
                tid = int(parts[1])
            except ValueError:
                continue
            if tid not in seen:
                seen.add(tid)
                out.append(tid)
    return out


# ---------------------------------------------------------------------------
# NCBI E-utilities fetch (mirrors build_tree.py conventions)
# ---------------------------------------------------------------------------

def _eutils_get(url: str, retries: int = 3, timeout: int = 60) -> str:
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "comparative-robustness/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except Exception as exc:  # transient network/HTTP -> backoff + retry
            last = exc
            time.sleep(1.0 + attempt)
    raise RuntimeError(f"E-utilities request failed after {retries} tries: {last}")


def _params(extra: Dict[str, str], email: Optional[str],
            api_key: Optional[str]) -> str:
    p = {"tool": "comparative-robustness"}
    p.update(extra)
    if email:
        p["email"] = email
    if api_key:
        p["api_key"] = api_key
    return urllib.parse.urlencode(p)


def resolve_species_taxids(taxids: List[int], email: Optional[str],
                           api_key: Optional[str]) -> Dict[int, int]:
    """Map each (often strain-level) taxid to its species-level taxid.

    Bacterial/archaeal 16S is deposited at the species level, not under a
    strain taxid, so `txid<strain>[Organism:exp]` (which only searches the
    strain's own subtree) misses most records. Searching the species taxid's
    subtree recovers them. SSU rRNA is ~invariant within a species, so a
    species-level SSU is a valid representative for a strain. Cached in
    data/ssu/taxid_to_species.tsv."""
    cache = os.path.join(SSU_DIR, "taxid_to_species.tsv")
    mapping: Dict[int, int] = {}
    if os.path.exists(cache):
        with open(cache, "r", encoding="utf-8") as fh:
            for line in fh:
                a, b = line.split()
                mapping[int(a)] = int(b)
    todo = [t for t in taxids if t not in mapping]
    os.makedirs(SSU_DIR, exist_ok=True)
    for i in range(0, len(todo), 100):
        chunk = todo[i:i + 100]
        url = EFETCH + "?" + _params(
            {"db": "taxonomy", "id": ",".join(str(t) for t in chunk),
             "retmode": "xml"}, email, api_key)
        root = ET.fromstring(_eutils_get(url))
        for taxon in root.findall("Taxon"):
            tid = int(taxon.findtext("TaxId"))
            sp = None
            if (taxon.findtext("Rank") or "").lower() == "species":
                sp = tid
            else:
                lex = taxon.find("LineageEx")
                if lex is not None:
                    for anc in lex.findall("Taxon"):
                        if (anc.findtext("Rank") or "").lower() == "species":
                            sp = int(anc.findtext("TaxId"))
                            break
            mapping[tid] = sp if sp else tid
        time.sleep(0.12 if api_key else 0.4)
    # any taxid the API did not return falls back to itself
    for t in taxids:
        mapping.setdefault(t, t)
    with open(cache, "w", encoding="utf-8") as fh:
        for a in sorted(mapping):
            fh.write(f"{a}\t{mapping[a]}\n")
    return mapping


def esearch_ssu(taxid: int, email: Optional[str],
                api_key: Optional[str]) -> List[str]:
    """Return up to N_CANDIDATES nuccore IDs for this taxon's SSU rRNA."""
    query = (
        f"txid{taxid}[Organism:exp] AND "
        f"(16S ribosomal RNA[Title] OR 18S ribosomal RNA[Title] OR "
        f"small subunit ribosomal RNA[Title]) AND "
        f"{MIN_LEN}:{MAX_LEN}[SLEN]"
    )
    url = ESEARCH + "?" + _params(
        {"db": "nuccore", "term": query, "retmax": str(N_CANDIDATES)},
        email, api_key)
    xml = _eutils_get(url)
    root = ET.fromstring(xml)
    return [e.text for e in root.findall(".//IdList/Id") if e.text]


def efetch_fasta(ids: List[str], email: Optional[str],
                 api_key: Optional[str]) -> Dict[str, str]:
    if not ids:
        return {}
    url = EFETCH + "?" + _params(
        {"db": "nuccore", "id": ",".join(ids), "rettype": "fasta",
         "retmode": "text"}, email, api_key)
    text = _eutils_get(url)
    # parse multi-FASTA from text
    seqs: Dict[str, str] = {}
    name = None
    buf: List[str] = []
    for line in text.splitlines():
        if line.startswith(">"):
            if name is not None:
                seqs[name] = "".join(buf).upper()
            name = line[1:].split()[0]
            buf = []
        elif name is not None:
            buf.append(line.strip())
    if name is not None:
        seqs[name] = "".join(buf).upper()
    return seqs


def pick_best(seqs: Dict[str, str]) -> Optional[str]:
    """Longest sequence within the SSU length window."""
    best = None
    best_len = -1
    for s in seqs.values():
        n = len(s.replace("-", "").replace("N", ""))
        if MIN_LEN <= n <= MAX_LEN and n > best_len:
            best, best_len = s, n
    return best


def fetch_all(taxids: List[int], email: Optional[str], api_key: Optional[str],
              limit: int = -1, species_level: bool = True) -> Dict[str, str]:
    """Fetch one SSU rRNA per taxid into data/ssu/<taxid>.fasta (cached),
    then assemble data/ssu/ssu_unaligned.fasta with headers t<taxid>.

    With species_level=True (default), the SSU search uses each taxid's
    species-level taxid (recovers strain taxids whose 16S is deposited at the
    species level); the tip label stays t<original taxid>."""
    os.makedirs(SSU_DIR, exist_ok=True)
    sleep = 0.12 if api_key else 0.4  # respect 10/s (key) or 3/s (no key)
    if limit > 0:
        taxids = taxids[:limit]
    sp_map: Dict[int, int] = {}
    if species_level:
        print(f"[fetch] resolving species-level taxids for {len(taxids)} taxa ...")
        sp_map = resolve_species_taxids(taxids, email, api_key)
    collected: Dict[str, str] = {}
    n_fetched = n_cached = n_missing = 0
    for k, tid in enumerate(taxids):
        cache = os.path.join(SSU_DIR, f"{tid}.fasta")
        if os.path.exists(cache):
            d = read_fasta(cache)
            if d:
                collected[f"t{tid}"] = next(iter(d.values()))
                n_cached += 1
                continue
        search_tid = sp_map.get(tid, tid)
        try:
            ids = esearch_ssu(search_tid, email, api_key)
            time.sleep(sleep)
            seqs = efetch_fasta(ids, email, api_key)
            time.sleep(sleep)
        except Exception as exc:
            print(f"  [{k+1}/{len(taxids)}] taxid {tid}: fetch error: {exc}")
            n_missing += 1
            continue
        best = pick_best(seqs)
        if best is None:
            print(f"  [{k+1}/{len(taxids)}] taxid {tid}: no SSU in window")
            n_missing += 1
            continue
        write_fasta({f"t{tid}": best}, cache)
        collected[f"t{tid}"] = best
        n_fetched += 1
        if (k + 1) % 25 == 0:
            print(f"  ... {k+1}/{len(taxids)} "
                  f"(fetched {n_fetched}, cached {n_cached}, missing {n_missing})")
    write_fasta(collected, UNALIGNED)
    print(f"[fetch] {len(collected)} SSU sequences "
          f"(fetched {n_fetched}, cached {n_cached}, missing {n_missing}) "
          f"-> {UNALIGNED}")
    return collected


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------

def align_mafft(in_fasta: str = UNALIGNED, out_fasta: str = ALIGNED) -> bool:
    """Align with MAFFT if available. Returns True on success."""
    mafft = shutil.which("mafft")
    if not mafft:
        print("[align] MAFFT not found on PATH.")
        print("  Recommended (NEE-grade): align SSU rRNA with SINA against the")
        print("  SILVA seed, then: python build_tree_molecular.py --tree "
              "--aligned <silva_alignment.fasta>")
        print("  Quick route: install MAFFT (e.g. `sudo apt install mafft` or")
        print("  `conda install -c bioconda mafft`) and re-run --align.")
        return False
    print(f"[align] running MAFFT --auto on {in_fasta} ...")
    with open(out_fasta, "w", encoding="utf-8") as out:
        proc = subprocess.run([mafft, "--auto", in_fasta],
                              stdout=out, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        print(f"[align] MAFFT failed: {proc.stderr[-500:]}")
        return False
    print(f"[align] wrote {out_fasta}")
    return True


# ---------------------------------------------------------------------------
# Tree
# ---------------------------------------------------------------------------

def build_tree(aligned_fasta: str = ALIGNED, out: str = TREE_OUT) -> str:
    aln = read_fasta(aligned_fasta)
    lengths = {len(s) for s in aln.values()}
    if len(lengths) != 1:
        raise ValueError(
            f"alignment not rectangular: sequence lengths {sorted(lengths)}. "
            "Run an aligner first (--align) or supply --aligned.")
    if len(aln) < 3:
        raise ValueError(f"need >=3 aligned sequences, got {len(aln)}")
    newick = phylo_nj.build_from_alignment(aln, model="jc")
    # sanity: must parse with the project's Newick parser
    phylo.parse_newick(newick)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(newick + "\n")
    print(f"[tree] neighbour-joining on {len(aln)} taxa -> {out}")
    return newick


# ---------------------------------------------------------------------------
# Offline self-test (no network, no MAFFT)
# ---------------------------------------------------------------------------

def _self_test() -> None:
    import tempfile

    # FASTA round-trip (incl. wrapped lines, lowercase, header extra tokens).
    seqs = {"t1": "ACGTACGTAC", "t2": "ACGTACGTAT", "t3": "TTTTGGGGCC"}
    with tempfile.TemporaryDirectory() as tmp:
        fp = os.path.join(tmp, "x.fasta")
        write_fasta(seqs, fp, width=4)
        back = read_fasta(fp)
        assert back == seqs, (back, seqs)

        # header with description is truncated to first token
        with open(fp, "w", encoding="utf-8") as fh:
            fh.write(">t9 some description here\nACGT\nACGT\n")
        assert read_fasta(fp) == {"t9": "ACGTACGT"}

    # pick_best honours the length window and prefers the longest in-window.
    short = "A" * (MIN_LEN - 5)
    good = "C" * (MIN_LEN + 50)
    better = "G" * (MIN_LEN + 300)
    huge = "T" * (MAX_LEN + 100)
    assert pick_best({"a": short, "b": good, "c": better, "d": huge}) == better
    assert pick_best({"a": short, "d": huge}) is None

    # tree build from a tiny aligned set: tips are t<id>, two clear sisters,
    # and the Newick round-trips through phylo.parse_newick.
    aln = {
        "t100": "AAAAAAAAAAAAAAAAAAAA",
        "t101": "AAAAAAAAAAAAAAAAAAAT",   # sister of t100
        "t200": "GGGGGGGGGGGGGGGGGGGG",
        "t201": "GGGGGGGGGGGGGGGGGGGC",   # sister of t200
    }
    with tempfile.TemporaryDirectory() as tmp:
        af = os.path.join(tmp, "aln.fasta")
        tp = os.path.join(tmp, "tree.nwk")
        write_fasta(aln, af)
        nwk = build_tree(af, tp)
    parsed = phylo.parse_newick(nwk)
    tips = set(phylo._tip_depths(parsed))
    assert tips == {"t100", "t101", "t200", "t201"}, tips

    def tipset(node):
        if not node["children"]:
            return frozenset([node["name"]])
        s = frozenset()
        for c in node["children"]:
            s |= tipset(c)
        return s

    clades = set()

    def collect(node):
        if node["children"]:
            clades.add(tipset(node))
            for c in node["children"]:
                collect(c)

    collect(parsed)
    assert (frozenset(["t100", "t101"]) in clades
            or frozenset(["t200", "t201"]) in clades), clades

    # non-rectangular alignment is rejected
    with tempfile.TemporaryDirectory() as tmp:
        af = os.path.join(tmp, "bad.fasta")
        write_fasta({"t1": "ACGT", "t2": "ACG", "t3": "ACGTA"}, af)
        try:
            build_tree(af, os.path.join(tmp, "t.nwk"))
            raise AssertionError("expected ValueError on ragged alignment")
        except ValueError:
            pass

    print("build_tree_molecular self-test OK: FASTA I/O, SSU length filter, "
          "NJ tree build (t<taxid> tips, correct sisters, parses), and "
          "ragged-alignment rejection.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build SSU-rRNA molecular tree.")
    ap.add_argument("--all", action="store_true",
                    help="fetch -> align (MAFFT) -> tree")
    ap.add_argument("--fetch", action="store_true", help="download SSU FASTA")
    ap.add_argument("--align", action="store_true",
                    help="align ssu_unaligned.fasta with MAFFT")
    ap.add_argument("--tree", action="store_true",
                    help="build NJ tree from the alignment")
    ap.add_argument("--aligned", default=None,
                    help="use this pre-aligned FASTA (e.g. SINA/SILVA output) "
                         "for the tree step instead of MAFFT output")
    ap.add_argument("--email", default=None, help="polite Entrez identification")
    ap.add_argument("--api-key", default=None, dest="api_key",
                    help="NCBI API key (raises rate limit to 10/s)")
    ap.add_argument("--limit", type=int, default=-1,
                    help="only the first N taxids (debugging)")
    ap.add_argument("--no-species-level", action="store_false",
                    dest="species_level",
                    help="search the exact taxid instead of its species-level "
                         "taxid (lower coverage for strain taxids)")
    ap.add_argument("--selftest", action="store_true",
                    help="run the offline self-test and exit")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.selftest:
        _self_test()
        return

    did = False
    if args.all or args.fetch:
        fetch_all(load_taxids(), args.email, args.api_key, limit=args.limit,
                  species_level=args.species_level)
        did = True
    if args.all or args.align:
        if not align_mafft():
            if not args.aligned:
                sys.exit("[align] no alignment produced; supply --aligned or "
                         "install MAFFT.")
        did = True
    if args.all or args.tree:
        build_tree(args.aligned or ALIGNED, TREE_OUT)
        print("\nNext: python scale_pgls.py --molecular-tree "
              f"{os.path.relpath(TREE_OUT, THIS_DIR)}")
        did = True
    if not did:
        print("Nothing to do. Use --all, --fetch, --align, --tree, or "
              "--selftest. See --help.")


if __name__ == "__main__":
    main()
