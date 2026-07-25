"""
Fetch RNA-seq TPM + CDS and emit expression-weighted per-codon weights.
(Direction 1, the external-data upgrade for expression_weighted_decoding.py.)

Pipeline
--------
1. Download a per-gene TPM matrix (EBI Expression Atlas baseline experiment).
2. Download the matching CDS FASTA (Ensembl / Ensembl Genomes).
3. For each gene present in both, count its codons and accumulate
       weighted[c]   += TPM_gene * codoncount_gene[c]
       unweighted[c] +=            codoncount_gene[c]
4. Write data/expression/<key>.tsv with columns (codon, tpm_weight), where
       tpm_weight[c] = (weighted_freq[c] / unweighted_freq[c])   (mean-normalised)
   i.e. the multiplicative tilt that turns genomic codon usage into
   transcriptome-abundance-weighted codon usage. This is exactly the weight
   load_expression_weights() multiplies onto usage.tsv.

The output <key> must match the genus+species key used by
expression_weighted_decoding.py (e.g. "saccharomyces_cerevisiae").

Documented URL patterns (verify the accession before trusting a run)
--------------------------------------------------------------------
  TPM  (Expression Atlas baseline RNA-seq, stable FTP mirror):
    https://ftp.ebi.ac.uk/pub/databases/microarray/data/atlas/experiments/<ACC>/<ACC>-tpms.tsv
    Format: header "GeneID\tGene Name\t<group1>\t<group2>..."; each group cell
    is either a single value or a quantile summary "min,q1,median,q3,max"
    (parse_tpm takes the per-group median, then averages over groups).
    Find baseline accessions via https://www.ebi.ac.uk/gxa/json/experiments
    (filter experimentType == "Baseline" for your species).
  CDS  (Ensembl FTP):
    https://ftp.ensembl.org/pub/release-111/fasta/<species>/cds/<Species>.<assembly>.cds.all.fa.gz
    Ensembl Fungi/Plants/etc. live under ftp.ensemblgenomes.org.
    FASTA headers carry the gene id as a "gene:<ID>" token.

Verified working example (yeast; small, fast):
  python fetch_expression.py --key saccharomyces_cerevisiae \
    --tpm-url https://ftp.ebi.ac.uk/pub/databases/microarray/data/atlas/experiments/E-MTAB-8626/E-MTAB-8626-tpms.tsv \
    --cds-url https://ftp.ensembl.org/pub/release-111/fasta/saccharomyces_cerevisiae/cds/Saccharomyces_cerevisiae.R64-1-1.cds.all.fa.gz

Then re-run:  python expression_weighted_decoding.py   (now uses the TPM weights)

stdlib only (urllib, gzip). Network access required; nothing is fabricated -- if
a URL 404s the script says so and exits non-zero.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import os
import re
import sys
import urllib.request
from collections import defaultdict
from typing import Dict, Iterable, Tuple

import codes

SENSE = [c for c, a in codes.STANDARD_CODE.items() if a != "Stop"]
EXPR_DIR = os.path.join("data", "expression")
_UA = {"User-Agent": "genetic-code-research/1.0 (expression fetcher)"}
_GENE_RE = re.compile(r"gene:(\S+)")


def _strip_version(gene_id: str) -> str:
    return gene_id.split(".")[0].strip()


def _download(url: str) -> bytes:
    print(f"  GET {url}")
    req = urllib.request.Request(url, headers=_UA)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
    except Exception as exc:  # noqa: BLE001 - report and abort, never fabricate
        sys.exit(f"ERROR downloading {url}: {exc}")
    print(f"    {len(data):,} bytes")
    return data


def _maybe_gunzip(data: bytes, url: str) -> bytes:
    if url.endswith(".gz") or data[:2] == b"\x1f\x8b":
        return gzip.decompress(data)
    return data


# --------------------------------------------------------------------------
# Parsers
# --------------------------------------------------------------------------
def _cell_value(cell: str) -> float | None:
    """A TPM cell is either a single value or an Expression Atlas quantile
    summary 'min,q1,median,q3,max'. Return the median (robust to both)."""
    cell = cell.strip()
    if not cell:
        return None
    nums = []
    for tok in cell.split(","):
        tok = tok.strip()
        if tok:
            try:
                nums.append(float(tok))
            except ValueError:
                return None
    if not nums:
        return None
    nums.sort()
    return nums[len(nums) // 2]  # median


def parse_tpm(text: str) -> Dict[str, float]:
    """gene_id (version-stripped) -> mean over group columns of each group's
    median TPM. Handles both single-value and quantile-summary cells."""
    tpm: Dict[str, float] = {}
    header = None
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if header is None:
            header = parts  # GeneID, Gene Name, <group columns...>
            continue
        gene = _strip_version(parts[0])
        vals = [v for cell in parts[2:] if (v := _cell_value(cell)) is not None]
        if vals:
            tpm[gene] = sum(vals) / len(vals)
    if not tpm:
        sys.exit("ERROR: parsed 0 genes from TPM file (unexpected format).")
    print(f"  TPM: {len(tpm):,} genes")
    return tpm


def iter_fasta(text: str) -> Iterable[Tuple[str, str]]:
    header, seq = None, []
    for line in text.splitlines():
        if line.startswith(">"):
            if header is not None:
                yield header, "".join(seq)
            header, seq = line[1:], []
        else:
            seq.append(line.strip())
    if header is not None:
        yield header, "".join(seq)


def parse_cds_codons(text: str) -> Dict[str, Dict[str, int]]:
    """gene_id -> {codon: count}, summed over that gene's CDS transcripts."""
    per_gene: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    n_tx = 0
    for header, seq in iter_fasta(text):
        m = _GENE_RE.search(header)
        gene = _strip_version(m.group(1)) if m else _strip_version(header.split()[0])
        seq = seq.upper().replace("U", "T")
        n_tx += 1
        for i in range(0, len(seq) - 2, 3):
            codon = seq[i:i + 3]
            if codon in codes.STANDARD_CODE and "N" not in codon:
                per_gene[gene][codon] += 1
    print(f"  CDS: {n_tx:,} transcripts -> {len(per_gene):,} genes")
    return {g: dict(c) for g, c in per_gene.items()}


# --------------------------------------------------------------------------
# Core
# --------------------------------------------------------------------------
def build_weights(tpm: Dict[str, float],
                  cds: Dict[str, Dict[str, int]]) -> Dict[str, float]:
    weighted: Dict[str, float] = defaultdict(float)
    unweighted: Dict[str, float] = defaultdict(float)
    joined = 0
    for gene, counts in cds.items():
        if gene not in tpm:
            continue
        joined += 1
        w = tpm[gene]
        for c, n in counts.items():
            weighted[c] += w * n
            unweighted[c] += n
    if joined == 0:
        sys.exit("ERROR: 0 genes joined between TPM and CDS (gene-id mismatch). "
                 "Check that both use the same identifier namespace.")
    print(f"  joined genes (TPM & CDS): {joined:,}")

    wtot = sum(weighted.values()) or 1.0
    utot = sum(unweighted.values()) or 1.0
    ratios: Dict[str, float] = {}
    for c in SENSE:
        wf = weighted.get(c, 0.0) / wtot
        uf = unweighted.get(c, 0.0) / utot
        ratios[c] = (wf / uf) if uf > 0 else 1.0
    # mean-normalise so the average weight is 1 (weights only re-tilt usage)
    mean = sum(ratios.values()) / len(ratios)
    return {c: (r / mean if mean else 1.0) for c, r in ratios.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", required=True,
                    help="genus+species output key, e.g. saccharomyces_cerevisiae")
    ap.add_argument("--tpm-url", required=True, help="Expression Atlas tpms.tsv URL")
    ap.add_argument("--cds-url", required=True, help="Ensembl CDS FASTA(.gz) URL")
    args = ap.parse_args()

    print(f"[1/3] TPM matrix for {args.key}")
    tpm = parse_tpm(_maybe_gunzip(_download(args.tpm_url), args.tpm_url).decode("utf-8", "replace"))

    print(f"[2/3] CDS FASTA for {args.key}")
    cds = parse_cds_codons(_maybe_gunzip(_download(args.cds_url), args.cds_url).decode("utf-8", "replace"))

    print("[3/3] expression-weighted per-codon weights")
    weights = build_weights(tpm, cds)

    os.makedirs(EXPR_DIR, exist_ok=True)
    out = os.path.join(EXPR_DIR, args.key + ".tsv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["codon", "tpm_weight"])
        for c in sorted(SENSE):
            w.writerow([c, f"{weights[c]:.6f}"])
    hi = max(SENSE, key=lambda c: weights[c])
    lo = min(SENSE, key=lambda c: weights[c])
    print(f"\nwrote {out}")
    print(f"  most up-weighted codon:   {hi} x{weights[hi]:.2f}  ({codes.STANDARD_CODE[hi]})")
    print(f"  most down-weighted codon: {lo} x{weights[lo]:.2f}  ({codes.STANDARD_CODE[lo]})")
    print("  now re-run: python expression_weighted_decoding.py")


if __name__ == "__main__":
    main()
