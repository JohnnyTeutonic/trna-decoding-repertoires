"""
Batch driver for fetch_expression: pull RNA-seq TPM + CDS for every matched
species that has an Expression Atlas *baseline* RNA-seq experiment, and write
data/expression/<key>.tsv for each.

Availability (discovered 2026-07, Expression Atlas + Ensembl):
  * Baseline RNA-seq EXISTS only for eukaryotes here: homo_sapiens, mus_musculus,
    danio_rerio, saccharomyces_cerevisiae.
  * NONE for the matched bacteria/archaea (bacillus_subtilis, escherichia_coli,
    mycobacterium_tuberculosis, methanocaldococcus_jannaschii,
    sulfolobus_solfataricus) or for plasmodium_falciparum -> those keep the
    plain-usage proxy in expression_weighted_decoding.py. Prokaryotic expression
    weighting would require per-study GEO/SRA datasets (a separate effort).

Run once (network):  python batch_fetch_expression.py
Then:                python expression_weighted_decoding.py
"""

from __future__ import annotations

import csv
import os
import traceback

import fetch_expression as fx

ATLAS = "https://ftp.ebi.ac.uk/pub/databases/microarray/data/atlas/experiments"
ENS = "https://ftp.ensembl.org/pub/release-111/fasta"

# key -> (Atlas baseline accession, CDS FASTA url). Yeast already done.
JOBS = {
    "homo_sapiens": (
        f"{ATLAS}/E-GTEX-8/E-GTEX-8-tpms.tsv",
        f"{ENS}/homo_sapiens/cds/Homo_sapiens.GRCh38.cds.all.fa.gz",
    ),
    "mus_musculus": (
        f"{ATLAS}/E-MTAB-7322/E-MTAB-7322-tpms.tsv",
        f"{ENS}/mus_musculus/cds/Mus_musculus.GRCm39.cds.all.fa.gz",
    ),
    "danio_rerio": (
        f"{ATLAS}/E-ERAD-475/E-ERAD-475-tpms.tsv",
        f"{ENS}/danio_rerio/cds/Danio_rerio.GRCz11.cds.all.fa.gz",
    ),
}


def run_one(key: str, tpm_url: str, cds_url: str) -> str:
    tpm = fx.parse_tpm(fx._maybe_gunzip(fx._download(tpm_url), tpm_url).decode("utf-8", "replace"))
    cds = fx.parse_cds_codons(fx._maybe_gunzip(fx._download(cds_url), cds_url).decode("utf-8", "replace"))
    weights = fx.build_weights(tpm, cds)
    os.makedirs(fx.EXPR_DIR, exist_ok=True)
    out = os.path.join(fx.EXPR_DIR, key + ".tsv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["codon", "tpm_weight"])
        for c in sorted(fx.SENSE):
            w.writerow([c, f"{weights[c]:.6f}"])
    hi = max(fx.SENSE, key=lambda c: weights[c])
    lo = min(fx.SENSE, key=lambda c: weights[c])
    return f"OK  {out}  (up {hi} x{weights[hi]:.2f} / down {lo} x{weights[lo]:.2f})"


def main() -> None:
    results = {}
    for key, (tpm_url, cds_url) in JOBS.items():
        print("\n" + "=" * 70)
        print(f"### {key}")
        print("=" * 70)
        try:
            results[key] = run_one(key, tpm_url, cds_url)
        except SystemExit as exc:      # fetch_expression uses sys.exit on data errors
            results[key] = f"FAIL (data): {exc}"
        except Exception as exc:       # noqa: BLE001 - report per species, keep going
            results[key] = f"FAIL: {exc}"
            traceback.print_exc()
    print("\n" + "#" * 70)
    print("BATCH SUMMARY")
    for key, msg in results.items():
        print(f"  {key:<26} {msg}")


if __name__ == "__main__":
    main()
