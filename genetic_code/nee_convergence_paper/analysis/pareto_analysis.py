"""
Pareto frontier analysis of genetic codes across 310 genomes.

For each genome, compute:
  - S3: third-position silent edges (from anticodon data)
  - D_sw: minimal superwobble tRNA count
  - Position relative to Pareto frontier
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from typing import Dict, Tuple
import os
import sys

# Add comparative_robustness to path
COMP_ROBUST_DIR = r'C:\Users\jonat\OneDrive\Documents\research_portfolio_complete\genetic_code\comparative_robustness'
sys.path.insert(0, COMP_ROBUST_DIR)

from metric import silent_edges
from wobble_decoding import decoding_set_size
from codes import STANDARD_CODE

DATA_DIR = r'C:\Users\jonat\OneDrive\Documents\research_portfolio_complete\genetic_code\nee_convergence_paper\data'
ANALYSIS_DIR = r'C:\Users\jonat\OneDrive\Documents\research_portfolio_complete\genetic_code\nee_convergence_paper\analysis'

CODON_TO_AA = STANDARD_CODE


def build_code_from_anticodons(organism: str, trna_df: pd.DataFrame) -> Dict[str, str]:
    """
    Build a genetic code from anticodon data.
    Returns a code dict {codon: amino_acid} based on standard code.
    """
    code = {}

    # Get organism data
    org_data = trna_df[trna_df['organism'] == organism].copy()

    for _, row in org_data.iterrows():
        codon = row['codon']  # DNA notation (e.g., 'GTT')

        # Convert to RNA and look up amino acid
        codon_rna = codon.replace('T', 'U')
        if codon_rna in CODON_TO_AA:
            aa = CODON_TO_AA[codon_rna]
            code[codon] = aa

    # Fill in any missing codons with standard code
    for codon, aa in CODON_TO_AA.items():
        codon_dna = codon.replace('U', 'T')
        if codon_dna not in code and aa != "Stop":
            code[codon_dna] = aa

    return code


def compute_s3_dsw(organism: str, trna_df: pd.DataFrame) -> Tuple[int, int]:
    """Compute S3 and D_sw for an organism."""
    code = build_code_from_anticodons(organism, trna_df)
    s3 = silent_edges(code, position=2)  # 3rd position (0-indexed)
    dsw = decoding_set_size(code, mode="superwobble")
    return s3, dsw


def compute_pareto_frontier(results_df: pd.DataFrame) -> pd.DataFrame:
    """Identify codes on the Pareto frontier."""
    on_frontier = []

    for idx, row in results_df.iterrows():
        s3_i, dsw_i = row['S3'], row['D_sw']
        dominated = False

        for jdx, other in results_df.iterrows():
            if jdx != idx:
                s3_j, dsw_j = other['S3'], other['D_sw']
                # Other dominates if: S3_j >= S3_i AND D_sw_j < D_sw_i
                if s3_j >= s3_i and dsw_j < dsw_i:
                    dominated = True
                    break

        on_frontier.append(not dominated)

    results_df['on_frontier'] = on_frontier
    return results_df


def distance_to_frontier(s3: float, dsw: float, frontier_codes: pd.DataFrame) -> float:
    """Compute distance from (s3, dsw) to Pareto frontier."""
    if len(frontier_codes) == 0:
        return np.nan

    # Normalize to [0, 1]
    all_s3 = pd.concat([frontier_codes['S3'], pd.Series([s3])])
    all_dsw = pd.concat([frontier_codes['D_sw'], pd.Series([dsw])])

    s3_min, s3_max = all_s3.min(), all_s3.max()
    dsw_min, dsw_max = all_dsw.min(), all_dsw.max()

    s3_norm = (s3 - s3_min) / (s3_max - s3_min) if s3_max > s3_min else 0
    dsw_norm = (dsw - dsw_min) / (dsw_max - dsw_min) if dsw_max > dsw_min else 0

    # Min distance to any frontier point
    min_dist = float('inf')
    for _, frow in frontier_codes.iterrows():
        s3_f = (frow['S3'] - s3_min) / (s3_max - s3_min) if s3_max > s3_min else 0
        dsw_f = (frow['D_sw'] - dsw_min) / (dsw_max - dsw_min) if dsw_max > dsw_min else 0
        dist = np.sqrt((s3_norm - s3_f)**2 + (dsw_norm - dsw_f)**2)
        min_dist = min(min_dist, dist)

    return min_dist


def main():
    print("=" * 70)
    print("PARETO FRONTIER CONVERGENCE ANALYSIS")
    print("=" * 70)

    # Load data
    taxids = pd.read_csv(os.path.join(DATA_DIR, 'scale_taxids.tsv'), sep='\t')
    trna_data = pd.read_csv(os.path.join(DATA_DIR, 'trna_scale_anticodons.tsv'), sep='\t')

    print(f"\nLoaded {len(taxids)} organisms")

    # Compute S3 and D_sw for each organism
    results = []
    failed = 0
    for idx, row in taxids.iterrows():
        organism = row['organism']
        taxid = row['taxid']

        try:
            s3, dsw = compute_s3_dsw(organism, trna_data)
            results.append({
                'organism': organism,
                'taxid': taxid,
                'S3': s3,
                'D_sw': dsw
            })

            if (idx + 1) % 50 == 0:
                print(f"  Processed {idx + 1}/{len(taxids)} organisms")
        except Exception as e:
            failed += 1
            if failed <= 5:
                print(f"  Warning: {organism} failed: {type(e).__name__}")

    results_df = pd.DataFrame(results)
    print(f"\nSuccessfully processed {len(results_df)}/{len(taxids)} organisms ({failed} failures)")

    # Identify Pareto frontier
    results_df = compute_pareto_frontier(results_df)
    frontier_count = results_df['on_frontier'].sum()
    print(f"Pareto frontier contains {frontier_count} codes ({100*frontier_count/len(results_df):.1f}%)")

    # Compute distances from frontier
    frontier_codes = results_df[results_df['on_frontier']].copy()
    results_df['dist_to_frontier'] = results_df.apply(
        lambda row: distance_to_frontier(row['S3'], row['D_sw'], frontier_codes),
        axis=1
    )

    # Save results
    out_file = os.path.join(ANALYSIS_DIR, 'pareto_results.csv')
    results_df.to_csv(out_file, index=False)
    print(f"\nResults saved to {out_file}")

    # Summary statistics
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)
    print(f"\nS3 (silent edges):")
    print(f"  Mean: {results_df['S3'].mean():.2f}")
    print(f"  Median: {results_df['S3'].median():.2f}")
    print(f"  Std: {results_df['S3'].std():.2f}")
    print(f"  Range: [{results_df['S3'].min()}, {results_df['S3'].max()}]")

    print(f"\nD_sw (superwobble tRNAs):")
    print(f"  Mean: {results_df['D_sw'].mean():.2f}")
    print(f"  Median: {results_df['D_sw'].median():.2f}")
    print(f"  Std: {results_df['D_sw'].std():.2f}")
    print(f"  Range: [{results_df['D_sw'].min()}, {results_df['D_sw'].max()}]")

    # Correlation
    corr = results_df['S3'].corr(results_df['D_sw'])
    print(f"\nCorr(S3, D_sw): {corr:.3f}")
    print(f"  (Negative = dual optimality holds across genomes)")

    # Frontier coverage
    print(f"\nPareto frontier coverage: {frontier_count}/{len(results_df)} ({100*frontier_count/len(results_df):.1f}%)")

    print("\n" + "=" * 70)


if __name__ == '__main__':
    main()
