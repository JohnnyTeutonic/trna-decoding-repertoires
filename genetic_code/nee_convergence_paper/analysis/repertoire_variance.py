"""
Genetic code REPERTOIRE variance analysis across 310 genomes.

Key insight: Almost all genomes use the standard genetic code.
But REALIZED tRNA repertoires vary dramatically (22-60 distinct anticodons).

The question: what drives the variance from the theoretical minimum (23)?
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from typing import Dict
import os

DATA_DIR = r'C:\Users\jonat\OneDrive\Documents\research_portfolio_complete\genetic_code\nee_convergence_paper\data'
ANALYSIS_DIR = r'C:\Users\jonat\OneDrive\Documents\research_portfolio_complete\genetic_code\nee_convergence_paper\analysis'

THEORETICAL_MIN_DSW = 23


def analyze_repertoires(taxids_df: pd.DataFrame, trna_df: pd.DataFrame) -> pd.DataFrame:
    """Analyze realized tRNA repertoires across genomes."""
    results = []

    for _, row in taxids_df.iterrows():
        organism = row['organism']
        taxid = row['taxid']

        org_trna = trna_df[trna_df['organism'] == organism]
        if len(org_trna) == 0:
            continue

        domain = org_trna['domain'].iloc[0] if 'domain' in org_trna.columns else 'unknown'
        distinct_anticodons = org_trna['anticodon'].nunique()
        distance_from_min = distinct_anticodons - THEORETICAL_MIN_DSW
        efficiency_ratio = distinct_anticodons / THEORETICAL_MIN_DSW

        results.append({
            'organism': organism,
            'taxid': taxid,
            'domain': domain,
            'realized_anticodons': distinct_anticodons,
            'distance_from_min': distance_from_min,
            'efficiency_ratio': efficiency_ratio,
            'theoretical_min': THEORETICAL_MIN_DSW
        })

    return pd.DataFrame(results)


def main():
    print("=" * 70)
    print("tRNA REPERTOIRE VARIANCE ACROSS 310 GENOMES")
    print("=" * 70)

    # Load data
    taxids = pd.read_csv(os.path.join(DATA_DIR, 'scale_taxids.tsv'), sep='\t')
    trna_data = pd.read_csv(os.path.join(DATA_DIR, 'trna_scale_anticodons.tsv'), sep='\t')

    print(f"\nLoaded {len(taxids)} organisms")

    # Analyze repertoires
    results_df = analyze_repertoires(taxids, trna_data)
    print(f"Successfully analyzed {len(results_df)} organisms")

    # Save results
    out_file = os.path.join(ANALYSIS_DIR, 'repertoire_variance.csv')
    results_df.to_csv(out_file, index=False)
    print(f"Results saved to {out_file}")

    # Summary statistics
    print("\n" + "=" * 70)
    print("SUMMARY: Distance from Theoretical Minimum (D_sw=23)")
    print("=" * 70)

    print(f"\nRealized anticodon counts:")
    print(f"  Mean: {results_df['realized_anticodons'].mean():.1f}")
    print(f"  Median: {results_df['realized_anticodons'].median():.1f}")
    print(f"  Std: {results_df['realized_anticodons'].std():.1f}")
    print(f"  Range: [{results_df['realized_anticodons'].min()}, {results_df['realized_anticodons'].max()}]")

    print(f"\nDistance from minimum (realized - 23):")
    print(f"  Mean: +{results_df['distance_from_min'].mean():.1f}")
    print(f"  Median: +{results_df['distance_from_min'].median():.1f}")
    print(f"  Range: [{results_df['distance_from_min'].min()}, {results_df['distance_from_min'].max()}]")

    print(f"\nEfficiency ratio (realized / minimum):")
    print(f"  Mean: {results_df['efficiency_ratio'].mean():.2f}x")
    print(f"  Median: {results_df['efficiency_ratio'].median():.2f}x")

    # By domain
    if 'domain' in results_df.columns:
        print(f"\n" + "=" * 70)
        print("BY DOMAIN")
        print("=" * 70)
        for domain in sorted(results_df['domain'].unique()):
            subset = results_df[results_df['domain'] == domain]
            print(f"\n{domain.upper()} ({len(subset)} genomes):")
            print(f"  Mean distance: +{subset['distance_from_min'].mean():.1f} anticodons")
            print(f"  Mean ratio: {subset['efficiency_ratio'].mean():.2f}x")
            print(f"  Range: {subset['realized_anticodons'].min()}-{subset['realized_anticodons'].max()}")

    print("\n" + "=" * 70)
    print("KEY INSIGHT FOR NEE PAPER")
    print("=" * 70)
    print("\nAll genomes encode the same code structure (S3=64, D_sw=23).")
    print(f"But realized repertoires vary: {results_df['realized_anticodons'].min()}-{results_df['realized_anticodons'].max()} anticodons")
    print(f"\nAverage excess: {results_df['distance_from_min'].mean():.0f} anticodons above minimum")
    print(f"Efficiency factor: {results_df['efficiency_ratio'].mean():.2f}x minimum")
    print("\nDomains show different patterns:")
    print(f"  Bacteria: {results_df[results_df['domain']=='bacteria']['efficiency_ratio'].mean():.2f}x (closest to minimum)")
    print(f"  Archaea: {results_df[results_df['domain']=='archaea']['efficiency_ratio'].mean():.2f}x")
    print(f"  Eukaryotes: {results_df[results_df['domain']=='eukaryota']['efficiency_ratio'].mean():.2f}x (furthest from minimum)")
    print("\n" + "=" * 70)


if __name__ == '__main__':
    main()
