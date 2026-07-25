"""
Visualization of tRNA repertoire convergence across 310 genomes.
"""

import pandas as pd
import os
import sys

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as np
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("WARNING: matplotlib not available; skipping visualizations")

DATA_DIR = r'C:\Users\jonat\OneDrive\Documents\research_portfolio_complete\genetic_code\nee_convergence_paper\data'
ANALYSIS_DIR = r'C:\Users\jonat\OneDrive\Documents\research_portfolio_complete\genetic_code\nee_convergence_paper\analysis'
FIGURE_DIR = r'C:\Users\jonat\OneDrive\Documents\research_portfolio_complete\genetic_code\nee_convergence_paper\figures'

def create_visualizations():
    """Create figures for the NEE paper."""
    if not HAS_MATPLOTLIB:
        print("Skipping visualizations (matplotlib not available)")
        return

    # Load results
    results = pd.read_csv(os.path.join(ANALYSIS_DIR, 'repertoire_variance.csv'))

    # Create figure with multiple subplots
    fig = plt.figure(figsize=(14, 10))

    # Plot 1: Distribution of distances from minimum, by domain
    ax1 = plt.subplot(2, 2, 1)
    domains = sorted(results['domain'].unique())
    colors = {'bacteria': '#1f77b4', 'archaea': '#ff7f0e', 'eukaryota': '#2ca02c'}

    for domain in domains:
        subset = results[results['domain'] == domain]
        ax1.hist(subset['distance_from_min'], bins=15, alpha=0.6,
                label=domain.capitalize(), color=colors.get(domain, 'gray'))

    ax1.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Theoretical minimum')
    ax1.set_xlabel('Distance from minimum (observed anticodons - 23)')
    ax1.set_ylabel('Number of genomes')
    ax1.set_title('A) Distribution of tRNA Repertoire Excess by Domain')
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Plot 2: Box plot by domain
    ax2 = plt.subplot(2, 2, 2)
    data_by_domain = [results[results['domain'] == d]['distance_from_min'].values
                     for d in domains]
    bp = ax2.boxplot(data_by_domain, labels=[d.capitalize() for d in domains],
                     patch_artist=True)

    for patch, domain in zip(bp['boxes'], domains):
        patch.set_facecolor(colors.get(domain, 'gray'))

    ax2.axhline(y=0, color='red', linestyle='--', linewidth=2)
    ax2.set_ylabel('Distance from minimum')
    ax2.set_title('B) Variance in tRNA Excess Across Domains')
    ax2.grid(alpha=0.3, axis='y')

    # Plot 3: Efficiency ratio by domain
    ax3 = plt.subplot(2, 2, 3)
    means = results.groupby('domain')['efficiency_ratio'].mean()
    stds = results.groupby('domain')['efficiency_ratio'].std()

    x_pos = range(len(domains))
    bars = ax3.bar(x_pos, [means[d] for d in domains],
                   yerr=[stds[d] for d in domains],
                   alpha=0.7, capsize=5)

    for bar, domain in zip(bars, domains):
        bar.set_color(colors.get(domain, 'gray'))

    ax3.axhline(y=1.0, color='red', linestyle='--', linewidth=2, label='Minimum')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([d.capitalize() for d in domains])
    ax3.set_ylabel('Efficiency ratio (observed/minimum)')
    ax3.set_title('C) Mean tRNA Excess Relative to Minimum')
    ax3.set_ylim([0, 2.5])
    ax3.legend()
    ax3.grid(alpha=0.3, axis='y')

    # Plot 4: Scatter: realized anticodons, colored by domain
    ax4 = plt.subplot(2, 2, 4)
    for domain in domains:
        subset = results[results['domain'] == domain]
        ax4.scatter(range(len(subset)), subset['realized_anticodons'].values,
                   alpha=0.6, s=50, label=domain.capitalize(),
                   color=colors.get(domain, 'gray'))

    ax4.axhline(y=23, color='red', linestyle='--', linewidth=2, label='Theoretical minimum')
    ax4.set_xlabel('Genome (sorted by domain)')
    ax4.set_ylabel('Realized anticodon count')
    ax4.set_title('D) tRNA Repertoire Sizes Across All Genomes')
    ax4.legend(loc='upper right')
    ax4.grid(alpha=0.3, axis='y')

    plt.tight_layout()

    # Save figure
    figfile = os.path.join(FIGURE_DIR, 'repertoire_convergence.png')
    plt.savefig(figfile, dpi=300, bbox_inches='tight')
    print(f"Saved: {figfile}")

    # Summary figure: domain means and ranges
    fig2, ax = plt.subplots(figsize=(10, 6))

    domain_data = []
    for domain in domains:
        subset = results[results['domain'] == domain]
        domain_data.append({
            'domain': domain,
            'mean': subset['realized_anticodons'].mean(),
            'min': subset['realized_anticodons'].min(),
            'max': subset['realized_anticodons'].max(),
            'n': len(subset)
        })

    domain_df = pd.DataFrame(domain_data)
    x = np.arange(len(domain_df))

    # Plot with error bars
    ax.errorbar(x, domain_df['mean'],
               yerr=[domain_df['mean'] - domain_df['min'],
                    domain_df['max'] - domain_df['mean']],
               fmt='o', markersize=10, capsize=5, capthick=2)

    ax.axhline(y=23, color='red', linestyle='--', linewidth=2, label='Theoretical minimum')
    ax.set_xticks(x)
    ax.set_xticklabels([f"{row['domain'].capitalize()}\n(n={int(row['n'])})"
                        for _, row in domain_df.iterrows()])
    ax.set_ylabel('Anticodon count')
    ax.set_title('tRNA Repertoire Patterns: Mean and Range by Domain')
    ax.set_ylim([0, 65])
    ax.legend()
    ax.grid(alpha=0.3, axis='y')

    figfile2 = os.path.join(FIGURE_DIR, 'domain_summary.png')
    plt.savefig(figfile2, dpi=300, bbox_inches='tight')
    print(f"Saved: {figfile2}")


if __name__ == '__main__':
    os.makedirs(FIGURE_DIR, exist_ok=True)
    create_visualizations()
    print("\nVisualization complete!")
