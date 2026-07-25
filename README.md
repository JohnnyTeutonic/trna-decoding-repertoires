# tRNA decoding repertoires: analysis and reproducibility artifact

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21548989.svg)](https://doi.org/10.5281/zenodo.21548989)

Code, data and generated results for:

> Reich J. *Genomic GC content and translational investment shape tRNA decoding
> repertoires above a reference combinatorial minimum.*

This repository regenerates every statistic, table and figure reported in the
manuscript from the supplied inputs.

**Archived release:** version 1.0.0, DOI
[10.5281/zenodo.21548989](https://doi.org/10.5281/zenodo.21548989).

## Reproduce

```bash
pip install -r genetic_code/comparative_robustness/requirements.txt
cd genetic_code/nee_convergence_paper/analysis
python regenerate.py
```

The driver runs the full pipeline (`paper_stats.py`, `revision_analysis.py`,
`make_figures.py`) and rewrites:

| Output | Contents |
|---|---|
| `analysis/paper_stats_results.txt` | every reported statistic, section by section (S0-S9) |
| `analysis/master_analysis_table.tsv` | genome-level audit table: organism, taxid, all predictors and responses, inclusion flags, tree coverage |
| `analysis/benchmark_23_channels.tsv` | the 23-channel reference benchmark |
| `analysis/reproducibility_manifest.json` | entry point, sources, seed, threshold |
| `manuscript/figure1.pdf`, `figure1.png` | Figure 1 |

The run is deterministic (species-cluster bootstrap seed `20260719`,
primary completeness threshold 20 distinct anticodons) and reproduces
`paper_stats_results.txt` byte for byte.

## Layout

```
genetic_code/
  comparative_robustness/      analysis engine (imported modules) + data/
  nee_convergence_paper/
    analysis/                  regenerate.py driver, revision analysis, result tables
    manuscript/                generated figure
```

Paths are relative and the directory structure is load bearing: `regenerate.py`
resolves the engine at `../../comparative_robustness`.

## Data provenance

| Input | Source | Licence |
|---|---|---|
| `data/trna_scale*.tsv` | tRNA gene inventories derived from GtRNAdb (Chan and Lowe 2016) | GtRNAdb terms |
| `data/madin_traits.csv` | Madin et al. 2020, *Scientific Data* 7:170, condensed prokaryotic trait compilation | CC BY 4.0 |
| `data/euk_gc.tsv` | per-assembly GC from the NCBI Datasets genome-report API | NCBI public domain |
| `data/scale_tree*.nwk`, `scale_taxids.tsv` | NCBI taxonomy topology (Grafen lengths) and a molecular-branch-length tree | NCBI public domain |

Redistributed third-party data is included so that the pipeline runs without
network access. Please cite the original sources listed above alongside this
repository.

## Not included

Inputs belonging to other manuscripts in the same programme are excluded to keep
this artifact scoped to the paper: the Codetta reassignment corpus and the SSU
sequence set used only for de novo tree construction. The trees those sequences
produce are included in built form (`scale_tree*.nwk`).

## Licence

Code is released under the MIT Licence (`LICENSE`). Redistributed data remains
under the licences of its original sources, listed above.
