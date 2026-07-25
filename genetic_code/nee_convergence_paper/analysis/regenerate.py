from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2] / "comparative_robustness"
sys.path.insert(0, str(PROJECT_DIR))

import make_figures
import paper_stats
import revision_analysis


def main() -> None:
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        paper_stats.main()
        revision_analysis.main()
        make_figures.main()
    text = output.getvalue()
    print(text, end="")
    result_dir = Path(__file__).resolve().parent
    (result_dir / "paper_stats_results.txt").write_text(text, encoding="utf-8")
    manifest = {
        "entry_point": "genetic_code/nee_convergence_paper/analysis/regenerate.py",
        "analysis_sources": [
            "genetic_code/comparative_robustness/paper_stats.py",
            "genetic_code/nee_convergence_paper/analysis/revision_analysis.py",
        ],
        "data_directory": "genetic_code/comparative_robustness/data",
        "results": [
            "genetic_code/nee_convergence_paper/analysis/paper_stats_results.txt",
            "genetic_code/nee_convergence_paper/analysis/master_analysis_table.tsv",
            "genetic_code/nee_convergence_paper/analysis/benchmark_23_channels.tsv",
            "genetic_code/nee_convergence_paper/manuscript/figure1.pdf",
            "genetic_code/nee_convergence_paper/manuscript/figure1.png",
        ],
        "primary_completeness_threshold": 20,
        "bootstrap_seed": 20260719,
    }
    (result_dir / "reproducibility_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
